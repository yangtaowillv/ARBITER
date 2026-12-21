from __future__ import annotations

from typing import Dict, Iterable

import torch
from torch import nn
import torch.nn.functional as F


STATE_B, STATE_P, STATE_N, STATE_U = 0, 1, 2, 3

GAIN_TARGETS = (
    (0.0, 1.0, -1.0, -1.0),
    (1.0, 0.0, 1.0, -1.0),
    (-1.0, 1.0, 0.0, -1.0),
    (-1.0, -1.0, -1.0, 0.0),
)


class RegionComparison(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_regions: int = 4,
        rff_features: int = 256,
        bandwidths: Iterable[float] = (0.5, 1.0, 2.0, 4.0),
    ) -> None:
        super().__init__()
        bandwidths = tuple(float(b) for b in bandwidths)
        if not bandwidths or any(b <= 0 for b in bandwidths):
            raise ValueError("bandwidths must be positive")
        if num_regions <= 0 or rff_features < len(bandwidths):
            raise ValueError("invalid random Fourier feature configuration")

        self.hidden_size = hidden_size
        self.num_regions = num_regions
        self.rff_features = rff_features

        per_group = (rff_features + len(bandwidths) - 1) // len(bandwidths)
        omega, psi = [], []
        for b in bandwidths:
            omega.append(torch.randn(hidden_size, per_group) / b)
            psi.append(torch.rand(per_group) * (2.0 * torch.pi))
        self.register_buffer("omega", torch.cat(omega, dim=1)[:, :rff_features], persistent=True)
        self.register_buffer("psi", torch.cat(psi, dim=0)[:rff_features], persistent=True)

        self.kernel_projection = nn.Sequential(
            nn.LayerNorm(rff_features),
            nn.Linear(rff_features, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.token_norm = nn.LayerNorm(hidden_size)

    def phi(self, tokens: torch.Tensor) -> torch.Tensor:
        tokens = F.layer_norm(tokens.float(), (tokens.size(-1),))
        projected = torch.einsum("bnd,df->bnf", tokens, self.omega.float())
        return (2.0 / self.rff_features) ** 0.5 * torch.cos(projected + self.psi.float())

    @staticmethod
    def _weighted_mean(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        numerator = torch.einsum("bnr,bnf->brf", weights, values.float())
        denominator = weights.sum(dim=1).unsqueeze(-1).clamp_min(1e-6)
        return numerator / denominator

    def forward(
        self,
        current_tokens: torch.Tensor,
        prior_tokens: torch.Tensor,
        current_membership: torch.Tensor,
        prior_membership: torch.Tensor,
        has_prior_image: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        current = current_tokens[:, 1:]
        prior = prior_tokens[:, 1:]
        n = min(current.size(1), prior.size(1))
        current, prior = current[:, :n], prior[:, :n]
        alpha_cur = current_membership[:, :n].float()
        alpha_pri = prior_membership[:, :n].float()

        mu_diff = self._weighted_mean(self.phi(current), alpha_cur) - self._weighted_mean(self.phi(prior), alpha_pri)
        mean_diff = self._weighted_mean(current, alpha_cur) - self._weighted_mean(prior, alpha_pri)
        region_mmd = mu_diff.square().sum(-1)

        dtype = self.kernel_projection[1].weight.dtype
        xi = self.token_norm(self.kernel_projection(mu_diff.to(dtype)) + mean_diff.to(dtype))

        mask = has_prior_image.to(device=current_tokens.device, dtype=torch.bool)
        return {
            "tokens": (xi * mask[:, None, None]).to(current_tokens.dtype),
            "region_mmd": region_mmd.to(current_tokens.dtype) * mask[:, None],
        }


class FindingArbitration(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_findings: int = 18,
        num_heads: int = 8,
        gate_slope_init: float = 6.0,
        gate_threshold_init: float = 0.15,
        transition_decay_init: float = 3.5,
    ) -> None:
        super().__init__()
        self.num_findings = num_findings
        self.clinical_queries = nn.Parameter(torch.randn(num_findings, hidden_size) * 0.02)

        self.read_prior = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True)
        self.read_obs = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True)
        self.read_delta = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True)
        self.read_disagreement = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True)
        self.norm_prior = nn.LayerNorm(hidden_size)
        self.norm_obs = nn.LayerNorm(hidden_size)
        self.norm_delta = nn.LayerNorm(hidden_size)
        self.norm_disagreement = nn.LayerNorm(hidden_size)

        self.f_prior = nn.Linear(hidden_size, 1)
        self.f_obs = nn.Linear(hidden_size, 1)
        self.f_disagreement = nn.Linear(hidden_size, 1)
        self.eta = nn.Parameter(torch.tensor(-4.0))

        self.state_classifier = nn.Linear(hidden_size, 4)

        self.beta = nn.Parameter(torch.tensor(gate_slope_init))
        self.tau = nn.Parameter(torch.tensor(gate_threshold_init))

        self.gamma = nn.Parameter(torch.tensor(transition_decay_init))
        self.f_dir = nn.Linear(hidden_size, 1)

    @staticmethod
    def _read(queries, memory, attention, norm):
        attended, _ = attention(queries, memory, memory, need_weights=False)
        return norm(queries + attended)

    def forward(
        self,
        prior_memory: torch.Tensor,
        obs_memory: torch.Tensor,
        delta_memory: torch.Tensor,
        disagreement_memory: torch.Tensor | None,
        arbitration_available: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        batch_size = obs_memory.size(0)
        q = self.clinical_queries.unsqueeze(0).expand(batch_size, -1, -1)

        s_prior = self._read(q, prior_memory, self.read_prior, self.norm_prior)
        s_obs = self._read(q, obs_memory, self.read_obs, self.norm_obs)
        e_delta = self._read(q, delta_memory, self.read_delta, self.norm_delta)

        v_prior = F.softplus(self.f_prior(s_prior)) + 1e-6
        v_obs_base = F.softplus(self.f_obs(s_obs))
        if disagreement_memory is None:
            u = torch.zeros_like(s_obs)
            v_disagreement = torch.zeros_like(v_obs_base)
        else:
            u = self._read(q, disagreement_memory, self.read_disagreement, self.norm_disagreement)
            v_disagreement = F.softplus(self.f_disagreement(u))
        v_obs = v_obs_base + F.softplus(self.eta) * v_disagreement + 1e-6

        rho = v_prior / (v_prior + v_obs)

        logits_prior = self.state_classifier(s_prior)
        logits_obs = self.state_classifier(s_obs)
        pi_prior = F.softmax(logits_prior.float(), dim=-1)
        pi_obs = F.softmax(logits_obs.float(), dim=-1)

        p_prior, n_prior = pi_prior[..., STATE_P], pi_prior[..., STATE_B] + pi_prior[..., STATE_N]
        p_obs, n_obs = pi_obs[..., STATE_P], pi_obs[..., STATE_B] + pi_obs[..., STATE_N]
        kappa_new = n_prior * p_obs
        kappa_resolved = p_prior * n_obs
        kappa = (kappa_new + kappa_resolved).clamp(0.0, 1.0)

        beta = F.softplus(self.beta) + 0.1
        tau = torch.sigmoid(self.tau) * 0.4
        c = torch.sigmoid((kappa - tau) * beta).unsqueeze(-1).to(s_obs.dtype)

        gain = rho * c
        available = arbitration_available.to(device=gain.device, dtype=torch.bool)
        gain = torch.where(available[:, None, None], gain, torch.ones_like(gain))

        s_updated = (1.0 - gain) * s_prior + gain * s_obs
        e_gated = e_delta * c
        logits_updated = self.state_classifier(s_updated)

        gamma = F.softplus(self.gamma) + 1.0
        nu_stable = torch.exp(-gamma * kappa).clamp(1e-4, 1.0 - 1e-4)
        zeta = torch.sigmoid(
            self.f_dir(e_delta).squeeze(-1).float()
            + (torch.log(kappa_new + 1e-4) - torch.log(kappa_resolved + 1e-4))
        )
        nu = torch.stack([(1.0 - nu_stable) * (1.0 - zeta), nu_stable, (1.0 - nu_stable) * zeta], dim=-1)
        transition_logits = nu.clamp_min(1e-7).log().to(s_obs.dtype)

        return {
            "prior_state": s_prior,
            "observation_state": s_obs,
            "updated_state": s_updated,
            "comparison_evidence": e_delta,
            "gated_evidence": e_gated,
            "disagreement_cue": u,
            "conflict": kappa.to(s_obs.dtype),
            "conflict_gate": c.squeeze(-1),
            "reliability": rho.squeeze(-1),
            "gain": gain.squeeze(-1),
            "prior_uncertainty": v_prior.squeeze(-1),
            "observation_uncertainty": v_obs.squeeze(-1),
            "prior_state_logits": logits_prior,
            "observation_state_logits": logits_obs,
            "updated_state_logits": logits_updated,
            "transition_logits": transition_logits,
        }


def state_loss(logits: torch.Tensor, labels: torch.Tensor | None) -> torch.Tensor:
    if labels is None:
        return logits.sum() * 0.0
    labels = labels.to(device=logits.device, dtype=torch.long)
    valid = (labels >= 0) & (labels < logits.size(-1))
    if not valid.any():
        return logits.sum() * 0.0
    return F.cross_entropy(logits[valid], labels[valid])


def transition_loss(logits: torch.Tensor, labels: torch.Tensor | None) -> torch.Tensor:
    if labels is None:
        return logits.sum() * 0.0
    labels = labels.to(device=logits.device, dtype=torch.long)
    valid = (labels >= -1) & (labels <= 1)
    if not valid.any():
        return logits.sum() * 0.0
    return F.cross_entropy(logits[valid], labels[valid] + 1)


def gain_loss(
    gain: torch.Tensor,
    current_labels: torch.Tensor | None,
    prior_labels: torch.Tensor | None,
) -> torch.Tensor:
    if current_labels is None or prior_labels is None:
        return gain.sum() * 0.0
    current_labels = current_labels.to(gain.device)
    prior_labels = prior_labels.to(gain.device)
    valid_labels = (
        (current_labels >= 0) & (current_labels < 4)
        & (prior_labels >= 0) & (prior_labels < 4)
    )
    table = gain.new_tensor(GAIN_TARGETS)
    target = table[prior_labels.long().clamp(0, 3), current_labels.long().clamp(0, 3)]
    valid = valid_labels & (target >= 0)
    if not valid.any():
        return gain.sum() * 0.0
    return F.binary_cross_entropy(gain[valid].clamp(1e-5, 1 - 1e-5), target[valid])
