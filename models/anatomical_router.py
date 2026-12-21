from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F


class AnatomicalRouter(nn.Module):
    def __init__(self, hidden_size: int, num_regions: int) -> None:
        super().__init__()
        self.num_regions = num_regions
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Linear(hidden_size // 2, num_regions),
        )

    def forward(self, image_tokens: torch.Tensor) -> dict[str, torch.Tensor]:
        patches = image_tokens[:, 1:]
        logits = self.head(patches)
        return {"logits": logits, "membership": logits.sigmoid()}

    def distillation_loss(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor | None,
        available: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if targets is None:
            return logits.sum() * 0.0
        targets = self._targets_for_tokens(targets, logits.size(1)).to(
            device=logits.device, dtype=logits.dtype
        )
        per_patch = F.binary_cross_entropy_with_logits(logits, targets, reduction="none").mean(dim=-1)
        valid = torch.ones_like(per_patch, dtype=torch.bool)
        if available is not None:
            valid = valid & available.to(device=logits.device, dtype=torch.bool)[:, None]
        if not valid.any():
            return logits.sum() * 0.0
        return per_patch[valid].mean()

    def _targets_for_tokens(self, targets: torch.Tensor, token_count: int) -> torch.Tensor:
        side = math.isqrt(token_count)
        resized = F.interpolate(targets.float(), size=(side, side), mode="bilinear", align_corners=False)
        return resized.flatten(2).transpose(1, 2)
