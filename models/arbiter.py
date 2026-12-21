import json
import math
import re
from typing import Dict

import numpy as np
import torch
import torchmetrics
import transformers
from torch import nn
import torch.nn.functional as F
import pytorch_lightning as pl
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from pytorch_lightning.utilities import rank_zero_only
from transformers.configuration_utils import PretrainedConfig
from transformers import AutoModel, AutoConfig, AutoImageProcessor

from models.perceiver import Perceiver
from models.anatomical_router import AnatomicalRouter
from models.arbitration import (
    FindingArbitration,
    RegionComparison,
    gain_loss,
    state_loss,
    transition_loss,
)
from tools.metrics.chexbert import RadGraphMetrics, F1CheXbertMetrics
from tools.metrics.coco import COCOCaptionMetrics
from tools.metrics.report_logger import ReportLogger
from tools.generation_training import generation_losses, generation_scheduler
from tools.dataset import LongitudinalDataset, LongitudinalCollateFn


AUX_LOSS_NAMES = ('state_loss', 'visual_state_loss', 'transition_loss', 'gain_loss', 'anatomy_loss')


def view_position_id(vp2id, view_position):
    value = str(view_position).strip()
    aliases = {
        '': 'unk', 'nan': 'unk', 'none': 'unk', 'notcxr': 'unk',
        'lateral': 'LATERAL', 'lat': 'LATERAL', 'frontal': 'PA',
        'pa': 'PA', 'ap': 'AP', 'll': 'LL',
    }
    key = aliases.get(value.lower(), value.upper())
    if key not in vp2id:
        key = 'unk' if 'unk' in vp2id else next(iter(vp2id))
    return vp2id[key]


def build_perceiver(args):
    return Perceiver(
        byte_dim=args['hidden_size'],
        depth=args['perceiver_num_blocks'],
        num_latents=args['num_latents'],
        latent_dim=args['hidden_size'],
        cross_heads=8,
        latent_heads=8,
        cross_dim_head=64,
        latent_dim_head=64,
        attn_dropout=0.,
        ff_dropout=0.,
        weight_tie_layers=False,
        self_per_cross_attn=1,
    )


def load_cxr_text_encoder(args):
    config = AutoConfig.from_pretrained(args['cxr_bert_path'], trust_remote_code=True)
    config.num_hidden_layers = args['text_encoder_num_blocks']
    config.max_length = 200
    return AutoModel.from_pretrained(args['cxr_bert_path'], config=config, trust_remote_code=True)


def freeze(module):
    for param in module.parameters():
        param.requires_grad = False


class ProjectionHead(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim) -> None:
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv1d(input_dim, hidden_dim, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden_dim, output_dim, kernel_size=1, stride=1, padding=0),
        )

    def forward(self, x):
        return self.head(x.permute(0, 2, 1)).permute(0, 2, 1)


class VisualProjectionHead(ProjectionHead):
    def __init__(self, input_dim, hidden_dim, output_dim) -> None:
        super().__init__(input_dim, hidden_dim, output_dim)
        self.norm = nn.LayerNorm(input_dim)

    def forward(self, x):
        return super().forward(self.norm(x))


class CrossLayerFusion(nn.Module):
    def __init__(self, num_layers=12, hidden_size=768, num_heads=8, attention_dim=128, ff_mult=2):
        super().__init__()
        attention_dim = min(attention_dim, hidden_size)
        if attention_dim % num_heads or hidden_size % num_heads:
            raise ValueError('attention_dim and hidden_size must be divisible by num_heads')
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = attention_dim // num_heads
        self.layer_embedding = nn.Parameter(torch.randn(num_layers, hidden_size) * 0.02)
        self.input_norm = nn.LayerNorm(hidden_size)
        self.depth_mixer = nn.Conv1d(hidden_size, hidden_size, kernel_size=3, padding=1, groups=hidden_size)
        self.query_projection = nn.Linear(hidden_size, attention_dim)
        self.key_projection = nn.Linear(hidden_size, attention_dim)
        self.disagreement_head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size),
            nn.Softplus(),
        )
        gate_hidden = max(hidden_size // 2, 1)
        self.fusion_gate = nn.Sequential(
            nn.LayerNorm(hidden_size * 3),
            nn.Linear(hidden_size * 3, gate_hidden),
            nn.GELU(),
            nn.Linear(gate_hidden, hidden_size),
            nn.Sigmoid(),
        )
        self.ff_in = nn.Linear(hidden_size, hidden_size * ff_mult * 2)
        self.ff_out = nn.Linear(hidden_size * ff_mult, hidden_size)
        self.output_norm = nn.LayerNorm(hidden_size)

    def forward(self, x):
        batch, layers, tokens, hidden = x.shape
        if layers != self.num_layers or hidden != self.hidden_size:
            raise ValueError(f'expected [B, {self.num_layers}, N, {self.hidden_size}], got {tuple(x.shape)}')

        h = self.input_norm(x) + self.layer_embedding[None, :, None, :]
        depth_input = h.permute(0, 2, 3, 1).reshape(batch * tokens, hidden, layers)
        mixed = self.depth_mixer(depth_input).reshape(batch, tokens, hidden, layers).permute(0, 3, 1, 2)
        h = h + mixed

        per_token = h.permute(0, 2, 1, 3).reshape(batch * tokens, layers, hidden)
        query = self.query_projection(per_token[:, -1]).reshape(batch * tokens, self.num_heads, self.head_dim)
        keys = self.key_projection(per_token).reshape(batch * tokens, layers, self.num_heads, self.head_dim)
        attention = torch.einsum('bhd,blhd->bhl', query, keys)
        attention = (attention / math.sqrt(self.head_dim)).softmax(dim=-1)
        layer_weights = attention.mean(dim=1).reshape(batch, tokens, layers)
        values = per_token.reshape(batch * tokens, layers, self.num_heads, hidden // self.num_heads)
        evidence = torch.einsum('bhl,blhd->bhd', attention, values).reshape(batch, tokens, hidden)

        layer_mean = h.mean(dim=1)
        delta = (h - layer_mean[:, None]).square().mean(dim=1)
        disagreement = self.disagreement_head(torch.log1p(delta))

        last_layer = x[:, -1]
        gate = self.fusion_gate(torch.cat([last_layer, evidence, disagreement], dim=-1))
        fused = last_layer + gate * evidence + (1.0 - gate) * layer_mean
        values, gates = self.ff_in(fused).chunk(2, dim=-1)
        fused = self.output_norm(fused + self.ff_out(values * F.gelu(gates)))
        return {'tokens': fused, 'disagreement': disagreement, 'layer_weights': layer_weights}


class EpochLossMixin:
    def init_epoch_losses(self, loss_names, splits):
        self.epoch_losses = nn.ModuleDict({
            f'{split}_losses': nn.ModuleDict({name: torchmetrics.MeanMetric() for name in loss_names})
            for split in splits
        })
        self._epoch_batches = {split: 0 for split in splits}

    def update_epoch_losses(self, split, losses, batch_size):
        for name, metric in self.epoch_losses[f'{split}_losses'].items():
            metric.update(losses[name].detach(), weight=batch_size)
        self._epoch_batches[split] += 1

    def finish_epoch_losses(self, split):
        if self._epoch_batches.get(split, 0) == 0:
            return {}
        values = {}
        for name, metric in self.epoch_losses[f'{split}_losses'].items():
            values[name] = metric.compute()
            metric.reset()
        self._epoch_batches[split] = 0
        self.log_dict({f'{split}_epoch_{name}': value for name, value in values.items()},
                      on_step=False, on_epoch=True, prog_bar=False, sync_dist=False)
        summary = ', '.join(f'{name}={value.detach().cpu().item():.6f}' for name, value in values.items())
        self.log_once(f'Epoch {self.current_epoch} {split} losses: {summary}')
        return values

    @rank_zero_only
    def log_once(self, message):
        self.mylog.info(message)


class ArbiterCore:
    def init_arbiter_core(self):
        args = self.args
        h, D, R = args['hidden_size'], args['num_findings'], args['num_regions']
        self.context_perceiver = build_perceiver(args)
        self.region_comparison = RegionComparison(
            hidden_size=h, num_regions=R,
            rff_features=args['rff_features'], bandwidths=args['rff_bandwidths'],
        )
        self.anatomical_router = AnatomicalRouter(hidden_size=h, num_regions=R)
        self.arbitration = FindingArbitration(
            hidden_size=h, num_findings=D, num_heads=args['num_heads'],
            gate_slope_init=args['gate_slope_init'],
            gate_threshold_init=args['gate_threshold_init'],
            transition_decay_init=args['transition_decay_init'],
        )
        self.pre_classifier = nn.Linear(h, D * 4)
        self.state_embeddings = nn.Embedding(4, h)
        self.finding_embeddings = nn.Embedding(D, h)
        self.missing_prior_token = nn.Parameter(torch.zeros(1, 1, h))

    def soft_state_tokens(self, tokens):
        batch_size, D = tokens.size(0), self.args['num_findings']
        logits = self.pre_classifier(tokens[:, 0]).view(batch_size, D, 4)
        state_tokens = logits.softmax(dim=-1) @ self.state_embeddings.weight
        finding_ids = torch.arange(D, device=tokens.device)
        x_st = state_tokens + self.finding_embeddings(finding_ids).unsqueeze(0)
        return torch.cat((tokens, x_st), dim=1), logits

    @staticmethod
    def arbitration_availability(prior_reports, has_prior_image):
        has_report = torch.tensor(
            [str(report).strip() not in ('', '[NO_PRIOR]') for report in prior_reports],
            dtype=torch.bool, device=has_prior_image.device,
        )
        return has_prior_image & has_report

    def build_memory(
        self,
        context_embed,
        prior_report_embed,
        current_tokens,
        prior_tokens,
        has_prior_image,
        arbitration_available,
        anatomy_targets=None,
        disagreement_tokens=None,
    ):
        z_ctx = self.context_perceiver(context_embed)
        z_prior = self.perceiver(prior_report_embed)
        current_with_states, pre_logits_cur = self.soft_state_tokens(current_tokens)
        _, pre_logits_pri = self.soft_state_tokens(prior_tokens)
        z_obs = self.perceiver(current_with_states)
        z_prior = z_prior * arbitration_available[:, None, None].to(z_prior.dtype)

        route_cur = self.anatomical_router(current_tokens)
        route_pri = self.anatomical_router(prior_tokens)
        comparison = self.region_comparison(
            current_tokens, prior_tokens,
            route_cur['membership'], route_pri['membership'], has_prior_image,
        )
        anatomy_loss = self.anatomy_loss(route_cur, route_pri, anatomy_targets, has_prior_image, current_tokens)

        z_delta = self.perceiver(comparison['tokens'])
        z_delta = z_delta * has_prior_image[:, None, None].to(z_delta.dtype)
        z_u = None if disagreement_tokens is None else self.perceiver(disagreement_tokens)

        state = self.arbitration(
            prior_memory=z_prior,
            obs_memory=z_obs,
            delta_memory=z_delta,
            disagreement_memory=z_u,
            arbitration_available=arbitration_available,
        )
        state.update({
            'region_mmd': comparison['region_mmd'],
            'region_membership': route_cur['membership'],
            'prior_region_membership': route_pri['membership'],
            'anatomy_loss': anatomy_loss,
            'pre_state_logits': pre_logits_cur,
            'prior_pre_state_logits': pre_logits_pri,
        })
        state['memory'] = torch.cat([
            z_prior, state['gated_evidence'], state['updated_state'], z_ctx, z_obs,
        ], dim=1)
        return state

    def anatomy_loss(self, route_cur, route_pri, targets, has_prior_image, reference):
        if targets is None:
            return reference.sum() * 0.0
        current_available = targets['current_available']
        prior_available = targets['prior_available'].to(has_prior_image.device, dtype=torch.bool) & has_prior_image
        losses = []
        if bool(current_available.any()):
            losses.append(self.anatomical_router.distillation_loss(
                route_cur['logits'], targets['current'], current_available))
        if bool(prior_available.any()):
            losses.append(self.anatomical_router.distillation_loss(
                route_pri['logits'], targets['prior'], prior_available))
        if not losses:
            return reference.sum() * 0.0
        return torch.stack(losses).mean()

    def auxiliary_losses(self, state, current_labels=None, prior_labels=None, transition_labels=None):
        return {
            'state_loss': (
                state_loss(state['observation_state_logits'], current_labels)
                + state_loss(state['updated_state_logits'], current_labels)
                + state_loss(state['prior_state_logits'], prior_labels)
            ) / 3.0,
            'visual_state_loss': (
                state_loss(state['pre_state_logits'], current_labels)
                + state_loss(state['prior_pre_state_logits'], prior_labels)
            ) / 2.0,
            'transition_loss': transition_loss(state['transition_logits'], transition_labels),
            'gain_loss': gain_loss(state['gain'], current_labels, prior_labels),
            'anatomy_loss': state['anatomy_loss'],
        }

    def weighted_auxiliary(self, aux):
        a = self.args
        return (a['lambda_state'] * aux['state_loss']
                + a['lambda_vis'] * aux['visual_state_loss']
                + a['lambda_prog'] * aux['transition_loss']
                + a['lambda_gain'] * aux['gain_loss']
                + a['lambda_anat'] * aux['anatomy_loss'])

    def build_dataloader(self, dataset, shuffle):
        num_workers = self.args['num_workers']
        return DataLoader(
            dataset,
            batch_size=self.args['batch_size'],
            num_workers=num_workers,
            shuffle=shuffle,
            collate_fn=LongitudinalCollateFn(self.args, self.image_processor, self.encoder_tokenizer.sep_token),
            drop_last=shuffle,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=num_workers > 0,
        )

    def setup(self, stage=None):
        if stage == 'fit' or stage is None:
            self.train_set = LongitudinalDataset(self.args, 'train', self.decoder_tokenizer)
            self.val_set = LongitudinalDataset(self.args, 'val', self.decoder_tokenizer)
            self.log_once(f'No. of training & validation examples: {len(self.train_set)} & {len(self.val_set)}.')
        if stage == 'test' or stage is None:
            self.test_set = LongitudinalDataset(self.args, 'test', self.decoder_tokenizer)
            self.log_once(f'No. of test examples: {len(self.test_set)}.')

    def train_dataloader(self):
        return self.build_dataloader(self.train_set, shuffle=True)

    def val_dataloader(self):
        return self.build_dataloader(self.val_set, shuffle=False)

    def test_dataloader(self):
        return self.build_dataloader(self.test_set, shuffle=False)

    def image_encoder_forward(self, images):
        with torch.no_grad():
            outputs = self.image_encoder(images)
            last_hidden_state = outputs['last_hidden_state']
            hidden_states = torch.stack(outputs['hidden_states'][1:], dim=1)
        return hidden_states, last_hidden_state

    def view_embedding(self, view_positions):
        return torch.cat([self.view_embed[view_position_id(self.vp2id, vp)].unsqueeze(0)
                          for vp in view_positions], dim=0)


class Stage1Alignment(EpochLossMixin, ArbiterCore, pl.LightningModule):
    def __init__(self, args: Dict, encoder_tokenizer, decoder_tokenizer, logger, **kwargs):
        super().__init__()
        self.args = args
        self.encoder_tokenizer = encoder_tokenizer
        self.decoder_tokenizer = decoder_tokenizer
        self.mylog = logger
        self.train_set = self.val_set = self.test_set = None
        self.init_epoch_losses(('loss', 'align_loss') + AUX_LOSS_NAMES, ('train', 'val', 'test'))

        self.image_processor = AutoImageProcessor.from_pretrained(args['rad_dino_path'])
        self.image_encoder = AutoModel.from_pretrained(args['rad_dino_path'])
        self.image_encoder.config.output_hidden_states = True
        image_dim = self.image_encoder.config.hidden_size
        freeze(self.image_encoder)
        self.text_encoder = load_cxr_text_encoder(args)
        self.text_encoder.train()
        for param in self.text_encoder.parameters():
            param.requires_grad = True
        text_dim = self.text_encoder.config.hidden_size

        self.image_projection = VisualProjectionHead(image_dim, args['hidden_size'] // 2, args['hidden_size'])
        self.text_projection = ProjectionHead(text_dim, args['hidden_size'] // 2, args['hidden_size'])
        self.vp2id = json.load(open(args['view_position_dict']))
        self.view_embed = nn.Parameter(torch.randn(len(self.vp2id), 1, image_dim), requires_grad=True)
        self.exam_order_embed = nn.Parameter(torch.randn(2, 1, args['hidden_size']), requires_grad=True)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07), requires_grad=True)
        self.last_layer_norm = nn.LayerNorm(args['hidden_size'])

        self.perceiver = build_perceiver(args)
        self.init_arbiter_core()

    def configure_optimizers(self):
        params = [p for p in self.parameters() if p.requires_grad]
        optimiser = torch.optim.AdamW(params, lr=self.args['pt_lr'])
        scheduler = ReduceLROnPlateau(optimiser, mode=self.args['monitor_mode'], factor=0.1,
                                      patience=self.args['patience'])
        return {'optimizer': optimiser,
                'lr_scheduler': {'scheduler': scheduler, 'monitor': self.args['monitor_metric'], 'frequency': 1}}

    def text_features(self, texts, device):
        inputs = self.encoder_tokenizer(texts, padding=True, return_tensors='pt', return_token_type_ids=False,
                                        max_length=self.args['max_length'], truncation=True).to(device)
        embed = self.text_projection(self.text_encoder(**inputs)['last_hidden_state'])
        return embed * inputs['attention_mask'].unsqueeze(-1).to(embed.dtype)

    def visual_tokens(self, current_study, prior_study=None):
        _, last = self.image_encoder_forward(current_study['image'])
        cur = self.image_projection(self.view_embedding(current_study['view_position']) + last)
        current_tokens = self.last_layer_norm(cur + self.exam_order_embed[0].repeat(cur.shape[0], 1, 1))

        batch_size, token_count, _ = current_tokens.shape
        prior_tokens = self.missing_prior_token.to(current_tokens).expand(batch_size, token_count, -1).clone()
        has_prior_image = torch.zeros(batch_size, dtype=torch.bool, device=current_tokens.device)
        if prior_study is not None:
            _, pri_last = self.image_encoder_forward(prior_study['image'])
            pri = self.image_projection(self.view_embedding(prior_study['view_position']) + pri_last)
            encoded = self.last_layer_norm(self.exam_order_embed[1].repeat(pri.shape[0], 1, 1) + pri)
            prior_tokens[prior_study['pri_idx']] = encoded
            has_prior_image[prior_study['pri_idx']] = True
        return current_tokens, prior_tokens, has_prior_image

    def alignment_loss(self, memory_embed, report_embed, exam_ids):
        labels = (exam_ids.reshape(-1, 1) == exam_ids.reshape(1, -1)).astype(int)
        labels = torch.from_numpy(labels).float().to(memory_embed.device)
        labels = labels / labels.sum(1, keepdim=True)
        memory_embed = F.normalize(memory_embed, dim=-1, p=2)
        report_embed = F.normalize(report_embed, dim=-1, p=2)
        logits = self.logit_scale.exp() * memory_embed @ report_embed.t()
        return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels)) / 2.0

    def forward(self, batch):
        current_tokens, prior_tokens, has_prior_image = self.visual_tokens(batch['current_study'], batch['prior_study'])
        device = current_tokens.device
        context_embed = self.text_features(batch['clinical_context'], device)
        prior_report_embed = self.text_features(batch['prior_report'], device)
        available = self.arbitration_availability(batch['prior_report'], has_prior_image)
        state = self.build_memory(
            context_embed, prior_report_embed, current_tokens, prior_tokens, has_prior_image, available,
            anatomy_targets=batch.get('anatomy_targets'),
        )
        report_embed = self.text_features(batch['align_report'], device)
        align = self.alignment_loss(torch.mean(state['memory'], dim=1), report_embed[:, 0, :], batch['exam_ids'])
        aux = self.auxiliary_losses(state, batch['current_labels'], batch['prior_labels'], batch['transition_labels'])
        return {'loss': align + self.weighted_auxiliary(aux), 'align_loss': align, **aux}

    def _step(self, batch, batch_idx, split):
        losses = self(batch)
        n = len(batch['exam_ids'])
        self.log_dict({f'{split}_step_{k}': v for k, v in losses.items()}, on_step=True, on_epoch=False,
                      batch_size=n, prog_bar=(split == 'train'), sync_dist=True)
        if batch_idx % self.args['print_step'] == 0:
            items = ', '.join(f'{k}={v.detach().cpu().item():.4f}' for k, v in losses.items())
            self.log_once(f'Epoch {self.current_epoch}, {split} step {batch_idx}: {items}')
        if not (split == 'val' and self.trainer.sanity_checking):
            self.update_epoch_losses(split, losses, n)
        return losses['loss']

    def training_step(self, batch, batch_idx):
        return self._step(batch, batch_idx, 'train')

    def validation_step(self, batch, batch_idx):
        self._step(batch, batch_idx, 'val')

    def test_step(self, batch, batch_idx):
        self._step(batch, batch_idx, 'test')

    def on_train_epoch_end(self):
        self.finish_epoch_losses('train')

    def on_validation_epoch_end(self):
        if not self.trainer.sanity_checking:
            self.finish_epoch_losses('val')

    def on_test_epoch_end(self):
        self.finish_epoch_losses('test')


class ARBITER(EpochLossMixin, ArbiterCore, pl.LightningModule):
    def __init__(self, args: Dict, encoder_tokenizer, decoder_tokenizer, logger, **kwargs):
        super().__init__()
        self.args = args
        self.encoder_tokenizer = encoder_tokenizer
        self.decoder_tokenizer = decoder_tokenizer
        self.mylog = logger
        self.train_set = self.val_set = self.test_set = None
        self.val_best_scores = {'best_epoch': -1, 'best_monitor_metric': -1.0}
        self.init_epoch_losses(('loss', 'generation_loss', 'generation_objective') + AUX_LOSS_NAMES, ('train', 'val'))

        self.val_coco_metrics = COCOCaptionMetrics(metrics=['bleu', 'cider', 'rouge'])
        self.test_coco_metrics = COCOCaptionMetrics(metrics=['bleu', 'cider', 'rouge'])
        self.val_f1chexbert_metrics = F1CheXbertMetrics(chexbert_path=args['chexbert_path'],
                                                        model_path=args['bert_path'], mbatch_size=16)
        self.test_f1chexbert_metrics = F1CheXbertMetrics(chexbert_path=args['chexbert_path'],
                                                         model_path=args['bert_path'], mbatch_size=16)
        self.val_radgraph_metrics = RadGraphMetrics(radgraph_path=args['radgraph_path'], mbatch_size=16)
        self.test_radgraph_metrics = RadGraphMetrics(radgraph_path=args['radgraph_path'], mbatch_size=16)
        self.val_report_logger = ReportLogger(exp_dir=args['project_name'], split='val_reports')
        self.test_report_logger = ReportLogger(exp_dir=args['project_name'], split='test_reports')

        self.image_processor = AutoImageProcessor.from_pretrained(args['rad_dino_path'])
        self.image_encoder = AutoModel.from_pretrained(args['rad_dino_path'])
        self.image_encoder.config.output_hidden_states = True
        image_dim = self.image_encoder.config.hidden_size
        freeze(self.image_encoder)
        self.cross_layer_fusion = CrossLayerFusion(
            num_layers=self.image_encoder.config.num_hidden_layers,
            hidden_size=image_dim,
            num_heads=args['fusion_num_heads'],
            attention_dim=args['fusion_attention_dim'],
            ff_mult=args['fusion_ff_mult'],
        )

        self.text_encoder = load_cxr_text_encoder(args)
        self.text_encoder.train()
        for param in self.text_encoder.parameters():
            param.requires_grad = True
        text_dim = self.text_encoder.config.hidden_size

        self.image_projection = VisualProjectionHead(image_dim, args['hidden_size'] // 2, args['hidden_size'])
        self.disagreement_projection = VisualProjectionHead(image_dim, args['hidden_size'] // 2, args['hidden_size'])
        self.text_projection = ProjectionHead(text_dim, args['hidden_size'] // 2, args['hidden_size'])
        self.vp2id = json.load(open(args['view_position_dict']))
        self.view_embed = nn.Parameter(torch.randn(len(self.vp2id), 1, image_dim), requires_grad=False)
        self.exam_order_embed = nn.Parameter(torch.randn(2, 1, args['hidden_size']), requires_grad=False)
        self.visual_norm = nn.LayerNorm(args['hidden_size'])

        self.perceiver = build_perceiver(args)
        self.init_arbiter_core()
        self.text_decoder = self.build_text_decoder()

    def build_text_decoder(self):
        config = transformers.GPT2Config.from_pretrained(self.args['distilgpt2_path'])
        config.add_cross_attention = True
        config.is_decoder = True
        config.vocab_size = len(self.decoder_tokenizer)
        decoder = transformers.GPT2LMHeadModel(config=config)
        decoder.resize_token_embeddings(len(self.decoder_tokenizer))

        class MemoryEncoder:
            main_input_name = 'memory'

            class MemoryConfig(PretrainedConfig):
                model_type = 'bert'

            config = MemoryConfig()

            def __init__(self, hidden_size):
                self.config.hidden_size = hidden_size

            def forward(self, *args, **kwargs):
                pass

            def get_output_embeddings(cls):
                return None

        memory_encoder = MemoryEncoder(hidden_size=decoder.config.hidden_size)

        class Decoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder_decoder = transformers.EncoderDecoderModel(encoder=memory_encoder, decoder=decoder)

        return Decoder()

    def configure_optimizers(self):
        transferred, decoder = [], []
        for name, param in self.named_parameters():
            if param.requires_grad:
                (decoder if 'text_decoder' in name else transferred).append(param)
        optimiser = torch.optim.AdamW([
            {'params': transferred, 'lr': self.args['pt_lr'], 'name': 'pt'},
            {'params': decoder, 'lr': self.args['ft_lr'], 'name': 'ft'},
        ])
        scheduler = generation_scheduler(
            optimiser, epochs=self.args['epochs'],
            decay_start=self.args['generation_decay_start'],
            pt_min_ratio=self.args['generation_pt_min_ratio'],
            ft_min_ratio=self.args['generation_ft_min_ratio'],
        )
        return {'optimizer': optimiser,
                'lr_scheduler': {'scheduler': scheduler, 'interval': 'epoch', 'frequency': 1}}

    def text_features(self, texts, device):
        inputs = self.encoder_tokenizer(texts, padding=True, return_tensors='pt', return_token_type_ids=False,
                                        max_length=self.args['encoder_max_length'], truncation=True).to(device)
        embed = self.text_projection(self.text_encoder(**inputs)['last_hidden_state'])
        return embed * inputs['attention_mask'].unsqueeze(-1).to(embed.dtype)

    def visual_tokens(self, current_study, prior_study=None):
        hidden, last = self.image_encoder_forward(current_study['image'])
        fusion = self.cross_layer_fusion(hidden)
        current_tokens = self.visual_norm(
            self.image_projection(self.view_embedding(current_study['view_position']) + fusion['tokens'])
            + self.exam_order_embed[0].repeat(last.shape[0], 1, 1)
        )
        disagreement_tokens = self.disagreement_projection(fusion['disagreement'])

        batch_size, token_count, _ = current_tokens.shape
        prior_tokens = self.missing_prior_token.to(current_tokens).expand(batch_size, token_count, -1).clone()
        has_prior_image = torch.zeros(batch_size, dtype=torch.bool, device=current_tokens.device)
        if prior_study is not None:
            pri_hidden, pri_last = self.image_encoder_forward(prior_study['image'])
            pri_fusion = self.cross_layer_fusion(pri_hidden)
            encoded = self.visual_norm(
                self.image_projection(self.view_embedding(prior_study['view_position']) + pri_fusion['tokens'])
                + self.exam_order_embed[1].repeat(pri_last.shape[0], 1, 1)
            )
            prior_tokens[prior_study['pri_idx']] = encoded
            has_prior_image[prior_study['pri_idx']] = True
        return current_tokens, prior_tokens, has_prior_image, disagreement_tokens

    def encode(self, batch):
        current_tokens, prior_tokens, has_prior_image, disagreement_tokens = self.visual_tokens(
            batch['current_study'], batch['prior_study'])
        device = current_tokens.device
        context_embed = self.text_features(batch['clinical_context'], device)
        prior_report_embed = self.text_features(batch['prior_report'], device)
        available = self.arbitration_availability(batch['prior_report'], has_prior_image)
        return self.build_memory(
            context_embed, prior_report_embed, current_tokens, prior_tokens, has_prior_image, available,
            anatomy_targets=batch.get('anatomy_targets'),
            disagreement_tokens=disagreement_tokens,
        )

    def decoder_inputs(self, reports, device):
        inputs = self.decoder_tokenizer(reports, padding=True, return_tensors='pt', return_token_type_ids=False,
                                        max_length=self.args['max_length'], truncation=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        input_ids = inputs['input_ids']
        attention_mask = inputs['attention_mask'][:, :-1]
        labels = input_ids[:, 1:].detach().clone()
        labels[labels == self.decoder_tokenizer.pad_token_id] = -100
        input_ids = input_ids[:, :-1]
        input_ids[input_ids == self.decoder_tokenizer.sep_token_id] = self.decoder_tokenizer.pad_token_id
        return input_ids, attention_mask, labels

    def generate(self, memory):
        outputs = self.text_decoder.encoder_decoder.generate(
            max_length=self.args['max_length'],
            bos_token_id=self.decoder_tokenizer.bos_token_id,
            eos_token_id=self.decoder_tokenizer.eos_token_id,
            pad_token_id=self.decoder_tokenizer.pad_token_id,
            num_beams=self.args['num_beams'],
            return_dict_in_generate=True,
            use_cache=True,
            encoder_outputs=transformers.modeling_outputs.BaseModelOutput(last_hidden_state=memory),
        )
        texts = self.decoder_tokenizer.batch_decode(outputs['sequences'], skip_special_tokens=True)
        return [re.sub(r'[^\x20-\x7E]', '', text.strip()) for text in texts]

    def clean_references(self, reports):
        inputs = self.decoder_tokenizer(reports, padding=True, max_length=self.args['max_length'],
                                        truncation=True, return_tensors='pt')
        refs = self.decoder_tokenizer.batch_decode(inputs['input_ids'], skip_special_tokens=True)
        return [re.sub(r'[^\x20-\x7E]', '', ref.strip()) for ref in refs]

    def forward(self, batch, mode='train'):
        state = self.encode(batch)
        memory = state['memory']
        if mode == 'test':
            return self.generate(memory)

        input_ids, attention_mask, labels = self.decoder_inputs(batch['reference_report'], memory.device)
        outputs = self.text_decoder.encoder_decoder(
            decoder_input_ids=input_ids,
            decoder_attention_mask=attention_mask,
            encoder_outputs=transformers.modeling_outputs.BaseModelOutput(last_hidden_state=memory),
            return_dict=True,
        )
        nll, objective = generation_losses(
            outputs.logits, labels,
            smoothing=self.args['label_smoothing'] if mode == 'train' else 0.0,
        )
        aux = self.auxiliary_losses(state, batch['current_labels'], batch['prior_labels'], batch['transition_labels'])
        losses = {'loss': objective + self.weighted_auxiliary(aux),
                  'generation_loss': nll, 'generation_objective': objective, **aux}
        if mode == 'train':
            return losses
        return self.generate(memory), losses

    def training_step(self, batch, batch_idx):
        losses = self(batch, mode='train')
        self.log('train_loss', losses['loss'], on_step=True, prog_bar=True, sync_dist=True)
        self.log_dict({f'train_step_{k}': v.detach() for k, v in losses.items() if k != 'loss'},
                      on_step=True, on_epoch=False, sync_dist=True)
        if batch_idx % self.args['print_step'] == 0:
            items = ', '.join(f'{k}={v.detach().cpu().item():.4f}' for k, v in losses.items())
            self.log_once(f'Epoch {self.current_epoch}, training step {batch_idx}: {items}, '
                          f'lr: {self.optimizers().param_groups[0]["lr"]}')
        self.update_epoch_losses('train', losses, len(batch['exam_ids']))
        return losses['loss']

    def _record_reports(self, split, generated, batch):
        generated = [text if len(text) > 0 else '...' for text in generated]
        references = self.clean_references(batch['reference_report'])
        ids = batch['image_ids']
        getattr(self, f'{split}_report_logger').update(generated, dicom_ids=ids, reference_reports=references)
        getattr(self, f'{split}_f1chexbert_metrics').update(generated, references, ids=ids)
        getattr(self, f'{split}_coco_metrics').update(generated, references, ids=ids)
        getattr(self, f'{split}_radgraph_metrics').update(generated, references, ids=ids)

    def validation_step(self, batch, batch_idx):
        generated, losses = self(batch, mode='val')
        if not self.trainer.sanity_checking:
            self.update_epoch_losses('val', losses, len(batch['exam_ids']))
        self._record_reports('val', generated, batch)

    def test_step(self, batch, batch_idx):
        self._record_reports('test', self(batch, mode='test'), batch)

    def _compute_scores(self, split):
        scores = {}
        for name in ('radgraph', 'f1chexbert', 'coco'):
            metric = getattr(self, f'{split}_{name}_metrics')
            scores.update(metric.compute())
            metric.reset()
        scores['RCB'] = scores['F1-Radgraph-partial'] + scores['BLEU_4'] + scores['chexbert_all_micro_f1']
        return scores

    def on_train_epoch_end(self):
        self.finish_epoch_losses('train')

    def on_validation_epoch_end(self):
        if not self.trainer.sanity_checking:
            self.finish_epoch_losses('val')
        self.val_report_logger.compute(self.current_epoch)
        self.val_report_logger.reset()
        scores = self._compute_scores('val')
        self.log_dict(scores, on_step=False, on_epoch=True)
        if scores[self.args['monitor_metric']] > self.val_best_scores['best_monitor_metric']:
            self.val_best_scores = {'best_epoch': self.current_epoch,
                                    'best_monitor_metric': scores[self.args['monitor_metric']]}
        items = '\n'.join(f'{k}: {v}' for k, v in scores.items())
        self.log_once(f'Epoch {self.current_epoch} validation metrics (best epoch '
                      f'{self.val_best_scores["best_epoch"]}, {self.args["monitor_metric"]} = '
                      f'{self.val_best_scores["best_monitor_metric"]}):\n{items}\n')

    def on_test_epoch_end(self):
        self.test_report_logger.compute(self.current_epoch)
        self.test_report_logger.reset()
        scores = self._compute_scores('test')
        print(scores)
        self.log_dict(scores, on_step=False, on_epoch=True)
        self.log_once('Test metrics:\n' + '\n'.join(f'{k}: {v}' for k, v in scores.items()))
