import math
from functools import partial

import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR


def generation_losses(logits, labels, smoothing=0.0):
    if not 0.0 <= smoothing < 1.0:
        raise ValueError('label smoothing must be in [0, 1)')
    log_probs = F.log_softmax(logits.float(), dim=-1)
    valid = labels.ne(-100)
    targets = labels.masked_fill(~valid, 0)
    token_nll = -log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    count = valid.sum().clamp_min(1)
    nll = token_nll.masked_fill(~valid, 0).sum() / count
    if smoothing == 0:
        return nll, nll
    uniform_loss = -log_probs.mean(dim=-1)
    uniform_loss = uniform_loss.masked_fill(~valid, 0).sum() / count
    return nll, (1 - smoothing) * nll + smoothing * uniform_loss


def cosine_epoch_factor(epoch, *, epochs, decay_start, min_ratio):
    progress = min(1.0, max(0.0, (epoch + 1 - decay_start) / max(1, epochs - decay_start)))
    return min_ratio + (1 - min_ratio) * (1 + math.cos(math.pi * progress)) / 2


def generation_scheduler(optimizer, *, epochs, decay_start, pt_min_ratio, ft_min_ratio):
    if epochs < 1 or decay_start < 1:
        raise ValueError('epochs and decay_start must be positive')
    if not all(0 < ratio <= 1 for ratio in (pt_min_ratio, ft_min_ratio)):
        raise ValueError('minimum learning-rate ratios must be in (0, 1]')
    if len(optimizer.param_groups) != 2:
        raise ValueError('expected transferred-module and decoder parameter groups')
    return LambdaLR(optimizer, [
        partial(cosine_epoch_factor, epochs=epochs, decay_start=decay_start, min_ratio=ratio)
        for ratio in (pt_min_ratio, ft_min_ratio)
    ])
