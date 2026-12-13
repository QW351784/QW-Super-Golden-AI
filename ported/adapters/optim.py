"""参数分组与优化器。

搬自 OLMo/Chinchilla 常用做法：矩阵参数做 weight decay，
norm/bias/embedding/lm_head 不做 weight decay。
"""

from __future__ import annotations

from typing import Iterable, List

import torch


def _is_no_decay(name: str, param: torch.Tensor) -> bool:
    if param.ndim < 2:
        return True
    no_decay_keys = ("norm", "bias", "embed_tokens", "lm_head", "pos_embed")
    return any(k in name for k in no_decay_keys)


def build_param_groups(model: torch.nn.Module, weight_decay: float = 0.1) -> List[dict]:
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (no_decay if _is_no_decay(name, param) else decay).append((name, param))
    groups = []
    if decay:
        groups.append({"params": [p for _, p in decay], "weight_decay": float(weight_decay), "name": "decay"})
    if no_decay:
        groups.append({"params": [p for _, p in no_decay], "weight_decay": 0.0, "name": "no_decay"})
    return groups


def create_optimizer(
    model: torch.nn.Module,
    lr: float = 3e-4,
    weight_decay: float = 0.1,
    betas=(0.9, 0.95),
    eps: float = 1e-8,
) -> torch.optim.Optimizer:
    groups = build_param_groups(model, weight_decay=weight_decay)
    return torch.optim.AdamW(groups, lr=float(lr), betas=betas, eps=eps)
