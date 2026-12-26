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


def split_embedding_params(model: torch.nn.Module):
    """把可训练参数分成词嵌入（输入侧）与主干两组，供 GroupClip 解耦裁剪。"""
    embeds, backbone = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "embed_tokens" in name:
            embeds.append((name, param))
        else:
            backbone.append((name, param))
    return embeds, backbone


def group_clip_grad_norm_(model: torch.nn.Module, max_norm: float = 1.0,
                          use_fp64: bool = True) -> dict:
    """GroupClip（arXiv:2611.04449）：主干与输入词嵌入分别裁剪。

    近零嵌入行在门控序列模型里可能产生 >1e19 的梯度；全局 FP32 范数会溢出成 inf，
    导致主干更新被一起压没。这里把词嵌入单独裁剪，并提供两种稳健实现：
    - use_fp64=True：FP64 求范数，最准；
    - use_fp64=False：copy-free 重缩放，先除 inf-norm 再乘 min(inf_norm, max_norm/L2)，
      不额外分配 FP64 大张量。
    返回裁剪前两组范数，便于日志。
    """
    max_norm = float(max_norm)
    if max_norm <= 0:
        raise ValueError("max_norm must be > 0")
    embeds, backbone = split_embedding_params(model)
    backbone_params = [p for _, p in backbone]
    if backbone_params:
        torch.nn.utils.clip_grad_norm_(backbone_params, max_norm)
    embed_grads = [p.grad for _, p in embeds if p.grad is not None]
    embed_norm = 0.0
    if embed_grads:
        if use_fp64:
            total_sq = sum(float(g.detach().double().pow(2).sum().item()) for g in embed_grads)
            embed_norm = float(total_sq ** 0.5)
            scale = min(1.0, max_norm / (embed_norm + 1e-12))
            if scale < 1.0:
                for g in embed_grads:
                    g.mul_(scale)
        else:
            # 等价于对整体 embedding 梯度做 min(1, max_norm / ||g||_2)；
            # 逐张量 copy-free 归一化，避免 FP32 L2 范数溢出。
            norms = []
            for g in embed_grads:
                m = torch.linalg.vector_norm(g, float("inf")).clamp_min(1e-30)
                l2_scaled = torch.linalg.vector_norm(g / m)
                embed_norm += float((m.double() * l2_scaled.double()).item()) ** 2
                scale = torch.minimum(m, torch.as_tensor(max_norm / (l2_scaled + 1e-12),
                                                         dtype=g.dtype, device=g.device))
                g.mul_(scale / m)
            embed_norm = float(max(embed_norm, 0.0) ** 0.5)
    return {"embedding_norm": embed_norm, "backbone_params": len(backbone_params),
            "embedding_tensors": len(embed_grads)}
