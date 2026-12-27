"""从各家配方搬来的辅助损失/统计。"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: Optional[torch.Tensor] = None,
    temperature: float = 2.0,
    alpha: float = 0.5,
) -> torch.Tensor:
    """KL 蒸馏 + 可选 CE。student/teacher 形状 [B,T,V]。"""
    if student_logits.shape != teacher_logits.shape:
        raise ValueError("student and teacher logits must have the same shape")
    t = float(temperature)
    student_logp = F.log_softmax(student_logits.float() / t, dim=-1)
    teacher_p = F.softmax(teacher_logits.float() / t, dim=-1)
    kl = F.kl_div(student_logp, teacher_p, reduction="batchmean") * (t * t)
    if labels is None:
        return kl
    ce = F.cross_entropy(
        student_logits.float().reshape(-1, student_logits.shape[-1]),
        labels.reshape(-1),
        ignore_index=-100,
    )
    return alpha * ce + (1.0 - alpha) * kl


def aux_free_bias_update(
    bias: torch.Tensor,
    expert_counts: torch.Tensor,
    target: Optional[float] = None,
    rate: float = 1e-3,
) -> torch.Tensor:
    """DeepSeek aux-free 路由的偏置更新：负载低的专家 bias 上调。"""
    if bias.numel() != expert_counts.numel():
        raise ValueError("bias and expert_counts must have the same number of experts")
    counts = expert_counts.detach().float()
    target = float(counts.mean()) if target is None else float(target)
    with torch.no_grad():
        bias.add_(float(rate) * torch.sign(target - counts))
    return bias


def quantile_balance_bias_update(
    bias: torch.Tensor,
    scores: torch.Tensor,
    cutoff: Optional[torch.Tensor] = None,
    top_k: int = 1,
) -> torch.Tensor:
    """Kimi K3 Quantile Balancing：用余量分位数直接解出下一轮路由 bias。

    - scores: [m, n] 原始 router 分数（不带 bias）；
    - cutoff: [m] 当前带 bias 分数中第 k+1 大值（准入阈值）；未提供时由 scores+bias 现算；
    - 目标负载 q=mk/n，bias 取 headroom=scores-cutoff 的 (1-k/n) 分位数取负并去均值；
    - bias 只用于下一轮 top-k 选择，不参与专家混合权重；本函数原地更新并返回 bias。
    """
    if bias.numel() != scores.shape[-1]:
        raise ValueError("bias and scores must have the same number of experts")
    n = int(scores.shape[-1])
    k = int(top_k)
    if k < 1 or k >= n:
        return bias
    raw = scores.detach().float()
    if cutoff is None:
        selection = raw + bias.detach().float().view(1, -1)
        cutoff_f = selection.topk(k + 1, dim=-1).values[..., k]
    else:
        cutoff_f = cutoff.detach().float().reshape(-1)
    headroom = raw - cutoff_f.reshape(-1, 1)
    quantile = 1.0 - (k / n)
    raw_bias = -torch.quantile(headroom, quantile, dim=0)
    new_bias = raw_bias - raw_bias.mean()
    with torch.no_grad():
        bias.copy_(new_bias.to(dtype=bias.dtype, device=bias.device))
    return bias


def moe_load_stats(router_logits: torch.Tensor, top_k: int = 1):
    """返回 load/importance/entropy/z_loss，供日志和负载均衡损失使用。"""
    if router_logits.ndim != 2:
        raise ValueError("router_logits must be [tokens, experts]")
    probs = F.softmax(router_logits.float(), dim=-1)
    k = min(int(top_k), probs.shape[-1])
    top = torch.topk(probs, k=k, dim=-1).indices
    counts = torch.bincount(top.reshape(-1), minlength=probs.shape[-1]).float()
    load = counts / max(1, top.numel())
    importance = probs.mean(dim=0)
    entropy = -(probs * (probs.clamp_min(1e-9).log())).sum(dim=-1).mean()
    z_loss = probs.logsumexp(dim=-1).pow(2).mean()
    return {"load": load, "importance": importance, "entropy": entropy, "z_loss": z_loss}


def token_budget_penalty(gate: torch.Tensor, target: float = 0.5) -> torch.Tensor:
    """Step 的 head-wise gate 预算：让平均门控接近目标，避免全开/全关。"""
    return (gate.float().mean() - float(target)).pow(2)


def modality_loss_weights(batch: dict, text_weight: float = 1.0, image_weight: float = 0.5, audio_weight: float = 0.5):
    """MiMo 式多模态采样权重：按 batch 里实际出现的模态给损失权重。"""
    weights = {"text": float(text_weight)}
    if batch.get("pixel_values") is not None:
        weights["image"] = float(image_weight)
    if batch.get("audio_values") is not None:
        weights["audio"] = float(audio_weight)
    return weights


def on_policy_distill_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    response_weights: Optional[torch.Tensor | float] = None,
    token_mask: Optional[torch.Tensor] = None,
    hard_token_mask: Optional[torch.Tensor] = None,
    hard_weight: float = 0.0,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Nanbeige4.3 OPD：逐 token 对齐 + 响应级回报加权 + 困难 turn 加权。

    - 逐 token KL（dense token-level alignment）；
    - response_weights 可为标量或 [B]（例如按最终回报/奖励归一化）；
    - token_mask [B,T] 可屏蔽 prompt/无效 token；hard_token_mask [B,T] 可额外加重
      学生仍挣扎或教师擅长的关键 turn；返回按有效 token 数归一化的标量。
    """
    if student_logits.shape != teacher_logits.shape:
        raise ValueError("student and teacher logits must have the same shape")
    student_logits = student_logits.float()
    teacher_logits = teacher_logits.float()
    t = float(temperature)
    logp_s = F.log_softmax(student_logits / t, dim=-1)
    p_t = F.softmax(teacher_logits / t, dim=-1)
    # 逐 token KL: sum_v p_t * (log p_t - log p_s)
    kl = (p_t * (p_t.clamp_min(1e-9).log() - logp_s)).sum(dim=-1)   # [B,T]
    b, seq = kl.shape
    weights = torch.ones((b, seq), dtype=kl.dtype, device=kl.device)
    if token_mask is not None:
        weights = weights * token_mask.to(dtype=kl.dtype, device=kl.device)
    if response_weights is not None:
        rw = torch.as_tensor(response_weights, dtype=kl.dtype, device=kl.device)
        if rw.ndim == 0:
            weights = weights * rw
        elif rw.ndim == 1 and rw.shape[0] == b:
            weights = weights * rw.view(b, 1)
        else:
            raise ValueError("response_weights must be scalar or [B]")
    if hard_token_mask is not None and hard_weight:
        weights = weights * (1.0 + float(hard_weight) * hard_token_mask.to(dtype=kl.dtype, device=kl.device))
    denom = weights.sum().clamp_min(1e-9)
    return (kl * weights).sum() / denom
