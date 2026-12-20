"""FP8(E4M3) 数值验证工具：在 CPU 上模拟权重/激活逐行量化，检查 top-1 与 logits 偏移。

用途：在把 FP8 权重/激活真正推到 GPU 训练或 878B 配置前，先在 tiny/33B 配置上跑一遍
`--config`，用 loss 曲线 / cosine / top-1 一致性做门禁（不降能力才允许晋级）。
注意：这是量化数学校验，不替代 GPU 上的 FP8 TensorCore kernel 性能测试。
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

FP8_E4M3_MAX = 448.0


def quantize_dequantize_fp8(x: torch.Tensor, per_row: bool = True) -> torch.Tensor:
    """E4M3 饱和量化后反量化（模拟 FP8 存权重/激活、FP32 累加）。"""
    xf = x.float()
    if per_row:
        amax = xf.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    else:
        amax = xf.detach().abs().amax().clamp_min(1e-8)
    scale = amax / FP8_E4M3_MAX
    q = (xf / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).float()
    return (q * scale).to(x.dtype)


class SimFP8Linear(nn.Module):
    """用 FP8 量化后的输入与权重做线性层（累加仍在 FP32/BF16）。"""

    def __init__(self, lin: nn.Linear, per_row: bool = True):
        super().__init__()
        self.per_row = per_row
        self.in_features = lin.in_features
        self.out_features = lin.out_features
        self.weight = nn.Parameter(lin.weight.detach().clone(), requires_grad=False)
        self.bias = None if lin.bias is None else nn.Parameter(lin.bias.detach().clone(), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(
            quantize_dequantize_fp8(x, self.per_row),
            quantize_dequantize_fp8(self.weight, self.per_row),
            self.bias,
        )


def wrap_linears_fp8(module: nn.Module, per_row: bool = True, skip_names=("lm_head",)) -> nn.Module:
    """递归把 nn.Linear 换成 SimFP8Linear；返回同一 module（原地替换）。"""
    for name, child in list(module.named_children()):
        if name in skip_names:
            continue
        if isinstance(child, nn.Linear):
            setattr(module, name, SimFP8Linear(child, per_row=per_row))
        else:
            wrap_linears_fp8(child, per_row=per_row, skip_names=())
    return module


@torch.no_grad()
def evaluate_fp8_validation(model, input_ids: torch.Tensor, per_row: bool = True,
                            skip_lm_head: bool = True) -> dict:
    """对比原模型与 FP8 模拟模型的 logits / top-1 一致性，返回可做门禁的指标。"""
    was_training = model.training
    model.eval()
    qmodel = copy.deepcopy(model).eval()
    wrap_linears_fp8(qmodel, per_row=per_row, skip_names=("lm_head",) if skip_lm_head else ())
    ref = model(input_ids=input_ids)["logits"].float()
    qlog = qmodel(input_ids=input_ids)["logits"].float()
    diff = (qlog - ref).abs()
    rel_l2 = (diff.norm() / ref.norm().clamp_min(1e-8)).item()
    cos = F.cosine_similarity(ref.reshape(-1), qlog.reshape(-1), dim=0).item()
    top1 = (ref.argmax(-1) == qlog.argmax(-1)).float().mean().item()
    result = {
        "max_abs": diff.max().item(),
        "mean_abs": diff.mean().item(),
        "rel_l2": rel_l2,
        "cosine": cos,
        "top1_agreement": top1,
        "per_row": per_row,
        "skip_lm_head": skip_lm_head,
        "gate_cosine_0.999": cos >= 0.999,
        "gate_top1_0.99": top1 >= 0.99,
    }
    if was_training:
        model.train()
    return result


def main():
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root))
    from modeling_fusion import FusionConfig, FusionModel

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(root / "config_tiny.json"))
    ap.add_argument("--seq-len", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--per-tensor", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    cfg = FusionConfig.from_json(args.config)
    model = FusionModel(cfg).eval()
    ids = torch.randint(0, cfg.vocab_size, (1, args.seq_len))
    res = evaluate_fp8_validation(model, ids, per_row=not args.per_tensor)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()