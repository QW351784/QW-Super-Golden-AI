"""显存预算计算器：按配置公式估算 4bit 权重、MLA KV cache 与最大上下文。

用法：
  python3 vram_budget.py --config config_4060_8g.json --vram 8 --reserve 1.5
  python3 vram_budget.py --config config_33b.json --vram 10 --reserve 1.5 --kv-bytes 2

说明：
- 4bit 默认按 0.5625 B/参数 估算（0.5B 权重 + 组大小 64 的 FP32 scale 开销）；
- reserve 留给 Windows/桌面、CUDA 上下文、激活与临时缓冲区；
- expanded KV 是当前 modeling_fusion.KVCache 的缓存口径（每层存完整 K/V）；
- compressed KV 按 MLA 低秩 latent（kv_lora_rank + qk_rope_head_dim）估算，需推理后端支持。
"""

from __future__ import annotations

import argparse
import json

from modeling_fusion import FusionConfig
from count_params import count


def compute_budget(cfg: FusionConfig, vram_gb: float = 8.0, reserve_gb: float = 1.5,
                   weight_bytes_per_param: float = 0.5625, kv_bytes: int = 2) -> dict:
    total, active, active_all, parts, stats = count(cfg)
    n_mla = stats[0]
    weight_raw_gb = total * 0.5 / 1e9
    weight_gb = total * weight_bytes_per_param / 1e9
    kv_expanded_bpt = n_mla * cfg.num_attention_heads * (cfg.head_dim + cfg.v_head_dim) * kv_bytes
    kv_compressed_bpt = n_mla * (cfg.kv_lora_rank + cfg.qk_rope_head_dim) * kv_bytes
    usable_gb = vram_gb - reserve_gb
    headroom_gb = usable_gb - weight_gb
    if headroom_gb <= 0:
        ctx_expanded = ctx_compressed = 0
    else:
        ctx_expanded = int(headroom_gb * 1e9 // max(kv_expanded_bpt, 1))
        ctx_compressed = int(headroom_gb * 1e9 // max(kv_compressed_bpt, 1))
    return {
        "total_params_B": round(total / 1e9, 3),
        "active_params_text_B": round(active / 1e9, 3),
        "active_params_multimodal_B": round(active_all / 1e9, 3),
        "attn_layout": {"mla": stats[0], "delta": stats[1], "mamba": stats[2],
                        "moe_layers": stats[3], "dense_layers": stats[4]},
        "weight_4bit_raw_GB": round(weight_raw_gb, 2),
        "weight_4bit_with_scales_GB": round(weight_gb, 2),
        "vram_GB": vram_gb,
        "reserve_GB": reserve_gb,
        "usable_GB": round(usable_gb, 2),
        "headroom_after_weights_GB": round(headroom_gb, 2),
        "kv_expanded_bytes_per_token": int(kv_expanded_bpt),
        "kv_compressed_bytes_per_token": int(kv_compressed_bpt),
        "max_context_expanded_kv": ctx_expanded,
        "max_context_compressed_kv": ctx_compressed,
        "fits_pure_vram_weights": headroom_gb > 0,
    }


def compute_hybrid_budget(cfg: FusionConfig, vram_gb: float = 8.0, ram_gb: float = 16.0,
                          reserve_vram_gb: float = 1.5, reserve_ram_gb: float = 6.0,
                          gpu_weight_gb: float = 5.0, weight_bytes_per_param: float = 0.5625,
                          kv_bytes: int = 2) -> dict:
    """显存 + 内存混合卸载预算：GPU 放 gpu_weight_gb 权重，其余权重放系统内存。"""
    total, active, active_all, parts, stats = count(cfg)
    n_mla = stats[0]
    weight_gb = total * weight_bytes_per_param / 1e9
    gpu_w = min(gpu_weight_gb, weight_gb)
    ram_w = max(0.0, weight_gb - gpu_w)
    gpu_free = vram_gb - reserve_vram_gb - gpu_w
    ram_free = ram_gb - reserve_ram_gb - ram_w
    kv_expanded_bpt = n_mla * cfg.num_attention_heads * (cfg.head_dim + cfg.v_head_dim) * kv_bytes
    kv_compressed_bpt = n_mla * (cfg.kv_lora_rank + cfg.qk_rope_head_dim) * kv_bytes
    free_total = max(0.0, gpu_free) + max(0.0, ram_free)
    fits = gpu_free >= 0 and ram_free >= 0
    return {
        "total_params_B": round(total / 1e9, 3),
        "active_params_text_B": round(active / 1e9, 3),
        "active_params_multimodal_B": round(active_all / 1e9, 3),
        "weight_4bit_with_scales_GB": round(weight_gb, 2),
        "vram_GB": vram_gb,
        "ram_GB": ram_gb,
        "gpu_weight_GB": round(gpu_w, 2),
        "ram_weight_GB": round(ram_w, 2),
        "gpu_free_after_reserve_GB": round(gpu_free, 2),
        "ram_free_after_reserve_GB": round(ram_free, 2),
        "kv_expanded_bytes_per_token": int(kv_expanded_bpt),
        "kv_compressed_bytes_per_token": int(kv_compressed_bpt),
        "max_context_expanded_kv": int(free_total * 1e9 // max(kv_expanded_bpt, 1)) if free_total > 0 else 0,
        "max_context_compressed_kv": int(free_total * 1e9 // max(kv_compressed_bpt, 1)) if free_total > 0 else 0,
        "fits_hybrid": fits,
    }


def plan_hybrid_context(cfg: FusionConfig, context_tokens: int, vram_gb: float = 8.0,
                        reserve_vram_gb: float = 0.8, gpu_weight_gb: float = 4.8,
                        gpu_kv_gb: float = 2.0, weight_bytes_per_param: float = 0.5625,
                        kv_bytes: int = 2, min_gpu_gb: float = 0.0,
                        min_ram_ai_gb: float = 0.0) -> dict:
    """按指定上下文拆分 KV：优先占满显存中的 gpu_kv_gb，其余 KV 放内存。

    内存只统计 AI 自身（权重 + KV），不含 Windows/桌面预留；激活(activation)另按实测加。
    """
    total, active, active_all, parts, stats = count(cfg)
    n_mla = stats[0]
    weight_gb = total * weight_bytes_per_param / 1e9
    gpu_w = min(gpu_weight_gb, weight_gb)
    ram_w = max(0.0, weight_gb - gpu_w)
    kv_bpt = n_mla * cfg.num_attention_heads * (cfg.head_dim + cfg.v_head_dim) * kv_bytes
    gpu_free = max(0.0, vram_gb - reserve_vram_gb - gpu_w)
    gpu_kv_cap = min(gpu_kv_gb, gpu_free)
    gpu_kv_tokens = min(context_tokens, int(gpu_kv_cap * 1e9 // max(kv_bpt, 1)))
    ram_kv_tokens = context_tokens - gpu_kv_tokens
    gpu_kv_used = gpu_kv_tokens * kv_bpt / 1e9
    ram_kv_used = ram_kv_tokens * kv_bpt / 1e9
    gpu_used = gpu_w + reserve_vram_gb + gpu_kv_used
    ram_ai = ram_w + ram_kv_used
    return {
        "context_tokens": context_tokens,
        "kv_expanded_bytes_per_token": int(kv_bpt),
        "gpu_weight_GB": round(gpu_w, 2),
        "ram_weight_GB": round(ram_w, 2),
        "reserve_vram_GB": reserve_vram_gb,
        "gpu_kv_tokens": gpu_kv_tokens,
        "gpu_kv_GB": round(gpu_kv_used, 2),
        "ram_kv_tokens": ram_kv_tokens,
        "ram_kv_GB": round(ram_kv_used, 3),
        "gpu_total_GB": round(gpu_used, 2),
        "ram_ai_total_GB": round(ram_ai, 3),
        "gpu_slack_GB": round(vram_gb - gpu_used, 2),
        "fits_vram": gpu_used <= vram_gb,
        "meets_gpu_floor": gpu_used >= min_gpu_gb,
        "meets_ram_ai_floor": ram_ai >= min_ram_ai_gb,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_4060_8g.json")
    ap.add_argument("--vram", type=float, default=8.0)
    ap.add_argument("--ram", type=float, default=0.0, help=">0 时额外输出显存+内存混合预算")
    ap.add_argument("--reserve", type=float, default=1.5)
    ap.add_argument("--reserve-ram", type=float, default=6.0)
    ap.add_argument("--gpu-weight", type=float, default=5.0)
    ap.add_argument("--weight-bytes", type=float, default=0.5625)
    ap.add_argument("--kv-bytes", type=int, default=2, help="2=FP16 KV, 1=FP8 KV")
    ap.add_argument("--context", type=int, default=0, help=">0 时按指定上下文输出 GPU/内存 KV 拆分")
    ap.add_argument("--gpu-kv", type=float, default=2.0, help="拆分时放在 GPU 的 KV 上限（GB）")
    ap.add_argument("--min-gpu", type=float, default=0.0, help="显存占用下限检查（GB）")
    ap.add_argument("--min-ram-ai", type=float, default=0.0, help="AI 自身内存占用下限检查（GB，不含系统）")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    cfg = FusionConfig.from_json(args.config)
    res = compute_budget(cfg, args.vram, args.reserve, args.weight_bytes, args.kv_bytes)
    hyb = None
    if args.ram > 0:
        hyb = compute_hybrid_budget(cfg, args.vram, args.ram, args.reserve, args.reserve_ram,
                                    args.gpu_weight, args.weight_bytes, args.kv_bytes)
    split = None
    if args.ram > 0 and args.context > 0:
        split = plan_hybrid_context(cfg, args.context, args.vram, args.reserve, args.gpu_weight,
                                    args.gpu_kv, args.weight_bytes, args.kv_bytes,
                                    args.min_gpu, args.min_ram_ai)
    if args.json:
        print(json.dumps({"pure": res, "hybrid": hyb, "split": split}, ensure_ascii=False, indent=2))
        return
    print(f"配置：{args.config}")
    print(f"总参数：{res['total_params_B']:.2f}B；每 token 激活（纯文本）：{res['active_params_text_B']:.2f}B；含多模态/MTP：{res['active_params_multimodal_B']:.2f}B")
    print(f"层构成：{res['attn_layout']}")
    print(f"4bit 权重：纯权重 {res['weight_4bit_raw_GB']:.2f}GB；含 scale 按 {args.weight_bytes} B/参数 = {res['weight_4bit_with_scales_GB']:.2f}GB")
    print(f"显存预算：{args.vram:.1f}GB - 预留 {args.reserve:.1f}GB = 可用 {res['usable_GB']:.2f}GB；扣权重后剩余 {res['headroom_after_weights_GB']:.2f}GB")
    print(f"KV：expanded {res['kv_expanded_bytes_per_token']/1024:.1f}KB/token；compressed {res['kv_compressed_bytes_per_token']/1024:.2f}KB/token")
    print(f"最大上下文：expanded ≈ {res['max_context_expanded_kv']} tokens；compressed ≈ {res['max_context_compressed_kv']} tokens")
    print("纯显存结论：" + ("权重可放入，剩余容量按上表给 KV/激活" if res["fits_pure_vram_weights"] else "权重本身放不下"))
    if hyb is not None:
        print("-" * 52)
        print(f"混合预算：显存 {args.vram:.1f}GB + 内存 {args.ram:.1f}GB")
        print(f"4bit 权重 {hyb['weight_4bit_with_scales_GB']:.2f}GB：显存放 {hyb['gpu_weight_GB']:.2f}GB，内存放 {hyb['ram_weight_GB']:.2f}GB")
        print(f"扣预留后：显存余 {hyb['gpu_free_after_reserve_GB']:.2f}GB（预留 {args.reserve:.1f}GB）；内存余 {hyb['ram_free_after_reserve_GB']:.2f}GB（预留 {args.reserve_ram:.1f}GB）")
        print(f"可承载上下文合计：expanded ≈ {hyb['max_context_expanded_kv']} tokens；compressed ≈ {hyb['max_context_compressed_kv']} tokens")
        print("混合结论：" + ("权重可装入显存+内存" if hyb["fits_hybrid"] else "当前切分下放不下，需减少显存权重或加内存"))
    if split is not None:
        print("-" * 52)
        print(f"指定上下文拆分（{split['context_tokens']} tokens）：")
        print(f"4060 显存：权重 {split['gpu_weight_GB']:.2f} + 预留 {split['reserve_vram_GB']:.1f} + KV {split['gpu_kv_GB']:.2f}GB（{split['gpu_kv_tokens']} tokens） = {split['gpu_total_GB']:.2f}GB，距 8GB 余 {split['gpu_slack_GB']:.2f}GB")
        print(f"AI 内存：权重 {split['ram_weight_GB']:.2f} + KV {split['ram_kv_GB']:.3f}GB（{split['ram_kv_tokens']} tokens） = {split['ram_ai_total_GB']:.3f}GB（不含系统/桌面）")
        if args.min_gpu > 0 or args.min_ram_ai > 0:
            print(f"下限检查：显存≥{args.min_gpu:.2f}GB={split['meets_gpu_floor']}；AI内存≥{args.min_ram_ai:.2f}GB={split['meets_ram_ai_floor']}；显存不超8GB={split['fits_vram']}")


if __name__ == "__main__":
    main()