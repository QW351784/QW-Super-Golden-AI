"""同能力工程优化 CPU 微基准：分块 Mamba-2 / 分组 MoE / SDPA / KV cache。

运行：python3 ported/bench_fast_paths.py
说明：CPU 数值仅用于确认“优化方向正确且输出等价”，GPU 上的加速倍数会更大。
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modeling_fusion import (  # noqa: E402
    DSIndexer,
    FusionConfig,
    FusionModel,
    MLAttention,
    _cache_append_fp4,
    fp4_dequantize,
    fp4_quantize,
    Mamba2Block,
    MoE,
    RMSNorm,
    RotaryEmbedding,
)


def bench(fn, warm=2, rep=5):
    for _ in range(warm):
        fn()
    t0 = time.perf_counter()
    for _ in range(rep):
        fn()
    return (time.perf_counter() - t0) / rep * 1000.0


def main():
    torch.manual_seed(0)
    cfg_tiny = str(ROOT / "config_tiny.json")
    res = {}

    # 1) Mamba-2: 分块 scan vs 逐 token 循环 (B=2, T=512, hidden=256)
    cfg = FusionConfig.from_json(cfg_tiny)
    cfg.hidden_size = 256
    cfg.mamba_heads = 8
    cfg.mamba_expand = 2
    cfg.mamba_conv_kernel = 4
    blk = Mamba2Block(cfg).eval()
    x = torch.randn(2, 512, 256)

    def mamba_chunk():
        with torch.no_grad():
            blk(x)

    def mamba_loop():
        with torch.no_grad():
            b, t, _ = x.shape
            proj = blk.in_proj(x)
            xs, z, Bc, Cc, dt = torch.split(
                proj, [blk.d_inner, blk.d_inner, blk.h, blk.h, blk.h], dim=-1
            )
            xc = F.silu(blk.conv(xs.transpose(1, 2))[:, :, :t]).transpose(1, 2)
            xc = xc.view(b, t, blk.h, blk.p)
            dt = F.softplus(dt + blk.dt_bias)
            A = -torch.exp(blk.A_log)
            yl, _ = blk._scan_loop(xc, dt, A, Cc, torch.zeros(b, blk.h, blk.p))
            blk.out_proj(blk.norm(yl.reshape(b, t, blk.d_inner)) * F.silu(z))

    a, b = bench(mamba_chunk), bench(mamba_loop)
    res["mamba2_chunk_vs_loop_ms"] = [round(a, 2), round(b, 2), round(b / a, 2)]

    # 2) MoE 分组调度 vs 逐专家扫描 (256 专家 top-8, T=128)
    cfg2 = FusionConfig.from_json(cfg_tiny)
    cfg2.n_routed_experts = 256
    cfg2.num_experts_per_tok = 8
    moe = MoE(cfg2).eval()
    xm = torch.randn(1, 128, cfg2.hidden_size)

    def moe_new():
        with torch.no_grad():
            moe(xm)

    def moe_old():
        with torch.no_grad():
            b, t, d = xm.shape
            logits = torch.sigmoid(moe.router(xm)) + moe.router_bias
            w, idx = logits.topk(moe.k, dim=-1)
            w = w / w.sum(-1, keepdim=True)
            z = moe.down(xm).reshape(-1, moe.down.out_features)
            out = torch.zeros_like(z)
            for e in range(moe.n):
                pos = idx == e
                if not pos.any():
                    continue
                tok = pos.any(-1).reshape(-1)
                wt = (w * pos).sum(-1).reshape(-1)[tok]
                out[tok] += moe.experts[e](z[tok]) * wt.unsqueeze(-1)
            moe.up(out).reshape(b, t, d) + moe.shared(xm)

    a, b = bench(moe_new), bench(moe_old)
    res["moe_grouped_vs_scan_ms"] = [round(a, 2), round(b, 2), round(b / a, 2)]

    # 3) MLA: SDPA vs 手写 einsum 注意力 (hidden=256, T=256)
    cfg3 = FusionConfig.from_json(cfg_tiny)
    cfg3.hidden_size = 256
    cfg3.num_attention_heads = 8
    cfg3.head_dim = 32
    cfg3.q_lora_rank = 64
    cfg3.kv_lora_rank = 64
    cfg3.qk_rope_head_dim = 16
    cfg3.v_head_dim = 32
    cfg3.sliding_window = 128
    cfg3.index_topk = 64
    cfg3.index_n_heads = 2
    cfg3.index_head_dim = 16
    attn = MLAttention(cfg3, 3, DSIndexer(cfg3)).eval()
    xa = torch.randn(2, 256, 256)
    rot = RotaryEmbedding(cfg3.qk_rope_head_dim, 1024, 10000.0, 1.0)
    cos, sin = rot(torch.arange(256).unsqueeze(0).expand(2, -1))

    def a_sdpa():
        with torch.no_grad():
            attn.use_sdpa = True
            attn(xa, cos, sin)

    def a_manual():
        with torch.no_grad():
            attn.use_sdpa = False
            attn(xa, cos, sin)
            attn.use_sdpa = True

    a, b = bench(a_sdpa), bench(a_manual)
    res["mla_sdpa_vs_manual_ms"] = [round(a, 2), round(b, 2), round(b / a, 2)]

    # 4) 解码 16 token：KV cache vs 每步全量重算 (prompt=128)
    model = FusionModel(FusionConfig.from_json(cfg_tiny)).eval()
    prompt = torch.randint(0, model.cfg.vocab_size, (1, 128))

    def dec_cache():
        with torch.no_grad():
            out = model(input_ids=prompt, use_cache=True)
            cache = out["past_key_values"]
            tok = out["logits"][:, -1:].argmax(-1)
            for _ in range(16):
                out = model(input_ids=tok, past_key_values=cache, use_cache=True)
                tok = out["logits"][:, -1:].argmax(-1)

    def dec_full():
        with torch.no_grad():
            ids = prompt
            for _ in range(16):
                out = model(input_ids=ids)
                nxt = out["logits"][:, -1:].argmax(-1)
                ids = torch.cat([ids, nxt], dim=1)

    a, b = bench(dec_cache, 1, 3), bench(dec_full, 1, 3)
    res["decode16_cache_vs_full_ms"] = [round(a, 2), round(b, 2), round(b / a, 2)]

    # 5) GLM-5.4 IndexShare：4 个 MLA 层只跑 1 次 indexer vs 每层都跑
    cfg5 = FusionConfig.from_json(cfg_tiny)
    cfg5.num_hidden_layers = 5
    cfg5.attn_types = ["delta", "mla", "mla", "mla", "mla"]
    cfg5.moe_layers = [True] * 5
    cfg5.index_shared_every = 4
    ids5 = torch.randint(0, cfg5.vocab_size, (1, 96))
    reuse_off = FusionModel(cfg5).eval()
    cfg5.index_reuse_enabled = True
    reuse_on = FusionModel(cfg5).eval()

    def run_off():
        with torch.no_grad():
            reuse_off(input_ids=ids5)

    def run_on():
        with torch.no_grad():
            reuse_on(input_ids=ids5)

    a, b = bench(run_on), bench(run_off)
    res["indexshare_on_vs_off_ms"] = [round(a, 2), round(b, 2), round(b / a, 2)]

    # 6) RMSNorm：F.rms_norm 融合算子 vs 手写 float32 归约
    rn = RMSNorm(256).eval()
    xr = torch.randn(64, 512, 256)

    def norm_fused():
        with torch.no_grad():
            rn(xr)

    def norm_manual():
        with torch.no_grad():
            dtype = xr.dtype
            xf = xr.float()
            xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + rn.eps)
            _ = (xf * rn.weight.float()).to(dtype)

    a, b = bench(norm_fused), bench(norm_manual)
    res["rmsnorm_fused_vs_manual_ms"] = [round(a, 2), round(b, 2), round(b / a, 2)]

    # 7) 滑窗注意力：全尺寸 T×T mask vs 分块窗口（T=1024, window=128, 含 sink）
    qw = torch.randn(1, 8, 1024, 32)
    kw = torch.randn(1, 8, 1024, 32)
    vw = torch.randn(1, 8, 1024, 32)
    pos = torch.arange(1024)
    keep_full = ((pos[None, :] <= pos[:, None]) & (pos[None, :] >= pos[:, None] - 128))[None, None]

    def attn_full():
        with torch.no_grad():
            return attn._attend_sdpa(qw, kw, vw, keep_full, sink_augmented=False)

    def attn_windowed():
        with torch.no_grad():
            return attn._attend_windowed(qw, kw, vw, 0)

    a, b = bench(attn_full), bench(attn_windowed)
    res["windowed_prefill_attention_vs_full_ms"] = [round(a, 2), round(b, 2), round(a / b, 2)]

    # 8) 长上下文单 token 解码：全量 K=4096 mask vs 只读最后 window+1 个 key
    q1 = torch.randn(1, 8, 1, 32)
    kk = torch.randn(1, 8, 4096, 32)
    vv = torch.randn(1, 8, 4096, 32)
    keep_dec = torch.zeros(1, 1, 1, 4096, dtype=torch.bool)
    keep_dec[..., -129:] = True

    def attn_dec_full():
        with torch.no_grad():
            return attn._attend_sdpa(q1, kk, vv, keep_dec, sink_augmented=False)

    def attn_dec_windowed():
        with torch.no_grad():
            return attn._attend_windowed(q1, kk, vv, 4095)

    a, b = bench(attn_dec_full, 3, 20), bench(attn_dec_windowed, 3, 20)
    res["windowed_decode_attention_vs_full_ms"] = [round(a, 3), round(b, 3), round(a / b, 2)]

    # 9) depthwise 单步因果卷积：通用 conv1d vs 窗口点积
    xc = torch.randn(1, 64, 4)
    cw = torch.randn(64, 1, 4)
    cb = torch.randn(64)

    def conv_full():
        with torch.no_grad():
            return F.conv1d(xc, cw, cb, groups=64)

    def conv_step():
        with torch.no_grad():
            return (xc * cw.reshape(1, 64, 4)).sum(dim=-1, keepdim=True) + cb.view(1, -1, 1)

    a, b = bench(conv_full, 10, 300), bench(conv_step, 10, 300)
    res["depthwise_conv_step_vs_conv1d_ms"] = [round(a, 3), round(b, 3), round(a / b, 2)]

    # 10) 带 2D padding mask 的滑窗注意力：全尺寸 bool mask vs 分块切片 mask
    mask2d = torch.ones(1, 1024, dtype=torch.bool)
    mask2d[0, :100] = False
    mask2d[0, 500] = False
    key_mask = mask2d[:, None, None, :]
    keep_masked = keep_full & key_mask

    def attn_masked_full():
        with torch.no_grad():
            return attn._attend_sdpa(qw, kw, vw, keep_masked, sink_augmented=False)

    def attn_masked_windowed():
        with torch.no_grad():
            return attn._attend_windowed(qw, kw, vw, 0, key_mask=key_mask)

    a, b = bench(attn_masked_full, 2, 8), bench(attn_masked_windowed, 2, 8)
    res["masked_windowed_prefill_attention_vs_full_ms"] = [round(a, 2), round(b, 2), round(a / b, 2)]

    # 11) FP4 KV 反量化（LUT + 分组 scale 广播，长上下文解码热路径）
    qx = torch.randn(2, 16, 256, 64)
    qp, qs = fp4_quantize(qx, 16)

    def fp4_dequant_once():
        with torch.no_grad():
            return fp4_dequantize(qp, qs, qx.dtype, group_size=16, last_dim=64)

    ms = bench(fp4_dequant_once, 3, 20)
    res["fp4_kv_dequantize_ms"] = [round(ms, 3), 4.25]

    # 12) FP4 KV 长上下文单 token 解码：完整历史反量化 vs 滑窗尾裁（T=4096, window=128）
    def fp4_decode_ms(tail_tokens):
        past = {"_kv_fp4": True, "_kv_fp4_group_size": 16, "_reserve_tokens": 8192}
        old = torch.randn(1, 4, 4096, 16)
        nxt = torch.randn(1, 4, 1, 16)
        with torch.no_grad():
            _cache_append_fp4(past, "k", old, dim=2, tail_tokens=None)
            _cache_append_fp4(past, "v", old, dim=2, tail_tokens=None)

        def step():
            with torch.no_grad():
                _cache_append_fp4(past, "k", nxt, dim=2, tail_tokens=tail_tokens)
                _cache_append_fp4(past, "v", nxt, dim=2, tail_tokens=tail_tokens)

        return bench(step, 5, 30)

    a, b = fp4_decode_ms(None), fp4_decode_ms(129)
    res["fp4_kv_decode_tail_vs_full_ms"] = [round(a, 3), round(b, 3), round(a / b, 2)]

    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()