"""按公式统计 Fusion 配置的参数量（不真正分配 34B 参数）。"""

import json
import sys

from modeling_fusion import FusionConfig


def count(cfg: FusionConfig):
    d = cfg.hidden_size
    H = cfg.num_attention_heads
    rope = cfg.qk_rope_head_dim
    nope = cfg.head_dim - rope
    parts = {}

    parts["词嵌入(与lm_head/MTP共享)"] = cfg.vocab_size * d

    mla = (
        d * cfg.q_lora_rank
        + cfg.q_lora_rank * H * cfg.head_dim
        + d * (cfg.kv_lora_rank + rope)
        + cfg.kv_lora_rank * H * (nope + cfg.v_head_dim)
        + H * cfg.v_head_dim * d
        + d * H  # head-wise gate
        + H      # sink
    )
    parts["MLA（每层）"] = mla
    parts["索引器（全局共享1个）"] = d * cfg.index_n_heads * cfg.index_head_dim + d * cfg.index_head_dim
    delta = (
        d * H * cfg.delta_head_dim * 2
        + d * H * cfg.delta_head_dim
        + 2 * d * H
        + d * cfg.conv_kernel
        + H * cfg.delta_head_dim * d
    )
    parts["Gated DeltaNet（每层）"] = delta
    # Kimi K3 KDA（每层）：2×q/k + v + beta + alpha 投影 + alpha_bias/A_log
    # + 输出 gate + head RMSNorm + o_proj + depthwise short conv
    kda = (
        d * H * cfg.delta_head_dim * 2
        + d * H * cfg.delta_head_dim
        + d * H
        + d * H * cfg.delta_head_dim
        + H * cfg.delta_head_dim
        + H
        + d * H * cfg.delta_head_dim
        + cfg.delta_head_dim
        + H * cfg.delta_head_dim * d
        + d * cfg.conv_kernel
        + d                 # depthwise Conv1d bias
    )
    parts["Kimi KDA（每层）"] = kda
    d_inner = d * cfg.mamba_expand
    mamba = (
        d * (2 * d_inner + 3 * cfg.mamba_heads)
        + d_inner * cfg.mamba_conv_kernel
        + d_inner * d
        + 3 * cfg.mamba_heads
    )
    parts["Mamba-2（每层）"] = mamba
    dense = d * cfg.intermediate_size * 3
    parts["Dense MLP（每层）"] = dense
    # Kimi K3 Normalized LatentMoE：路由 latent 聚合后、up 投影前的 RMSNorm 权重
    latent_norm = cfg.moe_latent_size if getattr(cfg, "moe_latent_norm", False) else 0
    router_bias = cfg.n_routed_experts if getattr(cfg, "gpt_oss_router_bias", False) else 0
    moe = (
        d * cfg.n_routed_experts
        + router_bias
        + 2 * d * cfg.moe_latent_size
        + cfg.n_routed_experts * cfg.moe_latent_size * cfg.moe_intermediate_size * 3
        + d * cfg.moe_intermediate_size * max(cfg.n_shared_experts, 1) * 3
        + latent_norm
    )
    parts["MoE（每层）"] = moe
    parts["Engram（每层）"] = cfg.engram_vocab_size * cfg.engram_n_heads * cfg.engram_head_dim + cfg.engram_n_heads * cfg.engram_head_dim * d

    n_mla = sum(1 for t in cfg.attn_types if t == "mla")
    n_swa = sum(1 for t in cfg.attn_types if t == "swa")
    n_delta = sum(1 for t in cfg.attn_types if t == "delta")
    n_kda = sum(1 for t in cfg.attn_types if t == "kda")
    n_mamba = sum(1 for t in cfg.attn_types if t == "mamba")
    n_moe = sum(cfg.moe_layers)
    n_dense = cfg.num_hidden_layers - n_moe

    total = parts["词嵌入(与lm_head/MTP共享)"] + parts["索引器（全局共享1个）"]
    # swa 层与 mla 层都实例化 MLAttention（只是不建 indexer / 不同窗口），参数同口径计入
    total += mla * (n_mla + n_swa) + delta * n_delta + kda * n_kda + mamba * n_mamba
    total += dense * n_dense + moe * n_moe
    total += parts["Engram（每层）"] * len(cfg.engram_layer_ids)

    # MTP：2 层，每层 proj(2d->d) + 一个 Delta block + dense MLP
    mtp = 2 * (2 * d * d + delta + dense)
    total += mtp

    # 视觉
    dv = cfg.vision_config.hidden_size
    vblk = 4 * dv * dv + 2 * dv * cfg.vision_config.intermediate_size
    vision = (
        3 * dv * cfg.vision_config.patch_size ** 2
        + cfg.vision_config.max_num_patches * dv
        + vblk * cfg.vision_config.num_hidden_layers
        + dv * cfg.vision_config.merge_size ** 2 * dv
        + dv * d
    )
    # 音频
    da = cfg.audio_config.hidden_size
    ablks = cfg.audio_config.num_hidden_layers
    audio_patch = 0
    if cfg.audio_config.patch_frames > 1:
        audio_patch = cfg.audio_config.patch_frames * da * da
    audio = (
        cfg.audio_config.mel_bins * da * cfg.audio_config.conv_kernel
        + da * da * cfg.audio_config.conv_kernel
        + ablks * (4 * da * da + 2 * da * cfg.audio_config.intermediate_size)
        + da * d
        + audio_patch
    )
    # 可选残差流 / mHC 混合矩阵（默认单流、关闭时为 0）
    streams = 0
    if cfg.num_residual_streams > 1:
        S = cfg.num_residual_streams
        streams = cfg.num_hidden_layers * (S * d)  # gates: Linear(d, S, bias=False)
        if cfg.hc_sinkhorn_iters > 0:
            streams += cfg.num_hidden_layers * (S * S * d + S * S)  # mix: Linear(d, S*S, bias=True)
    # Kimi K3 Block AttnRes：每层一个 D 维 pseudo-query + 一个最终 D 维 query
    attn_res = 0
    if getattr(cfg, "attn_res_block_size", 0) > 0:
        attn_res = (cfg.num_hidden_layers + 1) * d
    total += vision + audio + streams + attn_res
    parts["视觉 ViT（整体）"] = vision
    parts["音频编码器（整体）"] = audio
    if streams:
        parts["残差流/mHC（全部层）"] = streams
    if attn_res:
        parts["深度注意力残差 AttnRes"] = attn_res
    parts["MTP（2层）"] = mtp

    active = parts["索引器（全局共享1个）"]
    active += mla * (n_mla + n_swa) + delta * n_delta + kda * n_kda + mamba * n_mamba
    per_moe_active = (
        d * cfg.n_routed_experts
        + router_bias
        + 2 * d * cfg.moe_latent_size
        + cfg.num_experts_per_tok * cfg.moe_latent_size * cfg.moe_intermediate_size * 3
        + d * cfg.moe_intermediate_size * max(cfg.n_shared_experts, 1) * 3
        + latent_norm
    )
    active += per_moe_active * n_moe + dense * n_dense + streams + attn_res
    active_all = active + vision + audio + mtp
    return total, active, active_all, parts, (n_mla, n_delta, n_mamba, n_moe, n_dense)


if __name__ == "__main__":
    cfg = FusionConfig.from_json(sys.argv[1] if len(sys.argv) > 1 else "config.json")
    total, active, active_all, parts, stats = count(cfg)
    n_kda = sum(1 for t in cfg.attn_types if t == "kda")
    n_swa = sum(1 for t in cfg.attn_types if t == "swa")
    print(f"层构成：MLA {stats[0]} / SWA {n_swa} / DeltaNet {stats[1]} / KDA {n_kda} / Mamba-2 {stats[2]} / MoE {stats[3]} / Dense {stats[4]}")
    print(f"总参数：{total/1e9:.2f}B")
    print(f"每 token 激活（纯文本）：{active/1e9:.2f}B")
    print(f"每 token 激活（含视觉/音频/MTP）：{active_all/1e9:.2f}B")
    print("-" * 52)
    for k, v in parts.items():
        print(f"{k:<28}{v/1e6:>10.2f} M")
