"""
Fusion-33B: 把 DeepSeek / Kimi / GLM / Qwen / MiMo / Step / Nemotron / Gemma / OLMo
各自最强的一项机制装进同一个骨架的参考实现（纯 PyTorch，无 transformers 依赖）。

这不是权重合并的产物——不同架构的权重形状互不兼容，无法直接平均。
本实现做的是“架构级融合”：同一份模型里同时具备 MLA+DSA、Gated DeltaNet、
Mamba-2、latent MoE、Engram、MTP、视觉/音频编码器，可按配置裁剪。

训练脚本见 test_forward.py（小尺寸前向/反向/过拟合验证）。
"""

from __future__ import annotations

import importlib.util
import json
import math
from dataclasses import dataclass, field, asdict
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 五档深度思考（与客户端 低 / 中 / 高 / 极高 / 最高 五档一一对应）
# ---------------------------------------------------------------------------

THINKING_LEVELS = ("低", "中", "高", "极高", "最高")
THINKING_LEVEL_ALIASES = {
    "low": "低", "min": "低",
    "medium": "中", "mid": "中",
    "high": "高",
    "xhigh": "极高", "very_high": "极高", "very-high": "极高", "extreme": "极高",
    "max": "最高", "maximum": "最高", "highest": "最高",
}
# loop_passes 是“至少执行的循环遍数”（不降低配置已有的 loop_passes）；
# thinking_budget_tokens 是给推理/服务层的思考 token 预算口径。
THINKING_LEVEL_SPECS = {
    "低": {"rank": 1, "loop_passes": 1, "thinking_budget_tokens": 1024},
    "中": {"rank": 2, "loop_passes": 2, "thinking_budget_tokens": 4096},
    "高": {"rank": 3, "loop_passes": 3, "thinking_budget_tokens": 16384},
    "极高": {"rank": 4, "loop_passes": 4, "thinking_budget_tokens": 32768},
    "最高": {"rank": 5, "loop_passes": 5, "thinking_budget_tokens": 65536},
}


def normalize_thinking_level(level: str) -> str:
    """把中文五档或 low/medium/high/xhigh/max 别名归一化为中文档位名。"""
    if isinstance(level, str):
        key = level.strip()
        if key in THINKING_LEVEL_SPECS:
            return key
        alias = THINKING_LEVEL_ALIASES.get(key.lower())
        if alias is not None:
            return alias
    raise ValueError(
        f"thinking_level 必须是 {THINKING_LEVELS} 之一，或 low/medium/high/xhigh/max"
    )


def thinking_level_spec(level: str) -> dict:
    """返回某档思考能力的 rank / loop_passes / thinking_budget_tokens 副本。"""
    key = normalize_thinking_level(level)
    spec = dict(THINKING_LEVEL_SPECS[key])
    spec["level"] = key
    return spec


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------

def default_attn_types(n: int) -> List[str]:
    """40 层 -> 20 DeltaNet + 10 Mamba-2 + 10 MLA（3:1 线性:全注意力）。"""
    out = []
    for i in range(n):
        r = i % 4
        out.append("mla" if r == 3 else ("delta" if r in (0, 1) else "mamba"))
    return out


def gemma4_attn_pattern(n: int, local_layers: int = 5, global_every: int = 6) -> List[str]:
    """Gemma 4 式 5 局部 SWA : 1 全局层；配合 gemma4_layer_windows 使用。"""
    return ["mla" if (i + 1) % global_every == 0 else "swa" for i in range(n)]


def gemma4_layer_windows(n: int, swa_window: int = 1024, global_every: int = 6) -> List[int]:
    """5 层窗口 attention + 1 层全局（0 表示不加窗口）的逐层窗口表。"""
    return [0 if (i + 1) % global_every == 0 else int(swa_window) for i in range(n)]


def olmicro_attn_types(n: int, local_every: int = 5) -> List[str]:
    """Ai2 Olmicro 式 80% Gated DeltaNet + 20% 全注意力（4:1，无位置编码时配 use_rope=False）。"""
    return ["mla" if (i + 1) % local_every == 0 else "delta" for i in range(n)]


def ling33_attn_types(n: int = 72, kda_layers: int = 7, csa_layers: int = 1) -> List[str]:
    """inclusionAI Ling-3.3-flash 式 7:1 KDA:CSA 混合（72 层 = 63 delta + 9 mla）。

    QW 用已有的 GatedDeltaNet（delta）对应 KDA，用 MLA+DSIndexer（mla）对应 CSA；
    索引压缩比 4 / top-k 2048 通过 qsa_block_size/qsa_block_topk 配置。
    """
    period = int(kda_layers) + int(csa_layers)
    if period <= 0:
        raise ValueError("kda_layers + csa_layers must be > 0")
    return ["mla" if (i + 1) % period == 0 else "delta" for i in range(n)]


def muse_glimmer_attn_types(n: int = 52, local_layers: int = 3, global_layers: int = 1) -> List[str]:
    """Meta Muse Glimmer 1.5：每 4 层 = 3 局部 SWA（2,048）+ 1 全局层，52 层重复 13 次。"""
    period = int(local_layers) + int(global_layers)
    if period <= 0:
        raise ValueError("local_layers + global_layers must be > 0")
    return ["mla" if (i + 1) % period == 0 else "swa" for i in range(n)]


def muse_glimmer_layer_windows(n: int = 52, swa_window: int = 2048,
                               local_layers: int = 3, global_layers: int = 1) -> List[int]:
    """Muse Glimmer 1.5 逐层窗口：局部 2,048，全局 0（不截断）。"""
    period = int(local_layers) + int(global_layers)
    return [0 if (i + 1) % period == 0 else int(swa_window) for i in range(n)]


def ergo_attn_types(n: int = 64, local_layers: int = 3, global_layers: int = 1) -> List[str]:
    """Amazon Ergo：64 层 = 48 个 512-token SWA + 16 个全局 NoPE 层（3:1）。"""
    period = int(local_layers) + int(global_layers)
    if period <= 0:
        raise ValueError("local_layers + global_layers must be > 0")
    return ["mla" if (i + 1) % period == 0 else "swa" for i in range(n)]


def ergo_layer_windows(n: int = 64, swa_window: int = 512,
                       local_layers: int = 3, global_layers: int = 1) -> List[int]:
    """Amazon Ergo 逐层窗口：48 个局部层窗口 512，16 个全局层窗口 0。"""
    period = int(local_layers) + int(global_layers)
    return [0 if (i + 1) % period == 0 else int(swa_window) for i in range(n)]


def gpt_oss_attn_types(n: int, local_layers: int = 1, global_layers: int = 1) -> List[str]:
    """OpenAI gpt-oss 式交替带状 SWA（128）+ 完全注意力层。

    gpt-oss-120b/20b：36/24 层，注意力在带宽 128 的带状窗口与全密集模式之间交替，
    每 2 层 = 1 个局部 SWA + 1 个全局 MLA；padding 的全局层用 MLA 承载。
    """
    period = int(local_layers) + int(global_layers)
    if period <= 0:
        raise ValueError("local_layers + global_layers must be > 0")
    out: List[str] = []
    for i in range(int(n)):
        if i % period < int(local_layers):
            out.append("swa")
        else:
            out.append("mla")
    return out


def gpt_oss_layer_windows(n: int, swa_window: int = 128,
                          local_layers: int = 1, global_layers: int = 1) -> List[int]:
    """gpt-oss 逐层窗口：局部层 128，全局层 0（不截断）。"""
    period = int(local_layers) + int(global_layers)
    if period <= 0:
        raise ValueError("local_layers + global_layers must be > 0")
    return [int(swa_window) if (i % period) < int(local_layers) else 0
            for i in range(int(n))]


def mistral5_attn_types(num_blocks: int = 40, sparse_blocks: int = 8) -> List[str]:
    """Mistral 5 Nano/Flash 的混合块配比：GDP 线性注意力块 + 稀疏 softmax 块。

    Nano: 40 块 = 32 GDP + 8 稀疏注意力；Flash: 52 块 = 40 GDP + 12 稀疏注意力。
    稀疏块按均匀间隔放置；返回 ``gdp`` / ``mla`` 供 FusionConfig.attn_types 使用。
    """
    num_blocks = int(num_blocks)
    sparse_blocks = int(sparse_blocks)
    if num_blocks <= 0 or sparse_blocks < 0 or sparse_blocks > num_blocks:
        raise ValueError("invalid block counts")
    out = ["gdp"] * num_blocks
    if sparse_blocks:
        # 均匀分布并在末尾固定一个稀疏块（i+1 形式，保证 Flash/Nano 都覆盖最后一个块）
        step = num_blocks / float(sparse_blocks)
        positions = sorted({min(num_blocks - 1, int(round((i + 1) * step)) - 1) for i in range(sparse_blocks)})
        # 集合去重后不足时从后往前补齐
        j = num_blocks - 1
        while len(positions) < sparse_blocks and j >= 0:
            if j not in positions:
                positions.append(j)
                positions.sort()
            j -= 1
        for pos in positions[:sparse_blocks]:
            out[pos] = "mla"
    return out


@dataclass
class VisionConfig:
    hidden_size: int = 1280
    num_hidden_layers: int = 28
    num_attention_heads: int = 16
    intermediate_size: int = 5120
    patch_size: int = 16
    temporal_patch_size: int = 2
    merge_size: int = 2
    image_size: int = 448
    max_num_patches: int = 4096


@dataclass
class AudioConfig:
    mel_bins: int = 128
    hidden_size: int = 1024
    num_hidden_layers: int = 6
    num_attention_heads: int = 16
    intermediate_size: int = 4096
    conv_kernel: int = 3
    subsample: int = 4          # 24kHz / hop240 = 100 帧/秒 -> /4 = 25 token/秒
    num_codebooks: int = 20
    # MiMo-V2.6 音频 patch encoder：4 帧合成 1 个 patch（25Hz -> 6.25Hz），默认 1 关闭
    patch_frames: int = 1

    def __post_init__(self):
        if self.patch_frames < 1:
            raise ValueError("patch_frames must be >= 1")


@dataclass
class FusionConfig:
    vocab_size: int = 248320
    hidden_size: int = 2560
    num_hidden_layers: int = 40
    num_attention_heads: int = 32
    head_dim: int = 128
    q_lora_rank: int = 512
    kv_lora_rank: int = 256
    qk_rope_head_dim: int = 64
    v_head_dim: int = 128
    intermediate_size: int = 6912           # dense MLP（前 2 层）
    moe_intermediate_size: int = 1024       # 每个专家的隐层
    moe_latent_size: int = 1024             # Kimi 式 latent MoE 的降维维度
    n_routed_experts: int = 256
    n_shared_experts: int = 1
    num_experts_per_tok: int = 8
    first_k_dense_replace: int = 2
    sliding_window: int = 128
    # Hy4.1 flash 式局部 SWA 层：attn_types 可写 "swa"；不建 indexer，只保留因果+窗口掩码
    swa_window: int = 512
    # 可选逐层覆盖窗口（长度须等于 num_hidden_layers）；None 表示按类型用 sliding_window/swa_window
    layer_windows: Optional[List[int]] = None
    # Qwen4-35B-A3B：QSA 块级稀疏索引（每 qsa_block_size 个 token 一组，选 top-qsa_block_topk 块）
    # 512 块 × 4 token = 最多 2048 个可见位置；0 表示关闭，保持逐 token DSA
    qsa_block_size: int = 4
    qsa_block_topk: int = 0
    # DeepSeek-V4.1 CSA2 风格两级稀疏索引：先选 top-k 个候选块，再在候选块内选 token
    # 0 表示关闭；两级块配置需同时启用，块大小 >= 2
    index_candidate_block_size: int = 0
    index_candidate_topk_blocks: int = 0
    # Qwen4-35B-A3B：4 条残差流 + 门控残差连接（1 表示关闭，保持标准残差）
    num_residual_streams: int = 1
    # DeepSeek-V4.1 / GLM-5.3 mHC：多流读取时用 Sinkhorn 约束的动态混合矩阵（0 表示沿用普通门控残差）
    hc_sinkhorn_iters: int = 0
    hc_eps: float = 1e-6
    # DeepSeek-V4.1-Flash Single-Pass mHC：本块输入使用上一层产生的 A_{l-1}，
    # 本层只对当前残差流做一次 H(X_l) 得到下一层 A_l/B_l/C_l；默认关闭，需配合 mHC。
    hc_single_pass: bool = False
    # Kimi K3 Block AttnRes：深度维 attention residual，每 block_size 层汇总为一块；
    # 0 关闭；启用时与多流 mHC 互斥（两者都替换残差路径）。
    attn_res_block_size: int = 0
    attn_res_eps: float = 1e-6
    # Kimi K3 Stable LatentMoE：SiTU-GLU 平滑有界激活（β1 tanh(g/β1)σ(g) · β2 tanh(u/β2)）
    situ_glu: bool = False
    situ_beta_gate: float = 4.0
    situ_beta_up: float = 25.0
    # OpenAI gpt-oss 机制：clamped SwiGLU（gate 上界 7、up 双向 ±7、(up+1)*gate*sigmoid(1.702*gate)）
    gpt_oss_swiglu: bool = False
    gpt_oss_swiglu_alpha: float = 1.702
    gpt_oss_swiglu_limit: float = 7.0
    # OpenAI gpt-oss 机制：MoE 路由对选中的 top-k 原始 logits 做 softmax（线性层可带可学习 bias）
    gpt_oss_router_softmax: bool = False
    gpt_oss_router_bias: bool = False
    # Kimi K3 Normalized LatentMoE：路由专家聚合后的 latent 先 RMSNorm 再上投影
    moe_latent_norm: bool = False
    # Kimi K3 Quantile Balancing：用余量分位数直接解出下一轮路由 bias（bias 只影响 top-k 选择）
    moe_quantile_balancing: bool = False
    # Qwen4-35B-A3B：PLE 每层 n-gram 嵌入（0 关闭；ple_layers 指定层号）
    ple_vocab_size: int = 0
    ple_dim: int = 128
    ple_heads: int = 8
    ple_layers: List[int] = field(default_factory=list)
    # Inkling 2 Mini / GLM-5.4：循环 pass 之间加门控消息（默认关闭，不改变标准 Loop 参数量）
    loop_message_gate: bool = False
    # GLM-5.4：第二遍循环复用第一遍的稀疏 top-k（零额外 indexer 计算）；默认关闭
    loop_reuse_index: bool = False
    # GLM-5.4 Gated Progressive Updates：y = prev + gate*(y - prev)，默认关闭
    loop_progressive_gate: bool = False
    # GateFloor / GroupClip 配套：SiLU(z)+δ，避免门控混合模型嵌入近零时梯度爆炸
    gate_floor: float = 0.0
    # NoPE（Kimi Gated MLA / Olmicro）：关闭 RoPE 旋转，保留内容注意力
    use_rope: bool = True
    # Muse Glimmer 1.5 / Amazon Ergo：局部 SWA 层保留 RoPE，全局（mla）层用 NoPE
    global_nope: bool = False
    # Amazon Ergo：MoE 专家非门控 ReLU² + 每个激活专家输出独立 RMSNorm/可学习缩放
    moe_relu2: bool = False
    moe_expert_norm: bool = False
    # Amazon Ergo：所有注意力层对每个头的 Q/K 做 RMSNorm（稳定长上下文注意力）
    qk_norm_per_head: bool = False
    # Mistral 5：Gated DeltaProduct（gdp）每 token 做 gdp_steps 次 Householder 更新再读一次状态
    gdp_steps: int = 3
    index_topk: int = 256
    index_n_heads: int = 8
    index_head_dim: int = 128
    index_shared_every: int = 4
    # GLM-5.4：每 index_shared_every 个 MLA 层做一次完整 indexer，其余层复用其 top-k 选择
    index_reuse_enabled: bool = False
    # DeepSeek-V4.1 风格跨层 KV 复用（可选，默认 1=关闭）：把 MLA 层按每 N 层分组，
    # 每组第一个 MLA 层为 KV 源层，其余层复用源层的 K/V，不再重复投影/缓存自己的 K/V；
    # 目标层仍保留自己的 Q、门控与 idx_k，参数量不变（未使用的 K/V 投影权重保留）。
    kv_share_group_size: int = 1
    # DeepSeek-V4.1 风格 FP4 KV cache（仅推理可选，默认关闭）：
    # 主 K/V 按 E2M1 4bit 打包存储，每 kv_fp4_group_size 个通道共享一个 FP16 scale；
    # 读取时即时反量化，索引器 idx_k 与循环状态仍保持原精度。默认关闭保持逐位一致。
    kv_cache_fp4: bool = False
    kv_fp4_group_size: int = 16
    # FP4 KV 读取窗裁剪：仅当当前层走纯滑窗快路径时，从 FP4 存储只反量化本次注意力
    # 真正可见的尾部窗口（max_window + 当前块 token 数），底层 packed/scale 仍保留完整
    # 历史，不改变 KV cache 形状/快照/前缀复用语义；默认开启，可显式关闭做对照。
    kv_fp4_window_tail: bool = True
    # ZAYA1.5 式自投机解码：0 关闭；>0 时为模型创建共享 lm_head 的块草稿头，
    # 不新增 draft KV cache，generate_self_speculative() 用同一套目标权重验证/生成。
    self_speculative_block_size: int = 0
    # GLM-5.4 Loop Transformer：中段 [loop_start_layer, loop_end_layer) 共享权重重复执行
    # loop_passes=1 表示不循环；loop_passes=2 表示该段执行两遍（存储层数不变）
    loop_start_layer: int = -1
    loop_end_layer: int = -1
    loop_passes: int = 1
    # 五档深度思考：低 / 中 / 高 / 极高 / 最高；默认“中”，运行时可由 forward/generate 覆盖
    thinking_level: str = "中"
    attention_sink: bool = True
    head_wise_gate: bool = True
    partial_rotary_factor: float = 0.333
    rope_theta: float = 10000.0
    max_position_embeddings: int = 1048576
    max_output_tokens: int = 128000
    yarn_factor: float = 16.0
    norm_eps: float = 1e-5
    # Engram（DeepSeek 的 n-gram 记忆）
    ngram_size: int = 3
    engram_vocab_size: int = 10_000_000
    engram_n_heads: int = 8
    engram_head_dim: int = 256
    engram_layer_ids: List[int] = field(default_factory=lambda: [1, 20])
    # MTP
    mtp_num_layers: int = 2
    # 线性注意力
    delta_heads: int = 32
    delta_head_dim: int = 128
    conv_kernel: int = 4
    mamba_heads: int = 64
    mamba_expand: int = 2
    mamba_conv_kernel: int = 4
    # 多模态
    image_token_id: int = 248056
    audio_token_id: int = 248057
    vision_config: VisionConfig = field(default_factory=VisionConfig)
    audio_config: AudioConfig = field(default_factory=AudioConfig)
    # 结构
    attn_types: Optional[List[str]] = None
    moe_layers: Optional[List[bool]] = None
    tie_word_embeddings: bool = True

    def __post_init__(self):
        if isinstance(self.vision_config, dict):
            self.vision_config = VisionConfig(**self.vision_config)
        if isinstance(self.audio_config, dict):
            self.audio_config = AudioConfig(**self.audio_config)
        if self.attn_types is None:
            self.attn_types = default_attn_types(self.num_hidden_layers)
        if self.moe_layers is None:
            self.moe_layers = [i >= self.first_k_dense_replace for i in range(self.num_hidden_layers)]
        if self.loop_passes < 1:
            raise ValueError("loop_passes must be >= 1")
        if self.loop_passes > 1:
            if not (0 <= self.loop_start_layer < self.loop_end_layer <= self.num_hidden_layers):
                raise ValueError("loop layers must satisfy 0 <= start < end <= num_hidden_layers")
        self.thinking_level = normalize_thinking_level(self.thinking_level)
        if self.index_shared_every < 1:
            raise ValueError("index_shared_every must be >= 1")
        if self.kv_share_group_size < 1:
            raise ValueError("kv_share_group_size must be >= 1")
        if self.kv_fp4_group_size < 1:
            raise ValueError("kv_fp4_group_size must be >= 1")
        if self.self_speculative_block_size < 0:
            raise ValueError("self_speculative_block_size must be >= 0")
        if self.kv_share_group_size > 1:
            loop_configured = (0 <= self.loop_start_layer < self.loop_end_layer
                               <= self.num_hidden_layers)
            if loop_configured:
                for li in range(self.num_hidden_layers):
                    src = self.mla_kv_source(li)
                    if src is not None and src != li:
                        # 重复执行的 Loop 段里，源层与目标层必须同处段内或同处段外，
                        # 否则第二遍目标层拿不到同遍源层新算的 K/V。
                        if (src < self.loop_start_layer <= li
                                or src < self.loop_end_layer <= li):
                            raise ValueError(
                                "kv_share_group_size groups must not cross loop boundaries"
                            )
        if self.layer_windows is not None and len(self.layer_windows) != self.num_hidden_layers:
            raise ValueError("layer_windows length must equal num_hidden_layers")
        if self.num_residual_streams < 1:
            raise ValueError("num_residual_streams must be >= 1")
        if self.hc_sinkhorn_iters < 0:
            raise ValueError("hc_sinkhorn_iters must be >= 0")
        if self.hc_eps <= 0:
            raise ValueError("hc_eps must be > 0")
        if self.hc_single_pass:
            if self.num_residual_streams <= 1 or self.hc_sinkhorn_iters <= 0:
                raise ValueError("hc_single_pass requires num_residual_streams > 1 and hc_sinkhorn_iters > 0")
        if self.attn_res_block_size < 0:
            raise ValueError("attn_res_block_size must be >= 0")
        if self.attn_res_eps <= 0:
            raise ValueError("attn_res_eps must be > 0")
        if self.attn_res_block_size > 0:
            if self.num_residual_streams > 1:
                raise ValueError("attn_res_block_size is mutually exclusive with num_residual_streams > 1")
            if self.loop_passes > 1:
                raise ValueError("attn_res_block_size requires loop_passes == 1")
        if self.situ_beta_gate <= 0 or self.situ_beta_up <= 0:
            raise ValueError("situ_beta_gate and situ_beta_up must be > 0")
        if self.situ_glu and self.moe_relu2:
            raise ValueError("situ_glu and moe_relu2 are mutually exclusive")
        if self.gpt_oss_swiglu and (self.situ_glu or self.moe_relu2):
            raise ValueError("gpt_oss_swiglu is mutually exclusive with situ_glu and moe_relu2")
        if self.gpt_oss_swiglu_alpha <= 0 or self.gpt_oss_swiglu_limit <= 0:
            raise ValueError("gpt_oss_swiglu_alpha and gpt_oss_swiglu_limit must be > 0")
        if self.gpt_oss_router_softmax and self.moe_quantile_balancing:
            raise ValueError("gpt_oss_router_softmax and moe_quantile_balancing are mutually exclusive")
        if self.qsa_block_topk > 0 and self.qsa_block_size < 2:
            raise ValueError("qsa_block_size must be >= 2 when qsa_block_topk > 0")
        if (self.index_candidate_block_size > 0) != (self.index_candidate_topk_blocks > 0):
            raise ValueError("index_candidate_block_size and index_candidate_topk_blocks must both be > 0")
        if self.index_candidate_block_size > 0 and self.index_candidate_block_size < 2:
            raise ValueError("index_candidate_block_size must be >= 2")
        if self.ple_vocab_size > 0:
            if self.ple_heads < 2 or self.ple_heads % 2 != 0:
                raise ValueError("ple_heads must be an even number >= 2")
            if any(i < 0 or i >= self.num_hidden_layers for i in self.ple_layers):
                raise ValueError("ple_layers must be valid layer indices")
        if self.gate_floor < 0:
            raise ValueError("gate_floor must be >= 0")
        if self.gdp_steps < 1:
            raise ValueError("gdp_steps must be >= 1")

    def rope_for_layer(self, layer_idx: int) -> bool:
        """按层决定是否用 RoPE：global_nope 时全局 mla 层关闭旋转，局部 swa 保持。"""
        if not self.use_rope:
            return False
        if self.global_nope and self.attn_types[layer_idx] == "mla":
            return False
        return True

    def window_for_layer(self, layer_idx: int) -> int:
        if self.layer_windows is not None:
            return int(self.layer_windows[layer_idx])
        return int(self.swa_window if self.attn_types[layer_idx] == "swa" else self.sliding_window)

    def mla_kv_source(self, layer_idx: int) -> Optional[int]:
        """跨层 KV 复用：返回该 MLA 层的 K/V 源层号（源层返回自身）；关闭/非 MLA 返回 None。"""
        if self.kv_share_group_size <= 1:
            return None
        if not (0 <= layer_idx < self.num_hidden_layers):
            return None
        if self.attn_types[layer_idx] != "mla":
            return None
        mla_ids = [i for i, t in enumerate(self.attn_types) if t == "mla"]
        rank = mla_ids.index(layer_idx)
        group = int(self.kv_share_group_size)
        return mla_ids[(rank // group) * group]

    def thinking_spec(self, level: Optional[str] = None) -> dict:
        """返回当前/指定思考档位的 rank、loop_passes 与 thinking_budget_tokens。"""
        return thinking_level_spec(self.thinking_level if level is None else level)

    def loop_passes_for_thinking(self, level: Optional[str] = None) -> int:
        """思考档位只提升中段循环遍数（至少执行档位对应遍数），不降低配置值。"""
        if not (0 <= self.loop_start_layer < self.loop_end_layer <= self.num_hidden_layers):
            return int(self.loop_passes)
        spec = self.thinking_spec(level)
        return max(int(self.loop_passes), int(spec["loop_passes"]))

    def execution_schedule(self, loop_passes: Optional[int] = None) -> List[int]:
        """返回一次前向实际执行的层号序列；Loop Transformer 只重复执行中段权重。"""
        n = self.num_hidden_layers
        passes = int(self.loop_passes if loop_passes is None else loop_passes)
        if passes < 1:
            raise ValueError("loop_passes must be >= 1")
        if passes == 1:
            return list(range(n))
        start, end = self.loop_start_layer, self.loop_end_layer
        if not (0 <= start < end <= n):
            raise ValueError("loop layers must satisfy 0 <= start < end <= num_hidden_layers")
        return (
            list(range(0, start))
            + list(range(start, end)) * passes
            + list(range(end, n))
        )

    @classmethod
    def from_json(cls, path: str) -> "FusionConfig":
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        d.pop("model_type", None)
        return cls(**d)

    def to_json(self, path: str):
        d = asdict(self)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# 同能力工程优化：KV cache、分块 scan、FLA 内核适配
# ---------------------------------------------------------------------------

class KVCache:
    """无损增量解码缓存。

    - MLA 层存 post-RoPE 的 k/v 和该层共享索引器的 idx_k；
    - DeltaNet / Mamba-2 存循环状态与 depthwise conv 的尾部原始输入；
    - last_ids 存最近 ngram_size-1 个 token，供 Engram 做因果 n-gram 查表。
    """

    def __init__(self, num_layers: int, kv_fp4: bool = False, kv_fp4_group_size: int = 16):
        if int(kv_fp4_group_size) < 1:
            raise ValueError("kv_fp4_group_size must be >= 1")
        self.layers = [dict() for _ in range(num_layers)]
        self.seen = 0
        self.last_ids = None
        # 可选容量提示：预计缓存总 token 数（例如分块 prefill 的完整 prompt 长度）。
        # 首次分配 _k_buf/_v_buf/_idx_k_buf 时按该容量预留，后续分块追加不再反复
        # 重新分配并整段复制历史 KV；默认 0 保持原有按需扩容行为。
        self.reserve_tokens = 0
        # DeepSeek-V4.1 风格 FP4 主 KV 存储（默认关闭）：只压缩 k/v，idx_k 与
        # DeltaNet/Mamba 状态保持原精度；attention sink 开启时在读取端补零槽。
        self.kv_fp4 = bool(kv_fp4)
        self.kv_fp4_group_size = int(kv_fp4_group_size)

    def snapshot(self) -> dict:
        """返回紧凑、独立的前缀缓存快照（只复制有效张量，不带解码缓冲区）。

        快照可交给 PrefixKVCache 复用到相同前缀；后续对原 cache 或恢复出的 cache
        继续追加/解码都不会改写快照，也不会保留整段缓冲区视图。
        """
        layers = []
        for layer in self.layers:
            snap = {}
            for key, value in layer.items():
                # _k_buf/_v_buf/_idx_k_buf 及 _k_aug/_v_aug 是解码加速用的容量/视图别名，
                # 恢复时由 _cache_append 按需重建；只需保存有效键（k/v/idx_k/state/conv_tail）。
                if key.startswith("_"):
                    continue
                # FP4 模式下有效历史在 k_fp4_packed/k_fp4_scale；不再复制整份反量化 k/v。
                if self.kv_fp4 and key in ("k", "v") and f"{key}_fp4_packed" in layer:
                    continue
                snap[key] = value.detach().clone() if isinstance(value, torch.Tensor) else value
            layers.append(snap)
        last_ids = self.last_ids
        return {
            "layers": layers,
            "seen": int(self.seen),
            "last_ids": None if last_ids is None else last_ids.detach().clone(),
            "kv_fp4": bool(self.kv_fp4),
            "kv_fp4_group_size": int(self.kv_fp4_group_size),
        }

    @classmethod
    def from_snapshot(cls, snapshot: dict) -> "KVCache":
        """从 snapshot() 恢复一份独立可写的 KVCache（快照本身不被修改）。"""
        layers = snapshot.get("layers", [])
        cache = cls(len(layers), kv_fp4=bool(snapshot.get("kv_fp4", False)),
                    kv_fp4_group_size=int(snapshot.get("kv_fp4_group_size", 16)))
        cache.seen = int(snapshot.get("seen", 0))
        last_ids = snapshot.get("last_ids")
        cache.last_ids = None if last_ids is None else last_ids.detach().clone()
        for dst, src in zip(cache.layers, layers):
            for key, value in src.items():
                dst[key] = value.detach().clone() if isinstance(value, torch.Tensor) else value
        return cache


class PrefixKVCache:
    """单模型前缀 KV 缓存（参考实现）：按最长公共前缀复用已 prefill 的 KV/状态。

    典型用法：系统提示词只 prefill 一次，``model.prefill_prefix(system_ids)`` 得到条目，
    ``cache.put(entry)`` 后在同一模型的 ``generate(..., prefix_cache=cache)`` 中，
    重复前缀只处理新增后缀，完整历史语义与逐 token KV 一致。缓存不跨模型权重共享；
    条目按 ``execution_schedule()`` 区分，避免五档思考/循环调度不一致时错误复用。
    """

    def __init__(self, max_entries: int = 8):
        if int(max_entries) < 1:
            raise ValueError("max_entries must be >= 1")
        self.max_entries = int(max_entries)
        self.entries = []

    def put(self, entry: dict):
        if "tokens" not in entry or "snapshot" not in entry:
            raise ValueError("entry needs tokens and snapshot")
        tokens = entry["tokens"]
        if tokens.dim() != 2:
            raise ValueError("prefix tokens must be [B,T]")
        tokens = tokens.detach().clone()
        schedule = tuple(entry.get("schedule", ()))
        self.entries = [
            e for e in self.entries
            if not (e["schedule"] == schedule and e["tokens"].shape == tokens.shape
                    and torch.equal(e["tokens"], tokens))
        ]
        self.entries.append({
            "tokens": tokens,
            "snapshot": entry["snapshot"],
            "schedule": schedule,
        })
        if len(self.entries) > self.max_entries:
            self.entries = self.entries[-self.max_entries:]
        return self

    def match(self, tokens: torch.Tensor, schedule=None, max_prefix: Optional[int] = None):
        """返回 (entry, matched_len)：匹配所有 batch 行都一致的最长前缀。"""
        if tokens.dim() != 2:
            raise ValueError("tokens must be [B,T]")
        limit_cap = tokens.shape[1] if max_prefix is None else min(int(max_prefix), tokens.shape[1])
        if limit_cap <= 0:
            return None, 0
        sched = None if schedule is None else tuple(schedule)
        best, best_len = None, 0
        for entry in self.entries:
            if sched is not None and entry["schedule"] != sched:
                continue
            et = entry["tokens"]
            if et.shape[0] != tokens.shape[0]:
                continue
            limit = min(limit_cap, et.shape[1], tokens.shape[1])
            if limit <= 0:
                continue
            eq = (et[:, :limit] == tokens[:, :limit]).all(dim=0)
            if not bool(eq.any()):
                continue
            first_false = (~eq).nonzero(as_tuple=False)
            matched = int(first_false[0].item()) if first_false.numel() else limit
            if matched > best_len:
                best, best_len = entry, matched
        return best, best_len

    def restore(self, entry: dict) -> KVCache:
        return KVCache.from_snapshot(entry["snapshot"])

    def __len__(self):
        return len(self.entries)


def chunked_mamba2_scan(
    xc: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    Cc: torch.Tensor,
    D: torch.Tensor,
    chunk_size: int = 64,
    return_finite: bool = False,
    state: Optional[torch.Tensor] = None,
):
    """Mamba-2 对角循环的分块并行 scan（数学等价，仅把 T 次 Python 循环降为 T/chunk 次）。

    xc: [B,T,H,P]；dt: [B,T,H]；A: [H]（负值）；Cc: [B,T,H]；D: [H]。
    递推：state_t = exp(dt_t*A) * state_{t-1} + dt_t * xc_t；y_t = Cc_t * state_t + D * xc_t。
    块内用 cumulative product / sum 一次算完，块间只传 state；可选传入初始 state
    以支持把长序列分段时间块连续推进（状态与整段一次计算保持同一语义）。
    """
    b, t, h, p = xc.shape
    if state is None:
        state = xc.new_zeros(b, h, p)
    # 预分配输出并逐块写入，避免 list 累积后再 cat 的整份输出二次拷贝与峰值翻倍；
    # a/b_term 也在块内即时计算，避免再额外保留 [B,T,H,P] 与 [B,T,H] 的全长中间量。
    y = xc.new_empty(b, t, h, p)
    # 推理路径可以在块内复用 cumsum/归一化后的缓冲并直接写预分配 y，省掉每块
    # 多份 [B,C,H,P] 的除法/加法/乘法临时量；训练/求梯度路径保持原 out-of-place。
    inplace = (
        not torch.is_grad_enabled()
        and dt.dtype == xc.dtype and A.dtype == xc.dtype
        and Cc.dtype == xc.dtype and D.dtype == xc.dtype
        and state.dtype == xc.dtype
    )
    for start in range(0, t, chunk_size):
        end = min(start + chunk_size, t)
        dt_c = dt[:, start:end]
        a_c = torch.exp(dt_c * A.view(1, 1, h))
        b_c = dt_c.unsqueeze(-1) * xc[:, start:end]
        P = torch.cumprod(a_c, dim=1)                    # [B,C,H]
        if inplace:
            b_c.div_(P.unsqueeze(-1))
            st = torch.cumsum(b_c, dim=1)                # [B,C,H,P]
            del b_c
            st.add_(state.unsqueeze(1))
            st.mul_(P.unsqueeze(-1))
            # 拷贝出块尾状态，避免返回的 state 作为 st 视图把整块 [B,C,H,P] 缓冲
            # 拖在 cache / 下一块计算中；只多拷 [B,H,P]（默认每层约 32 KiB）。
            state = st[:, -1].clone()
            st.mul_(Cc[:, start:end].unsqueeze(-1))
            y_chunk = y[:, start:end]
            torch.mul(xc[:, start:end], D.view(1, 1, h, 1), out=y_chunk)
            y_chunk.add_(st)
            del st, P
        else:
            s = torch.cumsum(b_c / P.unsqueeze(-1), dim=1)   # [B,C,H,P]
            st = P.unsqueeze(-1) * (state.unsqueeze(1) + s)  # [B,C,H,P]
            # 拷贝出块尾状态，避免返回的 state 作为 st 视图把整块 [B,C,H,P] 缓冲
            # 拖在 cache / 下一块计算中；只多拷 [B,H,P]（默认每层约 32 KiB）。
            state = st[:, -1].clone()
            y[:, start:end] = (
                Cc[:, start:end].unsqueeze(-1) * st
                + D.view(1, 1, h, 1) * xc[:, start:end]
            )
    if return_finite:
        # 分段检查有限性：避免 torch.isfinite(y).all() 生成整段 [B,T,H,P] 布尔张量
        # （默认 170,929 上下文 fp16 下约 2.61 GiB 临时峰值）；分段后仅约 32 MiB。
        seg = 2048
        finite = y.new_ones((), dtype=torch.bool)
        for s in range(0, t, seg):
            finite &= torch.isfinite(y[:, s:s + seg]).all()
        return y, state, bool(finite)
    return y, state


_FLA_DISABLED = False


def _fla_likely_available() -> bool:
    """无缓存长 prefill 是否应优先保留 FLA 整段 CUDA 核（避免分块后失去内核加速）。"""
    if _FLA_DISABLED:
        return False
    try:
        return importlib.util.find_spec("fla.ops.gated_delta_rule") is not None
    except (ImportError, ValueError):
        return False


def try_fla_gated_delta(q, k, v, beta, alpha):
    """若装有 FLA 且在 CUDA 上，走 chunk_gated_delta_rule CUDA 核；否则返回 None 回退。"""
    global _FLA_DISABLED
    if _FLA_DISABLED or not q.is_cuda:
        return None
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule

        g = alpha.clamp_min(1e-6).log()
        out = chunk_gated_delta_rule(q=q, k=k, v=v, g=g, beta=beta, head_first=True)
        if isinstance(out, tuple):
            out = out[0]
        if out.shape == (q.shape[0], q.shape[1], q.shape[2], v.shape[-1]):
            return out
    except Exception:
        _FLA_DISABLED = True
    return None


# ---------------------------------------------------------------------------
# 基础组件
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        # PyTorch 2.4+ 融合 RMSNorm 在 CUDA/CPU 都可直接用：不再显式生成整份 float32
        # 中间张量（大激活时 CPU 上可少一份 2x 峰值内存），数值与手写路径一致。
        if hasattr(F, "rms_norm"):
            w = self.weight if self.weight.dtype == x.dtype else self.weight.to(dtype=x.dtype)
            return F.rms_norm(x, (x.shape[-1],), w, self.eps)
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * self.weight.float()).to(dtype)


class RotaryEmbedding(nn.Module):
    """部分 RoPE + 简化 YaRN（按 factor 拉伸位置）。"""

    def __init__(self, dim: int, max_pos: int, theta: float, yarn_factor: float = 1.0):
        super().__init__()
        self.dim = dim
        self.max_pos = max_pos
        self.yarn_factor = yarn_factor
        inv = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv, persistent=False)

    def forward(self, position_ids: torch.Tensor):
        # YaRN 简化：按 factor 拉伸位置；支持 [T] 或 [B,T]
        if position_ids.dim() == 1:
            position_ids = position_ids.unsqueeze(0)
        pos = position_ids.float()
        if self.yarn_factor != 1.0:
            pos = pos / self.yarn_factor
        freqs = torch.einsum("bt,d->btd", pos, self.inv_freq.to(pos.device))
        return freqs.cos(), freqs.sin()


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    """x: [B, H, T, D]，cos/sin: [B, T, D/2]"""
    x1, x2 = x[..., ::2], x[..., 1::2]
    cos = cos[:, None, :, :]
    sin = sin[:, None, :, :]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)


def apply_rotary_inplace(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """推理专用：把 rotary 写回 x 的偶数/奇数位置，避免再分配一份完整的 q/k。

    x 可以是 q[..., :rope_dim] / k[..., :rope_dim] 这样的切片视图；只要外部不再需要
    旋转前的 x 即可原地写回（MLAttention 推理分支满足）。cos/sin 对齐到 x.dtype，
    避免 fp16/bf16 推理时乘 float32 cos/sin 被提升成 float32 而白白翻倍。
    """
    dt = x.dtype
    if cos.dtype != dt:
        cos = cos.to(dtype=dt)
    if sin.dtype != dt:
        sin = sin.to(dtype=dt)
    cos = cos[:, None, :, :]
    sin = sin[:, None, :, :]
    x1, x2 = x[..., ::2], x[..., 1::2]
    # 保持与 apply_rotary 相同的乘/加顺序（逐位等价），但只保留 x1 旧值和一份
    # x2*sin 临时量（两份半尺寸），比 out-of-place 的 a/b 结果及中间乘法峰值更省；
    # q/k 的 rotary 切片随后只供本次注意力使用，不改变缓存语义。
    x1_old = x1.clone()
    tmp = x2 * sin
    x1.mul_(cos).sub_(tmp)
    del tmp
    x2.mul_(cos)
    x1_old.mul_(sin)
    x2.add_(x1_old)
    return x


# ---------------------------------------------------------------------------
# 1) MLA + DSA indexer + attention sink + head-wise gate（DeepSeek / GLM / Step / MiMo）
# ---------------------------------------------------------------------------

class DSIndexer(nn.Module):
    """DeepSeek 式稀疏索引器；GLM 的 shared indexer 通过跨层复用同一个模块实现。"""

    def __init__(self, cfg: FusionConfig):
        super().__init__()
        self.n_heads = cfg.index_n_heads
        self.head_dim = cfg.index_head_dim
        self.q_proj = nn.Linear(cfg.hidden_size, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.head_dim, bias=False)
        self.topk = cfg.index_topk
        # Qwen4 QSA：先按 4-token 块合并 key 选 top-512 块，再让块内 token 参与注意力
        self.qsa_block_size = int(cfg.qsa_block_size)
        self.qsa_block_topk = int(cfg.qsa_block_topk)
        self.candidate_block_size = int(cfg.index_candidate_block_size)
        self.candidate_topk_blocks = int(cfg.index_candidate_topk_blocks)

    def _qsa_block_select(self, scores: torch.Tensor, keep: Optional[torch.Tensor]) -> torch.Tensor:
        """QSA 块级稀疏选择：scores [B,H,T,S]，keep [B,1/ H,T,S] 或 None（无 mask 快速路径）。"""
        b, h, t, total = scores.shape
        bs = self.qsa_block_size
        pad = (bs - total % bs) % bs
        work = F.pad(scores, (0, pad), value=float("-inf")) if pad else scores
        nb = work.shape[-1] // bs
        # 块级打分：对块内所有 token 取最大值；全被 mask 的块保持 -inf
        block_scores = work.view(b, h, t, nb, bs).amax(dim=-1)
        kk = min(self.qsa_block_topk, nb)
        bidx = block_scores.topk(kk, dim=-1).indices
        block_keep = torch.zeros_like(block_scores, dtype=torch.bool).scatter_(-1, bidx, True)
        block_keep = block_keep & torch.isfinite(block_scores)
        selected = block_keep.unsqueeze(-1).expand(b, h, t, nb, bs).reshape(b, h, t, nb * bs)[..., :total]
        return selected if keep is None else (selected & keep.bool())

    def _candidate_block_select(self, scores: torch.Tensor, keep: Optional[torch.Tensor]) -> torch.Tensor:
        """CSA2 风格候选块：块内最大分作为块分，选 top-k 块后返回同形状 bool 掩码。"""
        b, h, t, total = scores.shape
        bs = self.candidate_block_size
        pad = (bs - total % bs) % bs
        work = F.pad(scores, (0, pad), value=float("-inf")) if pad else scores
        nb = work.shape[-1] // bs
        block_scores = work.view(b, h, t, nb, bs).amax(dim=-1)
        kk = min(self.candidate_topk_blocks, nb)
        bidx = block_scores.topk(kk, dim=-1).indices
        block_keep = torch.zeros_like(block_scores, dtype=torch.bool).scatter_(-1, bidx, True)
        block_keep = block_keep & torch.isfinite(block_scores)
        selected = block_keep.unsqueeze(-1).expand(b, h, t, nb, bs).reshape(b, h, t, nb * bs)[..., :total]
        return selected if keep is None else (selected & keep.bool())

    def _apply_candidate_blocks(self, scores: torch.Tensor, keep: Optional[torch.Tensor]) -> torch.Tensor:
        if self.candidate_block_size > 1 and self.candidate_topk_blocks > 0:
            cand = self._candidate_block_select(scores, keep)
            scores = scores.masked_fill(~cand, float("-inf"))
        return scores

    def forward(self, x, mask=None, return_k=False):
        b, t, _ = x.shape
        kk = min(self.topk, t)
        if self.qsa_block_topk == 0 and kk >= t:
            # 短序列不足 top-k 个：全部可见位置入选，跳过 q/k 投影、打分与 topk/scatter
            k = self.k_proj(x) if return_k else None
            if mask is None:
                keep = torch.ones(b, self.n_heads, t, t, dtype=torch.bool, device=x.device)
            else:
                m = mask if mask.dim() == 4 else mask[:, None, None, :]
                keep = m.bool().expand(b, self.n_heads, t, t)
            if return_k:
                return keep, k
            return keep
        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.head_dim)
        scores = torch.einsum("bhtd,bsd->bhts", q, k) / math.sqrt(self.head_dim)
        m = None
        if mask is not None:
            m = mask if mask.dim() == 4 else mask[:, None, None, :]
            scores = scores.masked_fill(~m.bool(), float("-inf"))
        scores = self._apply_candidate_blocks(scores, m)
        if self.qsa_block_topk > 0 and self.qsa_block_size > 1:
            keep = self._qsa_block_select(scores, m)
            if return_k:
                return keep, k
            return keep
        idx = scores.topk(kk, dim=-1).indices            # [B,H,T,k]
        keep = torch.zeros_like(scores, dtype=torch.bool)
        keep.scatter_(-1, idx, True)
        if m is not None:
            keep = keep & m.bool()
        if return_k:
            return keep, k
        return keep

    def step_keep(self, x, idx_k_all, keep, offset: int):
        """增量解码：只为新 token 计算索引器 q，与缓存的历史 idx_k 打分后 top-k。"""
        b, t, _ = x.shape
        total = idx_k_all.shape[1]
        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        scores = torch.einsum("bhtd,bsd->bhts", q, idx_k_all) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~keep, float("-inf"))
        scores = self._apply_candidate_blocks(scores, keep)
        if self.qsa_block_topk > 0 and self.qsa_block_size > 1:
            return self._qsa_block_select(scores, keep)
        kk = min(self.topk, total)
        idx = scores.topk(kk, dim=-1).indices
        keep_i = torch.zeros_like(scores, dtype=torch.bool)
        keep_i.scatter_(-1, idx, True)
        return keep_i & keep


class MLAttention(nn.Module):
    # 长 prefill 且只启用滑窗快路径（无外部 mask/跨层复用，首次空 cache 也可）时
    # 按时间分块；每块只保留最近 window 个 k/v 作为滚动尾窗，输出写入整段 out 缓冲。
    _INFER_CHUNK_TOKENS = 4096

    def __init__(self, cfg: FusionConfig, layer_idx: int, shared_indexer: Optional[DSIndexer],
                 use_indexer: bool = True, window: Optional[int] = None,
                 use_rope: Optional[bool] = None):
        super().__init__()
        self.cfg = cfg
        self.layer_idx = int(layer_idx)
        self.use_rope = cfg.use_rope if use_rope is None else bool(use_rope)
        self.n_heads = cfg.num_attention_heads
        self.head_dim = cfg.head_dim
        self.rope_dim = cfg.qk_rope_head_dim          # 与 kv_a_proj 的 rope 分量严格一致
        self.nope_dim = cfg.head_dim - self.rope_dim
        self.v_head_dim = cfg.v_head_dim

        self.q_a_proj = nn.Linear(cfg.hidden_size, cfg.q_lora_rank, bias=False)
        self.q_b_proj = nn.Linear(cfg.q_lora_rank, self.n_heads * cfg.head_dim, bias=False)
        self.kv_a_proj = nn.Linear(cfg.hidden_size, cfg.kv_lora_rank + cfg.qk_rope_head_dim, bias=False)
        self.kv_b_proj = nn.Linear(
            cfg.kv_lora_rank, self.n_heads * (self.nope_dim + cfg.v_head_dim), bias=False
        )
        self.o_proj = nn.Linear(self.n_heads * cfg.v_head_dim, cfg.hidden_size, bias=False)

        # GLM 式跨层共享：同组 MLA 层复用同一个轻量索引器；swa 层不建 indexer
        if use_indexer:
            self.indexer = shared_indexer if shared_indexer is not None else DSIndexer(cfg)
        else:
            self.indexer = None
        self.sink = nn.Parameter(torch.zeros(self.n_heads)) if cfg.attention_sink else None
        self.gate = nn.Linear(cfg.hidden_size, self.n_heads, bias=False) if cfg.head_wise_gate else None
        self.q_norm = RMSNorm(cfg.head_dim, cfg.norm_eps) if cfg.qk_norm_per_head else None
        self.k_norm = RMSNorm(cfg.head_dim, cfg.norm_eps) if cfg.qk_norm_per_head else None
        self.window = cfg.sliding_window if window is None else window
        self.use_sdpa = True                      # False 时走手写注意力（单测做等价对照）
        # 窗口内可见位置数 <= window+1；若 indexer top-k 已覆盖全部可见位置，
        # 索引器选择结果恒等于因果+窗口掩码，可直接跳过 q/score/topk（仍保留 idx_k 缓存）。
        self.indexer_fast_ok = False
        if self.indexer is not None and self.window > 0:
            self.indexer_fast_ok = (
                self.indexer.qsa_block_topk == 0 and self.indexer.topk >= self.window + 1
            )
            if self.indexer_fast_ok and cfg.index_reuse_enabled:
                # 跨层共享索引器时，若 MLA 层窗口不一致，锚点掩码会参与其他层裁剪，不能省略。
                mla_windows = [
                    cfg.window_for_layer(i)
                    for i, attn_type in enumerate(cfg.attn_types) if attn_type == "mla"
                ]
                self.indexer_fast_ok = all(w == self.window and w > 0 for w in mla_windows)
        kv_src = cfg.mla_kv_source(layer_idx)
        self.kv_share_enabled = kv_src is not None
        self.kv_is_share_source = bool(self.kv_share_enabled and kv_src == layer_idx)
        self.kv_share_source_layer = (
            kv_src if (self.kv_share_enabled and not self.kv_is_share_source) else None
        )
        # 源层向同组后续目标层暴露本次前向的 plain K/V（不含 sink 槽）；前向结束即清理。
        self._last_k_plain = None
        self._last_v_plain = None
        # 读取视图对应的完整历史长度与尾部起点：FP4 滑窗尾裁时 k/v 只是尾部视图，
        # 位置偏移仍按完整历史计算；跨层 KV 共享目标层需要沿用源层的这两个元数据。
        self._last_k_len = None
        self._last_k_tail_start = 0

    def _attend_manual(self, q, k, v, keep):
        scores = torch.einsum("bhqd,bhkd->bhqk", q, k) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~keep, float("-inf"))
        m = scores.max(dim=-1, keepdim=True).values
        if self.sink is not None:
            m = torch.maximum(m, self.sink.view(1, -1, 1, 1))
        p = torch.exp(scores - m)
        denom = p.sum(dim=-1, keepdim=True)
        if self.sink is not None:
            denom = denom + torch.exp(self.sink.view(1, -1, 1, 1) - m)
        return torch.einsum("bhqk,bhkd->bhqd", p, v) / denom

    def _attend_sdpa(self, q, k, v, keep, sink_augmented: bool = False):
        # 把 attention sink 变成一个 value=0 的额外 key，分数由 additive mask 直接给 sink，
        # 这样 softmax 分母自然多出 exp(sink)，与手写实现数学等价。
        # sink_augmented=True 时 k/v 已带缓冲区前置的 sink 槽，避免每步 cat 整段历史。
        b, h, t, _ = q.shape
        if self.sink is None:
            keep_b = keep if keep.dtype == torch.bool else keep.bool()
            return F.scaled_dot_product_attention(
                q, k, v, attn_mask=keep_b, dropout_p=0.0, is_causal=False
            )
        if not sink_augmented:
            k = torch.cat([k.new_zeros(b, h, 1, k.shape[-1]), k], dim=2)
            v = torch.cat([v.new_zeros(b, h, 1, v.shape[-1]), v], dim=2)
        k_len = k.shape[2]
        bias_b = 1 if keep.shape[0] == 1 else b
        bias = torch.zeros(bias_b, h, t, k_len, dtype=q.dtype, device=q.device)
        bias[..., 1:].masked_fill_(~keep, float("-inf"))
        bias[..., 0] = self.sink.to(q.dtype).view(1, h, 1)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=0.0, is_causal=False)

    def _attend_window_block(self, q, k, v, keep, keep_key, cache):
        """单个窗口块的 SDPA；推理复用 sink 偏置与带零槽的 k/v 缓冲，数值与 _attend_sdpa 相同。"""
        if self.sink is None or cache is None:
            # 无 sink 或训练/求梯度路径：保持一次性临时张量，绝不跨 query 块复用会被
            # autograd 保存的 k/v 缓冲或 bias，避免多块训练反传时原地改写版本冲突。
            return self._attend_sdpa(q, k, v, keep, sink_augmented=False)
        b, h, t, _ = q.shape
        klen = k.shape[2]
        buf_key = (klen, k.shape[-1], v.shape[-1], q.dtype, q.device)
        ka, va = cache.get(buf_key, (None, None))
        if ka is None:
            ka = k.new_zeros(b, h, klen + 1, k.shape[-1])
            va = v.new_zeros(b, h, klen + 1, v.shape[-1])
            cache[buf_key] = (ka, va)
        ka[:, :, 1:].copy_(k)
        va[:, :, 1:].copy_(v)
        bias = None
        if keep_key is not None:
            bias_key = ("bias", keep_key, q.dtype)
            bias = cache.get(bias_key)
        if bias is None:
            bias_b = 1 if keep.shape[0] == 1 else b
            bias = torch.zeros(bias_b, h, t, klen + 1, dtype=q.dtype, device=q.device)
            bias[..., 1:].masked_fill_(~keep, float("-inf"))
            bias[..., 0] = self.sink.to(q.dtype).view(1, h, 1)
            if keep_key is not None:
                cache[bias_key] = bias
        return F.scaled_dot_product_attention(q, ka, va, attn_mask=bias, dropout_p=0.0, is_causal=False)

    def _attend_windowed(self, q, k, v, position_offset: int, key_mask: Optional[torch.Tensor] = None,
                         out_bt: Optional[torch.Tensor] = None,
                         keep_cache: Optional[dict] = None,
                         sdpa_cache: Optional[dict] = None):
        """因果 + 滑窗掩码的分块 SDPA：每个 query 块只取可见 key 区间，数学等价。

        当 window 远小于历史长度时，把 O(T^2) 的全尺寸掩码/注意力降为每块
        O(block * (window + block))，解码单 token 时只读最后 window+1 个 key。
        key_mask 形如 [B,1,1,k_len]，只对 key 维做 padding 屏蔽，不展开 T×T。
        out_bt 可选传入 [B,T,H,V] 输出缓冲：块结果直接按 [B,T,H,V] 写入，返回后
        reshape 即视图，省掉 [B,H,T,V]->[B,T,H,V] 的整份转置拷贝。
        keep_cache/sdpa_cache 可跨调用复用（长 prefill 逐 token 分块时复用块掩码、
        sink 偏置与带零槽 k/v 缓冲），只在推理 no_grad 下共享；默认为单次调用局部缓存。
        """
        b, h, t, _ = q.shape
        k_len = k.shape[2]
        block = max(1, min(t, int(self.window)))
        # 预分配输出并逐块写入，省掉各块输出 list + cat 的整份注意力输出二次拷贝
        out = q.new_empty(b, h, t, v.shape[-1]) if out_bt is None else out_bt
        if keep_cache is None:
            keep_cache = {}
        # sink 开启时同一形状的窗口块掩码与 sink 偏置完全相同：长 prefill 逐块复用
        # 偏置张量，并用预分配的 k/v 零槽缓冲覆盖写入，避免每块重新分配/清零/拼接。
        if sdpa_cache is None:
            sdpa_cache = {} if (self.sink is not None and not torch.is_grad_enabled()) else None
        for start in range(0, t, block):
            end = min(start + block, t)
            qs = position_offset + start
            qe = position_offset + end
            k0 = max(0, qs - self.window)
            k1 = min(k_len, qe)
            if k1 <= k0:
                if out_bt is None:
                    out[:, :, start:end].zero_()
                else:
                    out[:, start:end].zero_()
                continue
            qb = q[:, :, start:end]
            kb = k[:, :, k0:k1]
            vb = v[:, :, k0:k1]
            # 满块的因果+滑窗相对位置掩码完全相同（相对偏移固定），按 (ql,kspan,offset)
            # 复用同一份 bool 掩码，省掉长上下文 prefill 每块重建 arange/比较的开销。
            keep_key = None
            if key_mask is None:
                keep_key = (end - start, k1 - k0, qs - k0)
                keep = keep_cache.get(keep_key)
            else:
                keep = None
            if keep is None:
                q_pos = torch.arange(qs, qe, device=q.device)
                k_pos = torch.arange(k0, k1, device=q.device)
                keep = k_pos[None, :] <= q_pos[:, None]
                keep = keep & (k_pos[None, :] >= (q_pos[:, None] - self.window))
                keep = keep[None, None]
                if key_mask is not None:
                    keep = keep & key_mask[:, :, :, k0:k1]
                elif keep_key is not None:
                    keep_cache[keep_key] = keep
            block_out = self._attend_window_block(
                qb, kb, vb, keep, keep_key if key_mask is None else None, sdpa_cache
            )
            if out_bt is None:
                out[:, :, start:end] = block_out
            else:
                out[:, start:end] = block_out.transpose(1, 2)
            del block_out
        return out

    def _forward_chunked_window(self, x, cos, sin, split_kv: bool = False, past=None,
                                input_norm=None):
        """长 prefill 滑窗快路径：按 token 分块投影/注意力，仅滚存 window 个 k/v。

        每个 query 位置的因果滑窗只依赖前 window 个 key，因此分块时把上一块尾部
        window 个 k/v 拼到当前块前，用局部 position_offset 调同一套 _attend_windowed
        即可与整段计算逐位置等价；不再保留整段 q/k/v/kv_b_proj/out_bt 中间量。
        若传入空 cache（首次 prefill），仍把完整历史 k/v/idx_k 写入 past，形状语义不变。
        input_norm 不为 None 时在块内做 norm1，避免调用方先落一份整段 [B,T,H] 归一化激活；
        分块后 kv_b_proj 直接单次 GEMM（块长仅 4096，不落整段 3.91 GiB 组合缓冲），
        并免去按 head 拆分权重产生的两份临时权重复制。
        """
        b, t, d = x.shape
        chunk = max(1, int(self._INFER_CHUNK_TOKENS))
        window = int(self.window)
        self._last_reuse_mask = None
        out = x.new_empty(b, t, self.o_proj.out_features)
        # 首次 prefill 若调用方传了空 cache（past={}），仍按完整历史语义写出 k/v/idx_k
        # 缓存；此时分块只省 q/kv_a/kv_b 等临时投影量，不改变缓存对象与原形状。
        cache_k = cache_v = cache_idx = None
        cache_k_buf = cache_v_buf = cache_idx_buf = None
        if past is not None:
            # 首块 prefill 直接把完整历史写入带余量的持久缓冲，并同步建立
            # _k_buf/_v_buf/_idx_k_buf 与 sink 前置零槽；这样后续首次增量解码
            # 直接写入预留空间，不再为整段历史做一次 malloc + 全量拷贝。
            reserve = int(past.get("_reserve_tokens", 0) or 0)
            cap = max(t + 256, reserve)
            lead = 1 if self.sink is not None else 0
            cache_k_buf = x.new_empty(b, self.n_heads, lead + cap, self.head_dim)
            cache_v_buf = x.new_empty(b, self.n_heads, lead + cap, self.v_head_dim)
            if lead:
                cache_k_buf.narrow(2, 0, 1).zero_()
                cache_v_buf.narrow(2, 0, 1).zero_()
            cache_k = cache_k_buf.narrow(2, lead, t)
            cache_v = cache_v_buf.narrow(2, lead, t)
            if self.indexer is not None:
                cache_idx_buf = x.new_empty(b, cap, self.indexer.head_dim)
                cache_idx = cache_idx_buf.narrow(1, 0, t)
        k_tail = None
        v_tail = None
        # 跨时间块复用满块掩码、sink 偏置与带零槽 k/v 缓冲：滚动尾窗下从第二块起
        # 所有满块相对偏移完全一致，避免每个 4096 块重新分配/清零/填充。
        keep_cache = {}
        sdpa_cache = {} if (self.sink is not None and not torch.is_grad_enabled()) else None
        for start in range(0, t, chunk):
            end = min(start + chunk, t)
            L = end - start
            xc = x[:, start:end]
            if input_norm is not None:
                xc = input_norm(xc)
            early_gate = (
                torch.sigmoid(self.gate(xc)) if self.gate is not None else None
            )
            q = self.q_b_proj(self.q_a_proj(xc)).view(
                b, L, self.n_heads, self.head_dim).transpose(1, 2)
            kv_a = self.kv_a_proj(xc)
            kv_c = kv_a[..., : self.cfg.kv_lora_rank]
            k_rope = kv_a[..., self.cfg.kv_lora_rank:]
            kv = self.kv_b_proj(kv_c).view(
                b, L, self.n_heads, self.nope_dim + self.v_head_dim)
            k_nope = kv[..., : self.nope_dim]
            v = kv[..., self.nope_dim:].transpose(1, 2)
            k_rope = k_rope[:, None].expand(-1, self.n_heads, -1, -1)
            k = torch.cat([k_nope.transpose(1, 2), k_rope], dim=-1)
            del kv_a, kv_c, k_rope, k_nope, kv
            if self.q_norm is not None:
                q = self.q_norm(q)
                k = self.k_norm(k)
            if self.use_rope:
                cos_c = cos[:, start:end] if cos.shape[1] == t else cos
                sin_c = sin[:, start:end] if sin.shape[1] == t else sin
                apply_rotary_inplace(q[..., : self.rope_dim], cos_c, sin_c)
                apply_rotary_inplace(k[..., : self.rope_dim], cos_c, sin_c)
            if past is not None:
                cache_k[:, :, start:end].copy_(k)
                cache_v[:, :, start:end].copy_(v)
                if cache_idx is not None:
                    cache_idx[:, start:end].copy_(self.indexer.k_proj(xc))
            del xc
            out_bt = q.new_empty(b, L, self.n_heads, self.v_head_dim)
            if k_tail is None or L <= window:
                # 首块或短块：key 总数不超过历史尾窗 + 当前块，直接沿用原来的局部拼接。
                if k_tail is None:
                    k_local, v_local, offset = k, v, 0
                else:
                    k_local = torch.cat([k_tail, k], dim=2)
                    v_local = torch.cat([v_tail, v], dim=2)
                    offset = k_tail.shape[2]
                self._attend_windowed(
                    q, k_local, v_local, position_offset=offset, out_bt=out_bt,
                    keep_cache=keep_cache, sdpa_cache=sdpa_cache,
                )
                if end < t:
                    tail_len = min(window, k_local.shape[2])
                    k_tail = k_local[:, :, -tail_len:].clone()
                    v_tail = v_local[:, :, -tail_len:].clone()
                else:
                    k_tail = v_tail = None
                del k_local, v_local
            else:
                # 长块且已有历史尾窗：只有前 window 个 query 会看到上一块尾部；
                # 其余 query 的可见 key 全在当前块内。因此把前 window 个 query 单独
                # 用 [tail + 当前块前缀] 的小缓冲算，剩余 query 直接读 k/v 当前块，
                # 不再为整块 4096 token 复制 [tail + k] 的整份 key/value 缓冲。
                tail_len = k_tail.shape[2]
                q_pref = q[:, :, :window]
                k_pref = torch.cat([k_tail, k[:, :, :window]], dim=2)
                v_pref = torch.cat([v_tail, v[:, :, :window]], dim=2)
                self._attend_windowed(
                    q_pref, k_pref, v_pref, position_offset=tail_len,
                    out_bt=out_bt[:, :window], keep_cache=keep_cache, sdpa_cache=sdpa_cache,
                )
                del q_pref, k_pref, v_pref
                if window < L:
                    self._attend_windowed(
                        q[:, :, window:], k, v, position_offset=window,
                        out_bt=out_bt[:, window:], keep_cache=keep_cache, sdpa_cache=sdpa_cache,
                    )
                if end < t:
                    tail_len_new = min(window, L)
                    k_tail = k[:, :, -tail_len_new:].clone()
                    v_tail = v[:, :, -tail_len_new:].clone()
                else:
                    k_tail = v_tail = None
            del q, k, v
            if early_gate is not None:
                if not torch.is_grad_enabled() and out_bt.dtype == early_gate.dtype:
                    out_bt.mul_(early_gate.unsqueeze(-1))
                else:
                    out_bt = out_bt * early_gate.unsqueeze(-1)
            y = out_bt.reshape(b, L, self.n_heads * self.v_head_dim)
            if b == 1:
                torch.matmul(
                    y.reshape(L, self.n_heads * self.v_head_dim),
                    self.o_proj.weight.t(),
                    out=out[0, start:end],
                )
            else:
                out[:, start:end] = self.o_proj(y)
            del out_bt, y, early_gate
        del keep_cache, sdpa_cache
        if past is not None:
            past["k"] = cache_k
            past["v"] = cache_v
            past["_k_buf"] = cache_k_buf
            past["_v_buf"] = cache_v_buf
            if self.sink is not None:
                past["_k_aug"] = cache_k_buf.narrow(2, 0, 1 + t)
                past["_v_aug"] = cache_v_buf.narrow(2, 0, 1 + t)
            if cache_idx is not None:
                past["idx_k"] = cache_idx
                past["_idx_k_buf"] = cache_idx_buf
        return out

    def forward(self, x, cos, sin, mask=None, past=None, position_offset: int = 0,
                reuse_sparse: Optional[torch.Tensor] = None, input_norm=None,
                kv_source: Optional[dict] = None, **kwargs):
        b, t, _ = x.shape
        inference = not torch.is_grad_enabled()
        window = int(self.window) if self.window is not None else 0
        # 仅以下划线开头的是容量/缓存别名等元数据（如 R21 的 _reserve_tokens），
        # 不算真实历史；否则带预留提示的首次长 prefill 会误判成已有缓存而绕过
        # 分块窗口快路径。
        fresh_past = past is None or all(k.startswith("_") for k in past)
        if (inference and fresh_past and position_offset == 0
                and t > self._INFER_CHUNK_TOKENS
                and window > 0 and window < t and window <= self._INFER_CHUNK_TOKENS
                and self.use_sdpa and mask is None and reuse_sparse is None
                and not self.kv_share_enabled
                and not (past is not None and past.get("_kv_fp4"))
                and (self.indexer is None or self.indexer_fast_ok)):
            return self._forward_chunked_window(
                x, cos, sin, split_kv=False, past=past, input_norm=input_norm
            )
        if input_norm is not None:
            x = input_norm(x)
        q = self.q_b_proj(self.q_a_proj(x)).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        shared_kv_target = self.kv_share_source_layer is not None
        # 目标层复用源层 KV，不投影自己的 kv_a；普通层先投影再释放 x，避免后续路径拿不到 x。
        kv_a = None if shared_kv_target else self.kv_a_proj(x)
        # 常见推理路径（无外部 mask、无跨层复用、目标窗口且 indexer 可跳过）在 q 投影后
        # 即可用最后一次 x 算 gate 与缓存 idx_k，并立刻释放 [B,T,H] 输入；其余路径保持
        # 原有惰性计算顺序。
        simple_window = (
            inference and self.use_sdpa and self.window > 0 and mask is None
            and reuse_sparse is None and (self.indexer is None or self.indexer_fast_ok)
        )
        early_gate = None
        early_idx_k = None
        if simple_window:
            if self.gate is not None:
                early_gate = torch.sigmoid(self.gate(x))
            if self.indexer is not None and past is not None:
                early_idx_k = self.indexer.k_proj(x)
            del x
        k = v = None
        if shared_kv_target:
            # 跨层 KV 复用：直接读取同一前向中源层算好的 K/V（已做过源层的 norm/RoPE），
            # 目标层不再重复 kv_a_proj/kv_b_proj、k_norm 与 k 的 RoPE，也不写自己的 k/v cache。
            if kv_source is None or kv_source.get("k") is None or kv_source.get("v") is None:
                raise RuntimeError("KV 共享目标层需要同一前向中源层产出的 k/v")
            k_all = kv_source["k"]
            v_all = kv_source["v"]
            if self.q_norm is not None:
                q = self.q_norm(q)
            if self.use_rope:
                if torch.is_grad_enabled():
                    q_rot, q_pass = q[..., : self.rope_dim], q[..., self.rope_dim:]
                    q = torch.cat([apply_rotary(q_rot, cos, sin), q_pass], dim=-1)
                    del q_rot, q_pass
                else:
                    apply_rotary_inplace(q[..., : self.rope_dim], cos, sin)
        else:
            kv_c, k_rope = kv_a[..., : self.cfg.kv_lora_rank], kv_a[..., self.cfg.kv_lora_rank:]
            if inference and t >= 256:
                # 长 prefill：把单次 [kv_lora] -> [H*(nope+V)] 投影拆成 nope/v 两次输出，
                # 避免先落一份完整的 kv 组合缓冲（默认 170,929 fp16 约 3.91 GiB）再切出
                # v 视图把整份缓冲拖到注意力结束；只在长 prefill 走，解码仍保留单 GEMM
                # 避免额外整理权重的开销。数学上仍是同一组 kv_b_proj 权重。
                w = self.kv_b_proj.weight.view(self.n_heads, self.nope_dim + self.v_head_dim, -1)
                wk = w[:, : self.nope_dim].reshape(self.n_heads * self.nope_dim, -1)
                k_nope = F.linear(kv_c, wk).view(b, t, self.n_heads, self.nope_dim)
                del wk
                wv = w[:, self.nope_dim:].reshape(self.n_heads * self.v_head_dim, -1)
                v = F.linear(kv_c, wv).view(b, t, self.n_heads, self.v_head_dim)
                del wv
                k_rope = k_rope[:, None].expand(-1, self.n_heads, -1, -1)
                k = torch.cat([k_nope.transpose(1, 2), k_rope], dim=-1)
                v = v.transpose(1, 2)
                del kv_a, kv_c, k_rope, k_nope
            else:
                kv = self.kv_b_proj(kv_c).view(b, t, self.n_heads, self.nope_dim + self.v_head_dim)
                k_nope, v = kv[..., : self.nope_dim], kv[..., self.nope_dim:]
                k_rope = k_rope[:, None].expand(-1, self.n_heads, -1, -1)
                k = torch.cat([k_nope.transpose(1, 2), k_rope], dim=-1)
                v = v.transpose(1, 2)
                # k/rope 已复制进新张量，及时释放投影中间量（尤其 kv_a 及旧 q/k 视图）
                del kv_a, kv_c, k_rope, k_nope, kv
            if self.q_norm is not None:
                q = self.q_norm(q)
                k = self.k_norm(k)

            if self.use_rope:
                if torch.is_grad_enabled():
                    q_rot, q_pass = q[..., : self.rope_dim], q[..., self.rope_dim:]
                    k_rot, k_pass = k[..., : self.rope_dim], k[..., self.rope_dim:]
                    q = torch.cat([apply_rotary(q_rot, cos, sin), q_pass], dim=-1)
                    k = torch.cat([apply_rotary(k_rot, cos, sin), k_pass], dim=-1)
                    # 删除旧 q/k 的切片视图，否则 rope 新建 q/k 后旧张量会一直被视图引用到函数结束
                    del q_rot, q_pass, k_rot, k_pass
                else:
                    # 推理不保留计算图：直接把 rotary 写回 q/k，省掉新 q、新 k 两份整段分配。
                    # q/k 之后只供本次注意力使用，原地改写不改变对外可见状态或缓存历史。
                    apply_rotary_inplace(q[..., : self.rope_dim], cos, sin)
                    apply_rotary_inplace(k[..., : self.rope_dim], cos, sin)
            # use_rope=False 时走 NoPE（Kimi Gated MLA / Olmicro / Muse 全局层 / Ergo 全局层）

        # KV cache：只追加历史（预留缓冲避免每步 torch.cat 拷贝），不改动任何投影/旋转计算。
        # sink 开启时在缓存缓冲区最前面预留 1 个零槽，SDPA 直接用聚合视图，避免每步复制。
        fp4_cache = past is not None and bool(past.get("_kv_fp4"))
        has_cache = past is not None and ("k" in past or "k_fp4_len" in past)
        lead = 1 if self.sink is not None else 0
        tail_start = 0
        if shared_kv_target:
            # 源层可能是 FP4 尾裁后的局部视图；完整历史长度与尾部偏移由源层元数据还原。
            k_len = int(kv_source.get("k_len") or k_all.shape[2])
            tail_start = int(kv_source.get("tail_start", 0) or 0)
        else:
            if fp4_cache:
                # 底层存 packed uint8 + scale；这里返回的是本次读取用的反量化视图。
                old_total = max(int(past.get("k_fp4_len", 0) or 0),
                                int(past.get("v_fp4_len", 0) or 0))
                full_total = old_total + t
                tail_tokens = None
                # 仅纯滑窗快路径（无外部 mask/跨层稀疏复用，索引器可跳过）不需要完整历史；
                # 跨层 KV 共享时确保源层尾窗覆盖组内所有目标层的最大窗口，且关闭 index_reuse
                # 以免目标层走非窗口 mask 路径（索引复用层需要完整历史 mask）。
                if bool(getattr(self.cfg, "kv_fp4_window_tail", True)) and simple_window:
                    windows = [int(self.window)]
                    if self.kv_is_share_source:
                        for i in range(self.cfg.num_hidden_layers):
                            if i != self.layer_idx and self.cfg.mla_kv_source(i) == self.layer_idx:
                                windows.append(int(self.cfg.window_for_layer(i)))
                    tail_ok = (not self.kv_share_enabled) or (
                        not self.cfg.index_reuse_enabled and all(w > 0 for w in windows)
                    )
                    max_window = max(windows) if windows else 0
                    if tail_ok and max_window > 0:
                        tail_tokens = min(full_total, max_window + t)
                        tail_start = full_total - tail_tokens
                k_all = _cache_append(past, "k", k, dim=2, leading=lead,
                                      tail_tokens=tail_tokens)
                v_all = _cache_append(past, "v", v, dim=2, leading=lead,
                                      tail_tokens=tail_tokens)
                k_len = full_total
            elif has_cache:
                k_all = _cache_append(past, "k", k, dim=2, leading=lead)
                v_all = _cache_append(past, "v", v, dim=2, leading=lead)
                k_len = k_all.shape[2]
            else:
                k_all, v_all = k, v
                k_len = k_all.shape[2]
            # 源层暴露 plain K/V（供同组目标层读取）；前向结束后由 FusionModel 清理。
            self._last_k_plain = k_all
            self._last_v_plain = v_all
        self._last_k_len = k_len
        self._last_k_tail_start = tail_start

        self._last_reuse_mask = None
        # 纯因果+滑窗（无外部 mask、无跨层复用）且索引器 top-k 覆盖全部可见位置时：
        # 索引器选择恒等于因果+窗口掩码，可直接跳过并走分块窗口 SDPA，不分配 T×T 全掩码。
        # 常见 2D padding mask 只屏蔽 key 维，可在窗口分块路径按块切片，无需展开 T×T。
        # 4D 等复杂 mask 仅在全 True（等价无 mask）时走窗口快路径，否则保守回退。
        mask_fast = mask is None
        key_mask = None
        if mask is not None:
            if mask.dim() == 2:
                m_key = mask[:, None, None, :].bool()
                if m_key.shape[-1] == 1:
                    m_key = m_key.expand(-1, -1, -1, k_len)
                if m_key.shape[-1] == k_len:
                    if bool(m_key.all()):
                        mask_fast = True
                    elif not self.cfg.index_reuse_enabled:
                        mask_fast = True
                        key_mask = m_key
            elif bool(mask.bool().all()):
                mask_fast = True
        window_only = (
            self.use_sdpa and self.window > 0 and mask_fast and reuse_sparse is None
            and (self.indexer is None or self.indexer_fast_ok)
        )
        keep = None
        has_idx_cache = past is not None and "idx_k" in past
        if window_only:
            if self.indexer is not None and past is not None:
                idx_k_new = early_idx_k if early_idx_k is not None else self.indexer.k_proj(x)
                if has_idx_cache:
                    _cache_append(past, "idx_k", idx_k_new, dim=1)
                else:
                    past["idx_k"] = idx_k_new
        else:
            # 因果 + 滑窗 + DSA top-k（缓存模式下用绝对位置构造 mask）
            q_pos = torch.arange(position_offset, position_offset + t, device=x.device)
            k_pos = torch.arange(k_len, device=x.device)
            keep = k_pos[None, :] <= q_pos[:, None]
            if self.window > 0:
                keep &= k_pos[None, :] >= (q_pos[:, None] - self.window)
            keep = keep[None, None]
            if mask is not None:
                m = mask if mask.dim() == 4 else mask[:, None, None, :]
                keep = keep & m.bool()
            if self.indexer is not None:
                if reuse_sparse is not None:
                    # GLM-5.4 IndexShare：后续层直接复用前一个完整 indexer 的 top-k 位置
                    keep = keep & reuse_sparse.bool()
                elif has_idx_cache:
                    idx_k_new = self.indexer.k_proj(x)
                    idx_k_all = _cache_append(past, "idx_k", idx_k_new, dim=1)
                    sparse = self.indexer.step_keep(x, idx_k_all, keep, position_offset)
                    reuse = sparse.any(dim=1, keepdim=True)
                    keep = keep & reuse
                    self._last_reuse_mask = reuse
                elif t > 1:
                    # 索引器只在因果+滑窗允许的位置里选 top-k（与增量解码的 step_keep 同口径）
                    sparse, idx_k = self.indexer(x, keep, return_k=True)
                    # 索引器头数与查询头数解耦：取并集后广播到所有查询头
                    reuse = sparse.any(dim=1, keepdim=True)
                    keep = keep & reuse
                    self._last_reuse_mask = reuse
                    if past is not None:
                        past["idx_k"] = idx_k
                elif past is not None:
                    past["idx_k"] = self.indexer.k_proj(x)
                    # 首 token 只有 1 个可见位置，后续复用层直接沿用当前因果/窗口 mask
                    self._last_reuse_mask = keep
        if past is not None and not shared_kv_target and not fp4_cache:
            past["k"] = k_all
            past["v"] = v_all

        if window_only:
            # 直接按 [B,T,H,V] 预分配并写入：返回后 reshape 给 o_proj 是零拷贝视图，
            # 省掉旧的 [B,H,T,V] -> [B,T,H*V] 整份转置拷贝。
            out_bt = q.new_empty(b, t, self.n_heads, self.v_head_dim)
            # FP4 尾裁时 k_all/v_all 是完整历史的尾部切片，查询位置需减去 tail_start
            # 转成局部坐标；未尾裁或普通 cache 时 tail_start=0，保持原位置偏移。
            out = self._attend_windowed(q, k_all, v_all, position_offset - tail_start,
                                        key_mask=key_mask, out_bt=out_bt)
            # 注意力输出已算完：q / k / v 局部引用（v 还可能间接持有整份 kv_b_proj
            # 输出缓冲）不再需要，o_proj 与门控前立即释放，避免与输出/投影结果重叠。
            del q, k, v, k_all, v_all
            if self.gate is not None:
                g = early_gate if early_gate is not None else torch.sigmoid(self.gate(x))
                if not torch.is_grad_enabled() and out.dtype == g.dtype:
                    out.mul_(g.unsqueeze(-1))
                else:
                    out = out * g.unsqueeze(-1)
            return self.o_proj(out.reshape(b, t, self.n_heads * self.v_head_dim))

        if self.use_sdpa:
            if (self.sink is not None and past is not None and "_k_aug" in past
                    and past["_k_aug"].shape[2] == k_len + 1):
                out = self._attend_sdpa(
                    q, past["_k_aug"], past["_v_aug"], keep, sink_augmented=True
                )
            else:
                out = self._attend_sdpa(q, k_all, v_all, keep, sink_augmented=False)
        else:
            out = self._attend_manual(q, k_all, v_all, keep)
        # 同上：注意力完成后立刻断开 q/k/v 引用（缓存字典自身仍持有历史 k/v）。
        del q, k, v, k_all, v_all

        if self.gate is not None:
            out = out * torch.sigmoid(self.gate(x)).transpose(1, 2).unsqueeze(-1)
        out = out.transpose(1, 2).reshape(b, t, self.n_heads * self.v_head_dim)
        return self.o_proj(out)


# ---------------------------------------------------------------------------
# 2) Gated DeltaNet（Qwen4）与 Mamba-2（Nemotron）
# ---------------------------------------------------------------------------

def chunked_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    alpha: torch.Tensor,
    state: Optional[torch.Tensor] = None,
    chunk_size: int = 64,
    out_layout: str = "bhtd",
):
    """Gated DeltaNet 的分块并行实现（数学等价，把 T 次逐 token 循环降为 T/chunk 次）。

    q/k: [B,H,T,Dk]；v: [B,H,T,Dv]；beta/alpha: [B,H,T]；state: [B,H,Dk,Dv] 或 None。
    递推：S_t = alpha_t*S_{t-1} + beta_t*k_t*(v_t - k_t^T*S_{t-1})^T，
          o_t = q_t^T*S_t。
    块内先解单位下三角线性方程组得到各 token 的有效更新 U，再用因果指数衰减矩阵
    一次算出整块输出和块末状态；只使用 <=0 的指数差值，避免长块下溢/溢出。
    """
    b, h, t, dk = q.shape
    dv = v.shape[-1]
    if state is None:
        state = q.new_zeros(b, h, dk, dv)
    if t == 0:
        if out_layout == "bthd":
            return q.new_zeros(b, 0, h, dv), state
        return q.new_zeros(b, h, 0, dv), state
    use_bt = out_layout == "bthd"
    csize = max(1, int(chunk_size))
    inference = not torch.is_grad_enabled()
    # 预分配整段输出与复用块内三角掩码：不保留各块输出再做 cat，峰值少一份 [B,H,T,Dv]。
    # out_layout="bthd" 时直接按投影输入布局写回，返回后 reshape 给 o_proj 为零拷贝视图。
    out_all = q.new_empty(b, t, h, dv) if use_bt else q.new_empty(b, h, t, dv)
    eye_cache = {}
    mask_cache = {}
    for start in range(0, t, csize):
        end = min(start + csize, t)
        length = end - start
        qc = q[:, :, start:end]
        kc = k[:, :, start:end]
        vc = v[:, :, start:end]
        bc = beta[:, :, start:end]
        ac = alpha[:, :, start:end]
        # g_i = sum_{j<=i} log(alpha_j)，块内累计衰减
        if inference:
            # 推理：所有临时矩阵都在块内原地复用，避免每块重复分配
            # [B,H,L,L] 级的 exp/权重/加法结果；不修改调用方输入。
            g = ac.clone()
            g.clamp_min_(1e-6).log_().cumsum_(dim=-1)
            g_prev = g.new_zeros(b, h, length)
            g_prev[:, :, 1:] = g[:, :, :-1]
        else:
            g = torch.cumsum(ac.clamp_min(1e-6).log(), dim=-1)
            g_prev = torch.cat([torch.zeros_like(g[:, :, :1]), g[:, :, :-1]], dim=-1)
        kk = kc @ kc.transpose(-1, -2)                         # k_i·k_j
        masks = mask_cache.get(length)
        if masks is None:
            strict = torch.tril(q.new_ones(length, length, dtype=torch.bool), diagonal=-1)
            tril_out = strict | torch.eye(length, dtype=torch.bool, device=q.device)
            masks = (strict, tril_out)
            mask_cache[length] = masks
        strict, tril_out = masks
        # (I + L) U = beta * (V - exp(g_{i-1}) * K S_prev)
        if inference:
            lmat = g_prev.unsqueeze(-1) - g.unsqueeze(-2)
            lmat.clamp_max_(0)
            lmat.exp_()
            lmat.mul_(bc.unsqueeze(-1))
            lmat.mul_(kk)
        else:
            diff_l = (g_prev.unsqueeze(-1) - g.unsqueeze(-2)).clamp_max(0)
            # 先原地生成下三角矩阵，再 masked_fill_ 清零上三角，省掉 zeros_like(kk) 整块
            # 临时量及 torch.where 输出拷贝；被清零位置的值随后丢弃，不影响数值。
            lmat = bc.unsqueeze(-1) * torch.exp(diff_l) * kk
        lmat.masked_fill_(~strict[None, None], 0)
        if inference:
            rhs = kc @ state
            rhs.mul_(torch.exp(g_prev).unsqueeze(-1))
            rhs.neg_()
            rhs.add_(vc)
            rhs.mul_(bc.unsqueeze(-1))
            # lmat 上三角已清零且为严格下三角；对角线原地加 1，省掉 eye+lmat 整块分配。
            lmat.diagonal(dim1=-2, dim2=-1).add_(1.0)
            upd = torch.linalg.solve_triangular(
                lmat, rhs, upper=False, unitriangular=True
            )
        else:
            eye = eye_cache.get(length)
            if eye is None:
                eye = torch.eye(length, dtype=q.dtype, device=q.device)
                eye_cache[length] = eye
            rhs = bc.unsqueeze(-1) * (
                vc - torch.exp(g_prev).unsqueeze(-1) * (kc @ state)
            )
            upd = torch.linalg.solve_triangular(
                eye + lmat, rhs, upper=False, unitriangular=True
            )
        # o_i = exp(g_i) * q_i^T*S_prev + sum_{j<=i} exp(g_i-g_j)*(q_i·k_j)*U_j
        if inference:
            weights = qc @ kc.transpose(-1, -2)
            diff_o = g.unsqueeze(-1) - g.unsqueeze(-2)
            diff_o.clamp_max_(0)
            diff_o.exp_()
            weights.mul_(diff_o)
            del diff_o
            weights.masked_fill_(~tril_out[None, None], 0)
            out = qc @ state
            out.mul_(torch.exp(g).unsqueeze(-1))
            out.add_(weights @ upd)
        else:
            diff_o = (g.unsqueeze(-1) - g.unsqueeze(-2)).clamp_max(0)
            weights = torch.exp(diff_o) * (qc @ kc.transpose(-1, -2))
            weights.masked_fill_(~tril_out[None, None], 0)
            out = torch.exp(g).unsqueeze(-1) * (qc @ state) + weights @ upd
        if use_bt:
            out_all[:, start:end] = out.transpose(1, 2)
        else:
            out_all[:, :, start:end] = out
        last_g = g[:, :, -1]
        if inference:
            scale = last_g.unsqueeze(-1) - g
            scale.clamp_max_(0)
            scale.exp_()
            kw = kc * scale.unsqueeze(-1)
            decay = torch.exp(last_g).unsqueeze(-1).unsqueeze(-1)
            new_state = kw.transpose(-1, -2) @ upd
            new_state.add_(state * decay)
            state = new_state
        else:
            kw = torch.exp((last_g.unsqueeze(-1) - g).clamp_max(0)).unsqueeze(-1) * kc
            state = torch.exp(last_g).unsqueeze(-1).unsqueeze(-1) * state + kw.transpose(-1, -2) @ upd
    return out_all, state


def chunked_kda_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    alpha: torch.Tensor,
    state: Optional[torch.Tensor] = None,
    chunk_size: int = 32,
    out_layout: str = "bhtd",
):
    """Kimi K3 KDA（Kimi Delta Attention）通道级遗忘门分块参考实现。

    q/k: [B,H,T,Dk]；v: [B,H,T,Dv]；beta: [B,H,T]；alpha: [B,H,T,Dk] ∈ (0,1)；
    state: [B,H,Dk,Dv]。递推：
      S_t = Diag(alpha_t) S_{t-1} + beta_t k_t (v_t - (k_t ⊙ alpha_t)^T S_{t-1})^T
      o_t = q_t^T S_t
    分块内用通道级累计 log 衰减 G 计算 U/输出/块末状态；参考实现按 chunk 内小循环
    展开 U 与输出，避免构造 [B,H,L,L,Dk] 的 5D 衰减张量。
    """
    b, h, t, dk = q.shape
    dv = v.shape[-1]
    if alpha.shape[-1] != dk:
        raise ValueError("KDA alpha must have shape [B,H,T,Dk]")
    if state is None:
        state = q.new_zeros(b, h, dk, dv)
    use_bt = out_layout == "bthd"
    if t == 0:
        empty = q.new_zeros((b, 0, h, dv) if use_bt else (b, h, 0, dv))
        return empty, state
    csize = max(1, int(chunk_size))
    chunk_outs = []
    for start in range(0, t, csize):
        end = min(start + csize, t)
        length = end - start
        qc = q[:, :, start:end]
        kc = k[:, :, start:end]
        vc = v[:, :, start:end]
        bc = beta[:, :, start:end]
        ac = alpha[:, :, start:end]
        # 通道级累计 log 衰减 G_i = sum_{r<=i} log alpha_r（fp32 计算稳定）
        G = torch.cumsum(ac.float().clamp_min(1e-6).log(), dim=2)
        gdt = q.dtype
        # 先解块内有效更新 U_i = beta_i * (v_i - k_i^T S~_i)
        # 用 list + stack 避免对 U 原地写入破坏 autograd 版本计数。
        U_list = []
        for i in range(length):
            g_i = G[:, :, i]                                  # [B,H,Dk]
            k_i = kc[:, :, i]
            decay_i = g_i.exp().to(dtype=gdt)
            pred = torch.einsum("bhc,bhcd->bhd", k_i * decay_i, state)
            if i > 0:
                diff = (g_i.unsqueeze(2) - G[:, :, :i]).clamp_max(0)
                coef = torch.einsum(
                    "bhc,bhic->bhi", k_i,
                    kc[:, :, :i] * diff.exp().to(dtype=gdt),
                )
                U_prev = torch.stack(U_list, dim=2)          # [B,H,i,Dv]
                pred = pred + torch.einsum("bhi,bhid->bhd", coef, U_prev)
            U_list.append(bc[:, :, i].unsqueeze(-1) * (vc[:, :, i] - pred))
        U = torch.stack(U_list, dim=2)                        # [B,H,L,Dv]
        # 输出 o_i = q_i^T S_i
        out_list = []
        for i in range(length):
            g_i = G[:, :, i]
            q_i = qc[:, :, i]
            decay_i = g_i.exp().to(dtype=gdt)
            out_i = torch.einsum("bhc,bhcd->bhd", q_i * decay_i, state)
            diff = (g_i.unsqueeze(2) - G[:, :, : i + 1]).clamp_max(0)
            coef = torch.einsum(
                "bhc,bhic->bhi", q_i,
                kc[:, :, : i + 1] * diff.exp().to(dtype=gdt),
            )
            out_i = out_i + torch.einsum("bhi,bhid->bhd", coef, U[:, :, : i + 1])
            out_list.append(out_i)
        chunk_outs.append(torch.stack(out_list, dim=2))       # [B,H,L,Dv]
        # 块末状态：S_end = exp(G_last) * S_0 + sum_j exp(G_last-G_j) ⊙ k_j U_j^T
        last_g = G[:, :, -1]
        diff = (last_g.unsqueeze(2) - G).clamp_max(0)
        kw = kc * diff.exp().to(dtype=gdt)
        last_decay = last_g.exp().to(dtype=gdt).unsqueeze(-1)
        state = state * last_decay + torch.einsum("bhlc,bhld->bhcd", kw, U)
    out = torch.cat(chunk_outs, dim=2)                        # [B,H,T,Dv]
    if use_bt:
        out = out.transpose(1, 2)
    return out, state


# ---------------------------------------------------------------------------
# DeepSeek-V4.1 风格 FP4 主 KV cache（E2M1 4bit 打包 + 每 group_size 通道 FP16 scale）
# ---------------------------------------------------------------------------

_FP4_ABS_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_FP4_MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
# 4bit nibble = 符号位(bit3) + 幅度编码(低3位)，直接查 16 项有符号表即可完成反量化，
# 避免旧实现里 nib 展开后额外的 idx/sign/torch.where 和多份 float32 中间张量。
_FP4_SIGNED_LEVELS = tuple(_FP4_ABS_LEVELS) + tuple(-v for v in _FP4_ABS_LEVELS)
# 按设备缓存两张 7/16 项只读小表，避免每个层/每步解码都从 CPU 重新创建并拷贝到设备。
_FP4_TABLE_CACHE = {}


def _fp4_tables(device: torch.device):
    entry = _FP4_TABLE_CACHE.get(device)
    if entry is None:
        entry = (
            torch.tensor(_FP4_MIDPOINTS, device=device, dtype=torch.float32),
            torch.tensor(_FP4_SIGNED_LEVELS, device=device, dtype=torch.float32),
        )
        _FP4_TABLE_CACHE[device] = entry
    return entry


def fp4_quantize(x: torch.Tensor, group_size: int = 16):
    """把最后一维按 group_size 分组量化成 E2M1 4bit 并两两打包成 uint8。

    返回 (packed, scale)：
    - packed: [..., ceil(last_dim/2)] uint8，低 4 位为偶数列、高 4 位为奇数列；
      nibble 最高位是符号位，低 3 位表示 {0,0.5,1,1.5,2,3,4,6}；
    - scale: [..., ceil(last_dim/group_size)] float16，每组一个 E4M3 风格缩放。
    默认 group_size=16 与 DeepSeek-V4.1 主 KV 的每 16 通道共享 scale 口径一致。
    """
    if group_size < 1:
        raise ValueError("group_size must be >= 1")
    if x.shape[-1] == 0:
        raise ValueError("fp4_quantize requires a non-empty last dimension")
    last = x.shape[-1]
    pad = (-last) % group_size
    xf = x.float()
    if pad:
        xf = F.pad(xf, (0, pad))
    padded_last = last + pad
    groups = xf.reshape(*xf.shape[:-1], padded_last // group_size, group_size)
    # 每组最大值映射到 E2M1 最大值 6；极小值给一个下界防止除零。
    scale = groups.abs().amax(dim=-1).clamp_min(1e-8) / 6.0
    q = (groups / scale.unsqueeze(-1)).clamp(-6.0, 6.0)
    mids = _fp4_tables(x.device)[0]
    idx = torch.bucketize(q.abs().contiguous(), mids, right=False).clamp_(0, 7).to(torch.uint8)
    sign = (q < 0).to(torch.uint8) << 3
    nib = (idx | sign).reshape(*x.shape[:-1], padded_last)
    packed = nib[..., 0::2] | (nib[..., 1::2] << 4)
    return packed.contiguous(), scale.to(torch.float16).contiguous()


def fp4_dequantize(packed: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype,
                   group_size: int = 16, last_dim: Optional[int] = None) -> torch.Tensor:
    """把 fp4_quantize 的 uint8 packed + scale 还原成指定 dtype 的浮点张量。

    低/高 nibble 直接查 16 项有符号 E2M1 表（索引 0..7 为正、8..15 为负），
    再按 ``group_size`` 分组广播 scale，避免展开 sign/idx 与整份 repeat_interleave
    scale 缓冲；结果与逐项反量化位级一致，长上下文 FP4 KV 解码时显著降低延迟与
    峰值临时内存。
    """
    if group_size < 1:
        raise ValueError("group_size must be >= 1")
    lo = (packed & 0x0F).long()
    hi = ((packed >> 4) & 0x0F).long()
    table = _fp4_tables(packed.device)[1]
    vals = torch.stack((table[lo], table[hi]), dim=-1).reshape(
        *packed.shape[:-1], packed.shape[-1] * 2
    )
    n = vals.shape[-1] if last_dim is None else min(int(last_dim), vals.shape[-1])
    if n <= 0:
        return vals[..., :n].to(dtype=dtype)
    vals = vals[..., :n]
    groups = (n + group_size - 1) // group_size
    padded = groups * group_size
    if padded > n:
        vals = F.pad(vals, (0, padded - n))
    vals = vals.reshape(*vals.shape[:-1], groups, group_size)
    vals = vals * scale.float()[..., :groups].unsqueeze(-1)
    vals = vals.reshape(*vals.shape[:-2], padded)[..., :n]
    return vals.to(dtype=dtype)


def _cache_append_fp4(past: dict, key: str, new: torch.Tensor, dim: int = 2,
                      slack: int = 256, group_size: int = 16,
                      tail_tokens: Optional[int] = None) -> torch.Tensor:
    """FP4 主 KV 的增量追加：底层只保存 packed uint8 + scale。

    tail_tokens=None 时反量化完整有效历史；给定正整数时只反量化最后 tail_tokens
    个 token 作为本次注意力读取视图（底层 packed/scale 与长度仍完整保留）。
    """
    if dim != 2 or new.dim() != 4:
        raise ValueError("FP4 KV cache only supports [B,H,T,D] tensors appended on dim=2")
    gs = int(group_size)
    last_dim = new.shape[-1]
    packed_key, scale_key = f"{key}_fp4_packed", f"{key}_fp4_scale"
    len_key, cap_key = f"{key}_fp4_len", f"{key}_fp4_cap"
    old_len = int(past.get(len_key, 0))
    with torch.no_grad():
        new_packed, new_scale = fp4_quantize(new.detach(), gs)
        total = old_len + new.shape[2]
        cap = int(past.get(cap_key, 0))
        if cap < total:
            reserve = int(past.get("_reserve_tokens", 0) or 0)
            cap = max(total + max(0, int(slack)), reserve)
            pshape = list(new_packed.shape)
            pshape[2] = cap
            sshape = list(new_scale.shape)
            sshape[2] = cap
            pbuf = new_packed.new_empty(pshape)
            sbuf = new_scale.new_empty(sshape)
            if old_len:
                pbuf.narrow(2, 0, old_len).copy_(past[packed_key].narrow(2, 0, old_len))
                sbuf.narrow(2, 0, old_len).copy_(past[scale_key].narrow(2, 0, old_len))
            past[packed_key] = pbuf
            past[scale_key] = sbuf
            past[cap_key] = cap
        past[packed_key].narrow(2, old_len, new.shape[2]).copy_(new_packed)
        past[scale_key].narrow(2, old_len, new.shape[2]).copy_(new_scale)
        past[len_key] = total
        start = 0
        count = total
        if tail_tokens is not None:
            count = max(0, min(int(tail_tokens), total))
            start = total - count
        packed_view = past[packed_key].narrow(2, start, count)
        scale_view = past[scale_key].narrow(2, start, count)
        return fp4_dequantize(packed_view, scale_view, new.dtype, gs, last_dim=last_dim)


def _cache_append(past: dict, key: str, new: torch.Tensor, dim: int, slack: int = 256,
                  leading: int = 0, tail_tokens: Optional[int] = None) -> torch.Tensor:
    """为 KV cache 追加一段张量；容量不足时按 slack 预留缓冲，避免每步 torch.cat O(T^2) 拷贝。

    leading > 0 时在缓冲区最前面预留 ``leading`` 个零槽（例如 attention sink 的
    value=0 key），``past[key]`` 仍只保存真实 token 的视图，聚合视图存到
    ``past[f"_{key}_aug"]``，这样解码时无需每步重新 cat 整个历史。
    """
    if past.get("_kv_fp4") and key in ("k", "v") and dim == 2:
        return _cache_append_fp4(
            past, key, new, dim=dim, slack=slack,
            group_size=int(past.get("_kv_fp4_group_size", 16) or 16),
            tail_tokens=tail_tokens,
        )
    old = past.get(key)
    if old is None:
        past[key] = new
        return new
    old_len = old.shape[dim]
    new_len = old_len + new.shape[dim]
    buf_key = f"_{key}_buf"
    buf = past.get(buf_key)
    if buf is None or buf.shape[dim] - leading < new_len:
        reserve = int(past.get("_reserve_tokens", 0) or 0)
        cap = max(new_len + max(0, int(slack)), reserve)
        shape = list(new.shape)
        shape[dim] = cap + leading
        with torch.no_grad():
            buf = new.new_empty(shape)
            if leading:
                buf.narrow(dim, 0, leading).zero_()
            if old_len:
                buf.narrow(dim, leading, old_len).copy_(old.detach())
        past[buf_key] = buf
    with torch.no_grad():
        buf.narrow(dim, leading + old_len, new.shape[dim]).copy_(new.detach())
    view = buf.narrow(dim, leading, new_len)
    past[key] = view
    if leading:
        past[f"_{key}_aug"] = buf.narrow(dim, 0, leading + new_len)
    return view


def _depthwise_causal_conv(conv: nn.Conv1d, x: torch.Tensor, past: Optional[dict]):
    """depthwise 因果卷积公共路径：单 token 解码直接窗口点积，避免通用 conv1d 调度开销。"""
    b, t, d = x.shape
    ksz = conv.kernel_size[0]
    tail_len = ksz - 1
    x_ct = x.transpose(1, 2)
    def _store_tail(past: Optional[dict], tail: torch.Tensor):
        # 尾状态必须拷贝成独立小张量：切片视图会把它背后的整段 [B,d,T] 输入/投影
        # 缓冲一直拖在缓存里（长上下文、带 cache 的预填充时可达数十 GiB），而实际
        # 只需要 [B,d,ks-1] 的尾部。拷贝量极小且不改变后续卷积读取的数值。
        if past is not None:
            past["conv_tail"] = tail.clone(memory_format=torch.contiguous_format)

    if past is not None and "conv_tail" in past:
        tail = past["conv_tail"]
        # 长块推理不再把 tail 与整段 x_ct 拼成 [B,d,T+k-1] 再卷积（默认 Mamba 层
        # 每块可省数百 MiB 拼接缓冲）：先对 x_ct 做带左侧 padding 的卷积，只有前
        # tail_len 个输出需要由 tail+x 前缀重算；数学上与拼接后 valid 卷积一致。
        causal_std = (
            conv.stride[0] == 1 and conv.dilation[0] == 1
            and conv.padding[0] == tail_len
        )
        if t > 1 and causal_std and tail_len > 0:
            y = F.conv1d(
                x_ct, conv.weight, conv.bias, stride=conv.stride, padding=conv.padding,
                dilation=conv.dilation, groups=conv.groups,
            )[:, :, :t]
            fix = min(tail_len, t)
            prefix = torch.cat([tail, x_ct[:, :, :fix]], dim=-1)
            y[:, :, :fix] = F.conv1d(prefix, conv.weight, conv.bias, groups=conv.groups)
            del prefix
            if t >= tail_len:
                new_tail = x_ct[:, :, -tail_len:]
            else:
                new_tail = torch.cat([tail[:, :, t:], x_ct], dim=-1)
            _store_tail(past, new_tail)
        else:
            xs = torch.cat([tail, x_ct], dim=-1)
            if t == 1 and conv.groups == conv.in_channels and conv.weight.shape[1] == 1:
                y = (xs * conv.weight.reshape(1, conv.out_channels, ksz)).sum(dim=-1, keepdim=True)
                if conv.bias is not None:
                    y = y + conv.bias.view(1, -1, 1)
            else:
                y = F.conv1d(xs, conv.weight, conv.bias, groups=conv.groups)
            _store_tail(past, xs[:, :, -tail_len:] if tail_len > 0 else xs[:, :, :0])
            del xs
    else:
        y = F.conv1d(
            x_ct, conv.weight, conv.bias, stride=conv.stride, padding=conv.padding,
            dilation=conv.dilation, groups=conv.groups,
        )[:, :, :t]
        if tail_len > 0 and t < tail_len:
            # 首块长度不足 k-1 时在左侧补零，保证 conv_tail 始终是完整尾窗，
            # 后续 chunk 的拼接/重算才不会缺通道（例如短 prompt 后继续解码）。
            tail_pad = x_ct.new_zeros(b, d, tail_len)
            tail_pad[:, :, -t:] = x_ct
            _store_tail(past, tail_pad)
        else:
            _store_tail(past, x_ct[:, :, -tail_len:] if tail_len > 0 else x_ct[:, :, :0])
    # 推理时 Silu 原地写回卷积输出，避免同形状 [B,T,d] 的整份新张量（默认 Mamba 层
    # d_inner=16384、170,929 上下文 fp16 约 5.21 GiB）；训练保留 out-of-place。
    if torch.is_grad_enabled():
        y = F.silu(y)
    else:
        F.silu(y, inplace=True)
    return y.transpose(1, 2)


class GatedDeltaNet(nn.Module):
    """简化版 chunk 外循环的 delta rule，用于验证结构可组合性。"""

    # 长序列推理按时间块推进 delta 递推与 depthwise conv（状态连续传递，数学等价），
    # 避免一次性展开整段 [B,T,H] 输入/输出与 q/k/v 投影缓冲。
    _INFER_CHUNK_TOKENS = 4096

    def __init__(self, cfg: FusionConfig):
        super().__init__()
        self.h = cfg.delta_heads
        self.dk = cfg.delta_head_dim
        self.dv = cfg.delta_head_dim
        self.q_proj = nn.Linear(cfg.hidden_size, self.h * self.dk, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.h * self.dk, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.h * self.dv, bias=False)
        self.beta_proj = nn.Linear(cfg.hidden_size, self.h, bias=False)
        self.alpha_proj = nn.Linear(cfg.hidden_size, self.h, bias=False)
        self.conv = nn.Conv1d(
            cfg.hidden_size, cfg.hidden_size, cfg.conv_kernel,
            groups=cfg.hidden_size, padding=cfg.conv_kernel - 1,
        )
        self.o_proj = nn.Linear(self.h * self.dv, cfg.hidden_size, bias=False)

    def _forward_chunked_inference(self, x, past, input_norm=None):
        """推理长序列按时间块推进；conv 尾状态与 Delta 状态跨块连续传递。"""
        b, t, _ = x.shape
        chunk = max(1, int(self._INFER_CHUNK_TOKENS))
        out = x.new_empty(b, t, self.o_proj.out_features)
        state = None
        conv_state = {}
        if past is not None and "conv_tail" in past:
            conv_state["conv_tail"] = past["conv_tail"]
        for start in range(0, t, chunk):
            end = min(start + chunk, t)
            L = end - start
            x_c = x[:, start:end]
            if input_norm is not None:
                x_c = input_norm(x_c)
            xc = _depthwise_causal_conv(self.conv, x_c, conv_state)
            del x_c
            q = self.q_proj(xc).view(b, L, self.h, self.dk)
            k = self.k_proj(xc).view(b, L, self.h, self.dk)
            F.normalize(q, dim=-1, out=q)
            F.normalize(k, dim=-1, out=k)
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = self.v_proj(xc).view(b, L, self.h, self.dv).transpose(1, 2)
            beta_t = self.beta_proj(xc)
            alpha_t = self.alpha_proj(xc)
            beta_t.sigmoid_()
            alpha_t.sigmoid_()
            beta, alpha = beta_t.transpose(1, 2), alpha_t.transpose(1, 2)
            del xc, beta_t, alpha_t
            out_c, state = chunked_gated_delta_rule(
                q, k, v, beta, alpha, state=state, out_layout="bthd"
            )
            del q, k, v, beta, alpha
            if b == 1:
                torch.matmul(
                    out_c.reshape(L, self.h * self.dv),
                    self.o_proj.weight.t(),
                    out=out[0, start:end],
                )
            else:
                y = self.o_proj(out_c.reshape(b, L, self.h * self.dv))
                out[:, start:end] = y
                del y
            del out_c
        if past is not None:
            past["state"] = state
            if "conv_tail" in conv_state:
                past["conv_tail"] = conv_state["conv_tail"]
        return out

    def forward(self, x, past=None, input_norm=None, **kwargs):
        b, t, _ = x.shape
        inference = not torch.is_grad_enabled()
        if (inference and t > self._INFER_CHUNK_TOKENS
                and (past is None or "state" not in past)
                and not (past is None and x.is_cuda and _fla_likely_available())):
            return self._forward_chunked_inference(x, past, input_norm=input_norm)
        if input_norm is not None:
            x = input_norm(x)
        xc = _depthwise_causal_conv(self.conv, x, past)
        del x
        # 推理归一化/激活原地写回投影结果，不额外分配同形状 q/k 与 sigmoid 输出。
        q = self.q_proj(xc).view(b, t, self.h, self.dk)
        k = self.k_proj(xc).view(b, t, self.h, self.dk)
        if inference:
            F.normalize(q, dim=-1, out=q)
            F.normalize(k, dim=-1, out=k)
        else:
            q = F.normalize(q, dim=-1)
            k = F.normalize(k, dim=-1)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = self.v_proj(xc).view(b, t, self.h, self.dv).transpose(1, 2)
        beta_t = self.beta_proj(xc)
        alpha_t = self.alpha_proj(xc)
        if inference:
            beta_t.sigmoid_()
            alpha_t.sigmoid_()
            beta, alpha = beta_t.transpose(1, 2), alpha_t.transpose(1, 2)
        else:
            beta = torch.sigmoid(beta_t).transpose(1, 2)      # [B,H,T]
            alpha = torch.sigmoid(alpha_t).transpose(1, 2)
        del xc  # 投影都已算完，及时释放 [B,T,H] 中间激活

        # CUDA + FLA：完整 prefill 走 chunk_gated_delta_rule 核；缓存增量/CPU 走分块实现
        if past is None:
            fla_out = try_fla_gated_delta(q, k, v, beta, alpha)
            if fla_out is not None:
                del q, k, v, beta, alpha
                out = fla_out.transpose(1, 2).reshape(b, t, self.h * self.dv)
                return self.o_proj(out)

        state = past["state"] if (past is not None and "state" in past) else None
        bt_layout = False
        if t == 1:
            # 单 token 增量：直接一步递推，避免为长度 1 构造三角矩阵
            if state is None:
                state = q.new_zeros(b, self.h, self.dk, self.dv)
            kt, vt = k[:, :, 0], v[:, :, 0]
            a = alpha[:, :, 0].unsqueeze(-1).unsqueeze(-1)
            be = beta[:, :, 0].unsqueeze(-1).unsqueeze(-1)
            kS = torch.matmul(kt.unsqueeze(-2), state).squeeze(-2)
            resid = vt - kS
            state = a * state + be * kt.unsqueeze(-1) * resid.unsqueeze(-2)
            out = torch.matmul(q[:, :, 0].unsqueeze(-2), state).squeeze(-2).unsqueeze(2)
        else:
            if inference:
                bt_layout = True
                out, state = chunked_gated_delta_rule(
                    q, k, v, beta, alpha, state=state, out_layout="bthd"
                )
            else:
                out, state = chunked_gated_delta_rule(q, k, v, beta, alpha, state=state)
        del q, k, v, beta, alpha
        if past is not None:
            past["state"] = state
        if bt_layout:
            out = out.reshape(b, t, self.h * self.dv)
        else:
            out = out.transpose(1, 2).reshape(b, t, self.h * self.dv)
        return self.o_proj(out)


class KimiDeltaAttention(nn.Module):
    """Kimi K3 KDA（Kimi Delta Attention）参考实现：通道级遗忘门 + delta rule。

    与 GatedDeltaNet 的区别：alpha 从每头标量变为每 key 通道 [H, Dk]，
    按论文的 -5·sigmoid(exp(A_log)·z + bias) 参数化到 (e^-5, 1)，其余保持
    q/k 短卷积 + Swish + L2Norm、v 短卷积 + Swish、输出 head RMSNorm + sigmoid gate。
    不新增 KV cache：仍只维护 [B,H,Dk,Dv] 常数状态 + conv 尾窗。
    """

    def __init__(self, cfg: FusionConfig):
        super().__init__()
        self.h = int(cfg.delta_heads)
        self.dk = int(cfg.delta_head_dim)
        self.dv = int(cfg.delta_head_dim)
        d = cfg.hidden_size
        self.q_proj = nn.Linear(d, self.h * self.dk, bias=False)
        self.k_proj = nn.Linear(d, self.h * self.dk, bias=False)
        self.v_proj = nn.Linear(d, self.h * self.dv, bias=False)
        self.beta_proj = nn.Linear(d, self.h, bias=False)
        self.alpha_proj = nn.Linear(d, self.h * self.dk, bias=False)
        self.alpha_bias = nn.Parameter(torch.zeros(self.h, self.dk))
        self.A_log = nn.Parameter(torch.zeros(self.h))
        self.conv = nn.Conv1d(
            d, d, cfg.conv_kernel, groups=d, padding=cfg.conv_kernel - 1
        )
        self.gate = nn.Linear(d, self.h * self.dv, bias=False)
        self.o_norm = RMSNorm(self.dv, cfg.norm_eps)
        self.o_proj = nn.Linear(self.h * self.dv, d, bias=False)
        self._INFER_CHUNK_TOKENS = 4096

    def forward(self, x, past=None, input_norm=None, **kwargs):
        b, t, _ = x.shape
        inference = not torch.is_grad_enabled()
        if input_norm is not None:
            x = input_norm(x)
        xc = _depthwise_causal_conv(self.conv, x, past)
        del x
        q = self.q_proj(xc).view(b, t, self.h, self.dk)
        k = self.k_proj(xc).view(b, t, self.h, self.dk)
        v = self.v_proj(xc).view(b, t, self.h, self.dv)
        if inference:
            F.silu(q, inplace=True)
            F.silu(k, inplace=True)
            F.silu(v, inplace=True)
            F.normalize(q, dim=-1, out=q)
            F.normalize(k, dim=-1, out=k)
        else:
            q = F.normalize(F.silu(q), dim=-1)
            k = F.normalize(F.silu(k), dim=-1)
            v = F.silu(v)
        q = q.transpose(1, 2)                              # [B,H,T,Dk]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)                              # [B,H,T,Dv]
        beta = torch.sigmoid(self.beta_proj(xc)).transpose(1, 2)   # [B,H,T]
        z = self.alpha_proj(xc).view(b, t, self.h, self.dk).transpose(1, 2)
        scale = torch.exp(self.A_log).view(1, self.h, 1, 1)
        g = -5.0 * torch.sigmoid(scale * z + self.alpha_bias.view(1, self.h, 1, self.dk))
        alpha = g.exp()                                    # [B,H,T,Dk] in (e^-5, 1)
        gate = torch.sigmoid(self.gate(xc)).view(b, t, self.h, self.dv)
        del xc
        state = past["state"] if (past is not None and "state" in past) else q.new_zeros(
            b, self.h, self.dk, self.dv
        )
        if t == 1:
            kt, vt, qt, at, bt = k[:, :, 0], v[:, :, 0], q[:, :, 0], alpha[:, :, 0], beta[:, :, 0]
            pred = torch.einsum("bhc,bhcd->bhd", kt * at, state)
            resid = vt - pred
            state = state * at.unsqueeze(-1) + (
                bt.unsqueeze(-1).unsqueeze(-1) * kt.unsqueeze(-1) * resid.unsqueeze(-2)
            )
            out = torch.einsum("bhc,bhcd->bhd", qt, state).unsqueeze(2)   # [B,H,1,Dv]
        else:
            out, state = chunked_kda_rule(
                q, k, v, beta, alpha, state=state, chunk_size=32, out_layout="bhtd"
            )
        del q, k, v, beta, alpha
        if past is not None:
            past["state"] = state
        out = out.transpose(1, 2)                          # [B,T,H,Dv]
        out = self.o_norm(out)
        if inference:
            y = out.mul_(gate)
        else:
            y = out * gate
        del gate
        return self.o_proj(y.reshape(b, t, self.h * self.dv))


class GatedDeltaProduct(nn.Module):
    """Mistral 5 Gated DeltaProduct 参考实现（每 token 做 gdp_steps 次 delta 更新再读一次）。

    与 GatedDeltaNet 的区别：一次读取状态前，用独立的 k/v/beta/alpha 投影连续做
    ``gdp_steps`` 次 Householder 式 delta 更新，提高循环记忆表达力；不引入额外 KV cache。
    为保持 CPU 可测，这里用逐 token 参考循环，不调用 FLA 核。
    """

    def __init__(self, cfg: FusionConfig):
        super().__init__()
        self.h = int(cfg.delta_heads)
        self.dk = int(cfg.delta_head_dim)
        self.dv = int(cfg.delta_head_dim)
        self.steps = max(1, int(cfg.gdp_steps))
        total = self.h * self.steps
        self.q_proj = nn.Linear(cfg.hidden_size, self.h * self.dk, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, total * self.dk, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, total * self.dv, bias=False)
        self.beta_proj = nn.Linear(cfg.hidden_size, total, bias=False)
        self.alpha_proj = nn.Linear(cfg.hidden_size, total, bias=False)
        self.conv = nn.Conv1d(
            cfg.hidden_size, cfg.hidden_size, cfg.conv_kernel,
            groups=cfg.hidden_size, padding=cfg.conv_kernel - 1,
        )
        self.o_proj = nn.Linear(self.h * self.dv, cfg.hidden_size, bias=False)

    def forward(self, x, past=None, input_norm=None, **kwargs):
        b, t, _ = x.shape
        inference = not torch.is_grad_enabled()
        if input_norm is not None:
            x = input_norm(x)
        xc = _depthwise_causal_conv(self.conv, x, past)
        del x
        q = self.q_proj(xc).view(b, t, self.h, self.dk)
        k = self.k_proj(xc).view(b, t, self.steps, self.h, self.dk)
        if inference:
            F.normalize(q, dim=-1, out=q)
            F.normalize(k, dim=-1, out=k)
        else:
            q = F.normalize(q, dim=-1)
            k = F.normalize(k, dim=-1)
        q = q.transpose(1, 2)
        k = k.permute(2, 0, 3, 1, 4)                   # [S,B,H,T,dk]
        v = self.v_proj(xc).view(b, t, self.steps, self.h, self.dv).permute(2, 0, 3, 1, 4)
        beta_t = self.beta_proj(xc).view(b, t, self.steps, self.h)
        alpha_t = self.alpha_proj(xc).view(b, t, self.steps, self.h)
        if inference:
            beta_t.sigmoid_()
            alpha_t.sigmoid_()
            beta, alpha = beta_t.permute(2, 0, 3, 1), alpha_t.permute(2, 0, 3, 1)
        else:
            beta = torch.sigmoid(beta_t).permute(2, 0, 3, 1)
            alpha = torch.sigmoid(alpha_t).permute(2, 0, 3, 1)
        del xc  # 投影结束后释放输入激活
        state = past["state"] if (past is not None and "state" in past) else q.new_zeros(
            b, self.h, self.dk, self.dv
        )
        # 预分配输出；推理直接按 [B,T,H,Dv] 写入，返回后 reshape 给 o_proj 零拷贝。
        if inference:
            out_heads = q.new_empty(b, t, self.h, self.dv)
        else:
            out_heads = q.new_empty(b, self.h, t, self.dv)
        for i in range(t):
            for s in range(self.steps):
                kt, vt = k[s, :, :, i], v[s, :, :, i]
                a = alpha[s, :, :, i].unsqueeze(-1).unsqueeze(-1)
                be = beta[s, :, :, i].unsqueeze(-1).unsqueeze(-1)
                kS = torch.matmul(kt.unsqueeze(-2), state).squeeze(-2)
                resid = vt - kS
                state = a * state + be * kt.unsqueeze(-1) * resid.unsqueeze(-2)
            token_out = torch.matmul(q[:, :, i].unsqueeze(-2), state).squeeze(-2)
            if inference:
                out_heads[:, i] = token_out
            else:
                out_heads[:, :, i] = token_out
        del q, k, v, beta, alpha
        if past is not None:
            past["state"] = state
        if inference:
            out = out_heads.reshape(b, t, self.h * self.dv)
        else:
            out = out_heads.transpose(1, 2).reshape(b, t, self.h * self.dv)
        return self.o_proj(out)


class Mamba2Block(nn.Module):
    """简化 Mamba-2：对角 A、选择性 scan、门控输出。"""

    # 长上下文推理把时间维分段推进（conv 尾状态 + scan 状态连续传递，数学等价）：
    # 避免一次性展开 [B,T,2*d_inner+3*h] 投影、卷积、scan、门控的整段激活缓冲。
    _INFER_CHUNK_TOKENS = 4096

    def __init__(self, cfg: FusionConfig):
        super().__init__()
        self.h = cfg.mamba_heads
        self.d_inner = cfg.hidden_size * cfg.mamba_expand
        self.p = self.d_inner // self.h
        self.in_proj = nn.Linear(cfg.hidden_size, 2 * self.d_inner + 2 * self.h + self.h, bias=False)
        self.conv = nn.Conv1d(
            self.d_inner, self.d_inner, cfg.mamba_conv_kernel,
            groups=self.d_inner, padding=cfg.mamba_conv_kernel - 1,
        )
        self.dt_bias = nn.Parameter(torch.zeros(self.h))
        self.A_log = nn.Parameter(torch.zeros(self.h))
        self.D = nn.Parameter(torch.ones(self.h))
        self.norm = RMSNorm(self.d_inner, cfg.norm_eps)
        self.out_proj = nn.Linear(self.d_inner, cfg.hidden_size, bias=False)

    def _forward_chunked_inference(self, x, past, input_norm=None):
        """推理长序列按时间块推进；任一块出现非有限值返回 None 交给原整段路径兜底。"""
        b, t, _ = x.shape
        chunk = max(1, int(self._INFER_CHUNK_TOKENS))
        out = x.new_empty(b, t, self.out_proj.out_features)
        A = -torch.exp(self.A_log)
        state = None
        conv_state = {}
        if past is not None and "conv_tail" in past:
            conv_state["conv_tail"] = past["conv_tail"]
        for start in range(0, t, chunk):
            end = min(start + chunk, t)
            x_c = x[:, start:end]
            if input_norm is not None:
                x_c = input_norm(x_c)
            proj = self.in_proj(x_c)
            del x_c
            xs = proj[..., : self.d_inner]
            xc = _depthwise_causal_conv(self.conv, xs, conv_state).view(b, end - start, self.h, self.p)
            z = proj[..., self.d_inner: 2 * self.d_inner]
            Cc = proj[..., 2 * self.d_inner + self.h: 2 * self.d_inner + 2 * self.h]
            dt = F.softplus(proj[..., 2 * self.d_inner + 2 * self.h:] + self.dt_bias)
            y4, state, finite = chunked_mamba2_scan(
                xc, dt, A, Cc, self.D, return_finite=True, state=state
            )
            if not finite:
                # 不改动 past：调用方会用原数值相同的整段路径重新计算并兜底。
                return None
            y = y4.reshape(b, end - start, self.d_inner)
            del y4, xc, Cc, dt
            gate = F.silu(z)
            del z, proj, xs
            y = self.norm(y)
            y.mul_(gate)
            del gate
            if b == 1:
                # 单 batch 的 out[:, start:end] 等价于连续二维切片，直接写入省掉块输出拷贝。
                torch.matmul(
                    y.reshape(end - start, self.d_inner),
                    self.out_proj.weight.t(),
                    out=out[0, start:end],
                )
            else:
                out_c = self.out_proj(y)
                out[:, start:end] = out_c
                del out_c
            del y
        if past is not None:
            past["state"] = state
            if "conv_tail" in conv_state:
                past["conv_tail"] = conv_state["conv_tail"]
        return out

    def _scan_loop(self, xc, dt, A, Cc, state):
        """逐 token 参考实现：CPU 上作为 chunked scan 的数值回退，也用于单测对照。"""
        b, t, h, p = xc.shape
        # 预分配输出，避免逐 token list + stack 的二次拷贝（数值回退路径同样适用）
        ys = xc.new_empty(b, t, self.d_inner)
        for i in range(t):
            d = dt[:, i].unsqueeze(-1)
            state = torch.exp(d * A.view(1, -1, 1)) * state + d * xc[:, i]
            y_t = Cc[:, i].unsqueeze(-1) * state + self.D.view(1, -1, 1) * xc[:, i]
            ys[:, i] = y_t.reshape(b, self.d_inner)
        return ys, state

    def forward(self, x, past=None, input_norm=None, **kwargs):
        b, t, _ = x.shape
        inference = not torch.is_grad_enabled()
        if (inference and t > self._INFER_CHUNK_TOKENS
                and (past is None or "state" not in past)):
            chunked_out = self._forward_chunked_inference(x, past, input_norm=input_norm)
            if chunked_out is not None:
                return chunked_out
        if input_norm is not None:
            x = input_norm(x)
        proj = self.in_proj(x)
        del x
        if inference:
            # 先做卷积，再把后续要用的 z/Cc/dt 拷出并释放整份 in_proj 输出（含未使用的 Bc）；
            # 否则 split 出来的视图会把 ~10.5 GiB 的 proj 缓冲一直拖到函数结束。
            xs = proj[..., : self.d_inner]
            xc = _depthwise_causal_conv(self.conv, xs, past).view(b, t, self.h, self.p)
            z = proj[..., self.d_inner: 2 * self.d_inner].clone()
            Cc = proj[..., 2 * self.d_inner + self.h: 2 * self.d_inner + 2 * self.h].clone()
            dt = proj[..., 2 * self.d_inner + 2 * self.h:].clone()
            del proj, xs
        else:
            xs, z, Bc, Cc, dt = torch.split(
                proj, [self.d_inner, self.d_inner, self.h, self.h, self.h], dim=-1
            )
            xc = _depthwise_causal_conv(self.conv, xs, past).view(b, t, self.h, self.p)
        dt = F.softplus(dt + self.dt_bias)
        A = -torch.exp(self.A_log)

        if past is not None and "state" in past:
            # 增量解码：从缓存 state 继续；单 token 直接一步递推，避免 list/stack 开销。
            # 多 token 续写（例如前缀缓存命中后的后缀 prefill）走分块并行 scan，
            # 不再逐 token Python 循环；非有限时回退逐 token 参考实现兜底。
            if t == 1:
                x1 = xc[:, 0]
                d = dt[:, 0].unsqueeze(-1)
                state = torch.exp(d * A.view(1, -1, 1)) * past["state"] + d * x1
                y4 = (Cc[:, 0].unsqueeze(-1) * state + self.D.view(1, -1, 1) * x1).unsqueeze(1)
            elif inference:
                y4, state, finite = chunked_mamba2_scan(
                    xc, dt, A, Cc, self.D, return_finite=True, state=past["state"]
                )
                if not finite:
                    y4, state = self._scan_loop(xc, dt, A, Cc, past["state"])
            else:
                y4, state = chunked_mamba2_scan(
                    xc, dt, A, Cc, self.D, state=past["state"]
                )
            y = y4.reshape(b, t, self.d_inner)
            del y4
        else:
            if inference:
                y4, state, finite = chunked_mamba2_scan(
                    xc, dt, A, Cc, self.D, return_finite=True
                )
            else:
                y4, state = chunked_mamba2_scan(xc, dt, A, Cc, self.D)
                finite = bool(torch.isfinite(y4).all())
            if not finite:
                state0 = xc.new_zeros(b, self.h, self.p)
                y4, state = self._scan_loop(xc, dt, A, Cc, state0)
            y = y4.reshape(b, t, self.d_inner)
            del y4
        if inference:
            del xc  # scan 已结束，释放 [B,T,H,P] 输入激活
        if past is not None:
            past["state"] = state
        y = self.norm(y)
        # 推理时原地乘门控，避免再分配一份同形状 [B,T,d_inner] 结果；训练保留 out-of-place
        gate = F.silu(z)
        if inference:
            del z
        if torch.is_grad_enabled():
            y = y * gate
        else:
            y.mul_(gate)
            del gate
        return self.out_proj(y)


# ---------------------------------------------------------------------------
# 3) Latent MoE（Kimi）+ aux-free 路由（DeepSeek）+ shared expert
# ---------------------------------------------------------------------------

def situ_glu_activation(gate: torch.Tensor, up: torch.Tensor,
                        beta_gate: float = 4.0, beta_up: float = 25.0) -> torch.Tensor:
    """Kimi K3 SiTU-GLU：β1 tanh(g/β1)·σ(g) ⊙ β2 tanh(u/β2)。

    在 fp32 中计算 tanh/sigmoid 再转回输入 dtype（与公开参考实现一致），
    输出有界 |y| ≤ β1·β2，原点附近与 SwiGLU 一阶一致。
    """
    if beta_gate <= 0 or beta_up <= 0:
        raise ValueError("situ betas must be > 0")
    dtype = gate.dtype
    g = gate.float()
    u = up.float()
    y = (float(beta_gate) * torch.tanh(g / float(beta_gate)) * torch.sigmoid(g))
    y = y * (float(beta_up) * torch.tanh(u / float(beta_up)))
    return y.to(dtype)


def gpt_oss_clamped_swiglu_activation(gate: torch.Tensor, up: torch.Tensor,
                                      alpha: float = 1.702, limit: float = 7.0) -> torch.Tensor:
    """OpenAI gpt-oss 的 clamped SwiGLU（含 up+1 残差式偏置）。

    参考公开实现：gate = clamp(gate, max=7), up = clamp(up, [-7, 7]),
    glu = gate * sigmoid(gate * 1.702), output = (up + 1) * glu。
    不增加参数；默认关闭，保持现有 SwiGLU/SiTU-GLU/ReLU² 路径逐位不变。
    """
    if alpha <= 0 or limit <= 0:
        raise ValueError("gpt-oss swiglu alpha and limit must be > 0")
    gate_c = gate.clamp(max=float(limit))
    up_c = up.clamp(min=-float(limit), max=float(limit))
    glu = gate_c * torch.sigmoid(gate_c * float(alpha))
    return (up_c + 1.0) * glu


class Expert(nn.Module):
    # 共享/稠密专家的输入是 [B,T,d]：长上下文推理按 token 维分块，避免 [B,T,inter]
    # 门控/中间激活整段展开；路由专家输入是 [tokens,d]（已是局部小组）保持原路径。
    _INFER_CHUNK_TOKENS = 4096

    def __init__(self, dim: int, inter: int, gate_floor: float = 0.0,
                 non_gated_relu2: bool = False, situ_glu: bool = False,
                 situ_beta_gate: float = 4.0, situ_beta_up: float = 25.0,
                 gpt_oss_swiglu: bool = False, gpt_oss_swiglu_alpha: float = 1.702,
                 gpt_oss_swiglu_limit: float = 7.0):
        super().__init__()
        self.w1 = nn.Linear(dim, inter, bias=False)
        self.w2 = nn.Linear(inter, dim, bias=False)
        self.non_gated_relu2 = bool(non_gated_relu2)
        self.situ_glu = bool(situ_glu)
        self.gpt_oss_swiglu = bool(gpt_oss_swiglu)
        if self.situ_glu and self.non_gated_relu2:
            raise ValueError("situ_glu and non_gated_relu2 are mutually exclusive")
        if self.gpt_oss_swiglu and (self.situ_glu or self.non_gated_relu2):
            raise ValueError("gpt_oss_swiglu is mutually exclusive with situ_glu and non_gated_relu2")
        self.situ_beta_gate = float(situ_beta_gate)
        self.situ_beta_up = float(situ_beta_up)
        self.gpt_oss_swiglu_alpha = float(gpt_oss_swiglu_alpha)
        self.gpt_oss_swiglu_limit = float(gpt_oss_swiglu_limit)
        if not self.non_gated_relu2:
            self.w3 = nn.Linear(dim, inter, bias=False)
        self.gate_floor = float(gate_floor)

    def _situ(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        return situ_glu_activation(gate, up, self.situ_beta_gate, self.situ_beta_up)

    def _gpt_oss_glu(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        return gpt_oss_clamped_swiglu_activation(
            gate, up, self.gpt_oss_swiglu_alpha, self.gpt_oss_swiglu_limit
        )

    def _forward_inference(self, x):
        # 推理：激活/平方/乘门控全部原地写回同一份专家中间张量，并在 w2 前释放 w3x，
        # 避免 [B,T,inter] 级中间量成倍堆积；训练保持原始 out-of-place autograd 路径。
        if self.non_gated_relu2:
            h = self.w1(x)
            del x
            F.relu(h, inplace=True)
            h.pow_(2)
            return self.w2(h)
        gate = self.w1(x)
        if self.situ_glu or self.gpt_oss_swiglu:
            up = self.w3(x)
            del x
            h = self._situ(gate, up) if self.situ_glu else self._gpt_oss_glu(gate, up)
            del gate, up
            return self.w2(h)
        F.silu(gate, inplace=True)
        if self.gate_floor:
            gate.add_(self.gate_floor)
        w3x = self.w3(x)
        del x
        gate.mul_(w3x)
        del w3x
        return self.w2(gate)

    def _forward_inference_into(self, x, out):
        # 分块版直接把 w2 结果写入输出缓冲，省掉块输出再拷贝一次。
        if self.non_gated_relu2:
            h = self.w1(x)
            F.relu(h, inplace=True)
            h.pow_(2)
            torch.matmul(h, self.w2.weight.t(), out=out)
            return
        gate = self.w1(x)
        if self.situ_glu or self.gpt_oss_swiglu:
            up = self.w3(x)
            h = self._situ(gate, up) if self.situ_glu else self._gpt_oss_glu(gate, up)
            del gate, up
            torch.matmul(h, self.w2.weight.t(), out=out)
            return
        F.silu(gate, inplace=True)
        if self.gate_floor:
            gate.add_(self.gate_floor)
        w3x = self.w3(x)
        gate.mul_(w3x)
        del w3x
        torch.matmul(gate, self.w2.weight.t(), out=out)

    def add_into_residual(self, residual, norm):
        """推理专用：把 norm(residual) 经本专家后的结果分块原地加回 residual。

        稠密层残差已经是一块独立的 [B,T,H] 张量，逐 token 分块可同时省掉整份
        norm 激活与整份专家输出两份中间量；每 token 的归一化/投影互相独立，结果
        与 ``residual + self(norm(residual))`` 等价。
        """
        if residual.dim() != 3:
            raise ValueError("add_into_residual expects [B,T,D]")
        b, t, d = residual.shape
        n = b * t
        flat = residual.reshape(n, d)
        chunk = max(1, int(self._INFER_CHUNK_TOKENS))
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            r_c = flat[start:end]
            n_c = norm(r_c)
            tmp = self._forward_inference(n_c)
            del n_c
            if r_c.dtype == tmp.dtype:
                r_c.add_(tmp)
            else:
                flat[start:end] = r_c + tmp
            del tmp
        return residual

    def forward(self, x):
        if torch.is_grad_enabled():
            if self.non_gated_relu2:
                # Amazon Ergo：非门控 ReLU² FFN（约 50% 激活为精确 0，便于稀疏内核跳过）
                return self.w2(F.relu(self.w1(x)).pow(2))
            if self.situ_glu:
                return self.w2(self._situ(self.w1(x), self.w3(x)))
            if self.gpt_oss_swiglu:
                return self.w2(self._gpt_oss_glu(self.w1(x), self.w3(x)))
            # GateFloor：SiLU(z)+δ，防近零嵌入在门控混合模型里放大梯度；
            # δ=0（默认/未启用）时跳过标量加法，少一次中间张量遍历与分配。
            gate = F.silu(self.w1(x))
            if self.gate_floor:
                gate = gate + self.gate_floor
            w3x = self.w3(x)
            return self.w2(gate * w3x)
        if x.dim() == 3:
            b, t, d = x.shape
            chunk = max(1, int(self._INFER_CHUNK_TOKENS))
            if b * t > chunk:
                flat = x.reshape(b * t, d)
                out = flat.new_empty(b * t, self.w2.out_features)
                for start in range(0, b * t, chunk):
                    end = min(start + chunk, b * t)
                    self._forward_inference_into(flat[start:end], out[start:end])
                return out.reshape(b, t, self.w2.out_features)
        return self._forward_inference(x)


class MoE(nn.Module):
    def __init__(self, cfg: FusionConfig):
        super().__init__()
        self.n = cfg.n_routed_experts
        self.k = cfg.num_experts_per_tok
        self.gpt_oss_router_softmax = bool(cfg.gpt_oss_router_softmax)
        self.router = nn.Linear(cfg.hidden_size, self.n, bias=bool(cfg.gpt_oss_router_bias))
        self.register_buffer("router_bias", torch.zeros(self.n))
        self.down = nn.Linear(cfg.hidden_size, cfg.moe_latent_size, bias=False)
        self.expert_norm = bool(cfg.moe_expert_norm)
        self.quantile_balancing = bool(cfg.moe_quantile_balancing)
        # Kimi K3 Normalized LatentMoE：聚合 routed latent 后、up 投影前的 RMSNorm
        self.latent_norm = (
            RMSNorm(cfg.moe_latent_size, cfg.norm_eps) if cfg.moe_latent_norm else None
        )
        self._qb_scores = None
        self._qb_cutoff = None
        if self.expert_norm:
            # Ergo：每个路由专家输出独立 RMSNorm 后再乘每专家可学习缩放，防幅度大的专家支配加权和
            self.expert_scale = nn.Parameter(torch.ones(self.n, cfg.moe_latent_size))
        expert_kwargs = dict(
            gate_floor=cfg.gate_floor, non_gated_relu2=cfg.moe_relu2,
            situ_glu=cfg.situ_glu, situ_beta_gate=cfg.situ_beta_gate,
            situ_beta_up=cfg.situ_beta_up,
            gpt_oss_swiglu=cfg.gpt_oss_swiglu,
            gpt_oss_swiglu_alpha=cfg.gpt_oss_swiglu_alpha,
            gpt_oss_swiglu_limit=cfg.gpt_oss_swiglu_limit,
        )
        self.experts = nn.ModuleList(
            [Expert(cfg.moe_latent_size, cfg.moe_intermediate_size, **expert_kwargs)
             for _ in range(self.n)]
        )
        self.up = nn.Linear(cfg.moe_latent_size, cfg.hidden_size, bias=False)
        self.shared = Expert(cfg.hidden_size, cfg.moe_intermediate_size * max(cfg.n_shared_experts, 1),
                             **expert_kwargs)

    # 长上下文推理按 token 块完整走完路由、专家与共享专家，避免为全序列同时保留
    # 多份 [T, latent] / [T, hidden] 级缓冲；块越大专家分组 GEMM 越集中。
    _INFER_CHUNK_TOKENS = 4096

    def add_into_residual(self, residual, norm):
        """推理专用：把 MoE(norm(residual)) 分块原地累加进 residual。

        每个 token 的 MoE 输出彼此独立，直接把 token 维切成较大的块，块内完整走
        一遍「norm → router/top-k → down latent → 路由专家 → 共享专家 → up」并
        原地加回 residual。这样不再保留整段 z、routed、w/idx 缓冲，同时共享专家
        和 routed 的活跃区也只按块存在；数学上仍是
        residual + (up(routed) + shared(norm(residual)))，逐 token 等价。
        """
        if residual.dim() != 3:
            raise ValueError("add_into_residual expects [B,T,D]")
        b, t, d = residual.shape
        n_tok = b * t
        flat = residual.reshape(n_tok, d)
        chunk = max(1, int(self._INFER_CHUNK_TOKENS))
        k = self.k
        for start in range(0, n_tok, chunk):
            end = min(start + chunk, n_tok)
            length = end - start
            r_c = flat[start:end]
            n_c = norm(r_c)
            if self.gpt_oss_router_softmax:
                logits = self.router(n_c)
                selection = logits + self.router_bias
                idx_c = selection.topk(k, dim=-1).indices
                del selection
                w_c = F.softmax(logits.gather(-1, idx_c), dim=-1)
                del logits
            else:
                raw = self.router(n_c)
                raw.sigmoid_()
                if self.quantile_balancing:
                    selection = raw + self.router_bias
                    idx_c = selection.topk(k, dim=-1).indices
                    del selection
                    w_c = raw.gather(-1, idx_c)
                    del raw
                    w_c.div_(w_c.sum(-1, keepdim=True).clamp_min(1e-9))
                else:
                    raw.add_(self.router_bias)
                    w_c, idx_c = raw.topk(k, dim=-1)
                    del raw
                    w_c.div_(w_c.sum(-1, keepdim=True))
            z_c = torch.matmul(n_c, self.down.weight.t())
            routed_c = self._dispatch_grouped(
                z_c, idx_c.reshape(-1), w_c.reshape(-1), length
            )
            del z_c, idx_c, w_c
            if self.latent_norm is not None:
                routed_c = self.latent_norm(routed_c)
            # 先算共享专家并释放归一化块，再算 up，避免三份 [L,hidden] 同时驻留。
            shared = self.shared._forward_inference(n_c)
            del n_c
            up = F.linear(routed_c, self.up.weight)
            del routed_c
            if up.dtype == shared.dtype:
                up.add_(shared)
                del shared
            else:
                up = up + shared
                del shared
            if r_c.dtype == up.dtype:
                r_c.add_(up)
            else:
                flat[start:end] = r_c + up
            del up
        return residual

    def apply_quantile_balance(self) -> torch.Tensor:
        """Kimi K3 Quantile Balancing：用最近一次训练前向的余量分布更新路由 bias。

        bias 只影响下一轮 top-k 选择，不进入专家混合权重；推理时冻结。
        """
        if not self.quantile_balancing or self._qb_scores is None:
            self._qb_scores = None
            self._qb_cutoff = None
            return self.router_bias
        try:
            from ported.adapters.losses import quantile_balance_bias_update
            quantile_balance_bias_update(
                self.router_bias, self._qb_scores, self._qb_cutoff, top_k=self.k
            )
        finally:
            self._qb_scores = None
            self._qb_cutoff = None
        return self.router_bias

    def forward(self, x, **kwargs):
        b, t, d = x.shape
        if self.gpt_oss_router_softmax:
            # gpt-oss：top-k 原始 logits 做 softmax；router_bias 只影响选择，不进入权重。
            logits = self.router(x)
            selection = logits + self.router_bias
            idx = selection.topk(self.k, dim=-1).indices
            del selection
            w = F.softmax(logits.gather(-1, idx), dim=-1)
            del logits
        elif self.quantile_balancing:
            # 原始 sigmoid 分数用于专家权重；带 bias 的分数只参与 top-k 选择。
            raw = self.router(x)
            if torch.is_grad_enabled():
                raw = torch.sigmoid(raw)
            else:
                raw.sigmoid_()
            selection = raw + self.router_bias
            if self.k < self.n:
                topv, idx = selection.topk(self.k + 1, dim=-1)
                w = raw.gather(-1, idx[..., :self.k])
                idx = idx[..., :self.k]
                if torch.is_grad_enabled():
                    self._qb_scores = raw.detach().reshape(-1, self.n)
                    self._qb_cutoff = topv[..., self.k].detach().reshape(-1)
            else:
                idx = selection.topk(self.k, dim=-1).indices
                w = raw.gather(-1, idx)
                self._qb_scores = None
                self._qb_cutoff = None
            del raw, selection
            if torch.is_grad_enabled():
                w = w / w.sum(-1, keepdim=True).clamp_min(1e-9)
            else:
                w.div_(w.sum(-1, keepdim=True).clamp_min(1e-9))
        else:
            if torch.is_grad_enabled():
                logits = torch.sigmoid(self.router(x)) + self.router_bias
            else:
                # 推理原地 sigmoid/add，少一份 [B,T,E] 路由 logits 拷贝
                logits = self.router(x)
                logits.sigmoid_()
                logits.add_(self.router_bias)
            w, idx = logits.topk(self.k, dim=-1)
            del logits  # 路由 logits [B,T,E] 不再需要，先释放再分配 latent/专家中间量
            if torch.is_grad_enabled():
                w = w / w.sum(-1, keepdim=True)
            else:
                w.div_(w.sum(-1, keepdim=True))
        n_tok = b * t
        z = self.down(x).reshape(n_tok, self.down.out_features)
        routed = self._dispatch_grouped(z, idx.reshape(-1), w.reshape(-1), n_tok)
        del z, idx, w
        if self.latent_norm is not None:
            routed = self.latent_norm(routed)
        if not torch.is_grad_enabled():
            # 推理：先算 shared expert（此时 routed 仍是较小的 latent [B,T,latent]，
            # 而不是已 up 到 hidden 的结果），随后释放 x 和 routed 再做 up，显著降低
            # shared 中间量与 hidden 结果重叠的峰值；最后原地相加。
            shared = self.shared(x)
            del x
            out = self.up(routed).reshape(b, t, d)
            del routed
            if out.dtype == shared.dtype:
                out.add_(shared)
                return out
            return out + shared
        out = self.up(routed).reshape(b, t, d)
        shared = self.shared(x)
        return out + shared

    def _dispatch_grouped(self, z, flat_idx, flat_w, n_tok):
        """按专家 ID 排序后分组计算：只遍历本 batch 命中的专家，不再对 1044 个专家逐位比较。

        与逐专家 mask 的参考实现数学等价；GPU 上可把本方法体替换为 DeepGEMM / Triton
        的 grouped GEMM（输入仍是排序后的 token 分组），接口保持不变。
        """
        order = torch.argsort(flat_idx)
        sorted_e = flat_idx[order]
        # flat_idx 按 token 主序展开，排序后位置 p 对应的原 token 为 p // k
        sorted_tok = torch.div(order, self.k, rounding_mode="floor")
        sorted_w = flat_w[order]
        uniq, counts = torch.unique_consecutive(sorted_e, return_counts=True)
        del order, sorted_e
        out = torch.zeros_like(z)
        start = 0
        for e, c in zip(uniq.tolist(), counts.tolist()):
            sl = slice(start, start + c)
            tok = sorted_tok[sl]
            y = self.experts[e](z[tok])
            if self.expert_norm:
                y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-6) * self.expert_scale[e]
            sw = sorted_w[sl].unsqueeze(-1)
            # 推理时原地乘路由权重，少一份 [c,latent] 中间拷贝
            if not torch.is_grad_enabled() and y.dtype == sw.dtype:
                y.mul_(sw)
            else:
                y = y * sw
            out.index_add_(0, tok, y)
            del y
            start += c
        return out


# ---------------------------------------------------------------------------
# 4) Engram（DeepSeek 的 n-gram 记忆）
# ---------------------------------------------------------------------------

class Engram(nn.Module):
    # 长上下文推理按 token 分块查表+投影：避免把 [B,T, n_heads*head_dim] 的
    # 整段嵌入激活（默认 2048 维、170,929 上下文 fp16 约 0.65 GiB）一次展开。
    _INFER_CHUNK_TOKENS = 8192

    def __init__(self, cfg: FusionConfig):
        super().__init__()
        self.vocab = cfg.engram_vocab_size
        self.n_heads = cfg.engram_n_heads
        self.head_dim = cfg.engram_head_dim
        self.ngram = cfg.ngram_size
        self.emb = nn.Embedding(self.vocab, self.n_heads * self.head_dim)
        self.proj = nn.Linear(self.n_heads * self.head_dim, cfg.hidden_size, bias=False)

    def _causal_ngram(self, ids: torch.Tensor):
        """用当前 token 与前 ngram-1 个 token 计算 n-gram hash（不再 roll 到未来 token）。"""
        h = ids
        T = ids.shape[1]
        for i in range(1, self.ngram):
            if T > i:
                prev = F.pad(ids[:, : T - i], (i, 0))
            else:
                prev = torch.zeros_like(ids)
            h = (h * 1_000_003 + prev) % self.vocab
        return h

    def forward(self, input_ids: torch.Tensor, past_ids: Optional[torch.Tensor] = None):
        if past_ids is not None and self.ngram > 1:
            ext = torch.cat([past_ids, input_ids], dim=1)
            h = self._causal_ngram(ext)[:, -input_ids.shape[1]:]
        else:
            h = self._causal_ngram(input_ids)
        if not torch.is_grad_enabled():
            n_tok = h.numel()
            chunk = max(1, int(self._INFER_CHUNK_TOKENS))
            if n_tok > chunk:
                flat = h.reshape(-1)
                out = torch.empty(
                    n_tok, self.proj.out_features,
                    dtype=self.proj.weight.dtype, device=h.device,
                )
                for start in range(0, n_tok, chunk):
                    end = min(start + chunk, n_tok)
                    e = self.emb(flat[start:end])
                    torch.matmul(e, self.proj.weight.t(), out=out[start:end])
                return out.reshape(*h.shape, self.proj.out_features)
        e = self.emb(h).view(*h.shape, self.n_heads, self.head_dim)
        return self.proj(e.flatten(-2))


# ---------------------------------------------------------------------------
# 4.5) Qwen4 PLE：每层 n-gram 嵌入（每 token 只查表，不把大表放算力路径）
# ---------------------------------------------------------------------------

class PerLayerEmbedding(nn.Module):
    """Qwen4-35B-A3B 式 PLE：bigram/trigram 多 head 查表 + 门控 + 短卷积。

    为控制参考实现体积，表大小可由 cfg.ple_vocab_size 调小；真实 Qwen4 约 20.5B 参数、
    每 token 读 16 行（8 行 bigram + 8 行 trigram），本实现按 ple_heads 均分。
    """

    def __init__(self, cfg: FusionConfig):
        super().__init__()
        self.vocab = int(cfg.ple_vocab_size)
        self.heads = int(cfg.ple_heads)
        self.dim = int(cfg.ple_dim)
        self.half = self.heads // 2
        self.table = nn.Embedding(self.vocab, self.dim)
        self.proj = nn.Linear(self.heads * self.dim, cfg.hidden_size, bias=False)
        self.gate = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.short_conv = nn.Conv1d(
            cfg.hidden_size, cfg.hidden_size, 3, padding=2, groups=cfg.hidden_size
        )

    def _hash(self, ids: torch.Tensor, order: int) -> torch.Tensor:
        h = ids
        T = ids.shape[1]
        for i in range(1, order):
            if T > i:
                prev = F.pad(ids[:, : T - i], (i, 0))
            else:
                prev = torch.zeros_like(ids)
            h = (h * 1_000_003 + prev) % self.vocab
        return h

    def forward(self, input_ids: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        b, t = input_ids.shape
        h2 = self._hash(input_ids, 2)
        h3 = self._hash(input_ids, 3)
        offsets = torch.arange(self.heads, device=input_ids.device) * 1009
        base = torch.cat([
            h2.unsqueeze(-1).expand(b, t, self.half),
            h3.unsqueeze(-1).expand(b, t, self.heads - self.half),
        ], dim=-1)
        idx = (base + offsets) % self.vocab             # [B,T,H]
        e = self.table(idx).reshape(b, t, -1)
        y = self.proj(e)
        y = y * torch.sigmoid(self.gate(x))
        y = F.conv1d(y.transpose(1, 2), self.short_conv.weight, self.short_conv.bias,
                     padding=2, groups=self.short_conv.groups)[:, :, :t].transpose(1, 2)
        return y


# ---------------------------------------------------------------------------
# 5) Transformer block
# ---------------------------------------------------------------------------

class FusionBlock(nn.Module):
    def __init__(self, cfg: FusionConfig, layer_idx: int, shared_indexer: Optional[DSIndexer] = None):
        super().__init__()
        self.layer_idx = layer_idx
        self.attn_type = cfg.attn_types[layer_idx]
        self.norm1 = RMSNorm(cfg.hidden_size, cfg.norm_eps)
        self.norm2 = RMSNorm(cfg.hidden_size, cfg.norm_eps)
        if self.attn_type == "mla":
            self.attn = MLAttention(cfg, layer_idx, shared_indexer,
                                    use_indexer=True, window=cfg.window_for_layer(layer_idx),
                                    use_rope=cfg.rope_for_layer(layer_idx))
        elif self.attn_type == "swa":
            self.attn = MLAttention(cfg, layer_idx, None,
                                    use_indexer=False, window=cfg.window_for_layer(layer_idx),
                                    use_rope=cfg.rope_for_layer(layer_idx))
        elif self.attn_type == "delta":
            self.attn = GatedDeltaNet(cfg)
        elif self.attn_type == "kda":
            self.attn = KimiDeltaAttention(cfg)
        elif self.attn_type == "gdp":
            self.attn = GatedDeltaProduct(cfg)
        elif self.attn_type == "mamba":
            self.attn = Mamba2Block(cfg)
        else:
            raise ValueError(self.attn_type)
        self.moe = (MoE(cfg) if cfg.moe_layers[layer_idx]
                    else Expert(cfg.hidden_size, cfg.intermediate_size, cfg.gate_floor,
                                situ_glu=cfg.situ_glu, situ_beta_gate=cfg.situ_beta_gate,
                                situ_beta_up=cfg.situ_beta_up,
                                gpt_oss_swiglu=cfg.gpt_oss_swiglu,
                                gpt_oss_swiglu_alpha=cfg.gpt_oss_swiglu_alpha,
                                gpt_oss_swiglu_limit=cfg.gpt_oss_swiglu_limit))
        self.engram = Engram(cfg) if layer_idx in cfg.engram_layer_ids else None
        self.ple = PerLayerEmbedding(cfg) if layer_idx in cfg.ple_layers and cfg.ple_vocab_size > 0 else None

    def forward(self, x, cos=None, sin=None, mask=None, input_ids=None, past=None,
                past_ids=None, position_offset: int = 0, reuse_sparse=None,
                kv_source=None, **kwargs):
        if self.engram is not None and input_ids is not None:
            x = x + self.engram(input_ids, past_ids=past_ids)
        if self.ple is not None and input_ids is not None:
            x = x + self.ple(input_ids, x)
        inference = not torch.is_grad_enabled()
        if self.attn_type in ("mla", "swa"):
            if inference:
                # 推理由注意力/序列层自己在分块循环内做 norm1，避免先落一整份
                # [B,T,H] 归一化激活（默认 170,929 fp16 约 2.61 GiB）。
                attn_out = self.attn(x, cos=cos, sin=sin, mask=mask,
                                     past=past, position_offset=position_offset,
                                     reuse_sparse=reuse_sparse, input_norm=self.norm1,
                                     kv_source=kv_source)
            else:
                attn_out = self.attn(self.norm1(x), cos=cos, sin=sin, mask=mask,
                                     past=past, position_offset=position_offset,
                                     reuse_sparse=reuse_sparse, kv_source=kv_source)
        else:
            if inference:
                attn_out = self.attn(x, past=past, input_norm=self.norm1)
            else:
                attn_out = self.attn(self.norm1(x), past=past)
        # 推理复用注意力输出张量作为第一段残差结果：attn_out ← attn_out + residual，
        # 少分配/少驻留一份 [B,T,H]（默认上下文 fp16 约 2.61 GiB），数学上仍是 x+attn；
        # 训练仍走 out-of-place autograd。
        if inference and attn_out.dtype == x.dtype and attn_out.shape == x.shape:
            attn_out.add_(x)
            x = attn_out
        else:
            x = x + attn_out
        if inference:
            # 此处的 x 已是第一段残差的新张量/独立注意力输出缓冲（不别名 streams），
            # 推理可直接把 MLP 输出分块原地累加回 x：稠密 Expert 连 norm2 激活一起分块；
            # MoE 连整份 norm2、shared/up/MoE 输出一起省掉。权重与激活 dtype 不同则回退。
            moe = self.moe
            if (isinstance(moe, Expert) and x.is_contiguous()
                    and x.dtype == moe.w1.weight.dtype
                    and x.dtype == moe.w2.weight.dtype):
                return moe.add_into_residual(x, self.norm2)
            if (isinstance(moe, MoE) and x.is_contiguous()
                    and x.dtype == moe.router.weight.dtype
                    and x.dtype == moe.down.weight.dtype
                    and x.dtype == moe.shared.w1.weight.dtype
                    and x.dtype == moe.shared.w2.weight.dtype
                    and x.dtype == moe.up.weight.dtype):
                return moe.add_into_residual(x, self.norm2)
        moe_out = self.moe(self.norm2(x))
        # 此处的 x 已是第一段残差的新张量，可原地累加 mlp 输出；省一份 [B,T,H] 峰值结果
        if not torch.is_grad_enabled() and x.dtype == moe_out.dtype:
            x.add_(moe_out)
            return x
        x = x + moe_out
        return x


# ---------------------------------------------------------------------------
# 6) MTP（DeepSeek 多 token 预测）
# ---------------------------------------------------------------------------

class MTPModule(nn.Module):
    def __init__(self, cfg: FusionConfig):
        super().__init__()
        self.cfg = cfg
        self.norm = RMSNorm(cfg.hidden_size, cfg.norm_eps)
        self.proj = nn.Linear(2 * cfg.hidden_size, cfg.hidden_size, bias=False)
        self.block = FusionBlock(cfg, 0, None)
        self.rotary = RotaryEmbedding(
            cfg.qk_rope_head_dim, cfg.max_position_embeddings, cfg.rope_theta, cfg.yarn_factor
        )
        self.head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    def forward(self, hidden, next_emb):
        h = self.proj(torch.cat([hidden, next_emb], dim=-1))
        t = h.shape[1]
        cos, sin = self.rotary(torch.arange(t, device=h.device).unsqueeze(0))
        h = self.block(self.norm(h), cos=cos, sin=sin)
        return self.head(h)


# ---------------------------------------------------------------------------
# 7) 视觉 / 音频编码器（MiMo）
# ---------------------------------------------------------------------------

class ViTBlock(nn.Module):
    def __init__(self, cfg: VisionConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.hidden_size, 1e-6)
        self.norm2 = RMSNorm(cfg.hidden_size, 1e-6)
        self.qkv = nn.Linear(cfg.hidden_size, 3 * cfg.hidden_size, bias=False)
        self.proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False),
            nn.GELU(),
            nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False),
        )
        self.h = cfg.num_attention_heads
        self.d = cfg.hidden_size // cfg.num_attention_heads

    def forward(self, x):
        b, n, _ = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(b, n, 3, self.h, self.d).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn_out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        x = x + self.proj(attn_out.transpose(1, 2).reshape(b, n, -1))
        return x + self.mlp(self.norm2(x))


class VisionEncoder(nn.Module):
    def __init__(self, cfg: VisionConfig, out_dim: int):
        super().__init__()
        self.cfg = cfg
        self.patch = nn.Conv2d(3, cfg.hidden_size, cfg.patch_size, cfg.patch_size)
        self.pos = nn.Parameter(torch.zeros(1, cfg.max_num_patches, cfg.hidden_size))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList([ViTBlock(cfg) for _ in range(cfg.num_hidden_layers)])
        self.merge_at = cfg.num_hidden_layers // 2
        self.merge = nn.Linear(cfg.hidden_size * cfg.merge_size ** 2, cfg.hidden_size, bias=False)
        self.norm = RMSNorm(cfg.hidden_size, 1e-6)
        self.proj = nn.Linear(cfg.hidden_size, out_dim, bias=False)

    def forward(self, pixel_values):
        # [B, C, H, W] 或 [B, C, T, H, W]
        if pixel_values.dim() == 5:
            b, c, t, h, w = pixel_values.shape
            pixel_values = pixel_values.reshape(b * t, c, h, w)
        else:
            b = pixel_values.shape[0]
        x = self.patch(pixel_values).flatten(2).transpose(1, 2)
        x = x + self.pos[:, : x.shape[1]]
        for i, blk in enumerate(self.blocks):
            x = blk(x)
            if i + 1 == self.merge_at and x.shape[1] > 1:
                b_, n_, d_ = x.shape
                m = self.cfg.merge_size
                if n_ % (m * m) == 0:
                    x = x.reshape(b_, n_ // (m * m), m * m * d_)
                    x = self.merge(x)
        return self.proj(self.norm(x))


class AudioEncoder(nn.Module):
    def __init__(self, cfg: AudioConfig, out_dim: int):
        super().__init__()
        self.conv1 = nn.Conv1d(cfg.mel_bins, cfg.hidden_size, cfg.conv_kernel, stride=2, padding=1)
        self.conv2 = nn.Conv1d(cfg.hidden_size, cfg.hidden_size, cfg.conv_kernel, stride=2, padding=1)
        self.blocks = nn.ModuleList([
            ViTBlock(VisionConfig(
                hidden_size=cfg.hidden_size,
                num_hidden_layers=1,
                num_attention_heads=cfg.num_attention_heads,
                intermediate_size=cfg.intermediate_size,
            )) for _ in range(cfg.num_hidden_layers)
        ])
        self.patch_frames = int(cfg.patch_frames)
        self.patch_proj = (
            nn.Linear(cfg.hidden_size * self.patch_frames, cfg.hidden_size, bias=False)
            if self.patch_frames > 1 else None
        )
        self.norm = RMSNorm(cfg.hidden_size, 1e-6)
        self.proj = nn.Linear(cfg.hidden_size, out_dim, bias=False)

    def forward(self, mel):
        x = F.gelu(self.conv1(mel))
        x = F.gelu(self.conv2(x)).transpose(1, 2)
        if self.patch_frames > 1:
            # MiMo-V2.6：连续 patch_frames 帧拼成一个 patch 后线性压缩（4 帧时 25Hz -> 6.25Hz）
            b, t, h = x.shape
            pad = (self.patch_frames - t % self.patch_frames) % self.patch_frames
            if pad:
                x = F.pad(x, (0, 0, 0, pad))
            x = x.reshape(b, (t + pad) // self.patch_frames, h * self.patch_frames)
            x = self.patch_proj(x)
        for blk in self.blocks:
            x = blk(x)
        return self.proj(self.norm(x))


# ---------------------------------------------------------------------------
# 8) 主模型
# ---------------------------------------------------------------------------

class BlockAttnRes(nn.Module):
    """Kimi K3 Block Attention Residuals 参考实现（深度维 softmax 混合）。

    每层持有一个零初始化 pseudo-query w_l，对 ``[embedding, 已完成块摘要..., 当前块部分和]``
    做无权重 RMSNorm 后的深度 softmax，再按权重混合原始表示；每 ``block_size`` 层把
    当前块部分和固化成一个摘要，深度状态从 O(L·d) 降到 O(N·d)。零初始化时权重均匀。
    """

    def __init__(self, cfg: FusionConfig):
        super().__init__()
        self.block_size = int(cfg.attn_res_block_size)
        if self.block_size < 1:
            raise ValueError("attn_res_block_size must be >= 1")
        self.eps = float(cfg.attn_res_eps)
        self.pseudo_query = nn.Parameter(torch.zeros(cfg.num_hidden_layers, cfg.hidden_size))
        self.final_query = nn.Parameter(torch.zeros(cfg.hidden_size))

    def _mix(self, sources, query: torch.Tensor) -> torch.Tensor:
        stacked = torch.stack(sources, dim=0)             # [N_src, B, T, D]
        x = stacked.float()
        # 参数无关 RMSNorm：只按每个 token 的均方根归一化，避免深层大范数垄断 softmax
        norm = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        scores = torch.einsum("d,sbtd->sbt", query.float(), norm)
        alpha = torch.softmax(scores, dim=0)               # [N_src, B, T]
        out = torch.einsum("sbt,sbtd->btd", alpha, x)
        return out.to(stacked.dtype)

    def combine(self, sources, layer_idx: Optional[int] = None) -> torch.Tensor:
        if not sources:
            raise ValueError("AttnRes needs at least one residual source")
        query = self.final_query if layer_idx is None else self.pseudo_query[layer_idx]
        return self._mix(sources, query)


class GatedResidualStreams(nn.Module):
    """Qwen4-35B-A3B 式多条残差流 + 门控残差。

    S=1 时完全旁路，不新增任何参数，保持与标准残差逐位等价。
    S>1 时每层从所有流门控聚合读出，再把该层输出写回轮转的目标流。
    hc_single_pass=True 时按 DeepSeek-V4.1 Single-Pass mHC：本层输入消费上一层
    产出的 A_{l-1}，写入时只对当前残差流做一次 H(X_l) 计算 B_l/C_l/A_l。
    """

    def __init__(self, cfg: FusionConfig):
        super().__init__()
        self.num_streams = int(cfg.num_residual_streams)
        self.enabled = self.num_streams > 1
        self.hc_sinkhorn_iters = int(cfg.hc_sinkhorn_iters) if self.enabled else 0
        self.hc_eps = float(cfg.hc_eps)
        self.hc_enabled = self.enabled and self.hc_sinkhorn_iters > 0
        self.hc_single_pass = bool(cfg.hc_single_pass)
        if self.hc_single_pass and not self.hc_enabled:
            raise ValueError("hc_single_pass requires mHC (num_residual_streams > 1, hc_sinkhorn_iters > 0)")
        if self.enabled:
            self.gates = nn.ModuleList([
                nn.Linear(cfg.hidden_size, self.num_streams, bias=False)
                for _ in range(cfg.num_hidden_layers)
            ])
        if self.hc_enabled:
            # 动态 Hyper-Connections 读取混合矩阵：S×S 行随机初始化后做 Sinkhorn 双随机约束。
            self.mix = nn.ModuleList([
                nn.Linear(cfg.hidden_size, self.num_streams * self.num_streams, bias=True)
                for _ in range(cfg.num_hidden_layers)
            ])
            for m in self.mix:
                with torch.no_grad():
                    nn.init.zeros_(m.weight)
                    bias = torch.full_like(m.bias, -3.0)
                    bias.view(self.num_streams, self.num_streams).diagonal().fill_(3.0)
                    m.bias.copy_(bias)

    def _sinkhorn(self, m: torch.Tensor) -> torch.Tensor:
        """对最后一维 [..., S, S] 的非负矩阵交替行/列归一化，近似双随机。"""
        if torch.is_grad_enabled() or m.dim() != 4:
            for _ in range(self.hc_sinkhorn_iters):
                m = m / (m.sum(dim=-1, keepdim=True) + self.hc_eps)
                m = m / (m.sum(dim=-2, keepdim=True) + self.hc_eps)
            return m
        # 推理：m 来自本次 softmax 的临时张量，可直接原地归一化；行/列分母复用
        # 两块 [B,T,S,1]/[B,T,1,S] 小缓冲，避免 20 次迭代每轮分配 4 份中间矩阵。
        b, t, s, _ = m.shape
        row = m.new_empty(b, t, s, 1)
        col = m.new_empty(b, t, 1, s)
        for _ in range(self.hc_sinkhorn_iters):
            torch.sum(m, dim=-1, keepdim=True, out=row)
            row.add_(self.hc_eps)
            m.div_(row)
            torch.sum(m, dim=-2, keepdim=True, out=col)
            col.add_(self.hc_eps)
            m.div_(col)
        return m

    def hc_matrix(self, layer_idx: int, ref: torch.Tensor) -> torch.Tensor:
        """返回 [B,T,S,S] 的流形约束混合矩阵；仅在 hc_sinkhorn_iters > 0 时可用。"""
        if not self.hc_enabled:
            raise RuntimeError("hc_sinkhorn_iters must be > 0 and num_residual_streams > 1")
        b, t, _ = ref.shape
        raw = self.mix[layer_idx](ref).view(b, t, self.num_streams, self.num_streams)
        return self._sinkhorn(F.softmax(raw, dim=-1))

    def init(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return x
        streams = x.new_zeros((self.num_streams, *x.shape))
        streams[0] = x
        return streams

    def read(self, streams: torch.Tensor, layer_idx: int, coeff: Optional[torch.Tensor] = None) -> torch.Tensor:
        if not self.enabled:
            return streams
        if self.hc_single_pass and coeff is not None:
            # Single-Pass mHC：直接消费上一层算好的 A_{l-1}，本层不再重复读流算系数
            return torch.einsum("sbtd,bts->btd", streams, coeff.to(dtype=streams.dtype))
        if self.hc_enabled:
            ref = streams.mean(dim=0)                                # [B,T,H]：所有流汇总后再算混合系数
            w = torch.sigmoid(self.gates[layer_idx](ref))             # [B,T,S]
            if torch.is_grad_enabled():
                w = torch.cat([torch.ones_like(w[..., :1]), w[..., 1:]], dim=-1)
            else:
                w[..., 0] = 1.0
            mix = self.hc_matrix(layer_idx, ref)                      # [B,T,S,S] 双随机
            # 有效读取系数 = sum_s w_s * M[s,j]，让流形约束的混合矩阵参与跨流读取
            coeff = torch.einsum("bts,btsj->btj", w, mix)
            return torch.einsum("sbtd,btj->btd", streams, coeff)
        ref = streams[0]
        w = torch.sigmoid(self.gates[layer_idx](ref))               # [B,T,S]
        # 0 号流始终直通，其余流按门控叠加，初始时只读 0 号流即标准残差
        if torch.is_grad_enabled():
            w = torch.cat([torch.ones_like(w[..., :1]), w[..., 1:]], dim=-1)
        else:
            w[..., 0] = 1.0
        return torch.einsum("sbtd,bts->btd", streams, w)

    def write(self, streams: torch.Tensor, layer_idx: int, y: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            # 单流推理时原地累加，省掉每层一份 [B,T,H] 的新流张量；训练保持 out-of-place。
            if not torch.is_grad_enabled() and streams.dtype == y.dtype:
                streams.add_(y)
                return streams
            return streams + y
        target = layer_idx % self.num_streams
        # 多流推理：read() 已产生独立的 x_in，层内不会再改 streams，可原地写入目标流，
        # 省掉每层 clone 整份 [S,B,T,H] 的开销；训练保持 clone 以保护 autograd。
        if not torch.is_grad_enabled() and streams.dtype == y.dtype:
            streams[target].add_(y)
            return streams
        streams = streams.clone()
        streams[target] = streams[target] + y
        return streams

    def write_single_pass(self, streams: torch.Tensor, layer_idx: int, y: torch.Tensor):
        """Single-Pass mHC 写入：一次 H(X_l) 得到 B_l/C_l/A_l，返回 (X_{l+1}, A_l)。"""
        if not self.hc_single_pass:
            raise RuntimeError("write_single_pass requires hc_single_pass=True")
        b, t, _ = y.shape
        s_count = self.num_streams
        ref = streams.mean(dim=0)                                 # [B,T,H]
        w = torch.sigmoid(self.gates[layer_idx](ref))             # [B,T,S]
        if torch.is_grad_enabled():
            w = torch.cat([torch.ones_like(w[..., :1]), w[..., 1:]], dim=-1)
        else:
            w[..., 0] = 1.0
        c = w / w.sum(dim=-1, keepdim=True).clamp_min(float(self.hc_eps))
        mix = self.hc_matrix(layer_idx, ref)                      # [B,T,S,S] 双随机
        # A_l：本层读出流权重（供下一层输入混合）；C_l：把块输出分配到各流；B_l=mix 混合残差流
        coeff_a = torch.einsum("bts,btsj->btj", w, mix)
        # einsum 混合后的流为 [S,B,T,H]，随后按 C_l 把 y 写入所有流
        out_streams = torch.einsum("btsj,sbtd->jbtd", mix, streams)
        out_streams = out_streams + c.permute(2, 0, 1).unsqueeze(-1) * y.unsqueeze(0)
        return out_streams, coeff_a

    def merge(self, streams: torch.Tensor, coeff: Optional[torch.Tensor] = None) -> torch.Tensor:
        if not self.enabled:
            return streams
        if self.hc_single_pass and coeff is not None:
            return torch.einsum("sbtd,bts->btd", streams, coeff.to(dtype=streams.dtype))
        return streams.sum(dim=0)


class FusionModel(nn.Module):
    def __init__(self, cfg: FusionConfig):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.rotary = RotaryEmbedding(
            cfg.qk_rope_head_dim,
            cfg.max_position_embeddings, cfg.rope_theta, cfg.yarn_factor,
        )
        shared = DSIndexer(cfg)
        self.layers = nn.ModuleList([
            FusionBlock(cfg, i, shared) for i in range(cfg.num_hidden_layers)
        ])
        self.streams = GatedResidualStreams(cfg)
        # Kimi K3 Block AttnRes：可选深度注意力残差（默认关闭，与多流 mHC 互斥）
        self.attn_res = BlockAttnRes(cfg) if cfg.attn_res_block_size > 0 else None
        # Inkling 2 Mini：中间层循环执行时把上一遍的输出作为门控消息送回本层
        self.loop_gates = nn.ModuleList([
            nn.Linear(cfg.hidden_size, 1, bias=False)
            for _ in range(cfg.num_hidden_layers)
        ]) if cfg.loop_message_gate else None
        # GLM-5.4 Gated Progressive Updates：重复 pass 用 per-token 门控混合新旧输出
        self.loop_update_gates = nn.ModuleList([
            nn.Linear(cfg.hidden_size, 1, bias=False)
            for _ in range(cfg.num_hidden_layers)
        ]) if cfg.loop_progressive_gate else None
        self.norm = RMSNorm(cfg.hidden_size, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight
        self.vision = VisionEncoder(cfg.vision_config, cfg.hidden_size)
        self.audio = AudioEncoder(cfg.audio_config, cfg.hidden_size)
        self.mtp = nn.ModuleList([MTPModule(cfg) for _ in range(cfg.mtp_num_layers)])
        for m in self.mtp:                      # MTP 头与词嵌入共享，省 2×V×d 参数
            m.head.weight = self.embed_tokens.weight
        # ZAYA1.5 自投机：可选草稿头（默认关闭）。草稿头只带 mask 嵌入 + Markov
        # 偏置，复用目标 lm_head 与目标隐状态，不建独立 draft KV cache。
        self.self_spec_head = None
        if cfg.self_speculative_block_size > 0:
            from ported.adapters.speculative import ZayaSelfSpeculativeHead
            self.self_spec_head = ZayaSelfSpeculativeHead(
                cfg.hidden_size, cfg.vocab_size,
                block_size=cfg.self_speculative_block_size,
            )

    def _inject(self, x, input_ids, embeds, token_id):
        if input_ids is None or embeds is None:
            return x
        mask = input_ids == token_id
        if not mask.any():
            return x
        src = embeds.reshape(-1, embeds.shape[-1])
        n = int(mask.sum())
        if src.shape[0] < n:
            n = src.shape[0]
            mask = mask.clone()
            flat = mask.view(-1)
            idx = flat.nonzero().flatten()[:n]
            flat[:] = False
            flat[idx] = True
            mask = flat.view_as(mask)
        return x.masked_scatter(mask.unsqueeze(-1).expand_as(x), src[:n])

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        audio_values: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        use_cache: bool = False,
        past_key_values: Optional[KVCache] = None,
        position_ids: Optional[torch.Tensor] = None,
        thinking_level: Optional[str] = None,
        thinking_budget_tokens: Optional[int] = None,
        logits_to_keep: Optional[int] = None,
        return_hidden_states: bool = True,
        **kwargs,
    ):
        level = normalize_thinking_level(
            self.cfg.thinking_level if thinking_level is None else thinking_level
        )
        if logits_to_keep is not None:
            logits_to_keep = int(logits_to_keep)
            if logits_to_keep < 0:
                raise ValueError("logits_to_keep must be >= 0")
            if labels is not None:
                raise ValueError("logits_to_keep cannot be combined with labels")
        spec = self.cfg.thinking_spec(level)
        budget = int(spec["thinking_budget_tokens"] if thinking_budget_tokens is None
                     else thinking_budget_tokens)
        if budget < 0:
            raise ValueError("thinking_budget_tokens must be >= 0")
        effective_passes = self.cfg.loop_passes_for_thinking(level)
        if self.attn_res is not None and effective_passes > 1:
            raise ValueError("attn_res_block_size currently supports loop_passes == 1 only")
        schedule = self.cfg.execution_schedule(loop_passes=effective_passes)
        cache = past_key_values if past_key_values is not None else (
            KVCache(len(schedule), kv_fp4=self.cfg.kv_cache_fp4,
                    kv_fp4_group_size=self.cfg.kv_fp4_group_size) if use_cache else None
        )
        if cache is not None:
            if input_ids is None:
                raise ValueError("KV cache 增量解码需要 input_ids")
            if pixel_values is not None or audio_values is not None:
                raise ValueError("KV cache 增量解码暂不支持与多模态输入同用")
            if len(cache.layers) != len(schedule):
                raise ValueError(
                    "KV cache 层数与当前 thinking_level 的执行调度不一致；"
                    "预填充与增量解码需使用同一 thinking_level"
                )
        caller_embeds = inputs_embeds is not None
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        x = inputs_embeds
        if pixel_values is not None:
            x = self._inject(x, input_ids, self.vision(pixel_values), self.cfg.image_token_id)
        if audio_values is not None:
            x = self._inject(x, input_ids, self.audio(audio_values), self.cfg.audio_token_id)

        # 推理原地累加残差流会写回初始张量；只有调用方直接传入 inputs_embeds 且未被
        # 多模态注入替换成新张量时才需复制，内部 embed_tokens 产生的张量无需再整体 clone。
        if not torch.is_grad_enabled() and caller_embeds and x is inputs_embeds:
            x = x.clone()
        b, t, _ = x.shape
        seen = cache.seen if cache is not None else 0
        if position_ids is None:
            pos = torch.arange(seen, seen + t, device=x.device).unsqueeze(0).expand(b, -1)
        else:
            pos = position_ids
        cos, sin = self.rotary(pos)
        past_ids = cache.last_ids if (cache is not None and seen > 0) else None
        streams = self.streams.init(x)
        mhc_coeff = None
        if self.streams.hc_single_pass:
            # 首块没有上一层 A：用 one-hot 取 0 号流（初始只有流 0 承载 embedding）
            mhc_coeff = x.new_zeros((b, t, self.streams.num_streams))
            mhc_coeff[..., 0] = 1.0
        attn_blocks = [x] if self.attn_res is not None else None
        attn_partial = None
        loop_prev = {}
        loop_reuse_cache = {}
        shared_kv = {}
        mla_seen = 0
        last_reuse = None
        for exec_idx, layer_idx in enumerate(schedule):
            layer = self.layers[layer_idx]
            layer_past = cache.layers[exec_idx] if cache is not None else None
            if layer_past is not None:
                if getattr(cache, "reserve_tokens", 0):
                    layer_past["_reserve_tokens"] = int(cache.reserve_tokens)
                if getattr(cache, "kv_fp4", False):
                    layer_past["_kv_fp4"] = True
                    layer_past["_kv_fp4_group_size"] = int(
                        getattr(cache, "kv_fp4_group_size", 16)
                    )
            kv_source = None
            share_src = getattr(layer.attn, "kv_share_source_layer", None)
            if share_src is not None:
                kv_source = shared_kv.get(share_src)
                if kv_source is None:
                    raise RuntimeError(
                        f"KV 共享目标层 {layer_idx} 的源层 {share_src} 尚未在当前前向执行"
                    )
            reuse_sparse = None
            is_shared_anchor = False
            if self.cfg.index_reuse_enabled and layer.attn_type == "mla":
                is_shared_anchor = (mla_seen % self.cfg.index_shared_every == 0)
                if not is_shared_anchor and last_reuse is not None:
                    reuse_sparse = last_reuse
                mla_seen += 1
            # GLM-5.4：循环第二遍复用第一遍的稀疏 top-k，不再重复跑 indexer
            if (self.cfg.loop_reuse_index and layer.attn_type == "mla"
                    and layer_idx in loop_reuse_cache):
                reuse_sparse = loop_reuse_cache[layer_idx]
            if self.attn_res is not None:
                attn_sources = attn_blocks + ([attn_partial] if attn_partial is not None else [])
                x_in = self.attn_res.combine(attn_sources, layer_idx=layer_idx)
            else:
                x_in = self.streams.read(
                    streams, layer_idx,
                    coeff=mhc_coeff if self.streams.hc_single_pass else None,
                )
            if self.loop_gates is not None and layer_idx in loop_prev:
                # 门控消息 m = sigmoid(g·h_prev) * h_prev，只在同一层重复执行时消费
                prev = loop_prev[layer_idx]
                x_in = x_in + torch.sigmoid(self.loop_gates[layer_idx](prev)) * prev
            y = layer(x_in, cos=cos, sin=sin, mask=attention_mask, input_ids=input_ids,
                      past=layer_past, past_ids=past_ids, position_offset=seen,
                      reuse_sparse=reuse_sparse, kv_source=kv_source)
            if getattr(layer.attn, "kv_is_share_source", False):
                shared_kv[layer_idx] = {
                    "k": layer.attn._last_k_plain,
                    "v": layer.attn._last_v_plain,
                    "k_len": getattr(layer.attn, "_last_k_len", None),
                    "tail_start": int(getattr(layer.attn, "_last_k_tail_start", 0) or 0),
                }
            if self.loop_update_gates is not None and layer_idx in loop_prev:
                # Gated Progressive Updates：y = prev + g*(y - prev)
                prev = loop_prev[layer_idx]
                g = torch.sigmoid(self.loop_update_gates[layer_idx](prev))
                y = prev + g * (y - prev)
            if self.loop_gates is not None or self.loop_update_gates is not None:
                loop_prev[layer_idx] = y
            if self.attn_res is not None:
                attn_partial = y if attn_partial is None else attn_partial + y
                if (exec_idx + 1) % self.attn_res.block_size == 0:
                    attn_blocks.append(attn_partial)
                    attn_partial = None
            elif self.streams.hc_single_pass:
                streams, mhc_coeff = self.streams.write_single_pass(streams, layer_idx, y)
            else:
                streams = self.streams.write(streams, layer_idx, y)
            if is_shared_anchor:
                last_reuse = getattr(layer.attn, "_last_reuse_mask", None)
            if (self.cfg.loop_reuse_index and layer.attn_type == "mla"
                    and layer_idx not in loop_reuse_cache):
                mask = getattr(layer.attn, "_last_reuse_mask", None)
                if mask is not None:
                    loop_reuse_cache[layer_idx] = mask
            # 层输出 y 在写回残差流后立即释放：否则它会一直存活到下一层 forward
            # 返回（Python for 变量重绑定时机），额外常驻一份 [B,T,H] 激活（默认
            # 170,929 上下文 fp16 约 2.61 GiB）；多流时的 x_in 也一并释放。
            del y, x_in
        if shared_kv or any(getattr(l.attn, "kv_share_enabled", False) for l in self.layers):
            # 清掉源层对本次 K/V 激活的引用，避免无 cache 前向结束后仍把上一批 k/v 拖在模块上。
            for lay in self.layers:
                attn = getattr(lay, "attn", None)
                if attn is not None and hasattr(attn, "_last_k_plain"):
                    attn._last_k_plain = None
                    attn._last_v_plain = None
                    attn._last_k_len = None
                    attn._last_k_tail_start = 0
            shared_kv.clear()
        if self.attn_res is not None:
            final_sources = attn_blocks + ([attn_partial] if attn_partial is not None else [])
            x = self.attn_res.combine(final_sources, layer_idx=None)
        else:
            x = self.streams.merge(
                streams, coeff=mhc_coeff if self.streams.hc_single_pass else None
            )

        if cache is not None:
            cache.seen = seen + t
            if input_ids is not None and self.cfg.ngram_size > 1:
                n = self.cfg.ngram_size - 1
                seq = input_ids if cache.last_ids is None else torch.cat([cache.last_ids, input_ids], dim=1)
                if seq.shape[1] >= n:
                    # 存独立小张量，避免缓存视图拖住整段 input_ids（预填充长序列时）
                    cache.last_ids = seq[:, -n:].clone()
                else:
                    cache.last_ids = torch.cat(
                        [seq.new_zeros(seq.shape[0], n - seq.shape[1]), seq], dim=1
                    )

        # 推理且调用方明确不需要 hidden_states 时，只对需要 logits 的尾部 token
        # 做最终 RMSNorm：长 prompt 的最终 norm 从整段 [B,T,D] 降为 [B,keep,D]，
        # 既省一次整段归约，也避免多驻留一份整段为 hidden_states 的激活/归一化张量；
        # logits_to_keep=0（分块 prefill 中间块）连 norm/lm_head 都整个跳过。
        # 训练/带 labels（MTP 需要整段 hidden）与默认调用保持原有输出语义。
        tail_only_logits = (
            not return_hidden_states and not torch.is_grad_enabled()
            and not self.training and labels is None and logits_to_keep is not None
        )
        if tail_only_logits:
            if logits_to_keep == 0:
                hidden = None
                logits = None
            else:
                keep = min(int(logits_to_keep), t)
                hidden = self.norm(x[:, t - keep:])
                logits = self.lm_head(hidden)
        else:
            hidden = self.norm(x)
            logits_keep = logits_to_keep
            if logits_keep is None:
                logits = self.lm_head(hidden)
            elif logits_keep == 0:
                # 长 prompt 分块 prefill 的中间块不需要 lm_head 输出。
                logits = None
            else:
                keep = min(logits_keep, t)
                logits = self.lm_head(hidden[:, t - keep:])

        mtp_logits = []
        mtp_loss = (hidden if hidden is not None else x).new_zeros(())
        if self.training or labels is not None:
            for i, module in enumerate(self.mtp):
                # h_t 拼接 emb(x_{t+i+1})，预测 x_{t+i+2}
                next_ids = torch.roll(input_ids, shifts=-(i + 1), dims=1)
                next_emb = self.embed_tokens(next_ids)
                logits_i = module(hidden, next_emb)
                mtp_logits.append(logits_i)
                if labels is not None and t > i + 2:
                    mtp_loss = mtp_loss + F.cross_entropy(
                        logits_i[:, : t - i - 2].float().reshape(-1, logits_i.shape[-1]),
                        labels[:, i + 2 :].reshape(-1),
                        ignore_index=-100,
                    )

        out = {
            "logits": logits,
            "hidden_states": None if tail_only_logits else hidden,
            "mtp_logits": mtp_logits,
            "thinking_level": level,
            "thinking_budget_tokens": budget,
            "loop_passes": effective_passes,
        }
        if cache is not None:
            out["past_key_values"] = cache
        if labels is not None:
            shift_logits = logits[:, :-1].float()
            shift_labels = labels[:, 1:]
            loss = F.cross_entropy(
                shift_logits.reshape(-1, shift_logits.shape[-1]),
                shift_labels.reshape(-1),
                ignore_index=-100,
            )
            out["loss"] = loss + 0.1 * mtp_loss
            out["lm_loss"] = loss
            out["mtp_loss"] = mtp_loss
        return out

    @torch.no_grad()
    def prefill_prefix(self, input_ids: torch.Tensor, thinking_level: Optional[str] = None,
                       **kwargs) -> dict:
        """预填充一段可复用的前缀，返回 PrefixKVCache.put() 可直接接收的条目。"""
        level = normalize_thinking_level(
            self.cfg.thinking_level if thinking_level is None else thinking_level
        )
        passes = self.cfg.loop_passes_for_thinking(level)
        schedule = tuple(self.cfg.execution_schedule(loop_passes=passes))
        kwargs.pop("use_cache", None)
        # 前缀缓存只消费 KV/状态快照，不消费 logits/hidden；跳过最终 norm 与整个
        # 前缀的 lm_head 投影（长上下文下可省 [B,T,V] 巨型 logits 与一次整段 norm）。
        kwargs.pop("logits_to_keep", None)
        out = self.forward(
            input_ids=input_ids, use_cache=True, thinking_level=level,
            logits_to_keep=0, return_hidden_states=False, **kwargs
        )
        return {
            "tokens": input_ids.detach().clone(),
            "snapshot": out["past_key_values"].snapshot(),
            "schedule": schedule,
        }

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 8, use_cache: bool = True,
                 thinking_level: Optional[str] = None, thinking_budget_tokens: Optional[int] = None,
                 prefix_cache: Optional[PrefixKVCache] = None,
                 prefill_chunk_size: Optional[int] = None):
        """贪心生成；use_cache=True 走 KVCache 增量解码，False 每步全量重算（用于等价对照）。

        thinking_level 控制五档深度思考（低/中/高/极高/最高），会贯穿每一步增量解码。
        """
        was_training = self.training
        self.eval()
        try:
            level = normalize_thinking_level(
                self.cfg.thinking_level if thinking_level is None else thinking_level
            )
            passes = self.cfg.loop_passes_for_thinking(level)
            schedule = self.cfg.execution_schedule(loop_passes=passes)
            cache = KVCache(len(schedule), kv_fp4=self.cfg.kv_cache_fp4,
                            kv_fp4_group_size=self.cfg.kv_fp4_group_size) if use_cache else None
            if max_new_tokens <= 0:
                return input_ids
            if prefill_chunk_size is not None:
                prefill_chunk_size = int(prefill_chunk_size)
                if prefill_chunk_size < 1:
                    raise ValueError("prefill_chunk_size must be >= 1")
            if cache is None:
                ids = input_ids
                for _ in range(max_new_tokens):
                    out = self.forward(
                        input_ids=ids, use_cache=False,
                        thinking_level=level, thinking_budget_tokens=thinking_budget_tokens,
                        logits_to_keep=1, return_hidden_states=False,
                    )
                    nxt = out["logits"][:, -1].argmax(dim=-1, keepdim=True)
                    ids = torch.cat([ids, nxt], dim=1)
                return ids
            # 带 KV cache：只把新生成 token 追加进列表，结束一次性拼接，避免每步
            # torch.cat([ids, nxt]) 把整段 prompt（长上下文下可达百万 token）重复拷贝。
            # 命中前缀缓存时跳过已缓存前缀，只 prefill 后缀（至少保留 1 个 token 取 logits）。
            prompt_ids = input_ids
            if prefix_cache is not None and input_ids.shape[1] > 1:
                entry, hit = prefix_cache.match(
                    input_ids, schedule=tuple(schedule), max_prefix=input_ids.shape[1] - 1
                )
                if hit > 0 and entry is not None:
                    cache = prefix_cache.restore(entry)
                    prompt_ids = input_ids[:, hit:]
            prompt_len = prompt_ids.shape[1]
            if prefill_chunk_size is not None:
                # 分块 prefill：按完整 prompt 总投资 KV 缓冲容量，避免每个后缀块
                # 追加时因容量不足反复 malloc/整段复制前缀历史（长上下文下是 O(块数²) 拷贝）。
                cache.reserve_tokens = int(input_ids.shape[1]) + 256
            first_logits = None
            if prefill_chunk_size is not None and prompt_len > prefill_chunk_size:
                # 分块 prefill：中间块跳过 lm_head（logits_to_keep=0），最后一块只算
                # 最后一个位置的 logits（logits_to_keep=1），避免 [B,T,V] 巨型输出。
                cs = prefill_chunk_size
                for start in range(0, prompt_len, cs):
                    end = min(start + cs, prompt_len)
                    out = self.forward(
                        input_ids=prompt_ids[:, start:end], past_key_values=cache, use_cache=True,
                        thinking_level=level, thinking_budget_tokens=thinking_budget_tokens,
                        logits_to_keep=1 if end == prompt_len else 0,
                        return_hidden_states=False,
                    )
                    if end == prompt_len:
                        first_logits = out["logits"]
            else:
                out = self.forward(
                    input_ids=prompt_ids, past_key_values=cache, use_cache=True,
                    thinking_level=level, thinking_budget_tokens=thinking_budget_tokens,
                    logits_to_keep=1, return_hidden_states=False,
                )
                first_logits = out["logits"]
            generated = [first_logits[:, -1:].argmax(dim=-1)]
            for _ in range(max_new_tokens - 1):
                out = self.forward(
                    input_ids=generated[-1], past_key_values=cache, use_cache=True,
                    thinking_level=level, thinking_budget_tokens=thinking_budget_tokens,
                    logits_to_keep=1, return_hidden_states=False,
                )
                generated.append(out["logits"][:, -1:].argmax(dim=-1))
            return torch.cat([input_ids, *generated], dim=1)
        finally:
            self.train(was_training)

    @torch.no_grad()
    def generate_self_speculative(self, input_ids: torch.Tensor, max_new_tokens: int = 8,
                                  thinking_level: Optional[str] = None,
                                  thinking_budget_tokens: Optional[int] = None):
        """ZAYA1.5 式自投机参考生成：同一套目标权重草稿 + 精确贪心验证。

        与 `generate` 的贪心结果逐 token 一致；草稿头复用目标 `lm_head` 与最后隐状态，
        不维护独立 draft KV cache，参数只在 `self_speculative_block_size > 0` 时创建。
        """
        if self.self_spec_head is None:
            raise ValueError("请设置 self_speculative_block_size > 0 并重建模型以启用自投机")
        if input_ids.shape[0] != 1:
            raise ValueError("generate_self_speculative 目前只支持 batch_size=1")
        max_new_tokens = int(max_new_tokens)
        if max_new_tokens <= 0:
            return input_ids
        was_training = self.training
        self.eval()
        try:
            from ported.adapters.speculative import speculative_verify
            level = normalize_thinking_level(
                self.cfg.thinking_level if thinking_level is None else thinking_level
            )
            block = int(self.cfg.self_speculative_block_size)
            L0 = input_ids.shape[1]
            ids = input_ids
            while ids.shape[1] - L0 < max_new_tokens:
                remaining = max_new_tokens - (ids.shape[1] - L0)
                k = min(block, remaining)
                out = self.forward(
                    input_ids=ids, thinking_level=level,
                    thinking_budget_tokens=thinking_budget_tokens, logits_to_keep=1,
                )
                anchor_hidden = out["hidden_states"][:, -1:]
                anchor_ids = ids[:, -1]
                draft_logits = self.self_spec_head(
                    anchor_hidden, anchor_ids, self.lm_head
                )[:, :k]
                draft = draft_logits.argmax(dim=-1)
                full = torch.cat([ids, draft], dim=1)
                target_logits = self.forward(
                    input_ids=full, thinking_level=level,
                    thinking_budget_tokens=thinking_budget_tokens,
                )["logits"][:, ids.shape[1] - 1: ids.shape[1] + k, :]
                acc, _ = speculative_verify(target_logits, draft)
                take = acc[0][:remaining]
                next_ids = torch.tensor([take], device=ids.device, dtype=ids.dtype)
                ids = torch.cat([ids, next_ids], dim=1)
            return ids[:, : L0 + max_new_tokens]
        finally:
            self.train(was_training)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def audit_embedding_rows(model: nn.Module, threshold: float = 1e-3) -> dict:
    """GateFloor 体检：统计各行范数近零的嵌入行比例（Qwen4 发现近零行会放大梯度）。

    返回 {"total_rows", "near_zero_rows", "near_zero_ratio", "min_row_norm"}。
    """
    emb = getattr(model, "embed_tokens", None)
    if emb is None or not hasattr(emb, "weight"):
        return {"total_rows": 0, "near_zero_rows": 0, "near_zero_ratio": 0.0, "min_row_norm": 0.0}
    w = emb.weight.detach().float()
    norms = w.norm(dim=-1)
    nz = int((norms < threshold).sum().item())
    total = int(norms.numel())
    return {
        "total_rows": total,
        "near_zero_rows": nz,
        "near_zero_ratio": nz / max(total, 1),
        "min_row_norm": float(norms.min().item()) if total else 0.0,
    }
