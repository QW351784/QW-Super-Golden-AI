"""
Fusion-33B: 把 DeepSeek / Kimi / GLM / Qwen / MiMo / Step / Nemotron / Gemma / OLMo
各自最强的一项机制装进同一个骨架的参考实现（纯 PyTorch，无 transformers 依赖）。

这不是权重合并的产物——不同架构的权重形状互不兼容，无法直接平均。
本实现做的是“架构级融合”：同一份模型里同时具备 MLA+DSA、Gated DeltaNet、
Mamba-2、latent MoE、Engram、MTP、视觉/音频编码器，可按配置裁剪。

训练脚本见 test_forward.py（小尺寸前向/反向/过拟合验证）。
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, asdict
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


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
    index_topk: int = 256
    index_n_heads: int = 8
    index_head_dim: int = 128
    index_shared_every: int = 4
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
# 基础组件
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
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

    def forward(self, x, mask=None):
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.head_dim)
        scores = torch.einsum("bhtd,bsd->bhts", q, k) / math.sqrt(self.head_dim)
        if mask is not None:
            scores = scores.masked_fill(~mask[:, None, None, :], float("-inf"))
        kk = min(self.topk, t)
        idx = scores.topk(kk, dim=-1).indices            # [B,H,T,k]
        keep = torch.zeros_like(scores, dtype=torch.bool)
        keep.scatter_(-1, idx, True)
        if mask is not None:
            keep = keep & mask[:, None]
        return keep


class MLAttention(nn.Module):
    def __init__(self, cfg: FusionConfig, layer_idx: int, shared_indexer: Optional[DSIndexer]):
        super().__init__()
        self.cfg = cfg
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

        # GLM 式跨层共享：同组 MLA 层复用同一个轻量索引器
        self.indexer = shared_indexer if shared_indexer is not None else DSIndexer(cfg)
        self.sink = nn.Parameter(torch.zeros(self.n_heads)) if cfg.attention_sink else None
        self.gate = nn.Linear(cfg.hidden_size, self.n_heads, bias=False) if cfg.head_wise_gate else None
        self.window = cfg.sliding_window

    def forward(self, x, cos, sin, mask=None, **kwargs):
        b, t, _ = x.shape
        q = self.q_b_proj(self.q_a_proj(x)).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        kv_a = self.kv_a_proj(x)
        kv_c, k_rope = kv_a[..., : self.cfg.kv_lora_rank], kv_a[..., self.cfg.kv_lora_rank:]
        kv = self.kv_b_proj(kv_c).view(b, t, self.n_heads, self.nope_dim + self.v_head_dim)
        k_nope, v = kv[..., : self.nope_dim], kv[..., self.nope_dim:]
        k_rope = k_rope[:, None].expand(-1, self.n_heads, -1, -1)
        k = torch.cat([k_nope.transpose(1, 2), k_rope], dim=-1)
        v = v.transpose(1, 2)

        q_rot, q_pass = q[..., : self.rope_dim], q[..., self.rope_dim:]
        k_rot, k_pass = k[..., : self.rope_dim], k[..., self.rope_dim:]
        q = torch.cat([apply_rotary(q_rot, cos, sin), q_pass], dim=-1)
        k = torch.cat([apply_rotary(k_rot, cos, sin), k_pass], dim=-1)

        # 因果 + 滑窗 + DSA top-k
        causal = torch.ones(t, t, dtype=torch.bool, device=x.device).tril()
        if self.window > 0:
            idx = torch.arange(t, device=x.device)
            causal &= (idx[None, :] >= (idx[:, None] - self.window))
        keep = causal[None, None]
        if mask is not None:
            keep = keep & mask[:, None, None, :]
        if self.indexer is not None and t > 1:
            sparse = self.indexer(x, mask)               # [B,Hidx,T,T]
            # 索引器头数与查询头数解耦：取并集后广播到所有查询头
            keep = keep & sparse.any(dim=1, keepdim=True)

        scores = torch.einsum("bhqd,bhkd->bhqk", q, k) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~keep, float("-inf"))

        # attention sink：在分母里加一个可学习的 exp(sink)
        m = scores.max(dim=-1, keepdim=True).values
        if self.sink is not None:
            m = torch.maximum(m, self.sink.view(1, -1, 1, 1))
        p = torch.exp(scores - m)
        denom = p.sum(dim=-1, keepdim=True)
        if self.sink is not None:
            denom = denom + torch.exp(self.sink.view(1, -1, 1, 1) - m)
        out = torch.einsum("bhqk,bhkd->bhqd", p, v) / denom

        if self.gate is not None:
            out = out * torch.sigmoid(self.gate(x)).transpose(1, 2).unsqueeze(-1)
        out = out.transpose(1, 2).reshape(b, t, self.n_heads * self.v_head_dim)
        return self.o_proj(out)


# ---------------------------------------------------------------------------
# 2) Gated DeltaNet（Qwen4）与 Mamba-2（Nemotron）
# ---------------------------------------------------------------------------

class GatedDeltaNet(nn.Module):
    """简化版 chunk 外循环的 delta rule，用于验证结构可组合性。"""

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

    def forward(self, x, **kwargs):
        b, t, _ = x.shape
        xc = F.silu(self.conv(x.transpose(1, 2))[:, :, :t]).transpose(1, 2)
        q = F.normalize(self.q_proj(xc).view(b, t, self.h, self.dk), dim=-1).transpose(1, 2)
        k = F.normalize(self.k_proj(xc).view(b, t, self.h, self.dk), dim=-1).transpose(1, 2)
        v = self.v_proj(xc).view(b, t, self.h, self.dv).transpose(1, 2)
        beta = torch.sigmoid(self.beta_proj(xc)).transpose(1, 2)      # [B,H,T]
        alpha = torch.sigmoid(self.alpha_proj(xc)).transpose(1, 2)

        state = x.new_zeros(b, self.h, self.dk, self.dv)
        outs = []
        for i in range(t):
            kt, vt = k[:, :, i], v[:, :, i]
            a = alpha[:, :, i].unsqueeze(-1).unsqueeze(-1)
            be = beta[:, :, i].unsqueeze(-1).unsqueeze(-1)
            kv = torch.einsum("bhd,bhe->bhde", kt, vt)
            kS = torch.einsum("bhd,bhde->bhe", kt, state)
            state = a * state + be * (kv - kt.unsqueeze(-1) * kS.unsqueeze(-2))
            outs.append(torch.einsum("bhd,bhde->bhe", q[:, :, i], state))
        out = torch.stack(outs, dim=2).transpose(1, 2).reshape(b, t, self.h * self.dv)
        return self.o_proj(out)


class Mamba2Block(nn.Module):
    """简化 Mamba-2：对角 A、选择性 scan、门控输出。"""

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

    def forward(self, x, **kwargs):
        b, t, _ = x.shape
        proj = self.in_proj(x)
        xs, z, Bc, Cc, dt = torch.split(
            proj, [self.d_inner, self.d_inner, self.h, self.h, self.h], dim=-1
        )
        xc = F.silu(self.conv(xs.transpose(1, 2))[:, :, :t]).transpose(1, 2)
        xc = xc.view(b, t, self.h, self.p)
        dt = F.softplus(dt + self.dt_bias)
        A = -torch.exp(self.A_log)
        state = x.new_zeros(b, self.h, self.p)
        ys = []
        for i in range(t):
            d = dt[:, i].unsqueeze(-1)                     # [B,H,1]
            state = torch.exp(d * A.view(1, -1, 1)) * state + d * xc[:, i]
            y_t = Cc[:, i].unsqueeze(-1) * state + self.D.view(1, -1, 1) * xc[:, i]
            ys.append(y_t.reshape(b, self.d_inner))
        y = torch.stack(ys, dim=1)                          # [B,T,d_inner]
        y = self.norm(y) * F.silu(z)
        return self.out_proj(y)


# ---------------------------------------------------------------------------
# 3) Latent MoE（Kimi）+ aux-free 路由（DeepSeek）+ shared expert
# ---------------------------------------------------------------------------

class Expert(nn.Module):
    def __init__(self, dim: int, inter: int):
        super().__init__()
        self.w1 = nn.Linear(dim, inter, bias=False)
        self.w2 = nn.Linear(inter, dim, bias=False)
        self.w3 = nn.Linear(dim, inter, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class MoE(nn.Module):
    def __init__(self, cfg: FusionConfig):
        super().__init__()
        self.n = cfg.n_routed_experts
        self.k = cfg.num_experts_per_tok
        self.router = nn.Linear(cfg.hidden_size, self.n, bias=False)
        self.register_buffer("router_bias", torch.zeros(self.n))
        self.down = nn.Linear(cfg.hidden_size, cfg.moe_latent_size, bias=False)
        self.experts = nn.ModuleList(
            [Expert(cfg.moe_latent_size, cfg.moe_intermediate_size) for _ in range(self.n)]
        )
        self.up = nn.Linear(cfg.moe_latent_size, cfg.hidden_size, bias=False)
        self.shared = Expert(cfg.hidden_size, cfg.moe_intermediate_size * max(cfg.n_shared_experts, 1))

    def forward(self, x, **kwargs):
        b, t, d = x.shape
        logits = torch.sigmoid(self.router(x)) + self.router_bias
        w, idx = logits.topk(self.k, dim=-1)
        w = w / w.sum(-1, keepdim=True)
        z = self.down(x).reshape(-1, self.down.out_features)
        out = torch.zeros_like(z)
        for e in range(self.n):
            pos = (idx == e)
            if not pos.any():
                continue
            token_mask = pos.any(-1).reshape(-1)
            weight = (w * pos).sum(-1).reshape(-1)[token_mask]
            out[token_mask] += self.experts[e](z[token_mask]) * weight.unsqueeze(-1)
        out = self.up(out).reshape(b, t, d)
        return out + self.shared(x)


# ---------------------------------------------------------------------------
# 4) Engram（DeepSeek 的 n-gram 记忆）
# ---------------------------------------------------------------------------

class Engram(nn.Module):
    def __init__(self, cfg: FusionConfig):
        super().__init__()
        self.vocab = cfg.engram_vocab_size
        self.n_heads = cfg.engram_n_heads
        self.head_dim = cfg.engram_head_dim
        self.ngram = cfg.ngram_size
        self.emb = nn.Embedding(self.vocab, self.n_heads * self.head_dim)
        self.proj = nn.Linear(self.n_heads * self.head_dim, cfg.hidden_size, bias=False)

    def forward(self, input_ids: torch.Tensor):
        h = input_ids
        for i in range(1, self.ngram):
            h = (h * 1_000_003 + input_ids.roll(shifts=-i, dims=1)) % self.vocab
        e = self.emb(h).view(*input_ids.shape, self.n_heads, self.head_dim)
        return self.proj(e.flatten(-2))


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
            self.attn = MLAttention(cfg, layer_idx, shared_indexer)
        elif self.attn_type == "delta":
            self.attn = GatedDeltaNet(cfg)
        elif self.attn_type == "mamba":
            self.attn = Mamba2Block(cfg)
        else:
            raise ValueError(self.attn_type)
        self.moe = MoE(cfg) if cfg.moe_layers[layer_idx] else Expert(cfg.hidden_size, cfg.intermediate_size)
        self.engram = Engram(cfg) if layer_idx in cfg.engram_layer_ids else None

    def forward(self, x, cos=None, sin=None, mask=None, input_ids=None, **kwargs):
        if self.engram is not None and input_ids is not None:
            x = x + self.engram(input_ids)
        x = x + self.attn(self.norm1(x), cos=cos, sin=sin, mask=mask)
        x = x + self.moe(self.norm2(x))
        return x


# ---------------------------------------------------------------------------
# 6) MTP（DeepSeek 多 token 预测）
# ---------------------------------------------------------------------------

class MTPModule(nn.Module):
    def __init__(self, cfg: FusionConfig):
        super().__init__()
        self.norm = RMSNorm(cfg.hidden_size, cfg.norm_eps)
        self.proj = nn.Linear(2 * cfg.hidden_size, cfg.hidden_size, bias=False)
        self.block = FusionBlock(cfg, 0, None)
        self.head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    def forward(self, hidden, next_emb):
        h = self.proj(torch.cat([hidden, next_emb], dim=-1))
        h = self.block(self.norm(h))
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
        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.d)
        x = x + self.proj((attn.softmax(-1) @ v).transpose(1, 2).reshape(b, n, -1))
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
        self.norm = RMSNorm(cfg.hidden_size, 1e-6)
        self.proj = nn.Linear(cfg.hidden_size, out_dim, bias=False)

    def forward(self, mel):
        x = F.gelu(self.conv1(mel))
        x = F.gelu(self.conv2(x)).transpose(1, 2)
        for blk in self.blocks:
            x = blk(x)
        return self.proj(self.norm(x))


# ---------------------------------------------------------------------------
# 8) 主模型
# ---------------------------------------------------------------------------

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
        self.norm = RMSNorm(cfg.hidden_size, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight
        self.vision = VisionEncoder(cfg.vision_config, cfg.hidden_size)
        self.audio = AudioEncoder(cfg.audio_config, cfg.hidden_size)
        self.mtp = nn.ModuleList([MTPModule(cfg) for _ in range(cfg.mtp_num_layers)])
        for m in self.mtp:                      # MTP 头与词嵌入共享，省 2×V×d 参数
            m.head.weight = self.embed_tokens.weight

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
        **kwargs,
    ):
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        x = inputs_embeds
        if pixel_values is not None:
            x = self._inject(x, input_ids, self.vision(pixel_values), self.cfg.image_token_id)
        if audio_values is not None:
            x = self._inject(x, input_ids, self.audio(audio_values), self.cfg.audio_token_id)

        b, t, _ = x.shape
        pos = torch.arange(t, device=x.device).unsqueeze(0).expand(b, -1)
        cos, sin = self.rotary(pos)
        for layer in self.layers:
            x = layer(x, cos=cos, sin=sin, mask=attention_mask, input_ids=input_ids)

        hidden = self.norm(x)
        logits = self.lm_head(hidden)

        mtp_logits = []
        mtp_loss = logits.new_zeros(())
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

        out = {"logits": logits, "hidden_states": hidden, "mtp_logits": mtp_logits}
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


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
