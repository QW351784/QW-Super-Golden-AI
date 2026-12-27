"""DFlash / DSpark 风格块级投机解码适配器。

搬自 MiMo-V2.6 `dflash/`（5 层 SWA drafter、block_size=8、读取目标模型 5 层隐状态）：
- 目标模型一次前向给出 K+1 个位置的 logits；
- draft 模型一次前向并行提出 K 个 token；
- 验证器做贪心接受：从前往后匹配，首个不匹配位置用目标模型 token 修正并停止；
- 全部匹配则额外接受一个 bonus token。

另搬 DeepSeek-V4.1-Flash-1214 `inference/model.py` 的 DSpark 前向组件（MIT）：
- `build_dspark_draft_ids`：DSpark 草稿输入布局（锚 token + block_size-1 个 noise token）；
- `DSparkMarkovHead`：低秩 Markov 偏置（embed vocab→rank，head rank→vocab），逐位置加到草稿 logits；
- `DSparkConfidenceHead`：拼接 draft hidden 与 Markov embedding 输出标量置信度；
- 官方只提供草稿前向，接受循环仍由本文件的 `speculative_verify` 完成。

这里的 `BlockDraftHead` 是 CPU 可跑的教学版结构，不是 MiMo 权重的复刻；
`target_layer_ids` / `extract_context_feature` / 验证逻辑与 MiMo dflash.py 同口径。

另加 Hy4.1 flash / Tencent DFly2 的零 KV 草稿参考：`DFly2DraftLayer` / `DFly2Drafter`
直接复用目标模型对应层的稀疏 KV 与 indexer top-k 位置，不维护自己的 KV cache。
"""

from __future__ import annotations

import math
from typing import List, Sequence

import torch
import torch.nn as nn


def build_target_layer_ids(num_target_layers: int, num_draft_layers: int) -> List[int]:
    """与 MiMo dflash.py 相同的目标层选取规则。"""
    num_target_layers = int(num_target_layers)
    num_draft_layers = int(num_draft_layers)
    if num_draft_layers <= 0:
        raise ValueError("num_draft_layers must be positive")
    if num_draft_layers == 1:
        return [num_target_layers // 2]
    start = 1
    end = num_target_layers - 3
    span = end - start
    return [
        int(round(start + (i * span) / (num_draft_layers - 1)))
        for i in range(num_draft_layers)
    ]


def extract_context_feature(
    hidden_states: Sequence[torch.Tensor],
    layer_ids: Sequence[int],
    offset: int = 1,
) -> torch.Tensor:
    """按层号抽取隐状态并沿特征维拼接；offset=1 表示 hidden_states[0] 是 embedding。"""
    selected = [hidden_states[int(layer_id) + int(offset)] for layer_id in layer_ids]
    return torch.cat(selected, dim=-1)


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class BlockDraftHead(nn.Module):
    """简化版 DFlash drafter：K 个 mask 查询并行出 K 个 token 的 logits。

    输入：
      target_hidden: [B, N, context_layers * hidden_size]（来自目标模型若干层拼接）
      noise_embedding: [B, K, hidden_size]（K 个 mask/噪声查询）
    输出：
      logits: [B, K, vocab_size]
    """

    def __init__(
        self,
        hidden_size: int,
        vocab_size: int,
        num_layers: int = 5,
        num_heads: int = 8,
        block_size: int = 8,
        context_layers: int = 5,
        intermediate_size: int | None = None,
        dropout: float = 0.0,
    ):
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")
        self.hidden_size = int(hidden_size)
        self.block_size = int(block_size)
        self.fc = nn.Linear(int(context_layers) * self.hidden_size, self.hidden_size, bias=False)
        self.hidden_norm = _RMSNorm(self.hidden_size)
        self.noise_embed = nn.Parameter(torch.zeros(1, self.block_size, self.hidden_size))
        nn.init.trunc_normal_(self.noise_embed, std=0.02)
        self.layers = nn.ModuleList([
            nn.TransformerDecoderLayer(
                d_model=self.hidden_size,
                nhead=int(num_heads),
                dim_feedforward=int(intermediate_size or self.hidden_size * 2),
                dropout=float(dropout),
                batch_first=True,
                norm_first=True,
            )
            for _ in range(int(num_layers))
        ])
        self.norm = _RMSNorm(self.hidden_size)
        self.lm_head = nn.Linear(self.hidden_size, int(vocab_size), bias=False)

    def forward(self, target_hidden: torch.Tensor, noise_embedding: torch.Tensor | None = None):
        b, _, _ = target_hidden.shape
        if noise_embedding is None:
            noise_embedding = self.noise_embed.expand(b, -1, -1)
        k = noise_embedding.shape[1]
        if k > self.block_size:
            raise ValueError(f"draft block length {k} exceeds block_size {self.block_size}")
        memory = self.hidden_norm(self.fc(target_hidden))
        x = noise_embedding
        # 块内不做因果 mask（DFlash 是并行块预测），上下文与块内互相可见
        for layer in self.layers:
            x = layer(x, memory)
        return self.lm_head(self.norm(x))


def build_dspark_draft_ids(
    anchor_ids: torch.Tensor,
    block_size: int = 5,
    noise_token_id: int = 128799,
) -> torch.Tensor:
    """DeepSeek-V4.1-Flash-1214 DSpark 草稿输入：首位置是锚 token，其余填 noise token。

    anchor_ids: [B]；返回 [B, block_size]。
    """
    anchor_ids = torch.as_tensor(anchor_ids)
    if anchor_ids.ndim != 1:
        raise ValueError("anchor_ids must be [B]")
    block_size = int(block_size)
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    out = anchor_ids.new_full((anchor_ids.shape[0], block_size), int(noise_token_id))
    out[:, 0] = anchor_ids
    return out


class DSparkMarkovHead(nn.Module):
    """DSpark 低秩 Markov 偏置头（官方 vocab→256→vocab 结构）。

    返回 (logits_bias, markov_embedding)：bias 加到草稿 logits 上，
    embedding 供 `DSparkConfidenceHead` 使用。
    """

    def __init__(self, vocab_size: int, markov_rank: int = 256):
        super().__init__()
        self.embed = nn.Embedding(int(vocab_size), int(markov_rank))
        self.head = nn.Linear(int(markov_rank), int(vocab_size), bias=False)

    def forward(self, token_ids: torch.Tensor):
        embedding = self.embed(token_ids)
        return self.head(embedding), embedding


class DSparkConfidenceHead(nn.Module):
    """DSpark 置信度头：hidden 拼 markov_embedding 后输出每个草稿位置的标量分数。"""

    def __init__(self, hidden_size: int, markov_rank: int = 256):
        super().__init__()
        self.proj = nn.Linear(int(hidden_size) + int(markov_rank), 1)

    def forward(self, hidden: torch.Tensor, markov_embedding: torch.Tensor) -> torch.Tensor:
        return self.proj(torch.cat([hidden, markov_embedding], dim=-1)).squeeze(-1)


def speculative_verify(target_logits: torch.Tensor, draft_tokens: torch.Tensor):
    """贪心验证。

    target_logits: [B, K+1, V]；第 i 个位置验证 draft_tokens[:, i]，最后一位是 bonus。
    draft_tokens: [B, K]。
    返回 (accepted_ids, accepted_len)：
      accepted_ids: list[list[int]]，每个样本接受的 token（含修正 token 或 bonus）
      accepted_len: [B]，接受的 draft token 数（不含修正/bonus）
    """
    if target_logits.ndim != 3:
        raise ValueError("target_logits must be [B, K+1, V]")
    if draft_tokens.ndim != 2:
        raise ValueError("draft_tokens must be [B, K]")
    b, k = draft_tokens.shape
    if target_logits.shape[0] != b or target_logits.shape[1] != k + 1:
        raise ValueError("target_logits shape mismatch")
    pred = target_logits.argmax(dim=-1)  # [B, K+1]
    accepted_ids: List[List[int]] = []
    accepted_len: List[int] = []
    for bi in range(b):
        out: List[int] = []
        n = 0
        for i in range(k):
            if int(pred[bi, i]) == int(draft_tokens[bi, i]):
                out.append(int(draft_tokens[bi, i]))
                n += 1
            else:
                out.append(int(pred[bi, i]))
                break
        else:
            out.append(int(pred[bi, k]))  # bonus
        accepted_ids.append(out)
        accepted_len.append(n)
    return accepted_ids, accepted_len


class AcceptanceTracker:
    """统计平均接受长度（MiMo 报告 Coding 6.30 / Math 5.56 / Agent 4.29）。"""

    def __init__(self):
        self.total_draft = 0
        self.total_accepted = 0
        self.steps = 0

    def update(self, accepted_len: Sequence[int]):
        for n in accepted_len:
            self.total_accepted += int(n)
            self.steps += 1

    @property
    def mean_accepted(self) -> float:
        return self.total_accepted / max(1, self.steps)

    @property
    def mean_tokens_per_forward(self) -> float:
        """目标模型每前向平均产出 token 数 = 接受长度 + 修正/bonus 1 个。"""
        return self.mean_accepted + 1.0


# ---------------------------------------------------------------------------
# 接入主模型（modeling_fusion.FusionModel）：MTP 草稿 + 精确验证
# ---------------------------------------------------------------------------

@torch.no_grad()
def draft_with_mtp(model, input_ids: torch.Tensor, max_draft: int | None = None):
    """用目标模型主头 + MTP 头草稿出一段 token（只依赖目标模型隐状态，无额外 draft 权重）。

    第一个草稿 token 取自主 logits 的贪心 token；随后第 i 个 MTP 模块
    (h_{L-1}, emb(x_{L+i})) -> x_{L+i+1}，最多 1 + mtp_num_layers 个草稿。
    返回 [B, K] 的 draft_tokens。
    """
    out = model(input_ids=input_ids)
    hidden_last = out["hidden_states"][:, -1:]
    tok = out["logits"][:, -1:].argmax(dim=-1)
    drafts = [tok]
    limit = 1 + len(model.mtp) if max_draft is None else max_draft
    limit = min(limit, 1 + len(model.mtp))
    for i in range(limit - 1):
        logits_i = model.mtp[i](hidden_last, model.embed_tokens(tok))
        tok = logits_i[:, -1:].argmax(dim=-1)
        drafts.append(tok)
    return torch.cat(drafts, dim=1)


@torch.no_grad()
def speculative_decode_step(model, input_ids: torch.Tensor, draft_tokens: torch.Tensor):
    """一次投机解码验证步：目标模型并行给 K+1 个位置的 logits，贪心验证后返回接受序列。

    input_ids: [B, L]；draft_tokens: [B, K]。返回 (accepted_ids, accepted_len)，语义同
    `speculative_verify`：accepted_ids 是每个样本“接受的草稿 + 1 个修正/bonus token”。
    贪心验证保证：无论草稿来自哪里，接受结果与目标模型逐个贪心解码完全一致。
    """
    if input_ids.shape[0] != 1:
        # speculative_verify 支持 batch，但这里只做单样本的简单拼接，便于等价验证
        raise ValueError("speculative_decode_step 目前只支持 batch_size=1")
    L = input_ids.shape[1]
    K = draft_tokens.shape[1]
    full = torch.cat([input_ids, draft_tokens], dim=1)
    logits = model(input_ids=full)["logits"]
    target_logits = logits[:, L - 1: L + K, :]          # [B, K+1, V]
    return speculative_verify(target_logits, draft_tokens)


@torch.no_grad()
def speculative_generate(model, input_ids: torch.Tensor, max_new_tokens: int = 8):
    """单样本贪心投机生成（无 KV cache 教学版），输出与 model.generate(贪心) 完全一致。"""
    if input_ids.shape[0] != 1:
        raise ValueError("speculative_generate 目前只支持 batch_size=1")
    L0 = input_ids.shape[1]
    ids = input_ids
    while ids.shape[1] - L0 < max_new_tokens:
        draft = draft_with_mtp(model, ids)
        acc, _ = speculative_decode_step(model, ids, draft)
        ids = torch.cat([ids, torch.tensor([acc[0]], device=ids.device, dtype=ids.dtype)], dim=1)
    return ids[:, : L0 + max_new_tokens]


# ---------------------------------------------------------------------------
# DFly2 / DFly2.1 零 KV 草稿器（Hy4.1 flash / Tencent AngelSpec）
# ---------------------------------------------------------------------------

class DFly2DraftLayer(nn.Module):
    """DFly2 零 KV 草稿层：不保存自己的 K/V，只查询目标模型对应层的稀疏 KV。

    依据 Hy4.1 flash 模型卡：
    - KV Share：草稿层直接读目标模型对应稀疏注意力层的 KV cache；
    - Index Share：复用目标 indexer 已选出的 top-k 位置（最多约 2K keys）；
    - 因此每个草稿 token 的注意力成本与上下文长度无关，且草稿器没有额外 KV 内存。
    """

    def __init__(self, hidden_size: int, num_heads: int = 8, index_topk: int = 2048,
                 intermediate_size: int | None = None):
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.head_dim = self.hidden_size // self.num_heads
        self.index_topk = int(index_topk)
        self.norm1 = _RMSNorm(self.hidden_size)
        self.norm2 = _RMSNorm(self.hidden_size)
        # 只有 Q / O 与 FFN；没有 k_proj / v_proj，也没有 KVCache 字段
        self.q_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.o_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        inter = int(intermediate_size or self.hidden_size * 2)
        self.gate_proj = nn.Linear(self.hidden_size, inter, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, inter, bias=False)
        self.down_proj = nn.Linear(inter, self.hidden_size, bias=False)

    def forward(self, x: torch.Tensor, target_k: torch.Tensor, target_v: torch.Tensor,
                target_keep: torch.Tensor | None = None) -> torch.Tensor:
        """x: [B,K,D]；target_k/v: [B,H,S,dh]；target_keep: [B,1,1,S] 或 [B,H,K,S] bool。"""
        b, k, _ = x.shape
        q = self.q_proj(self.norm1(x)).view(b, k, self.num_heads, self.head_dim).transpose(1, 2)
        if target_k.shape[0] != b or target_k.shape[1] != self.num_heads:
            raise ValueError("target KV must be [B,H,S,dh] matching draft heads")
        scores = torch.einsum("bhqd,bhsd->bhqs", q, target_k) / math.sqrt(self.head_dim)
        if target_keep is not None:
            keep = target_keep.bool()
            if keep.shape[1] not in (1, self.num_heads):
                raise ValueError("target_keep heads must be 1 or num_heads")
            scores = scores.masked_fill(~keep, float("-inf"))
        weights = scores.softmax(dim=-1)
        out = torch.einsum("bhqs,bhsd->bhqd", weights, target_v)
        out = out.transpose(1, 2).reshape(b, k, self.hidden_size)
        x = x + self.o_proj(out)
        gate = torch.nn.functional.silu(self.gate_proj(self.norm2(x)))
        x = x + self.down_proj(gate * self.up_proj(self.norm2(x)))
        return x


class DFly2Drafter(nn.Module):
    """DFly2 / DFly2.1 参考草稿器（5 层、0.85B 量级配置可缩放；不复制任何权重）。

    目标模型一次 prefill 后，每个草稿层复用对应目标层的 KV 切片与 indexer top-k 位置；
    草稿器本身不维护 KV cache，所以 extra_kv_cache_bytes() 恒为 0。
    """

    uses_own_kv_cache = False

    def __init__(self, hidden_size: int, vocab_size: int, num_layers: int = 5,
                 num_heads: int = 8, index_topk: int = 2048,
                 intermediate_size: int | None = None):
        super().__init__()
        self.num_layers = int(num_layers)
        self.index_topk = int(index_topk)
        self.layers = nn.ModuleList([
            DFly2DraftLayer(hidden_size, num_heads, index_topk, intermediate_size)
            for _ in range(self.num_layers)
        ])
        self.norm = _RMSNorm(hidden_size)
        self.lm_head = nn.Linear(int(hidden_size), int(vocab_size), bias=False)

    @staticmethod
    def extra_kv_cache_bytes() -> int:
        return 0

    def forward(self, draft_hidden: torch.Tensor, target_kv: Sequence[tuple[torch.Tensor, torch.Tensor]],
                target_keep: Sequence[torch.Tensor | None] | torch.Tensor | None = None):
        if len(target_kv) != self.num_layers:
            raise ValueError("target_kv must supply one (k, v) per draft layer")
        if isinstance(target_keep, torch.Tensor) or target_keep is None:
            keeps = [target_keep] * self.num_layers
        else:
            if len(target_keep) != self.num_layers:
                raise ValueError("target_keep must supply one mask per draft layer")
            keeps = list(target_keep)
        x = draft_hidden
        for layer, (k, v), keep in zip(self.layers, target_kv, keeps):
            x = layer(x, k, v, keep)
        return self.lm_head(self.norm(x))


class DSparkMultiLayerDrafter(nn.Module):
    """inclusionAI Ling-3.3-flash 式 DSpark 草稿器（MIT）。

    Ling-3.3-flash 的 DSpark 草稿模型读取主模型最后 3 个 CSA 层的隐状态，
    一次并行提出最多 5 个 token 再由主模型验证。本类仅保留可离线单测的前向骨架：
    - ``hidden_states``：最后 context_layers 层各自最后的隐状态，每项 [B, H]；
    - ``draft_ids``：``build_dspark_draft_ids(anchor_ids, block_size=5)`` 的布局 [B, K]；
    - 输出 logits [B, K, V] 与每个位置的置信度 [B, K]。
    不复制任何上游权重，也不含草稿 KV cache。
    """

    uses_own_kv_cache = False

    def __init__(self, hidden_size: int, vocab_size: int, context_layers: int = 3,
                 block_size: int = 5, markov_rank: int = 256):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.block_size = int(block_size)
        self.fc = nn.Linear(int(context_layers) * self.hidden_size, self.hidden_size, bias=False)
        self.norm = _RMSNorm(self.hidden_size)
        self.noise_embed = nn.Parameter(torch.zeros(1, self.block_size, self.hidden_size))
        nn.init.trunc_normal_(self.noise_embed, std=0.02)
        self.lm_head = nn.Linear(self.hidden_size, int(vocab_size), bias=False)
        self.markov = DSparkMarkovHead(vocab_size, markov_rank)
        self.confidence = DSparkConfidenceHead(self.hidden_size, markov_rank)

    @staticmethod
    def extra_kv_cache_bytes() -> int:
        return 0

    def forward(self, hidden_states: Sequence[torch.Tensor], draft_ids: torch.Tensor):
        if len(hidden_states) == 0:
            raise ValueError("hidden_states must contain at least one layer")
        b = hidden_states[0].shape[0]
        k = draft_ids.shape[1]
        if k > self.block_size:
            raise ValueError(f"draft block length {k} exceeds block_size {self.block_size}")
        fused = self.fc(torch.cat([h.reshape(b, -1) for h in hidden_states], dim=-1))
        base = self.norm(fused).unsqueeze(1).expand(-1, k, -1)
        noise = self.noise_embed[:, :k].expand(b, -1, -1)
        h = base + noise
        markov_bias, markov_emb = self.markov(draft_ids)
        logits = self.lm_head(h) + markov_bias
        confidence = self.confidence(h, markov_emb)
        return {"logits": logits, "confidence": confidence}


class ZayaSelfSpeculativeHead(nn.Module):
    """ZAYA1.5-8B-Diffusion 式自投机草稿头（参考实现，不复制上游权重）。

    与 ZAYA1.5 一致：不建独立 draft 模型/KV cache，草稿头只学 mask 查询的隐状态
    变换与 rank-256 Markov 偏置，词表投影共享目标模型的 `lm_head`；目标模型用
    同一次验证前向精确检查草稿。`extra_kv_cache_bytes()` 恒为 0。
    """

    uses_own_kv_cache = False

    def __init__(self, hidden_size: int, vocab_size: int, block_size: int = 7,
                 markov_rank: int = 256):
        super().__init__()
        if int(block_size) < 1:
            raise ValueError("block_size must be >= 1")
        self.hidden_size = int(hidden_size)
        self.vocab_size = int(vocab_size)
        self.block_size = int(block_size)
        self.mask_embed = nn.Parameter(torch.zeros(1, self.block_size, self.hidden_size))
        nn.init.trunc_normal_(self.mask_embed, std=0.02)
        self.mix = nn.Linear(self.hidden_size * 2, self.hidden_size, bias=False)
        self.norm = _RMSNorm(self.hidden_size)
        # 与 ZAYA1.5 同结构的 rank-256 Markov 偏置头（小模型可按 hidden_size 缩放）
        self.markov = DSparkMarkovHead(self.vocab_size, int(markov_rank))

    @staticmethod
    def extra_kv_cache_bytes() -> int:
        return 0

    def forward(self, anchor_hidden: torch.Tensor, anchor_ids: torch.Tensor,
                lm_head: nn.Linear, block_size: int | None = None) -> torch.Tensor:
        """从锚点隐状态并行草稿 K 个 token，返回 [B,K,V] logits。

        anchor_hidden: [B,1,D] 或 [B,D]；anchor_ids: [B]；lm_head: 目标模型 lm_head。
        """
        if anchor_hidden.dim() == 2:
            anchor_hidden = anchor_hidden.unsqueeze(1)
        if anchor_hidden.dim() != 3:
            raise ValueError("anchor_hidden must be [B,1,D] or [B,D]")
        b, one, d = anchor_hidden.shape
        if one != 1 or d != self.hidden_size:
            raise ValueError("anchor_hidden shape mismatch")
        anchor_ids = torch.as_tensor(anchor_ids, device=anchor_hidden.device).reshape(-1)
        if anchor_ids.shape[0] != b:
            raise ValueError("anchor_ids must be [B]")
        k = self.block_size if block_size is None else int(block_size)
        if k < 1 or k > self.block_size:
            raise ValueError(f"block_size must be in [1, {self.block_size}]")
        base = anchor_hidden.expand(b, k, self.hidden_size)
        mask = self.mask_embed[:, :k].expand(b, -1, -1)
        h = self.norm(self.mix(torch.cat([base, mask], dim=-1)))
        prev_ids = anchor_ids.unsqueeze(1).expand(b, k)
        markov_bias, _ = self.markov(prev_ids)
        return lm_head(h) + markov_bias


def dflash2_verify_budget(batch_size: int, schedules=None) -> int:
    """Muse Glimmer 1.5 / DFlash2 的按批大小自适应验证预算（vLLM 口径）。

    默认：batch 1–7 验证 15 个草稿；8–31 验证 7 个；32–128 验证 3 个；更大批只验证 1 个。
    这样单用户能吃满 15-token 块，批量变大时不会让验证位置膨胀到 B×15。
    """
    if schedules is None:
        schedules = ((7, 15), (31, 7), (128, 3))
    n = int(batch_size)
    if n <= 0:
        raise ValueError("batch_size must be positive")
    for upper, budget in schedules:
        if n <= int(upper):
            return int(budget)
    return 1
