"""把 QW 混合版映射为 Ollama/llama.cpp 支持的标准 GQA+MoE 架构，并保持原 4060 预算。

目标（与 config_hybrid_4060_16g.json 对齐）：
- 总参数约 14.77B，每 token 激活约 1.16B（原 1.15B，略高）；
- 4bit 权重（含 scale，0.5625 B/参数）约 8.31GB；
- expanded KV 同为 56KB/token（28 层 * 4 个 KV head * 128 * K/V * FP16）；
- 152,152 tokens 上下文：显存 7.60GB（>=6.789GB 且 <=8GB），AI 自身内存 10.234GB（>=10.234GB）。

注意：这只是标准结构、预算和 Ollama 运行时配置生成器；真正推理仍需要权重（训练或已有标准权重转换）。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

WEIGHT_BYTES_PER_PARAM = 0.5625   # 4bit 权重 + group64 FP32 scale
VRAM_GB = 8.0
GPU_RESERVE_GB = 0.8
GPU_WEIGHT_GB = 4.8
GPU_KV_GB = 2.0
CONTEXT_TOKENS = 152152
GPU_FLOOR_GB = 6.789
RAM_FLOOR_GB = 10.234
DEFAULT_CONFIG = Path(__file__).with_name("config_ollama_4060.json")


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def count_standard(cfg: dict) -> dict:
    """按标准 Qwen2MoE/GQA 结构统计参数量（词嵌入与 lm_head 共享）。"""
    d = cfg["hidden_size"]
    L = cfg["num_hidden_layers"]
    H = cfg["num_attention_heads"]
    KV = cfg["num_key_value_heads"]
    hd = cfg["head_dim"]
    vocab = cfg["vocab_size"]
    dense_layers = cfg["first_k_dense_replace"]
    dense_inter = cfg["intermediate_size"]
    E = cfg["num_experts"]
    topk = cfg["num_experts_per_tok"]
    ff = cfg["moe_intermediate_size"]
    ff_shared = cfg["shared_expert_intermediate_size"]

    embed = vocab * d
    gqa = L * (d * H * hd + 2 * d * KV * hd + d * H * hd)
    dense = dense_layers * 3 * d * dense_inter
    moe_layers = L - dense_layers
    router = d * E
    experts = E * 3 * d * ff
    shared = 3 * d * ff_shared
    norms = L * 2 * d
    total = embed + gqa + dense + moe_layers * (router + experts + shared) + norms
    active = gqa + dense + moe_layers * (router + topk * 3 * d * ff + shared)
    return {
        "total_params": total,
        "active_params": active,
        "total_params_B": round(total / 1e9, 4),
        "active_params_B": round(active / 1e9, 4),
        "weight_4bit_GB": round(total * WEIGHT_BYTES_PER_PARAM / 1e9, 4),
        "experts": E,
        "experts_per_tok": topk,
        "layers": L,
        "kv_heads": KV,
        "attention_heads": H,
        "head_dim": hd,
    }


def kv_bytes_per_token(cfg: dict, kv_bytes: int = 2) -> int:
    """标准 GQA 的 expanded KV：K 和 V 各 kv_heads*head_dim 个元素。"""
    return int(cfg["num_hidden_layers"] * cfg["num_key_value_heads"] * cfg["head_dim"] * 2 * kv_bytes)


def memory_plan(cfg: dict, context_tokens: int = CONTEXT_TOKENS,
                vram_gb: float = VRAM_GB, reserve_vram_gb: float = GPU_RESERVE_GB,
                gpu_weight_gb: float = GPU_WEIGHT_GB, gpu_kv_gb: float = GPU_KV_GB,
                weight_bytes_per_param: float = WEIGHT_BYTES_PER_PARAM) -> dict:
    cnt = count_standard(cfg)
    total = cnt["total_params"]
    weight_gb = total * weight_bytes_per_param / 1e9
    gpu_w = min(gpu_weight_gb, weight_gb)
    ram_w = max(0.0, weight_gb - gpu_w)
    bpt = kv_bytes_per_token(cfg)
    gpu_free = max(0.0, vram_gb - reserve_vram_gb - gpu_w)
    gpu_kv_cap = min(gpu_kv_gb, gpu_free)
    gpu_kv_tokens = min(context_tokens, int(gpu_kv_cap * 1e9 // max(bpt, 1)))
    ram_kv_tokens = context_tokens - gpu_kv_tokens
    gpu_kv_used = gpu_kv_tokens * bpt / 1e9
    ram_kv_used = ram_kv_tokens * bpt / 1e9
    gpu_total = gpu_w + reserve_vram_gb + gpu_kv_used
    ram_ai = ram_w + ram_kv_used
    return {
        "context_tokens": context_tokens,
        "kv_bytes_per_token": bpt,
        "kv_KB_per_token": round(bpt / 1024, 2),
        "weight_4bit_GB": round(weight_gb, 4),
        "gpu_weight_GB": round(gpu_w, 4),
        "ram_weight_GB": round(ram_w, 4),
        "reserve_vram_GB": reserve_vram_gb,
        "gpu_kv_tokens": gpu_kv_tokens,
        "gpu_kv_GB": round(gpu_kv_used, 4),
        "ram_kv_tokens": ram_kv_tokens,
        "ram_kv_GB": round(ram_kv_used, 4),
        "gpu_total_GB": round(gpu_total, 4),
        "ram_ai_total_GB": round(ram_ai, 4),
        "gpu_slack_GB": round(vram_gb - gpu_total, 4),
        "fits_vram": gpu_total <= vram_gb,
        "meets_gpu_floor": gpu_total >= GPU_FLOOR_GB,
        "meets_ram_floor": ram_ai >= RAM_FLOOR_GB,
    }


def gguf_metadata(cfg: dict) -> dict:
    """生成 qwen2moe GGUF 的关键 metadata（供导出器/转换脚本核对）。"""
    return {
        "general.architecture": cfg["model_type"],
        "general.name": "QW-Super-Golden-AI-Ollama-GQA-MoE",
        "general.file_type": 2,
        "qwen2moe.context_length": cfg["max_position_embeddings"],
        "qwen2moe.embedding_length": cfg["hidden_size"],
        "qwen2moe.block_count": cfg["num_hidden_layers"],
        "qwen2moe.feed_forward_length": cfg["intermediate_size"],
        "qwen2moe.attention.head_count": cfg["num_attention_heads"],
        "qwen2moe.attention.head_count_kv": cfg["num_key_value_heads"],
        "qwen2moe.attention.key_length": cfg["head_dim"],
        "qwen2moe.attention.value_length": cfg["head_dim"],
        "qwen2moe.attention.layer_norm_rms_epsilon": cfg["rms_norm_eps"],
        "qwen2moe.rope.freq_base": cfg["rope_theta"],
        "qwen2moe.expert_count": cfg["num_experts"],
        "qwen2moe.expert_used_count": cfg["num_experts_per_tok"],
        "qwen2moe.expert_feed_forward_length": cfg["moe_intermediate_size"],
        "qwen2moe.expert_shared_feed_forward_length": cfg["shared_expert_intermediate_size"],
        "qwen2moe.attention.sliding_window": 0,
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": "qwen2",
        "tokenizer.ggml.bos_token_id": 151643,
        "tokenizer.ggml.eos_token_id": 151645,
    }


def runtime_env() -> dict:
    """本地 Windows 跑 Ollama 的推荐环境变量（不改模型结构）。"""
    return {
        "OLLAMA_FLASH_ATTENTION": "1",
        "OLLAMA_KV_CACHE_TYPE": "f16",
        "OLLAMA_CONTEXT_LENGTH": str(CONTEXT_TOKENS),
        "OLLAMA_NUM_PARALLEL": "1",
        "OLLAMA_MAX_LOADED_MODELS": "1",
        "OLLAMA_KEEP_ALIVE": "0",
    }


def modelfile(cfg: dict, gguf_name: str = "qw-hybrid-4060-ollama.gguf") -> str:
    """Ollama Modelfile；num_gpu 为起始值，需按 ollama ps 实测调到显存 7.60GB 左右。"""
    return "\n".join([
        f"FROM ./{gguf_name}",
        f"PARAMETER num_ctx {CONTEXT_TOKENS}",
        "PARAMETER num_gpu 16",
        "PARAMETER num_batch 512",
        "PARAMETER num_predict 4096",
        "PARAMETER temperature 0.6",
        'SYSTEM """你是 QW超级黄金AI（QW-Super-Golden-AI），本地 4060 混合部署版。"""',
    ])


def report(cfg: dict) -> dict:
    return {
        "config": cfg,
        "count": count_standard(cfg),
        "memory": memory_plan(cfg),
        "runtime_env": runtime_env(),
        "gguf_metadata": gguf_metadata(cfg),
    }


def main():
    ap = argparse.ArgumentParser(description="QW 混合版 -> Ollama 标准 GQA+MoE 结构与预算")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--write-modelfile", default="", help="写出 Modelfile 路径")
    args = ap.parse_args()
    cfg = load_config(args.config)
    r = report(cfg)
    if args.write_modelfile:
        Path(args.write_modelfile).write_text(modelfile(cfg), encoding="utf-8")
    if args.json:
        print(json.dumps(r, ensure_ascii=False, indent=2))
        return
    c = r["count"]; m = r["memory"]
    print(f"标准架构：{cfg['model_type']}（GQA {c['attention_heads']}/{c['kv_heads']} 头，"
          f"{c['layers']} 层，{c['experts']} 专家 top-{c['experts_per_tok']}）")
    print(f"总参数：{c['total_params_B']:.4f}B；每 token 激活：{c['active_params_B']:.4f}B；"
          f"4bit 权重（含 scale）：{c['weight_4bit_GB']:.3f}GB")
    print(f"KV：{m['kv_KB_per_token']:.1f}KB/token；上下文：{m['context_tokens']} tokens")
    print(f"RTX 4060 显存：{m['gpu_weight_GB']:.2f} 权重 + {m['reserve_vram_GB']:.1f} 预留 + "
          f"{m['gpu_kv_GB']:.2f}GB KV（{m['gpu_kv_tokens']} tokens） = {m['gpu_total_GB']:.3f}GB；"
          f"距 8GB 余 {m['gpu_slack_GB']:.3f}GB")
    print(f"AI 自身内存：{m['ram_weight_GB']:.3f} 权重 + {m['ram_kv_GB']:.3f}GB KV（{m['ram_kv_tokens']} tokens）"
          f" = {m['ram_ai_total_GB']:.4f}GB")
    print(f"下限检查：显存≥{GPU_FLOOR_GB}GB={m['meets_gpu_floor']}；"
          f"AI内存≥{RAM_FLOOR_GB}GB={m['meets_ram_floor']}；显存≤8GB={m['fits_vram']}")


if __name__ == "__main__":
    main()