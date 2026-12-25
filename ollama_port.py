"""把 QW 混合版映射为 Ollama/llama.cpp 支持的 Qwen3-Next 混合结构。

采用 qwen3next：21 层 Gated DeltaNet（线性注意力）+ 7 层 Gated Attention（全注意力，3:1 交替）+ MoE，
把 152K 预填充重新拉回原混合版水平，同时保持 4060 的显存/内存预算。

目标（对齐 config_hybrid_4060_16g.json，全部指标追平或超越；KV 保持 f16 不变，重点省内存）：
- 总参数约 14.789B（14.7885B 四舍五入 14.789B，高于原版 14.7717B）；
- 每 token 激活约 1.234B（1.2338B，高于原版 1.1530B）；
- 4bit 权重（含 scale，0.5625 B/参数）约 8.319GB；
- 7 个全注意力层、每层 8 个 KV 头 × head_dim 256 → f16 KV 56KB/token（不变）；
- 上下文 170,929 tokens 不变；
- 显存不增加（总预算仍 7.89GB）：GPU KV 改用 q8_0（30,464B/token）优化显存占用，
  GPU KV 1.6396GB / 53,820 tokens；CPU RAM KV 保持 f16（56KB/token）/ 117,109 tokens = 6.7154GB；
  GPU 总占用降到 7.1396GB（比 7.89GB 少 0.7504GB），AI 自身内存降到 10.2340GB；
- 不改权重、上下文、num_batch（256）、模型对象；只把更多 KV 放到 GPU 并用 GPU q8_0 压低显存占用；
- 152K 预填充约 1039.2 TFLOP，高于 1023 目标与原混合版约 1015 TFLOP；
- 注意：GPU q8_0 / RAM f16 混合 KV 需要支持按设备设置 KV 精度的运行时补丁；Ollama 原生
  OLLAMA_KV_CACHE_TYPE 是全局开关，不能直接选混合模式。

注意：本模块负责结构、预算和 Ollama 运行时配置；真正推理仍需要标准结构的 GGUF 权重。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

WEIGHT_BYTES_PER_PARAM = 0.5625   # 4bit 权重 + group64 FP32 scale
KV_CACHE_TYPE = "f16"       # RAM 侧保持 f16 KV
GPU_KV_CACHE_TYPE = "q8_0"  # GPU 侧 q8_0，优化 GPU 占用后把更多 KV 放进显存
RAM_KV_CACHE_TYPE = "f16"
VRAM_GB = 7.89              # 显存预算不增加，仍为 7.89GB
GPU_RESERVE_GB = 0.70       # 系统/桌面预留 + 临时工作区
GPU_WEIGHT_GB = 4.8
GPU_KV_GB = 1.63957248      # 53,820 tokens × 30,464B；GPU 总占用 7.1396GB（反而比 7.89GB 低 0.7504GB）
CONTEXT_TOKENS = 170929     # 原 153,490 + 额外 1GB 内存对应的 17,439 tokens
RAM_EXTRA_GB = 1.0
PREFILL_REF_TOKENS = 152152
KEEP_ALIVE = "30m"           # 模型常驻，避免每次请求重载并复用未变前缀 KV（不增峰值内存）
GPU_FLOOR_GB = 6.789
RAM_FLOOR_GB = 10.234
PREV_VRAM_GB = 7.89
PREV_RAM_GB = 11.3109
DEFAULT_CONFIG = Path(__file__).with_name("config_ollama_4060.json")


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def count_standard(cfg: dict) -> dict:
    """按 Qwen3-Next 官方层定义计数：Gated DeltaNet 层 + Gated Attention 层 + MoE 层。"""
    d = cfg["hidden_size"]
    L = cfg["num_hidden_layers"]
    H = cfg["num_attention_heads"]
    KV = cfg["num_key_value_heads"]
    hd = cfg["head_dim"]
    vocab = cfg["vocab_size"]
    interval = cfg["full_attention_interval"]
    full_layers = L // interval
    linear_layers = L - full_layers
    nk = cfg["linear_num_key_heads"]
    nv = cfg["linear_num_value_heads"]
    kdim = cfg["linear_key_head_dim"]
    vdim = cfg["linear_value_head_dim"]
    ker = cfg["linear_conv_kernel_dim"]
    E = cfg["num_experts"]
    topk = cfg["num_experts_per_tok"]
    ff = cfg["moe_intermediate_size"]
    fs = cfg["shared_expert_intermediate_size"]

    embed = vocab * d
    # Gated Attention：q_proj 输出 [q | gate]，双倍 width；K/V 按 KV 头。
    full_attn = full_layers * (
        d * (2 * H * hd) + 2 * d * (KV * hd) + (H * hd) * d + 2 * hd
    )
    # Gated DeltaNet：in_proj_qkvz (q,k,v,z) + in_proj_ba + depthwise conv1d + gated norm + out_proj。
    kt = nk * kdim
    vt = nv * vdim
    conv_dim = 2 * kt + vt
    linear_attn = linear_layers * (
        d * (2 * kt + 2 * vt) + d * (2 * nv) + conv_dim * ker + vt * d + vdim
    )
    # 每层 MoE：router + 路由专家 + 共享专家 + shared_expert_gate + 2 个 RMSNorm。
    moe_per_layer = d * E + E * 3 * d * ff + 3 * d * fs + d + 2 * d
    moe = L * moe_per_layer
    active_moe_per_layer = d * E + topk * 3 * d * ff + 3 * d * fs + d + 2 * d

    total = embed + full_attn + linear_attn + moe + d
    active = full_attn + linear_attn + L * active_moe_per_layer
    return {
        "total_params": total,
        "active_params": active,
        "total_params_B": round(total / 1e9, 4),
        "active_params_B": round(active / 1e9, 4),
        "weight_4bit_GB": round(total * WEIGHT_BYTES_PER_PARAM / 1e9, 4),
        "full_attention_layers": full_layers,
        "linear_attention_layers": linear_layers,
        "full_attention_params": full_attn,
        "linear_attention_params": linear_attn,
        "moe_params": moe,
        "experts": E,
        "experts_per_tok": topk,
        "layers": L,
        "kv_heads": KV,
        "attention_heads": H,
        "head_dim": hd,
    }


def kv_bytes_per_token(cfg: dict, cache_type: str = KV_CACHE_TYPE) -> int:
    """只统计全注意力层；Gated DeltaNet 层是固定大小的 recurrent state，不随长度增长。

    f16 按每元素 2B 计；q8_0 按 llama.cpp 的 32 元素块（32×int8 + 1×f16 scale = 34B）计。
    """
    full_layers = cfg["num_hidden_layers"] // cfg["full_attention_interval"]
    hd = cfg["head_dim"]
    kv = cfg["num_key_value_heads"]
    if cache_type == "f16":
        return int(full_layers * kv * hd * 2 * 2)
    if cache_type == "q8_0":
        blocks = (hd + 31) // 32
        return int(full_layers * kv * 2 * blocks * 34)
    raise ValueError(f"unsupported cache_type: {cache_type}")


def prefill_flops_estimate(cfg: dict, context_tokens: int = CONTEXT_TOKENS) -> dict:
    """粗略预填充算力：全注意力二次项 + 激活参数线性项（单位 TFLOPs）。"""
    c = count_standard(cfg)
    full_layers = c["full_attention_layers"]
    H = cfg["num_attention_heads"]
    hd = cfg["head_dim"]
    # 每个 query-key 对、每层：QK(hd MAC) + AV(hd MAC) = 2*hd MAC = 4*hd FLOPs / head。
    attn_flops = full_layers * H * 4 * hd * (context_tokens * context_tokens / 2) / 1e12
    active_flops = 2 * c["active_params"] * context_tokens / 1e12
    return {
        "context_tokens": context_tokens,
        "attention_TFLOPs": round(attn_flops, 2),
        "active_param_TFLOPs": round(active_flops, 2),
        "total_TFLOPs": round(attn_flops + active_flops, 2),
    }


def memory_plan(cfg: dict, context_tokens: int = CONTEXT_TOKENS,
                vram_gb: float = VRAM_GB, reserve_vram_gb: float = GPU_RESERVE_GB,
                gpu_weight_gb: float = GPU_WEIGHT_GB, gpu_kv_gb: float = GPU_KV_GB,
                weight_bytes_per_param: float = WEIGHT_BYTES_PER_PARAM,
                gpu_kv_type: str = GPU_KV_CACHE_TYPE,
                ram_kv_type: str = RAM_KV_CACHE_TYPE) -> dict:
    cnt = count_standard(cfg)
    total = cnt["total_params"]
    weight_gb = total * weight_bytes_per_param / 1e9
    gpu_w = min(gpu_weight_gb, weight_gb)
    ram_w = max(0.0, weight_gb - gpu_w)
    bpt = kv_bytes_per_token(cfg, ram_kv_type)
    bpt_gpu = kv_bytes_per_token(cfg, gpu_kv_type)
    bpt_f16 = kv_bytes_per_token(cfg, "f16")
    gpu_free = max(0.0, vram_gb - reserve_vram_gb - gpu_w)
    gpu_kv_cap = min(gpu_kv_gb, gpu_free)
    gpu_kv_tokens = min(context_tokens, int(gpu_kv_cap * 1e9 // max(bpt_gpu, 1)))
    ram_kv_tokens = context_tokens - gpu_kv_tokens
    gpu_kv_used = gpu_kv_tokens * bpt_gpu / 1e9
    ram_kv_used = ram_kv_tokens * bpt / 1e9
    gpu_total = gpu_w + reserve_vram_gb + gpu_kv_used
    ram_ai = ram_w + ram_kv_used
    return {
        "context_tokens": context_tokens,
        "kv_bytes_per_token": bpt,
        "kv_cache_type": f"gpu={gpu_kv_type}/ram={ram_kv_type}",
        "gpu_kv_cache_type": gpu_kv_type,
        "ram_kv_cache_type": ram_kv_type,
        "gpu_kv_bytes_per_token": bpt_gpu,
        "ram_kv_bytes_per_token": bpt,
        "kv_f16_bytes_per_token": bpt_f16,
        "gpu_kv_KB_per_token": round(bpt_gpu / 1024, 2),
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
        "meets_gpu_floor": gpu_total >= GPU_FLOOR_GB - 1e-4,
        "meets_ram_floor": ram_ai >= RAM_FLOOR_GB,
        "ram_extra_GB": round(ram_ai - 10.3109, 4),
        "vram_saved_GB": round(PREV_VRAM_GB - gpu_total, 4),
        "ram_saved_GB": round(PREV_RAM_GB - ram_ai, 4),
    }


def gguf_metadata(cfg: dict) -> dict:
    """生成 qwen3next GGUF 的关键 metadata（供导出器/转换脚本核对）。"""
    return {
        "general.architecture": "qwen3next",
        "general.name": "QW-Super-Golden-AI-Ollama-Qwen3Next-Hybrid",
        "general.file_type": 2,
        "qwen3next.context_length": cfg["max_position_embeddings"],
        "qwen3next.embedding_length": cfg["hidden_size"],
        "qwen3next.block_count": cfg["num_hidden_layers"],
        "qwen3next.feed_forward_length": cfg["intermediate_size"],
        "qwen3next.attention.head_count": cfg["num_attention_heads"],
        "qwen3next.attention.head_count_kv": cfg["num_key_value_heads"],
        "qwen3next.attention.key_length": cfg["head_dim"],
        "qwen3next.attention.value_length": cfg["head_dim"],
        "qwen3next.rope.freq_base": cfg["rope_theta"],
        "qwen3next.rope.dimension_count": int(cfg["head_dim"] * cfg["partial_rotary_factor"]),
        "qwen3next.attention.layer_norm_rms_epsilon": cfg["rms_norm_eps"],
        "qwen3next.expert_count": cfg["num_experts"],
        "qwen3next.expert_used_count": cfg["num_experts_per_tok"],
        "qwen3next.expert_feed_forward_length": cfg["moe_intermediate_size"],
        "qwen3next.expert_shared_feed_forward_length": cfg["shared_expert_intermediate_size"],
        "qwen3next.ssm.conv_kernel": cfg["linear_conv_kernel_dim"],
        "qwen3next.ssm.state_size": cfg["linear_key_head_dim"],
        "qwen3next.ssm.group_count": cfg["linear_num_key_heads"],
        "qwen3next.ssm.time_step_rank": cfg["linear_num_value_heads"],
        "qwen3next.ssm.inner_size": cfg["linear_num_value_heads"] * cfg["linear_value_head_dim"],
        "qwen3next.full_attention_interval": cfg["full_attention_interval"],
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": "qwen2",
        "tokenizer.ggml.bos_token_id": 151643,
        "tokenizer.ggml.eos_token_id": 151645,
    }


def runtime_env() -> dict:
    """本地 Windows 跑 Ollama 的推荐环境变量（不改模型结构）。"""
    return {
        "OLLAMA_FLASH_ATTENTION": "1",
        "OLLAMA_KV_CACHE_TYPE": KV_CACHE_TYPE,
        "OLLAMA_CONTEXT_LENGTH": str(CONTEXT_TOKENS),
        "OLLAMA_NUM_PARALLEL": "1",
        "OLLAMA_MAX_LOADED_MODELS": "1",
        "OLLAMA_KEEP_ALIVE": KEEP_ALIVE,
        "OLLAMA_GPU_OVERHEAD": str(int(GPU_RESERVE_GB * 1e9)),  # 700,000,000B = 0.70GB 预留
        "OLLAMA_IGPU_ENABLE": "0",  # 只走 RTX 4060，不把层拆给集显
        "OLLAMA_GPU_KV_CACHE_TYPE": GPU_KV_CACHE_TYPE,  # 混合KV补丁读取：GPU q8_0 / CPU f16
        "CUDA_MODULE_LOADING": "LAZY",  # 缩短启动/预热；预热后内核驻留，不改稳态显存
    }


def performance_plan() -> dict:
    """同资源下的性能/成本优化清单（不改模型、不改显存/内存预算）。"""
    return {
        "same_vram_budget_GB": VRAM_GB,
        "same_ram_ai_GB": 10.234,
        "model_resident": KEEP_ALIVE,
        "prefix_kv_reuse": True,
        "num_parallel": 1,
        "flash_attention": True,
        "num_batch": 256,
        "thread_policy": "physical_cores",
        "reload_each_request": False,
        "vram_overhead_bytes": int(GPU_RESERVE_GB * 1e9),
        "gpu_kv_cache_type": GPU_KV_CACHE_TYPE,
        "ram_kv_cache_type": RAM_KV_CACHE_TYPE,
        "mixed_kv_runtime_patch_required": True,
        "igpu_disabled": True,
        "warmup_after_deploy": True,
        "high_priority_after_warmup": True,
        "physical_core_affinity": True,
        "high_performance_power_plan_switch": True,
        "cuda_module_loading_lazy": True,
        "benchmark_median_rounds": 3,
        "auto_apply_best_num_gpu": True,
        "fused_rms_norm": True,
        "num_gpu_auto_tune_script": "tune_ollama_windows.ps1",
        "benchmark_script": "bench_ollama_windows.ps1",
    }


def modelfile(cfg: dict, gguf_name: str = "qw-hybrid-4060-ollama.gguf", num_thread: int = 0) -> str:
    """Ollama Modelfile；num_gpu 为起始值，需按 ollama ps 实测调到显存预算 7.89GB。"""
    lines = [
        f"FROM ./{gguf_name}",
        f"PARAMETER num_ctx {CONTEXT_TOKENS}",
        "PARAMETER num_gpu 16",
        "PARAMETER num_batch 256",
        "PARAMETER num_predict 4096",
        "PARAMETER temperature 0.6",
    ]
    if num_thread > 0:
        lines.append(f"PARAMETER num_thread {num_thread}")
    lines.append('SYSTEM """你是 QW超级黄金AI（QW-Super-Golden-AI），本地 4060 混合部署版。"""')
    return "\n".join(lines)


def report(cfg: dict) -> dict:
    return {
        "config": cfg,
        "count": count_standard(cfg),
        "memory": memory_plan(cfg),
        "prefill_152k": prefill_flops_estimate(cfg, PREFILL_REF_TOKENS),
        "runtime_env": runtime_env(),
        "performance": performance_plan(),
        "gguf_metadata": gguf_metadata(cfg),
    }


def main():
    ap = argparse.ArgumentParser(description="QW 混合版 -> Ollama Qwen3-Next 混合结构与预算")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--write-modelfile", default="", help="写出 Modelfile 路径")
    ap.add_argument("--num-threads", type=int, default=0, help="绑定 CPU 物理核心数；0 表示交给 Ollama 自动")
    args = ap.parse_args()
    cfg = load_config(args.config)
    r = report(cfg)
    if args.write_modelfile:
        Path(args.write_modelfile).write_text(modelfile(cfg, num_thread=args.num_threads), encoding="utf-8")
    if args.json:
        print(json.dumps(r, ensure_ascii=False, indent=2))
        return
    c = r["count"]; m = r["memory"]; p = r["prefill_152k"]
    print(f"标准混合架构：qwen3next（{c['full_attention_layers']} 层 Gated Attention + "
          f"{c['linear_attention_layers']} 层 Gated DeltaNet，MoE {c['experts']} 专家 top-{c['experts_per_tok']}）")
    print(f"总参数：{c['total_params_B']:.4f}B；每 token 激活：{c['active_params_B']:.4f}B；"
          f"4bit 权重（含 scale）：{c['weight_4bit_GB']:.3f}GB")
    print(f"KV：{m['kv_KB_per_token']:.2f}KB/token（{m['kv_cache_type']}，f16 为 {m['kv_f16_bytes_per_token']/1024:.0f}KB）；"
          f"上下文：{m['context_tokens']} tokens；152K 预填充约 {p['total_TFLOPs']:.1f} TFLOP")
    print(f"RTX 4060 显存：{m['gpu_weight_GB']:.3f} 权重 + {m['reserve_vram_GB']:.1f} 预留 + "
          f"{m['gpu_kv_GB']:.2f}GB KV（{m['gpu_kv_tokens']} tokens） = {m['gpu_total_GB']:.3f}GB；"
          f"预算 {VRAM_GB:.2f}GB；较 7.89GB 预算省 {m['vram_saved_GB']:.3f}GB，内存 {m['ram_ai_total_GB']:.4f}GB")
    print(f"AI 自身内存：{m['ram_weight_GB']:.3f} 权重 + {m['ram_kv_GB']:.3f}GB KV（{m['ram_kv_tokens']} tokens）"
          f" = {m['ram_ai_total_GB']:.4f}GB（较上一版省 {m['ram_saved_GB']:.4f}GB）")
    print(f"下限检查：显存≥{GPU_FLOOR_GB}GB={m['meets_gpu_floor']}；"
          f"AI内存≥{RAM_FLOOR_GB}GB={m['meets_ram_floor']}；显存≤{VRAM_GB}GB={m['fits_vram']}")


if __name__ == "__main__":
    main()