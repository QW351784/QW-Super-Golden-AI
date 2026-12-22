# QW 混合版 → Ollama Qwen3-Next 混合结构（4060 本地部署）

目标：**把内存 KV 移到物理显存，内存精确降到 10.234GB 且不再往下**——总参数 14.789B、每 token 激活 1.234B、4bit 权重 8.319GB、f16 KV 56KB/token、上下文 170,929 tokens、152K 预填充约 1039 TFLOP 全部不变；不改 `num_batch`（256）、不改模型对象。RTX 4060 物理显存是 **8GiB = 8.589934592GB**，保留 0.70363GB 系统/工作区余量后，GPU AI 用 7.8863GB（4.80GB 权重 + 3.0863GB KV / 53,820 tokens），RAM KV 117,109 tokens = 6.7154GB，AI 自身内存 **10.2340GB**。结构保持 `qwen3next` 的 21 层 Gated DeltaNet + 7 层 Gated Attention 混合（3:1）。

> 硬账：权重 8.3185GB + f16 KV 9.8017GB = **18.1202GB**；GPU AI 7.8863GB + RAM AI 10.2340GB = 18.1203GB。只把约 0.6963GB RAM KV 挪到物理显存，其他一律不动。

## 1. 结构映射

`qwen3next` 官方结构是 `3 × (Gated DeltaNet → MoE) + 1 × (Gated Attention → MoE)` 交替；28 层正好 **21 层 Gated DeltaNet + 7 层 Gated Attention**。

| 项目 | 原 QW 混合版 | 当前 Ollama 版 | 对比 |
|---|---|---:|---|
| 架构 | 7 MLA + 14 DeltaNet + 7 Mamba-2 | `qwen3next`：21 GDN + 7 Gated Attention + MoE | 标准混合 |
| 总参数 | 14.7717B | **14.7885B（按 14.789B 计）** | 超越 |
| 每 token 激活 | 1.1530B | **1.2338B（按 1.234B 计）** | 超越 |
| 4bit 权重（含 scale） | 8.3091GB | **8.3185GB（约 8.319GB）** | 超越 |
| 全注意力层 | 7 层 MLA（16 头 / 128+128） | **7 层 Gated Attention（8 头 / 8 KV 头 / head_dim 256）** | 追平 |
| 线性注意力层 | 21 层 DeltaNet/Mamba-2 | **21 层 Gated DeltaNet（16 KQ 头 / 32 V 头 / dim 128）** | 追平 |
| KV | 56KB/token（f16） | **56KB/token（f16，不变）** | 追平 |
| MoE | 160 专家 top-4 + 共享 | **269 专家 top-6 + 共享专家 384**，专家中间维度 288 | 超越 |
| 上下文 | 152,152 tokens | **170,929 tokens（不变）** | 超越 |
| 显存预算 | 7.89GB | **物理 8GiB = 8.5899GB**：4.80GB 权重 + 0.70363GB 预留 + 3.0863GB KV | 用满物理显存 |
| GPU / RAM KV tokens | 34,877 / 117,275 | **53,820 / 117,109** | GPU 多放 18,943 tokens |
| AI 自身内存 | 3.509GB + 6.725GB = 10.234GB | **3.5185GB + 6.7154GB = 10.2340GB** | 精确触底 |

## 2. 本次“内存移到 GPU”改动

| 优化项 | 改前 | 改后 | 效果 |
|---|---:|---:|---:|
| 显存总预算 | 7.89GB | **8.5899GB（物理 8GiB）** | 用上此前空着的物理显存 |
| 系统预留+临时工作区 | 0.70GB | **0.70363GB** | 留够约 0.70GB 安全余量 |
| `num_batch` | 256 | **256（不变）** | 不改批大小 |
| GPU KV 容量 | 2.39GB / 41,678 tokens | **3.0863GB / 53,820 tokens** | 多放 12,142 tokens KV |
| RAM KV | 7.4118GB / 129,251 tokens | **6.7154GB / 117,109 tokens** | 少占 0.6963GB |
| AI 自身内存 | 10.9303GB | **10.2340GB** | 精确 10.234GB，不再往下 |
| 权重 / KV / 上下文 / 预填充 | — | **全部不变** | — |

- 不量化 KV、不改权重、不改上下文；f16 KV 仍是 56KB/token。
- 显存口径：`8GiB = 8 × 1024³ B = 8.589934592GB`；Ollama 预留 `703630000B`。
- `RAM_AI = 3.5185 + 6.7154 = 10.2340GB`，满足 `≥10.234GB` 下限。

## 3. 152K 预填充算力（不变）

| 项目 | 当前值 |
|---|---:|
| 152K 全注意力二次项 | **约 663.8 TFLOP** |
| 152K 激活参数线性项（1.234B 激活） | **约 375.5 TFLOP** |
| 152K 预填充合计 | **约 1039.2 TFLOP（高于 1023，也高于原版约 1015）** |

## 4. 本地 Windows 部署步骤

前提：已导出 `qw-hybrid-4060-ollama.gguf`（`qwen3next` 标准 GGUF）。

```powershell
# 1) 核对参数、KV、显存/内存与 152K 预填充估算
python .\ollama_port.py --config .\config_ollama_4060.json

# 2) 设置模型目录到 D 盘并创建 Ollama 模型
.\deploy_ollama_windows.ps1 -Gguf .\qw-hybrid-4060-ollama.gguf

# 3) 看实际显存/内存，调整 Modelfile 的 num_gpu
ollama ps
ollama run qw-hybrid-4060-ollama
```

- 显存物理预算 **8.5899GB（8GiB）**，预留 **0.70363GB**；`ollama ps` 超过物理显存就调小 `num_gpu`。
- AI 自身内存规划 **10.2340GB**。
- 环境变量：`OLLAMA_MODELS=D:\ollama-models`、`OLLAMA_FLASH_ATTENTION=1`、`OLLAMA_KV_CACHE_TYPE=f16`、`OLLAMA_CONTEXT_LENGTH=170929`、`OLLAMA_NUM_PARALLEL=1`、`OLLAMA_MAX_LOADED_MODELS=1`、`OLLAMA_KEEP_ALIVE=30m`、`OLLAMA_GPU_OVERHEAD=703630000`、`OLLAMA_IGPU_ENABLE=0`。
- `num_thread` 自动设为 CPU 物理核心数；`num_batch` 保持 256。

## 5. 结论

- 模型规格不变：**14.789B 总参 / 1.234B 激活 / 8.319GB 4bit 权重 / f16 KV 56KB / 170,929 上下文 / 152K 预填充 1039.2 TFLOP**。
- 显存用满 **物理 8GiB**，把 0.6963GB RAM KV 移到显存，AI 内存精确 **10.2340GB**，不低于 10.234GB，也不动其他任何对象。
- 这就是不动权重/KV/上下文/批大小时的内存下限。

## 6. 同资源性能与推理成本优化

不改权重、KV、上下文和预填充算力，只在同样的物理 **8GiB 显存 + 10.2340GB AI 内存**内做运行时优化：

| 优化 | 做法 | 作用 | 是否增加峰值资源 |
|---|---|---|---:|
| 模型常驻 | `OLLAMA_KEEP_ALIVE=30m` | 30 分钟内不重复加载权重，重复请求直接复用内存中的模型 | 否（沿用已分配空间） |
| 前缀 KV 复用 | 模型常驻 + 固定 `SYSTEM` 前缀 | 相同系统提示/工具定义/对话前缀不再重算 | 否 |
| 物理核心绑定 | `num_thread=CPU 物理核心数` | CPU 侧权重与 RAM KV 避免超线程争抢 | 否 |
| 单并发、FlashAttention | `OLLAMA_NUM_PARALLEL=1`、`OLLAMA_FLASH_ATTENTION=1` | 不复制 KV cache，减少注意力临时缓冲 | 否 |
| 性能/成本基准 | `bench_ollama_windows.ps1` | 实测冷加载、暖 decode tok/s、每 1K 输出秒数、重复前缀加速比、显存增量 | 否 |

```powershell
.\bench_ollama_windows.ps1 -ModelName qw-hybrid-4060-ollama
```

输出 `ollama_perf_report.json`，核心看：`warm_decode.decode_tok_s`、`warm_decode.sec_per_1k_output`、`prefix_prefill_speedup`、`gpu_memory.within_budget`。

> 说明：模型结构、170,929 上下文与 f16 KV 均未变；降低的是“重复加载 + 重复前缀重算 + 线程争抢”的推理成本。

## 7. 显存硬边界 + 自动层分配

- `OLLAMA_GPU_OVERHEAD=703630000`：让 Ollama 给 GPU 固定留 0.70363GB，物理 8GiB 中可用约 7.8863GB 给权重+KV。
- `OLLAMA_IGPU_ENABLE=0`：只用 RTX 4060，不把层/上下文拆到集显。
- `tune_ollama_windows.ps1`：在物理显存内校验 GPU 增量 7.85–8.58GB，测暖机 decode tok/s，选出更快且不越界的 `num_gpu`；只改层放置，不改模型/上下文/KV/批大小。

```powershell
.\tune_ollama_windows.ps1 -ModelName qw-hybrid-4060-ollama
```

跑完后按输出的最佳 `num_gpu` 修改 `Modelfile.ollama` 并重新 `ollama create`。