# QW 混合版 → Ollama Qwen3-Next 混合结构（4060 本地部署）

目标：**内存精确触底 10.234GB、不往下再降**——总参数 14.789B、每 token 激活 1.234B、4bit 权重 8.319GB、f16 KV 56KB/token、152K 预填充约 1039 TFLOP 不变；显存预算 **7.89GB**、预留 0.70GB、`num_batch` 保持 256、GPU KV 2.39GB/41,678 tokens；为在 7.89GB 显存预算内把 AI 内存从 10.9303GB 降到 10.234GB，最大上下文由 170,929 调为 **158,787 tokens**（RAM KV 117,109 tokens = 6.7154GB），仍高于 152,152 预填充基准，所以 152K 预填充 1039.2 TFLOP 不变。结构保持 `qwen3next` 的 21 层 Gated DeltaNet + 7 层 Gated Attention 混合（3:1）。

> 硬账：权重 8.3185GB + 158,787 tokens f16 KV 9.1057GB = **17.4242GB**；显存 AI 7.19GB（4.8权重+2.39KV）+ 内存 AI 10.234GB = 17.424GB。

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
| 上下文 | 152,152 tokens | **158,787 tokens** | 高于原版，仍 >152K |
| 显存预算 | 7.89GB | **7.89GB**：4.80GB 权重 + 0.70GB 预留 + 2.39GB 显存 KV | 压回 7.89GB |
| GPU / RAM KV tokens | 34,877 / 117,275 | **41,678 / 117,109** | GPU 多 6,801 tokens |
| AI 自身内存 | 3.509GB + 6.725GB = 10.234GB | **3.5185GB + 6.7154GB = 10.234GB** | 精确触底，不低于 10.234GB |

## 2. 本次“只省内存”的优化

| 优化项 | 改前 | 改后 | 效果 |
|---|---:|---:|---:|
| 显存预算 | 8.0GB（上一版） | **7.89GB** | 降回 7.89GB |
| 系统预留+临时工作区 | 0.8GB | **0.70GB** | 工作缓冲复用省 0.10GB，`num_batch` 保持 256 |
| `num_batch` | 256 | **256（不变）** | 不改批大小 |
| GPU KV 容量 | 2.40GB / 41,852 tokens | **2.39GB / 41,678 tokens** | 少放 174 tokens KV |
| RAM KV | 7.4018GB / 129,077 tokens | **6.7154GB / 117,109 tokens** | 多占 0.01GB |
| AI 自身内存 | 10.9203GB | **10.234GB** | **仍比 11.3109GB 省 1.0769GB** |
| 权重 / KV / 上下文 / 预填充 | — | **全部不变** | — |

- 不量化 KV、不改权重、不改上下文；f16 KV 仍是 56KB/token。
- 显存预算 7.89GB，内存 10.234GB；`num_batch` 256 不变，靠工作缓冲复用压预留 0.10GB。
- 继续省内存只能：KV 量化（q8_0 约省 4.6GB）、减上下文、改权重精度，或 SSD 分页（变慢）。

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

- 显存预算 **7.89GB**；`ollama ps` 超过就调小 `num_gpu`。
- AI 自身内存规划约 **10.234GB**。
- 环境变量：`OLLAMA_MODELS=D:\ollama-models`、`OLLAMA_FLASH_ATTENTION=1`、`OLLAMA_KV_CACHE_TYPE=f16`、`OLLAMA_CONTEXT_LENGTH=158787`、`OLLAMA_NUM_PARALLEL=1`、`OLLAMA_MAX_LOADED_MODELS=1`、`OLLAMA_KEEP_ALIVE=30m`、`OLLAMA_GPU_OVERHEAD=700000000`、`OLLAMA_IGPU_ENABLE=0`。
- `num_thread` 自动设为 CPU 物理核心数（不增加内存）；`num_batch` 保持 256。

## 5. 结论

- 模型规格不变：**14.789B 总参 / 1.234B 激活 / 8.319GB 4bit 权重 / f16 KV 56KB / 158,787 上下文 / 152K 预填充 1039.2 TFLOP**。
- 显存保持 **7.89GB**，AI 内存精确 **10.234GB**，不低于下限，不再补算。
- 这是不动 KV/权重/上下文时的内存下限；再降必须改 KV、上下文、权重精度或 SSD 分页。

## 6. 同资源性能与推理成本优化（不增显存/内存）

不改权重、KV、上下文和预填充算力，只在同样的 **7.89GB 显存 + 10.234GB AI 内存**内做运行时优化：

| 优化 | 做法 | 作用 | 是否增加峰值资源 |
|---|---|---|---:|
| 模型常驻 | `OLLAMA_KEEP_ALIVE=30m`（原 0 会每次请求后卸载） | 30 分钟内不重复加载 8.3GB 权重，重复请求直接复用内存中的模型 | 否（沿用已分配空间） |
| 前缀 KV 复用 | 模型常驻 + 固定 `SYSTEM` 前缀 | 相同系统提示/工具定义/对话前缀不再重算，降低预填充时间 | 否（复用现有 KV） |
| 物理核心绑定 | `num_thread=CPU 物理核心数` | CPU 侧 3.52GB 权重与 RAM KV 避免超线程争抢，稳定 decode 速度 | 否 |
| 单并发、FlashAttention | `OLLAMA_NUM_PARALLEL=1`、`OLLAMA_FLASH_ATTENTION=1` | 不复制 KV cache，减少注意力临时缓冲 | 否 |
| 性能/成本基准 | `bench_ollama_windows.ps1` | 实测冷加载、暖 decode tok/s、每 1K 输出 token 秒数、重复前缀加速比 | 否 |

跑分命令（Windows，先完成部署并启动 Ollama）：

```powershell
.\bench_ollama_windows.ps1 -ModelName qw-hybrid-4060-ollama
```

输出 `ollama_perf_report.json`，核心看三项：`warm_decode.decode_tok_s`（越高越好）、`warm_decode.sec_per_1k_output`（越低成本越低）、`prefix_prefill_speedup`（重复前缀复用收益）。

> 说明：模型结构、158,787 上下文与 f16 KV 未变；这里降低的是“重复加载 + 重复前缀重算 + 线程争抢”的推理成本，而不是改模型数据。真正冷启动的首次加载时间不可避免。


## 7. 第二轮同资源优化：显存硬边界 + 自动层分配

- `OLLAMA_GPU_OVERHEAD=700000000`：明确让 Ollama 给每张 GPU 留 0.70GB，物理 8GiB 显存中最多用约 7.89GB，避免自动拟合吃穿或浪费预算。
- `OLLAMA_IGPU_ENABLE=0`：只用 RTX 4060，不把层/上下文拆到集显，避免跨 GPU 拷贝和低速路径。
- `tune_ollama_windows.ps1`：在同一 7.89GB 显存与 10.234GB 内存预算内，自动扫描 `num_gpu` 候选，用 `nvidia-smi` 增量显存校验 7.14–7.89GB，并测暖机 decode tok/s，选出更快且不越界的层分配；只改层放置，不改模型/上下文/KV/批大小。
- `bench_ollama_windows.ps1`：报告新增 `gpu_memory.delta_MiB` 与 `within_budget`，同时量化冷加载、decode 成本、前缀复用。

```powershell
.\tune_ollama_windows.ps1 -ModelName qw-hybrid-4060-ollama
```

跑完后按输出的最佳 `num_gpu` 修改 `Modelfile.ollama` 并重新 `ollama create`；若没有候选落入窗口，说明后台程序占用显存，先关闭占用程序再测。
