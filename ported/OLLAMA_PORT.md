# QW 混合版 → Ollama Qwen3-Next 混合结构（4060 本地部署）

目标：**总参数 14.789B、每 token 激活 1.234B、4bit 权重 8.319GB、KV 49KB/token、显存预算 7.89GB、AI 自身内存 ≥10.234GB、上下文 175,417 tokens**，结构保持 `qwen3next` 的 21 层 Gated DeltaNet + 7 层 Gated Attention 混合（3:1）。

> 当前仓库仍没有训练权重；本方案完成结构、预算、GGUF 元数据和本地 Ollama 运行配置，要真的对话仍需导出标准结构中权重的 GGUF。

## 1. 结构映射

`qwen3next` 官方结构是 `3 × (Gated DeltaNet → MoE) + 1 × (Gated Attention → MoE)` 交替；28 层正好 **21 层 Gated DeltaNet + 7 层 Gated Attention**。

| 项目 | 原 QW 混合版 | Ollama Qwen3-Next 混合版（当前） |
|---|---|---|
| 架构 | 7 MLA + 14 DeltaNet + 7 Mamba-2 | `qwen3next`：21 GDN + 7 Gated Attention + MoE |
| 总参数 | 14.7717B | **14.7892B（按 14.789B 计）** |
| 每 token 激活 | 1.1530B | **1.2342B（按 1.234B 计）** |
| 4bit 权重（含 scale） | 8.3091GB | **8.3189GB（约 8.319GB）** |
| 全注意力层 | 7 层 MLA（16 头 / 128+128） | **7 层 Gated Attention（8 头 / 8 KV 头 / head_dim 224）** |
| 线性注意力层 | 21 层 DeltaNet/Mamba-2 | **21 层 Gated DeltaNet（16 KQ 头 / 32 V 头 / dim 128）** |
| KV（FP16 expanded） | 56KB/token | **49KB/token**（7×8×224×K/V×2B） |
| MoE | 160 专家 top-4 + 共享 | **319 专家 top-6 + 共享专家 752**，专家中间维度 242 |
| 上下文 | 152,152 tokens | **175,417 tokens** |
| 显存预算 | 原 7.60GB | **7.89GB**：4.80GB 权重 + 1.0806GB 预留 + 2.0094GB 显存 KV = **7.89GB** |
| GPU / RAM KV tokens | 34,877 / 117,275 | **40,047 / 135,370** |
| AI 自身内存 | 3.509GB + 6.725GB = 10.234GB | **3.5189GB + 6.7923GB = 10.3112GB** |

## 2. 152K 预填充算力（目标 ≤1023 TFLOP，追平原版约 1015）

| 项目 | 原混合版（估算） | 上一版 28 层全注意力 | 当前 Qwen3-Next 混合版 |
|---|---:|---:|---:|
| 152K 全注意力二次项 | 约 663.8 TFLOP | 约 2660 TFLOP | **约 580.8 TFLOP** |
| 152K 激活参数线性项（1.234B 激活） | 约 351.0 TFLOP | 约 356 TFLOP | **约 375.6 TFLOP** |
| 152K 预填充合计 | 约 1014.8 TFLOP | 约 3016 TFLOP（约 3 倍） | **约 956.4 TFLOP（低于 1023，也低于原版）** |

- 7 层全注意力、每层 `8 头 × head_dim 224`，单 token KV 从 56KB 降到 49KB；上下文从 153,490 升到 175,417，总 KV 内存仍约 8.802GB，显存/内存占用不变。
- 21 层 Gated DeltaNet 是线性复杂度，152K 预填充不会平方爆炸。
- 通过 MoE 重排（319 专家 top-6、专家中间维度 242、共享专家 752）把总参数与每 token 激活重新对齐到 14.789B / 1.234B，没有靠降低激活参数换算力。

## 3. Ollama 运行时优化（本地 Windows）

| 优化项 | 作用 |
|---|---|
| llama.cpp `qwen3next` 原生混合内核 | Gated DeltaNet 线性层 + Gated Attention 全注意力层由 C++ 实现 |
| Flash Attention / fused kernels | 长上下文全注意力中间显存更小、更快 |
| 4bit GGUF（Q4_K_M / Q4_0） | 权重 8.319GB，走优化量化内核 |
| GDN recurrent state 固定大小 | 21 个线性层不随上下文增长 KV，仅 7 层全注意力 KV=49KB/token |
| CPU+GPU 分层卸载 | GPU 4.80GB 权重 + 2.0094GB KV（40,047 tokens），其余在内存 |
| KV cache f16 / 单并发 / 单模型常驻 | 与预算一致，不额外膨胀 |

结构能力方面：`qwen3next` 原生支持 MTP 投机解码，但本配置默认只计文本主干预算；原 Engram 查表和视觉/音频编码器不在 GGUF 内，需要时外置。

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

- 目标显存总预算 **7.89GB**（不超过 8GB）；`ollama ps` 实测高于 7.89GB 就调小 `num_gpu`，低于 6.789GB 就调大。
- AI 自身内存 **≥10.234GB**（当前规划 10.3112GB）。
- 环境变量：`OLLAMA_MODELS=D:\ollama-models`、`OLLAMA_FLASH_ATTENTION=1`、`OLLAMA_KV_CACHE_TYPE=f16`、`OLLAMA_CONTEXT_LENGTH=175417`、`OLLAMA_NUM_PARALLEL=1`、`OLLAMA_MAX_LOADED_MODELS=1`。

## 5. 结论

- 总参数约 **14.789B**、激活约 **1.234B**、4bit 权重约 **8.319GB**、KV **49KB/token**。
- 显存预算仍 **7.89GB**，AI 自身内存约 **10.311GB**，上下文升到 **175,417 tokens**，总 KV 内存约 **8.802GB**。
- 152K 预填充约 **956 TFLOP**，低于 **1023 TFLOP** 目标，也低于原混合版约 **1015 TFLOP**，差距已追平并反超；比 28 层全注意力版本的约 3016 TFLOP 低约 68%。
- 实际智能能力仍需训练/导出权重后实测。