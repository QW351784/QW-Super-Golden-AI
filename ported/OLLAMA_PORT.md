# QW 混合版 → Ollama Qwen3-Next 混合结构（4060 本地部署）

目标：**功能与模型规格不变，尽量降低显存和内存占用**——总参数 14.789B、每 token 激活 1.234B、4bit 权重 8.319GB、原始 f16 KV 56KB/token、上下文 170,929 tokens、152K 预填充约 1039 TFLOP 全部保持不变；只把运行时的 KV cache 改为 **q8_0**（29.75KB/token），显存预算从 7.89GB 降到 **6.789GB（省 1.101GB）**，AI 自身内存从 11.3109GB 降到 **7.5367GB（省 3.774GB）**。结构保持 `qwen3next` 的 21 层 Gated DeltaNet + 7 层 Gated Attention 混合（3:1）。

> 当前仓库仍没有训练权重；本方案完成结构、预算、GGUF 元数据和本地 Ollama 运行配置，要真的对话仍需导出标准结构中权重的 GGUF。q8_0 只量化 KV cache，不修改权重、参数或上下文；Ollama 官方说明 q8_0 精度损失很小、通常无明显影响。

## 1. 结构映射

`qwen3next` 官方结构是 `3 × (Gated DeltaNet → MoE) + 1 × (Gated Attention → MoE)` 交替；28 层正好 **21 层 Gated DeltaNet + 7 层 Gated Attention**。

| 项目 | 原 QW 混合版 | 当前 Ollama 版（降占用后） | 对比 |
|---|---|---:|---|
| 架构 | 7 MLA + 14 DeltaNet + 7 Mamba-2 | `qwen3next`：21 GDN + 7 Gated Attention + MoE | 标准混合 |
| 总参数 | 14.7717B | **14.7885B（按 14.789B 计）** | 超越 |
| 每 token 激活 | 1.1530B | **1.2338B（按 1.234B 计）** | 超越 |
| 4bit 权重（含 scale） | 8.3091GB | **8.3185GB（约 8.319GB）** | 超越 |
| 全注意力层 | 7 层 MLA（16 头 / 128+128） | **7 层 Gated Attention（8 头 / 8 KV 头 / head_dim 256）** | 追平 |
| 线性注意力层 | 21 层 DeltaNet/Mamba-2 | **21 层 Gated DeltaNet（16 KQ 头 / 32 V 头 / dim 128）** | 追平 |
| 原始 f16 KV | 56KB/token | **56KB/token**（7×8×256×K/V×2B） | 追平 |
| 运行 KV（q8_0） | 原未量化 | **29.75KB/token**（30,464B，约 53.1%） | 省约 46.9% |
| MoE | 160 专家 top-4 + 共享 | **269 专家 top-6 + 共享专家 384**，专家中间维度 288 | 超越 |
| 上下文 | 152,152 tokens | **170,929 tokens** | 超越（+18,777） |
| 显存预算 | 原 7.60GB | **6.789GB**：4.80GB 权重 + 0.8GB 预留 + 1.189GB 显存 KV = **6.789GB** | 省 1.101GB |
| GPU / RAM KV tokens | 34,877 / 117,275 | **39,029 / 131,900** | — |
| AI 自身内存 | 3.509GB + 6.725GB = 10.234GB | **3.5185GB + 4.0182GB = 7.5367GB** | 省 3.774GB |

## 2. 152K 预填充算力（与上一版一致）

| 项目 | 原混合版（估算） | 上一版 28 层全注意力 | 当前 Qwen3-Next 混合版 |
|---|---:|---:|---:|
| 152K 全注意力二次项 | 约 663.8 TFLOP | 约 2660 TFLOP | **约 663.8 TFLOP** |
| 152K 激活参数线性项（1.234B 激活） | 约 351.0 TFLOP | 约 356 TFLOP | **约 375.5 TFLOP** |
| 152K 预填充合计 | 约 1014.6 TFLOP | 约 3016 TFLOP（约 3 倍） | **约 1039.2 TFLOP（高于 1023，也高于原版约 1015）** |

- KV 从 f16 换成 q8_0 只改变缓存存储精度与带宽，不改变矩阵乘法的理论 FLOPs，因此预填充算力数字保持 1039.2 TFLOP。
- KV 带宽约降 46.9%，长上下文反而更省显存/内存。
- 21 层 Gated DeltaNet 是线性复杂度，152K 预填充不会平方爆炸。

## 3. Ollama 运行时优化（本地 Windows）

| 优化项 | 作用 |
|---|---|
| llama.cpp `qwen3next` 原生混合内核 | Gated DeltaNet 线性层 + Gated Attention 全注意力层由 C++ 实现 |
| Flash Attention / fused kernels | 长上下文全注意力中间显存更小、更快；q8_0 KV 需要开启 Flash Attention |
| 4bit GGUF（Q4_K_M / Q4_0） | 权重 8.319GB，走优化量化内核 |
| GDN recurrent state 固定大小 | 21 个线性层不随上下文增长 KV，仅 7 层全注意力 KV=29.75KB/token（q8_0） |
| KV cache q8_0 | KV 内存约减半：显存省 1.101GB、AI 内存省 3.774GB；权重/参数/上下文不变 |
| CPU+GPU 分层卸载 | GPU 4.80GB 权重 + 1.189GB KV（39,029 tokens），其余在内存 |
| 单并发 / 单模型常驻 | `OLLAMA_NUM_PARALLEL=1`、`OLLAMA_MAX_LOADED_MODELS=1`，避免重复分配 |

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

- 目标显存总预算 **6.789GB**（比上一版 7.89GB 省 1.101GB，且仍高于旧下限 6.789GB）；`ollama ps` 实测高于 6.789GB 就调小 `num_gpu`。
- AI 自身内存规划约 **7.5367GB**（比上一版 11.3109GB 省 3.774GB）。
- 环境变量：`OLLAMA_MODELS=D:\ollama-models`、`OLLAMA_FLASH_ATTENTION=1`、`OLLAMA_KV_CACHE_TYPE=q8_0`、`OLLAMA_CONTEXT_LENGTH=170929`、`OLLAMA_NUM_PARALLEL=1`、`OLLAMA_MAX_LOADED_MODELS=1`。
- 如果实测发现 q8_0 对任务质量有可见影响，把 `OLLAMA_KV_CACHE_TYPE` 改回 `f16` 即可恢复原精度，但显存/内存会回到 7.89GB / 11.3109GB。

## 5. 结论

- 模型功能不变：**14.789B 总参 / 1.234B 激活 / 8.319GB 4bit 权重 / 7 层全注意力 / 170,929 上下文 / 152K 预填充 1039.2 TFLOP** 全部保留。
- 显存预算 **7.89 → 6.789GB**，省 **1.101GB**；AI 内存 **11.3109 → 7.5367GB**，省 **3.774GB**。
- 代价仅是 KV cache 由 f16 改为 q8_0（精度损失很小）；不改变权重、参数或上下文。