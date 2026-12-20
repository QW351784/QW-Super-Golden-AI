# QW 混合版 → Ollama Qwen3-Next 混合结构（4060 本地部署）

目标：在 **7.60GB 显存 / 10.234GB AI 内存 / 152,152 tokens 上下文** 不变的前提下，把 QW 混合版映射成 Ollama/llama.cpp 原生支持的 `qwen3next` 混合结构，**同时补回长上下文预填充能力**。

> 当前仓库仍没有训练权重。这份方案完成的是结构、预算、GGUF 元数据和本地 Ollama 运行配置；要真的对话仍需导出标准结构的 GGUF 权重。

## 1. 结构映射（3:1 线性注意力 + 全注意力混合）

`qwen3next` 官方结构是 `3 × (Gated DeltaNet → MoE) + 1 × (Gated Attention → MoE)` 交替；28 层正好得到 **21 层 Gated DeltaNet + 7 层 Gated Attention**，与原 QW 混合版的 14 DeltaNet + 7 Mamba-2 + 7 MLA 等价于“21 层线性 + 7 层全注意力”。

| 项目 | 原 QW 混合版 | Ollama Qwen3-Next 混合版 |
|---|---|---|
| 架构 | 7 MLA + 14 DeltaNet + 7 Mamba-2，Engram/MTP/视觉/音频 | `qwen3next`：21 GDN + 7 Gated Attention + MoE，14.77B 文本主干 |
| 总参数 | 14.7717B | **14.7738B**（+0.014%） |
| 每 token 激活 | 1.1530B | **1.1695B**（+1.43%，不降） |
| 4bit 权重（含 scale） | 8.3091GB | **8.3102GB** |
| 全注意力层 | 7 层 MLA（16 头 / 128+128） | **7 层 Gated Attention（8 头 / 8 KV 头 / head_dim 256）** |
| 线性注意力层 | 21 层 DeltaNet/Mamba-2 | **21 层 Gated DeltaNet（8 KQ 头 / 16 V 头 / dim 128）** |
| KV（FP16 expanded） | 56KB/token | **56KB/token**（7×8×256×K/V×2B） |
| MoE | 160 专家 top-4 + 共享 | **138 专家 top-6 + 共享专家 384**，专家中间维度 576 |
| 上下文 | 152,152 tokens | **152,152 tokens** |
| GPU 权重 / 预留 / 显存 KV | 4.80 / 0.8 / 2.00GB → 7.60GB | **4.801 / 0.8 / 2.00GB → 7.60GB** |
| AI 自身内存 | 3.509GB + 6.725GB = 10.234GB | **3.509GB + 6.725GB = 10.234GB** |

## 2. 长上下文预填充差距怎么填平

上一版 `qwen2moe` 是 28 层全注意力，152K 预填充理论算力约 3010 TFLOP，是原混合版约 1015 TFLOP 的 3 倍。改为 `qwen3next` 后：

| 项目 | 原混合版（估算） | 上一版 `qwen2moe` | 新 `qwen3next` |
|---|---:|---:|---:|
| 152K 全注意力算力 | 约 664 TFLOP | 约 2660 TFLOP | **约 664 TFLOP** |
| 152K 激活参数线性项 | 约 351 TFLOP | 约 356 TFLOP | **约 356 TFLOP** |
| 152K 预填充合计 | 约 1015 TFLOP | 约 3016 TFLOP（约 3 倍） | **约 1020 TFLOP（约 1.005 倍）** |
| 8K 短上下文激活差距 | — | +0.7% 激活 | **+1.43% 激活** |

- 全注意力只有 **7 层**，且 `8 头 × head_dim 256 = 16 头 × (128+128)`，在原混合版同一 KV 字节数（56KB/token）下，二次注意力算力与原版基本一致。
- 其余 **21 层 Gated DeltaNet** 为线性复杂度，152K 预填充不会像全注意力那样平方爆炸。
- 152K 预填充差距从约 **3 倍压到约 0.5%**；代价是 MoE 激活参数从 1.153B 升到 1.170B，短上下文每 token 计算约 +1.4%（属于“略强但稍多算”，没有降低能力容量）。

## 3. Ollama 运行时优化（占用不变）

| 优化项 | 作用 |
|---|---|
| llama.cpp `qwen3next` 原生混合内核 | Gated DeltaNet 线性层 + Gated Attention 全注意力层直接由 C++ 实现 |
| Flash Attention / fused kernels | 长上下文全注意力显存中间量更小、更快 |
| 4bit GGUF（Q4_K_M / Q4_0） | 权重 8.310GB，走优化量化内核 |
| GDN recurrent state 固定大小 | 21 个线性层不随上下文增长 KV，只保留 7 层全注意力 KV=56KB/token |
| CPU+GPU 分层卸载 | GPU 约 16 层（4.801GB 权重）+ 2.0GB KV，其余层与 KV 在内存 |
| KV cache f16 / 单并发 / 单模型常驻 | 与预算一致，不额外膨胀 |

仍保留的结构限制：`qwen3next` 支持 MTP 投机解码，但本配置默认只计文本主干预算；原 Engram 查表和视觉/音频编码器不在 GGUF 内，需要时只能外置。

## 4. 本地 Windows 部署步骤

前提：已导出 `qw-hybrid-4060-ollama.gguf`（`qwen3next` 标准 GGUF）。

```powershell
# 1) 核对参数、KV、显存/内存与 152K 预填充估算
python .\ollama_port.py --config .\config_ollama_4060.json

# 2) 设置模型目录到 D 盘并创建 Ollama 模型
.\deploy_ollama_windows.ps1 -Gguf .\qw-hybrid-4060-ollama.gguf

# 3) 看实际占用并调整 Modelfile 的 num_gpu
ollama ps
ollama run qw-hybrid-4060-ollama
```

- 显存低于 **6.789GB**：`num_gpu` 每次 +1；超过 **8GB**：每次 −1；目标 **7.60GB 左右**。
- AI 自身内存目标 **≥10.234GB**（当前规划 10.2342GB）。
- 环境变量：`OLLAMA_MODELS=D:\ollama-models`、`OLLAMA_FLASH_ATTENTION=1`、`OLLAMA_KV_CACHE_TYPE=f16`、`OLLAMA_CONTEXT_LENGTH=152152`、`OLLAMA_NUM_PARALLEL=1`、`OLLAMA_MAX_LOADED_MODELS=1`。

## 5. 结论

- **占用不变**：显存 7.60GB、AI 自身内存 10.234GB、上下文 152,152 tokens，KV 仍为 56KB/token。
- **长上下文性能填平**：152K 预填充从 3 倍差距降到约 **1.005 倍**；短上下文激活参数比原版略高 **1.43%**。
- **实际能力**仍需训练/导出权重后实测，结构转换本身不会凭空生成智能。