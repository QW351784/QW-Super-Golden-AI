# QW 混合版 → Ollama Qwen3-Next 混合结构（4060 本地部署）

目标：**其他全部不变，只省内存，不省显存**——总参数 14.789B、每 token 激活 1.234B、4bit 权重 8.319GB、f16 KV 56KB/token、上下文 170,929 tokens、152K 预填充约 1039 TFLOP 全部保持不变；显存预算保持 **7.89GB**，把预留从 1.0806GB 压到 0.8GB（`num_batch` 512→256），腾出的 0.2806GB 显存全部用于 KV，AI 自身内存从 **11.3109GB 降到 11.0303GB（省 0.2806GB）**。结构保持 `qwen3next` 的 21 层 Gated DeltaNet + 7 层 Gated Attention 混合（3:1）。

> 硬账：权重 8.3185GB + f16 KV 9.8017GB = **18.1202GB**。这些数据必须在显存+内存里；4060 只有 8GB 显存，最多把显存预算用到 7.89GB，因此不改变 KV/权重/上下文时，内存最多只能靠“多塞进显存”省约 0.28GB。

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
| 上下文 | 152,152 tokens | **170,929 tokens** | 超越 |
| 显存预算 | 7.89GB | **7.89GB**：4.80GB 权重 + 0.8GB 预留 + 2.29GB 显存 KV | 不省显存，多装 KV |
| GPU / RAM KV tokens | 34,877 / 117,275 | **39,934 / 130,995** | GPU 多 4,893 tokens |
| AI 自身内存 | 3.509GB + 6.725GB = 10.234GB | **3.5185GB + 7.5118GB = 11.0303GB** | 比上一版省 0.2806GB |

## 2. 本次“只省内存”的优化

| 优化项 | 改前 | 改后 | 效果 |
|---|---:|---:|---:|
| 系统预留+临时工作区 | 1.0806GB | **0.8GB** | 腾出 0.2806GB 显存 |
| `num_batch` | 512 | **256** | 降低预填充临时工作区 |
| GPU KV 容量 | 2.0094GB / 35,041 tokens | **2.29GB / 39,934 tokens** | 多放 4,893 tokens KV |
| RAM KV | 7.7923GB / 135,888 tokens | **7.5118GB / 130,995 tokens** | 少占内存 |
| AI 自身内存 | 11.3109GB | **11.0303GB** | **省 0.2806GB** |
| 显存预算 | 7.89GB | **7.89GB** | 不变（不省显存） |
| 权重 / KV / 上下文 / 预填充 | — | **全部不变** | — |

- 不量化 KV、不改权重、不改上下文；f16 KV 仍是 56KB/token。
- 4060 显存预算 7.89GB 已用满；不改变 KV/权重/上下文时，内存最多只能再省这 0.28GB。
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

- 显存预算 **7.89GB**；`ollama ps` 高于它就调小 `num_gpu`。
- AI 自身内存规划约 **11.0303GB**。
- 环境变量：`OLLAMA_MODELS=D:\ollama-models`、`OLLAMA_FLASH_ATTENTION=1`、`OLLAMA_KV_CACHE_TYPE=f16`、`OLLAMA_CONTEXT_LENGTH=170929`、`OLLAMA_NUM_PARALLEL=1`、`OLLAMA_MAX_LOADED_MODELS=1`。

## 5. 结论

- 模型规格与功能全部不变：**14.789B 总参 / 1.234B 激活 / 8.319GB 4bit 权重 / f16 KV 56KB / 170,929 上下文 / 152K 预填充 1039.2 TFLOP**。
- 不省显存：显存预算保持 **7.89GB**，多出的 0.2806GB 用于多放 KV。
- 内存从 **11.3109GB 降到 11.0303GB**，省 **0.2806GB**；这是不动 KV/权重/上下文时能省的极限。