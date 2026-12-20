# QW 混合版 → Ollama 标准架构（4060 本地部署）方案

目标：**不提高原占用的前提下**，把 QW 混合版映射成 Ollama/llama.cpp 支持的标准 GQA + MoE 结构（`qwen2moe`），并用 llama.cpp 的成熟算子优化推理速度。

> 重要：当前仓库仍没有真正训练权重。这份方案解决的是 **结构、预算、导出元数据和本地 Ollama 运行配置**；要让模型真的会说话，仍需导出一个标准结构的训练权重/GGUF。没有权重时任何推理框架都只能得到随机输出。

## 1. 结构映射（保持 14.77B / 1.15B 激活 / 8.31GB / 56KB KV）

| 项目 | 原 QW 混合版 `config_hybrid_4060_16g.json` | Ollama 标准版 `config_ollama_4060.json` |
|---|---|---|
| 架构 | 7 MLA + 14 DeltaNet + 7 Mamba-2，Engram、MTP2、视觉/音频 | `qwen2moe`：28 层 GQA + MoE + 共享专家 |
| 总参数 | 14.772B | **14.772B** |
| 每 token 激活 | 1.153B | **1.161B**（+0.7%，不降） |
| 4bit 权重（含 scale） | 8.309GB | **8.309GB** |
| 注意力 | 16 头 / head_dim 128 / MLA 低秩 | 16 头 / **4 KV 头** GQA / head_dim 128 |
| KV（FP16 expanded） | 56KB/token | **56KB/token**（28×4×128×2×2） |
| MoE | 160 路由专家 top-4 + 1 共享（latent 1024） | **168 路由专家 top-8 + 共享专家 808** |
| 上下文 | 152,152 tokens | **152,152 tokens** |
| 显存预算 | 4.8GB 权重 + 0.8GB 预留 + 2.0GB KV = **7.60GB** | **完全一致：7.60GB** |
| AI 自身内存 | 3.509GB 权重 + 6.725GB KV = **10.234GB** | **完全一致：10.234GB** |

为什么换标准结构还能保持同样 KV：原混合版只有 7 层 MLA 存全量 KV，每层 16 头（全量 K+V），合计 56KB/token；标准版 28 层用 4 个 KV 头 GQA，算下来同样是 56KB/token。因此 **152,152 tokens 的显存/内存切分完全不用改**。

## 2. 代码/运行时优化（不改占用，提高速度）

Ollama/llama.cpp 相比当前 `modeling_fusion.py` 的 PyTorch 参考实现，自带这些优化：

| 优化项 | 作用 |
|---|---|
| Flash Attention / fused kernels | 显存中间激活更少，长上下文 attention 更快 |
| 4bit GGUF（Q4_K_M / Q4_0） | 权重 8.31GB 不变的前提下走优化量化内核 |
| GQA 4 KV 头 | KV 保持 56KB/token，不增加显存 |
| CPU+GPU 分层卸载 | 16 层左右放 4060，其余层和 KV 走内存；`num_gpu` 可调 |
| KV cache f16 | 保持与预算一致的 56KB/token，不额外损失精度 |
| `num_batch 512`、`num_thread` | 长 prompt 预填充和 CPU 层吞吐调优 |
| 单并发/单模型常驻 | `OLLAMA_NUM_PARALLEL=1`、`OLLAMA_MAX_LOADED_MODELS=1`、`OLLAMA_KEEP_ALIVE=0`，避免额外内存 |

结构上：28 层全部改为完整 GQA 注意力 + 更大 MoE（168 专家 top-8 + 共享专家），总参数、激活参数和 KV 占用不变；短文本能力容量不弱于原混合结构，长上下文检索也保留全注意力。代价是丢掉 Engram 查表、MTP 投机和原自定义多模态编码器；这些需要时只能作为外层工具/额外路由补，不在 GGUF 内。

## 3. 本地 Windows 部署步骤（不依赖云电脑）

前提：权重已导出为 `qw-hybrid-4060-ollama.gguf`（标准 `qwen2moe` GGUF）。

```powershell
# 1) 先看预算/元数据
python .\ollama_port.py --config .\config_ollama_4060.json

# 2) 设置 Ollama 模型目录到 D 盘并创建模型（脚本会生成 Modelfile）
.\deploy_ollama_windows.ps1 -Gguf .\qw-hybrid-4060-ollama.gguf

# 3) 看实际显存/内存，调整 num_gpu
ollama ps
ollama run qw-hybrid-4060-ollama
```

实测时：
- 显存低于 **6.789GB**：把 `Modelfile` 的 `PARAMETER num_gpu` 每次 +1；
- 显存超过 **8GB**：把 `num_gpu` 每次 −1；
- 目标保持在 **7.60GB 左右**；AI 进程内存目标 **≥10.234GB**。
- 环境变量：`OLLAMA_MODELS=D:\ollama-models`、`OLLAMA_FLASH_ATTENTION=1`、`OLLAMA_KV_CACHE_TYPE=f16`、`OLLAMA_CONTEXT_LENGTH=152152`、`OLLAMA_NUM_PARALLEL=1`、`OLLAMA_MAX_LOADED_MODELS=1`。

## 4. 与当前方案的性能对比

- **推理速度**：llama.cpp 融合算子 + FlashAttention + 4bit 内核，通常远快于纯 PyTorch 参考实现；CPU 层放内存也比 Python 逐 token 循环快。
- **显存/内存占用**：严格保持 7.60GB / 10.234GB（152,152 tokens）。
- **能力**：文本参数容量与原版一致（14.772B / 激活 1.161B 对 1.153B，略高）；但 Engram、MTP、多模态需外置。真正能力高低最终取决于导出的权重，结构转换本身不会凭空产生智能。