# QW超级黄金AI-Air-4060：RTX 4060 8GB 纯显存定制方案

> 目标硬件：RTX 4060 8GB（Windows 桌面环境，预留 1.5GB 给系统/CUDA/激活）。
> 目标：**权重和 KV cache 全部放显存，不依赖 CPU/内存专家卸载**。
> 配置文件：`config_4060_8g.json`。

## 1. 规格

| 项 | 数值 |
|---|---|
| 总参数 | **7.77B** |
| 每 token 激活（纯文本） | **0.89B** |
| 每 token 激活（含视觉/音频/MTP） | **1.12B** |
| 层数 | 24 层 = 12 Gated DeltaNet + 6 Mamba-2 + 6 MLA（3:1 线性:全注意力） |
| FFN | 2 层 Dense + 22 层 MoE |
| MoE | 120 个路由专家，**top-4** + 1 个共享专家；latent 1024，专家中间维 768 |
| hidden / heads | hidden 2048；16 查询头；head_dim 128；MLA kv_lora 256 + rope 64 |
| 稀疏注意力 | DSA indexer top-k 128，4 个索引头；滑窗 128 |
| Engram | 2 层（第 1、12 层），词表 100,000 × 4 头 × 128 维 |
| MTP | 2 层（保留投机解码头） |
| 多模态 | 视觉 ViT 768 宽 / 12 层 / 12 头；音频 512 宽 / 4 层 / 8 头 |
| 词表 | 256,000（与 10T 主模型一致，方便 logits 蒸馏） |
| 位置上限 | 1,050,000（配置上限；实际上下文按显存预算取 32K/128K，见下） |

设计原则：保留 QW 的混合层配方（DeltaNet + Mamba-2 + MLA）、DSA 稀疏索引、latent MoE、Engram、MTP 和多模态编码器；把宽度/层数/专家数缩到 8GB 纯显存放得下，而不是把模型做成普通 Dense。

## 2. 8GB 显存预算（`python3 vram_budget.py --config config_4060_8g.json --vram 8 --reserve 1.5`）

| 项 | 数值 |
|---|---:|
| 4bit 纯权重（0.5 B/参数） | **3.88GB** |
| 4bit 权重 + group-64 FP32 scale（按 0.5625 B/参数） | **4.37GB** |
| 8GB 显存 - 1.5GB 预留 | 可用 6.50GB |
| 扣权重后给 KV/激活的余量 | **2.13GB** |
| 当前 `KVCache` 的 expanded KV（FP16） | 48.0KB/token → 最多约 **43,350 tokens** |
| MLA 压缩 latent KV（FP16） | 3.75KB/token → 最多约 **554,885 tokens** |

结论：

- **默认纯显存建议上下文 32K**（expanded KV 约占 1.5GB，总占用约 4.37 + 1.5 + 1.5 = 7.37GB，给 8GB 留约 0.6GB 波动空间）。
- 16K 最稳（KV 约 0.75GB）；64K 的 expanded KV 约 3GB，8GB 纯显存放不下。
- 若推理后端改成 MLA latent 压缩 KV（或 FP8 KV），128K 的 KV 约 0.49GB，可把上下文拉到 128K；1.05M 只作为训练位置上限保留。
- 换成 10GB 显卡时可用：`python3 vram_budget.py --config config_4060_8g.json --vram 10 --reserve 1.5`。

## 3. 和 33B-A3B、10T 满血版的关系

| 版本 | 总参 | 激活（文本） | 4bit 权重 | 8GB 能否纯显存放权重 |
|---|---:|---:|---:|---|
| 10T 满血 | 10028.63B | 877.99B | ≈5TB | 不可能 |
| Air 33B-A3B | 33.05B | 2.99B | ≈16.5GB | 不能，只能走显存+内存混合卸载 |
| **Air-4060（本配置）** | **7.77B** | **0.89B** | **≈4.37GB** | **能，纯显存** |

需要明确：**纯显存 8GB 的物理容量决定了它必须比 33B-A3B 小，能力相对 33B 一定会有取舍**。本方案是在“4060 8GB 纯显存”约束下保留最多 QW 结构精华的配置；如果要求相对 33B-A3B 不降能力，只能走 33B 4bit 低成本混合卸载版，代价是速度降到约每秒几 token。

## 4. 训练/蒸馏与部署路线

1. 现在仓库只有架构和配置，**没有 7.77B 权重**；要真正装到 4060，需要先有教师/训练流程再蒸出该配置的权重。
2. 蒸馏建议：先用 33B-A3B 或现成开源强模型做教师，文本优先（logit KD 温度 2–4 + 隐藏状态对齐，MTP loss 权重 0.1），长上下文按 8K→32K→128K 课程；视觉/音频最后加。
3. 4bit 导出：NF4/AWQ/GPTQ group size 64，目标文件约 4.3–4.6GB；导出后用 `fp8_validation.py` 同口径做量化前后 cosine/top-1 门禁。
4. 推理运行时：Ollama/llama.cpp 不识别 QW 的 MLA + DeltaNet + Mamba-2 自定义混合结构，需要仓库自己的 PyTorch 推理代码或后续自写 CUDA/Triton 后端；`modeling_fusion.py` 的 `generate(use_cache=True)` 已支持纯文本 KV cache。

## 5. 复现验证

```bash
python3 count_params.py config_4060_8g.json
python3 vram_budget.py --config config_4060_8g.json --vram 8 --reserve 1.5
python3 ported/tests/test_4060_budget.py
```