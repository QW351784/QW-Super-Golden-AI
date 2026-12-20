# QW超级黄金AI：RTX 4060 8GB + 16GB 内存双方案（纯显存 / 混合）

> 目标硬件：RTX 4060 8GB 显存 + 16GB 系统内存（Windows 桌面环境）。
> 一套**纯显存版**（权重/KV 全放显存，不碰内存卸载）；一套**混合版**（权重按显存+内存分层，模型更大、速度慢一些）。

## 1. 两套配置对比

| 项目 | 纯显存版 Air-4060-Pure | 混合版 Air-4060-Hybrid |
|---|---|---|
| 配置文件 | `config_4060_8g.json` | `config_hybrid_4060_16g.json` |
| 总参数 | **7.77B** | **14.77B** |
| 每 token 激活（纯文本） | **0.89B** | **1.15B** |
| 每 token 激活（含视觉/音频/MTP） | **1.12B** | **1.38B** |
| 层数 | 24 层 = 12 DeltaNet + 6 Mamba-2 + 6 MLA | 28 层 = 14 DeltaNet + 7 Mamba-2 + 7 MLA |
| FFN | 2 层 Dense + 22 层 MoE | 2 层 Dense + 26 层 MoE |
| MoE | 120 专家 top-4 + 1 共享 | 160 专家 top-4 + 1 共享 |
| latent / 专家中间维 | 1024 / 768 | 1024 / 1024 |
| 词表 / hidden | 256,000 / 2048 | 256,000 / 2048 |
| Engram | 2 层（1、12），10 万词表 | 2 层（1、14），10 万词表 |
| MTP / 视觉 / 音频 | 2 层 / ViT 768×12 层 / 音频 512×4 层 | 2 层 / ViT 768×12 层 / 音频 512×4 层 |
| 4bit 纯权重（0.5 B/参） | 3.88GB | 7.39GB |
| 4bit 权重 + scale（0.5625 B/参） | **4.37GB** | **8.31GB** |
| 运行方式 | **全部权重进 8GB 显存** | **显存放 5.00GB + 内存放 3.31GB** |
| 预留 | 显存预留 1.5GB 给系统/CUDA/激活 | 显存预留 1.5GB；内存预留 6.0GB 给 Windows/应用 |
| 扣预留后余量 | 显存余 **2.13GB** 给 KV/激活 | 显存余 **1.50GB** + 内存余 **6.69GB** 给 KV/激活 |
| KV（当前 expanded 口径） | 48.0KB/token | 56.0KB/token |
| KV（MLA 压缩 latent 口径） | 3.75KB/token | 4.38KB/token |
| 推荐上下文 | **32K expanded**（16K 最稳）；压缩 KV 可 128K | **32K expanded**；压缩 KV 可 128K |
| 特点 | 速度快、完全不依赖 CPU 卸载；能力相对混合版小 | 模型更大、能力更接近 33B；部分专家在内存，速度较慢 |

## 2. 预算核对

### 纯显存版（8GB）

```bash
python3 count_params.py config_4060_8g.json
python3 vram_budget.py --config config_4060_8g.json --vram 8 --reserve 1.5
```

- 4bit + scale：4.37GB；8GB - 1.5GB 预留 = 6.50GB；剩余 2.13GB。
- 32K 上下文 expanded KV 约 1.50GB，总占用约 7.37GB，留约 0.6GB 波动余量。
- 16GB 系统内存够用：纯显存基本不占内存，只留系统和推理程序。

### 混合版（8GB 显存 + 16GB 内存）

```bash
python3 count_params.py config_hybrid_4060_16g.json
python3 vram_budget.py --config config_hybrid_4060_16g.json --vram 8 --ram 16 --reserve 1.5
```

- 4bit + scale：8.31GB；显存放 5.00GB 权重，内存放 3.31GB 权重。
- 显存：8.0 - 1.5 预留 - 5.0 权重 = **1.50GB** 余量给 KV/激活；
- 内存：16.0 - 6.0 预留（Windows/应用）- 3.31 权重 = **6.69GB** 余量给 KV/激活；
- 32K expanded KV 约 1.75GB，显存余量 + 内存余量合计约 8.19GB，足够放权重、KV 和激活。
- 明确结论：**当前 33B-A3B（4bit 含 scale 约 18.6GB）在 16GB 内存 + 8GB 显存下放不稳**，所以混合版选 14.77B 作为 16GB 内存下的上限档；以后加到 32GB 内存再上 33B 混合版。

## 3. 双下限目标：显存 ≥6.789GB，混合版 AI 自身内存 ≥10.234GB

按最新要求：**RTX 4060 显存占用不低于 6.789GB 且不超过 8GB；混合版的 AI 自身内存占用（不含系统/其他软件）不低于 10.234GB**。核显负责桌面显示，4060 只跑推理；4060 侧预留 0.8GB 给 CUDA 上下文/激活。

```bash
# 纯显存版：36K 上下文，4060 总占用约 6.98GB
python3 vram_budget.py --config config_4060_8g.json --vram 8 --reserve 0.8

# 混合版：152,152 tokens 上下文分层 KV（GPU 2.0GB KV + 内存 6.725GB KV），显存≥6.789GB 且 AI 内存≥10.234GB
python3 vram_budget.py --config config_hybrid_4060_16g.json --vram 8 --ram 16 --reserve 0.8 --reserve-ram 0 --gpu-weight 4.8 --context 152152 --gpu-kv 2.0 --min-gpu 6.789 --min-ram-ai 10.234
```

| 项目 | 纯显存版（显存 ≥6.789GB） | 混合版（显存 ≥6.789GB + AI 内存 ≥10.234GB） |
|---|---|---|
| 4bit 权重 | 4.37GB 全在显存 | 8.31GB：显存放 **4.80GB**，内存放 **3.51GB**（精确 3.509GB） |
| 4060 显存预留 | 0.8GB | 0.8GB |
| 上下文（expanded KV） | **36K**（KV ≈1.81GB，全在显存） | **152,152 tokens**：GPU 放 **34,877 tokens / 2.00GB**，内存放 **117,275 tokens / 6.725GB** |
| 4060 显存总占用 | 4.37 + 0.8 + 1.81 ≈ **6.98GB** | 4.80 + 0.8 + 2.00 = **7.60GB**（距 8GB 余 0.40GB） |
| AI 自身内存占用 | 0（纯显存版不把权重/KV 放内存） | 权重 3.509 + KV 6.725 = **10.234GB**（精确 10.23412GB；另加推理激活约 0.2–0.5GB，合计约 10.4–10.7GB） |
| 是否满足双下限 | 显存满足；内存 0 | **显存 7.60GB ≥6.789GB；AI 内存 10.234GB ≥10.234GB**；二者都不超过物理上限 |

说明：
- 之前 152.1K 上下文时 AI 内存约 10.231GB；现在提升到 **152,152 tokens 上下文**，AI 内存达到 **10.23412GB**，不再低于 10.234GB 下限，显存 7.60GB 仍落在 6.789–8GB 区间。
- 核显负责显示不会占 4060 的 8GB 显存；运行时在 Windows「设置 → 系统 → 显示 → 图形」里把 Python/推理程序设为**高性能 NVIDIA GPU**，或在 NVIDIA 控制面板指定独显运行。
- 如果你指的是 **BIOS/核显共享内存**：设 **1–2GB** 即可，不要设 6–7GB。
- 当前 `modeling_fusion.KVCache` 还没有实现 KV 的显存/内存分层卸载；上表是预算分配方案，推理后端需支持把约 117,275 tokens 的 KV 放内存。

## 4. 能力取舍

- 纯显存版 7.77B / 0.89B 激活：8GB 纯显存能直接放下，速度最快；能力相对 14.77B 混合版和 33B 原型会低。
- 混合版 14.77B / 1.15B 激活：体积约为 33B-A3B 的 45%，4bit 文件减半，保留 28 层混合注意力、160 专家 top-4、Engram、MTP、多模态；部分专家放内存，速度比纯显存版慢，但比 33B 混合版压力小得多。
- 没有“8GB 纯显存且相对 33B 不降能力”的物理方案；想完全不降只能回到 33B 4bit 混合卸载，但那需要 32GB 内存起步。

## 5. 训练/蒸馏与部署路线

1. 当前仓库只有架构和配置，**没有这两套配置的训练权重**；需先用 33B-A3B 或现成开源教师蒸馏出权重，再导出 4bit（NF4/AWQ/GPTQ group 64）。
2. 蒸馏顺序：文本优先（logits KD + 隐藏状态对齐，MTP loss 0.1）→ 长上下文课程（8K→32K→128K）→ 视觉/音频。
3. 推理运行时：Ollama/llama.cpp 不识别 QW 自定义混合结构（MLA + DeltaNet + Mamba-2），需要仓库 `modeling_fusion.py` 的 PyTorch 推理或后续自写 CUDA/Triton 后端；混合版还需支持把部分路由专家放内存、热点专家/主干放显存。
4. 导出 4bit 后用 `ported/adapters/fp8_validation.py` 同口径做量化门禁（cosine ≥0.999、top-1 ≥0.99 再晋级）。

## 6. 复现验证

```bash
python3 ported/tests/test_4060_budget.py
python3 vram_budget.py --config config_4060_8g.json --vram 8 --reserve 1.5
python3 vram_budget.py --config config_hybrid_4060_16g.json --vram 8 --ram 16 --reserve 1.5
python3 vram_budget.py --config config_4060_8g.json --vram 8 --reserve 0.8
python3 vram_budget.py --config config_hybrid_4060_16g.json --vram 8 --reserve 0.8 --gpu-weight 4.8 --ram 16 --reserve-ram 6.0
python3 vram_budget.py --config config_hybrid_4060_16g.json --vram 8 --ram 16 --reserve 0.8 --reserve-ram 0 --gpu-weight 4.8 --context 152152 --gpu-kv 2.0 --min-gpu 6.789 --min-ram-ai 10.234
```