# ported/：九家“能搬的部分”移植层

这里只放**能合法搬、能落地**的东西：

1. **参考源码副本**：`ported/vendor/<模型>/`，保留上游许可，只作对照，不被 QW 主体 import。
2. **训练适配器**：`ported/adapters/`，把 OLMo 的 WSD/checkpoint、DeepSeek 的 aux-free/MTP、Step 的 token 预算、MiMo 的多模态采样等，改写成 QW 能用的最小实现。
3. **配方模板**：`ported/recipes/`，数据配比、10T 训练超参、长上下文课程、多模态采样。都是**起始模板**，不是九家官方原值。
4. **测试**：`ported/tests/test_ported.py`，CPU 可跑。

## 不能搬的

- 九家的预训练权重（几个 TB，且许可各异）
- 九家的私有训练数据（15–20T tokens）
- 完整集群训练引擎（DeepSeek/Kimi/GLM/Qwen 的仓库主要是推理/config）
- 10T 级分布式训练的故障恢复、通信优化、数据管线

## 目录

```
ported/
├── adapters/
│   ├── scheduler.py      # WSD：warmup-stable-decay
│   ├── optim.py          # 参数分组 + AdamW
│   ├── checkpoint.py     # 原子 checkpoint / latest / 清理
│   ├── data.py           # 合成数据 + packed token memmap
│   ├── losses.py         # 蒸馏 / aux-free bias / MoE 统计 / token 预算
│   ├── speculative.py    # DFlash/DSpark 块投机解码：层号选择/上下文抽取/草稿 token/Markov 偏置/置信度头/块验证
│   └── trainer.py        # 最小训练循环
├── ACCELERATION.md       # 加速清单：结构级 / 推理引擎级 / 量化硬件级
├── recipes/
│   ├── transfer_manifest.json
│   ├── data_mix.json
│   ├── training_10t.json
│   ├── long_context.json
│   ├── multimodal.json
│   ├── speculative.json  # DFlash + DeepSeek 1214 DSpark 模板（block 5、noise 128799、target layers [37,38,39]）
│   └── acceleration.json # 加速招数与 QW 实现状态
├── vendor/               # 九家代表性源码副本（带 SOURCE.md / LICENSE）
└── tests/test_ported.py
```

## 跑起来

```bash
# 1) 移植层单测（CPU，约 3 秒）
python3 ported/tests/test_ported.py

# 2) QW-tiny 真训 20 步（CPU）
python3 train_qw.py --config config_tiny.json --steps 20 --batch-size 4 --seq-len 32

# 3) 多模态样本冒烟
python3 train_qw.py --config config_tiny.json --steps 3 --batch-size 2 --seq-len 24 --multimodal

# 4) 真实 packed token 数据（uint16/uint32 .bin）
python3 train_qw.py --config config_tiny.json --data tokens.bin --seq-len 512 --steps 100
```

`train_qw.py` 默认拒绝构造 >2B 参数的配置，避免在普通电脑上直接 OOM；33B/10T 配置要先加 `--force`，并且实际需要多卡集群，不是单机脚本能跑完的。

## 各家搬了什么

| 来源 | 搬进 QW 的东西 | 状态 |
|---|---|---|
| OLMo-3.1 | WSD 调度、checkpoint、日志、数据打包接口 | 已适配 |
| DeepSeek-V4.1-Flash-1214 | MLA/CSA2/Engram 对照、Hyper-Connections、DSpark 草稿布局 + Markov 偏置 + 置信度头、aux-free 路由、FP8/FP4 配方 | 已适配/参考 |
| Kimi-K3.1 Pro | Latent MoE、KDA+MLA 混合、**多模态处理器/MoonViT 视觉处理**、XTML 编码、长上下文配比 | 已适配/参考 + 配方 |
| GLM-5.3 | 跨层共享索引器、安全/Agent 数据阶段 | 仅配方（仓库无 Python 代码） |
| Qwen4-35B | Gated DeltaNet、256k 词表、中文配比 | 已适配/配方 |
| MiMo-V2.6 Pro/Flash | ViT、AudioTokenizer、模态 token、多模态采样、**DFlash 投机解码**（`dflash/dflash.py` 5 层 SWA、block 8） | 已适配 |
| Step-5 | head-wise gate、滑窗、稀疏 indexer、token 预算 | 已适配 |
| Nemotron-3.5 | Mamba-2 混合层 | 已适配 |
| Gemma-4-31B | 数据清洗、小模型蒸馏配方 | 仅配方（仓库无 Python 代码） |

## 许可

- QW 主体：Apache-2.0。
- `ported/vendor/` 下每个目录保留上游 `LICENSE` 或 `SOURCE.md` 说明；这些文件不改变原许可，也不代表 QW 主体采用该许可。
- MiMo-V2.6 的 DFlash 代码来自其 MIT 仓库；Kimi 为自定义许可，只作参考不改许可。
- 若要蒸馏 Kimi/GLM/Step/Nemotron/Gemma 的权重，先看各自许可条款。
