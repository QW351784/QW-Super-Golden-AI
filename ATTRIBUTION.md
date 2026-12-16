# QW超级黄金AI：机制来源与许可说明

`modeling_fusion.py` 是**原创实现**：借鉴公开论文、技术报告与模型 config 的结构思想。
`ported/vendor/` 下是**参考源码副本**，保留上游许可，不被 QW 主体 import；它们只用于对照和移植，不改变原许可。

| 机制 | 来源 | 上游许可 | 本仓库落点 |
|---|---|---|---|
| MLA / CSA2 / Engram / Hyper-Connections / DSpark / aux-free 路由 | DeepSeek-V4.1-Flash-1214 | MIT | `modeling_fusion.py`、`ported/adapters/losses.py`、`ported/adapters/speculative.py` |
| Latent MoE / KDA 门控 | Kimi-K3 | Kimi K3 License（自定义） | `modeling_fusion.py`、`ported/recipes/` |
| 跨层共享索引器 | GLM-5.3 | GLM-5.3 License（自定义） | `modeling_fusion.py`、`ported/recipes/data_mix.json` |
| Gated DeltaNet / 256k 词表 | Qwen4-35B | Apache-2.0 | `modeling_fusion.py`、`ported/recipes/` |
| ViT / 音频编码器 / 模态 token 路由 / DFlash 块投机解码 | MiMo-V2.6 | MIT | `modeling_fusion.py`、`ported/adapters/data.py`、`ported/adapters/speculative.py` |
| head-wise gate / 滑窗 / fp32 残差 | Step-5 | StepFun Model License 1.0 | `modeling_fusion.py`、`ported/adapters/losses.py` |
| Mamba-2 混合层 | Nemotron-3.5 | OpenMDW 1.1 | `modeling_fusion.py` |
| 数据清洗与蒸馏配方 | Gemma-4 | Gemma Terms of Use | `ported/recipes/`、`ported/adapters/losses.py` |
| 全流程可复现规范 | OLMo-3.1 | Apache-2.0 | `ported/adapters/trainer.py`、`ported/recipes/` |

本仓库主体代码：Apache-2.0。

`ported/vendor/` 的来源、commit 与许可见各目录 `SOURCE.md`；其中 DeepSeek、Kimi、GLM、Qwen、Step、OLMo 附有上游 LICENSE 副本。MiMo、Nemotron、Gemma 未附独立 LICENSE 文件，使用时以上游 README/模型卡为准。
