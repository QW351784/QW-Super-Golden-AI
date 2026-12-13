# QW超级黄金AI：机制来源与许可说明

本仓库是**原创实现**：只借鉴公开论文、技术报告与模型 config 中的结构思想，没有复制任何上游仓库的代码。
下列上游项目的许可证仅约束其自身代码/权重；若要蒸馏其权重，需另行遵守。

| 机制 | 来源 | 上游许可 |
|---|---|---|
| MLA / DSA 稀疏索引 / Engram / MTP / aux-free 路由 | DeepSeek-V4.1 | MIT |
| Latent MoE / KDA 全秩门控 | Kimi-K3 | Kimi K3 License（自定义） |
| 跨层共享索引器 | GLM-5.3 | GLM-5.3 License（自定义） |
| Gated DeltaNet / 256k 词表 | Qwen4-35B | Apache-2.0 |
| ViT / 音频编码器 / 模态 token 路由 | MiMo-V2.6 | MIT |
| head-wise gate / 滑窗 / fp32 残差 | Step-5 | StepFun Model License 1.0 |
| Mamba-2 混合层 | Nemotron-3.5 | OpenMDW 1.1 |
| 训练数据清洗与蒸馏配方 | Gemma-4 | Apache-2.0 |
| 全流程可复现规范 | OLMo-3.1 | Apache-2.0 |

本仓库代码：Apache-2.0。
