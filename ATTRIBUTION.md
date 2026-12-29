# QW超级黄金AI：机制来源与许可说明

`modeling_fusion.py` 是**原创实现**：借鉴公开论文、技术报告与模型 config 的结构思想。
`ported/vendor/` 下是**参考源码副本**，保留上游许可，不被 QW 主体 import；它们只用于对照和移植，不改变原许可。

| 机制 | 来源 | 上游许可 | 本仓库落点 |
|---|---|---|---|
| MLA / CSA2 / Engram / Hyper-Connections / DSpark / aux-free 路由 / FP4 KV（890 B/token） / 并行工具调用与 CUA Agent 轨迹 | DeepSeek-V4.1-Flash-1214 | MIT | `modeling_fusion.py`、`ported/adapters/losses.py`、`ported/adapters/speculative.py`、`ported/recipes/data_mix.json` |
| E2M1 FP4 主 KV cache（packed uint8 + 每 16 通道 FP16 scale，读取反量化） | DeepSeek-V4.1-Flash（FP4 KV 机制） | MIT | `modeling_fusion.py::fp4_quantize/fp4_dequantize/_cache_append_fp4`、`KVCache(kv_fp4=...)` |
| 自投机单模型草稿头（共享目标 lm_head，rank-256 Markov 偏置，无独立 draft KV） | ZAYA1.5-8B-Diffusion（Zyphra，Apache-2.0） | Apache-2.0（机制参考） | `ported/adapters/speculative.py::ZayaSelfSpeculativeHead`、`modeling_fusion.py::FusionModel.generate_self_speculative` |
| Single-Pass mHC（本层消费上一层 A_{l-1}，一次 H(X_l) 得 B_l/C_l/A_l） | DeepSeek-V4.1-Flash-1214（Mega-mHC） | MIT | `modeling_fusion.py::GatedResidualStreams.write_single_pass/merge`、`FusionConfig.hc_single_pass` |
| Block Attention Residuals（深度维 pseudo-query + RMSNorm softmax，块摘要 O(Nd)） | Kimi K3（MoonshotAI） | Kimi K3 License（自定义，机制参考） | `modeling_fusion.py::BlockAttnRes`、`FusionConfig.attn_res_block_size` |
| SiTU-GLU 平滑有界门控激活（β1 tanh(g/β1)σ(g) ⊙ β2 tanh(u/β2)） | Kimi K3 Stable LatentMoE | Kimi K3 License（自定义，机制参考） | `modeling_fusion.py::situ_glu_activation`、`Expert(situ_glu=...)` |
| Quantile Balancing（余量 (1-k/n) 分位点直接更新路由 bias） | Kimi K3 Stable LatentMoE | Kimi K3 License（自定义，机制参考） | `ported/adapters/losses.py::quantile_balance_bias_update`、`MoE.apply_quantile_balance`、`Trainer.train_step` |
| Normalized LatentMoE（聚合 routed latent 后、up 投影前 RMSNorm） | Kimi K3 Normalized LatentMoE | Kimi K3 License（自定义，机制参考） | `modeling_fusion.py::MoE.latent_norm`、`FusionConfig.moe_latent_norm` |
| KDA 通道级遗忘门（`-5·sigmoid(exp(A_log)·z+bias)` + 分块 delta rule） | Kimi K3 KDA（Kimi Delta Attention） | Kimi K3 License（自定义，机制参考） | `modeling_fusion.py::chunked_kda_rule`、`KimiDeltaAttention`、`attn_types="kda"` |
| Latent MoE / KDA 门控 + 仓库级代码编辑/PR 质量 | Kimi-K3 / Kimi-K3.1 Pro | Kimi K3 License（自定义） | `modeling_fusion.py`、`ported/recipes/`、`ported/vendor/Kimi-K3` |
| 跨层共享索引器 | GLM-5.3 | GLM-5.3 License（自定义） | `modeling_fusion.py`、`ported/recipes/data_mix.json` |
| Loop Transformer（中段 28 层执行两遍，存储层数不变）+ 每 4 层共享 DSA top-k + DFlash2/MTP | GLM-5.4 | GLM-5.4 License（自定义） | `modeling_fusion.py`（`loop_start_layer/loop_passes`、`index_reuse_enabled`）、`ported/adapters/speculative.py` |
| Gated DeltaNet / 256k 词表 / QSA 块级稀疏索引 / 4 残差流门控 / PLE 每层 n-gram 嵌入 / GateFloor | Qwen4-35B-A3B | Apache-2.0 | `modeling_fusion.py`（`qsa_block_size/qsa_block_topk`、`GatedResidualStreams`、`PerLayerEmbedding`、`gate_floor`、`audit_embedding_rows`）、`ported/recipes/` |
| ViT / 音频编码器 / 模态 token 路由 / DFlash 块投机解码 | MiMo-V2.6 | MIT | `modeling_fusion.py`、`ported/adapters/data.py`、`ported/adapters/speculative.py` |
| DFly2.1 零 KV 草稿器（复用目标稀疏 KV + indexer top-k，最多约 2K keys）+ 1:3 Sparse/SWA 交替 + LatentMoE + Engram n-gram | Hy4.1 flash（腾讯混元） | Tencent Hy License（权重）；DFly2 代码 Apache-2.0 | `ported/adapters/speculative.py`（`DFly2DraftLayer`/`DFly2Drafter`）、`modeling_fusion.py`（`swa` 层/`swa_window`/`layer_windows`）、`ported/recipes/hy4_1_flash_merge.json` |
| 可写长期记忆：chat L0-L7 / working fact+experience / coding diff-chain | Hy-Memory 2.0（腾讯混元） | Apache-2.0 | `ported/adapters/memory.py`（`HyMemoryLite`） |
| 1M 长上下文 3 局部 SWA（2,048 窗口）+ 1 全局层、DFlash-2 草稿、30B dense 本地编码 | Muse Glimmer 1.5（Meta） | Apache-2.0 | 结构参考：`modeling_fusion.py` 的 `swa`/`layer_windows`、`ported/RESCREEN_CAPABILITIES_2026-12-25.md`；未复制权重 |
| 速度/成本档真实 SWE 对照 | Amazon Ergo | 见上游模型卡 | 只记录于能力复筛，未复制权重/源码 |
| head-wise gate / 滑窗 / fp32 残差 | Step-5 | StepFun Model License 1.0 | `modeling_fusion.py`、`ported/adapters/losses.py` |
| Mamba-2 混合层 | Nemotron-3.5 | OpenMDW 1.1 | `modeling_fusion.py` |
| 数据清洗与蒸馏配方 | Gemma-4 | Gemma Terms of Use | `ported/recipes/`、`ported/adapters/losses.py` |
| 全流程可复现规范 | OLMo-3.1 | Apache-2.0 | `ported/adapters/trainer.py`、`ported/recipes/` |
| 交替 SWA-128/全注意力、clamped SwiGLU（`(up+1)·gate·σ(1.702·gate)`）、top-k 原始 logits softmax 路由 + 可学习 router bias、MXFP4（E2M1 + block-32 E8M0） | OpenAI gpt-oss-120b/20b | Apache-2.0 | `modeling_fusion.py`（`gpt_oss_attn_types`/`gpt_oss_layer_windows`/`gpt_oss_clamped_swiglu_activation`、`FusionConfig.gpt_oss_swiglu`/`gpt_oss_router_softmax`/`gpt_oss_router_bias`）、`ported/adapters/mxfp4.py`、`config_gpt_oss_4060_8g.json` |
| 政策即输入结构化裁决、developer/user 角色隔离、low/medium/high 推理力度、裁决审计 | OpenAI gpt-oss-safeguard-120b/20b | Apache-2.0 | `ported/adapters/gpt_oss.py`（`build_policy_prompt`/`build_safeguard_messages`/`parse_safeguard_verdict`/`GptOssSafeguardClassifier`） |
| Persistent mode 外层能力：持久任务状态、checkpoint/resume、验证闭环与失败反思/重规划 | GPT-Ada 公开能力特征参考（闭源，2026-12-21）；非权重/内部实现复制 | 公开能力方向参考 | `ported/adapters/persistent.py`（`PersistentTaskState`/`PersistentStep`/`PersistentLongHorizonRuntime`） |

## 2026-12-16 复筛：1214 接管了哪些“最强项”

DeepSeek-V4.1-Flash-1214 升级后，在下面 4 个原本记在别家头上的维度上已经反超，QW 的融合表按此改写（证据与来源见 `ported/RESCREEN_1214.md`）：

| 维度 | 原归属 | 现在由谁供给 |
|---|---|---|
| 编码与 Agent 执行 | Kimi-K3.1 Pro | **DeepSeek-1214**（SWE-sweep 13.1 vs 2.9、OSWorld 83.3 vs 79.6、WebDev 1701 vs 1682、TB-Science 46.5 vs 38.1、ResearchMath 65.7 vs 53.9） |
| 端到端效率 / 每任务成本 | Step-5 | **DeepSeek-1214**（Agent 任务 47→22 分钟、DualEntry 14.6 秒/任务、LiveBench 每成功任务 $0.15） |
| 长上下文 KV 显存 | Nemotron-3.5 | **DeepSeek-1214**（890 B/token，SWA Bounded Replay 持久 KV 降到 1/8） |
| 中文综合质量 | Qwen4-35B | **DeepSeek-1214**（猫榜极限 76.23 分第三，整轮成本 11.74 元） |

未被接管、保持原归属：GLM-5.3 网络安全、MiMo-V2.6 音频/视频全模态、Gemma-4-31B 单卡通用智能、OLMo-3.1 全流程可复现、Kimi-K3.1 Pro 综合智能指数（AA 47 vs 41）。

## 2026-12-25 复核：Kimi K3.2 Flash

月之暗面 2026-12-22 发布 Kimi K3.2 Flash（不是“T3.5 Flash”）。官方称 API 与开放权重将在未来几周推出，截至本日 Hugging Face / ModelScope 未见开放权重与源码副本；且官方说明 K3.1 Pro 在更高难度任务上仍更强。因此**不替换**现有 Kimi-K3 参考副本与 Kimi-K3.1 Pro 归属，待权重、config、许可开放后再评估。详见 [`ported/RESCREEN_KIMI_K3_2_FLASH_2026-12-25.md`](ported/RESCREEN_KIMI_K3_2_FLASH_2026-12-25.md)。

本仓库主体代码：Apache-2.0。

`ported/vendor/` 的来源、commit 与许可见各目录 `SOURCE.md`；其中 DeepSeek、Kimi、GLM、Qwen、Step、OLMo 附有上游 LICENSE 副本。MiMo、Nemotron、Gemma 未附独立 LICENSE 文件，使用时以上游 README/模型卡为准。


## 2026-12-25 新增：GLM-5.4 / Hy4.1 flash / DFly2 / Amazon Ergo

- **GLM-5.4**（2026-12-23 开放权重）：754B 总参 / ~32B 激活、78 存储层 / 106 执行层、Loop Transformer、MLA+DSA（每 4 层共享 indexer）、MTP + DFlash2。已把 Loop 层调度与 IndexShare 复用开关加进 `modeling_fusion.py`，不替换 Kimi-K3.1 Pro 的综合上限归属。
- **Hy4.1 flash**（2026-12-24 开放权重，Tencent Hy License）：220B（含 64B Engram）/12B 激活、1:3 Sparse/SWA、LatentMoE、内置 0.85B 五层 DFly2.1 零 KV 草稿器。已加 `DFly2Drafter` 参考实现。
- **Tencent DFly2 / AngelSpec**（Apache-2.0）：训练/推理代码开源；草稿权重按目标模型发布，未复制权重。
- **Amazon Ergo**（2026-12-01 开放权重，AA 38）：部分编码基准强于 Kimi K3.1 Pro（AI SWE 65.4 vs 58.6），综合仍低于 Kimi（43）与 1214；暂未加入代码。
- 逐项对比、许可与来源见 [`ported/RESCREEN_OPEN_MODELS_2026-12-25.md`](ported/RESCREEN_OPEN_MODELS_2026-12-25.md)。未下载任何新模型权重到仓库，也未改 `ported/vendor/` 的 9 家参考副本。


## 2026-12-25：按能力 sourcing（不再是单一综合榜绑死）

- 代码编辑/PR 质量：Kimi K3.1 Pro（Senior SWE-Bench tasteful 23.4% vs 1214 17.4%；DeepSWE 77.9）；终端并行工具/OSWorld/科学终端仍归 DeepSeek 1214。
- 可写长期/代码记忆：Hy-Memory 2.0（Apache-2.0，四记忆系统宏平均 55.49），QW 已加轻量适配器 `HyMemoryLite`；Engram 保留做模型内只读记忆。
- Hy4.1 flash：1:3 sparse/SWA、SWA 窗口、512 专家 top-16、Engram 4 层、DFly2.1 零 KV 草稿，机制合入见 `ported/recipes/hy4_1_flash_merge.json`。
- 国外四巨头：OpenAI gpt-oss（Apache-2.0，非第一梯队）、Google Gemma 4（已有）、Anthropic 无开放权重、Meta Muse Spark Open / Muse Glimmer 1.5（Glimmer 结构参考）；详见 [`ported/RESCREEN_CAPABILITIES_2026-12-25.md`](ported/RESCREEN_CAPABILITIES_2026-12-25.md)。

## 2026-12-26 追加：更多开源模型机制来源

直接来源与许可如下（只吸收机制/适配层，不下载权重，不改 `ported/vendor/` 既有 9 家参考副本）：

| 机制 | 来源 | 上游许可 | 本仓库落点 |
|---|---|---|---|
| QSA 块级稀疏索引、4 残差流 + 门控残差、PLE 每层 n-gram 嵌入、GateFloor + 嵌入行范数体检 | Qwen4-35B-A3B（2026-12-04） | Apache-2.0 | `modeling_fusion.py`（`DSIndexer._qsa_block_select`、`GatedResidualStreams`、`PerLayerEmbedding`、`Expert.gate_floor`、`audit_embedding_rows`） |
| 原生递归语言模型：持久 kernel、递归子 Agent、自动压缩上下文 | INTELLECT-4（2026-12-18，Prime Intellect） | MIT | `ported/adapters/recursive_agent.py` |
| 异步多智能体共享消息板 / 多 Peer 研究协作 | Hydra 1 Flash（2026-12-16，Perplexity） | MIT | `ported/adapters/multi_agent.py` |
| 52 层 23 Mamba + 23 MoE + 6 attention、128 专家 top-6 配比 | Nemotron-Labs Cascade-3-30B-A3B（2026-12-18，NVIDIA） | OpenMDW-1.1 | `ported/recipes/more_open_models_2026-12-26.json`（配方记录） |
| 循环 pass 门控消息 m=σ(g·h_prev)·h_prev | Inkling 2 Mini Base（2026-11-20，Thinking Machines） | Apache-2.0 | `modeling_fusion.py`（`loop_message_gate` / `loop_gates`） |
| 80% Gated DeltaNet + 20% 全注意力、NoPE | OLmicro（2026-12-01，Ai2） | Ai2 全文开放 | `modeling_fusion.py`（`olmico_attn_types`、`use_rope=False`） |
| 5 局部 SWA : 1 全局层配比 helper | Gemma 4 31B | Gemma Terms of Use | `modeling_fusion.py`（`gemma4_attn_pattern` / `gemma4_layer_windows`） |
| OpenEuroLLM Prelude 9B / Mistral 5 Nano·Flash / Bienenelfe-Mini / Nanbeige4.3-3B | 见各自上游模型卡 | 见各自上游 | 仅记录于复筛文档，不并入代码 |

逐项对比、许可与来源见 [`ported/RESCREEN_MORE_OPEN_MODELS_2026-12-26.md`](ported/RESCREEN_MORE_OPEN_MODELS_2026-12-26.md)。


## 2026-12-26 R2 追加：Ling-3.3-flash / GLM-5.4 细节 / GroupClip

| 机制 | 来源 | 上游许可 | 本仓库落点 |
|---|---|---|---|
| 7:1 KDA/CSA 混合配比（72 层 = 63 KDA + 9 CSA） | Ling-3.3-flash（inclusionAI / Ant Group，2026-12-24） | MIT | `modeling_fusion.py::ling33_attn_types`、`ported/recipes/ling33_merge.json` |
| DSpark 多层隐状态草稿器（读最后 3 个 CSA 层，提出最多 5 token） | Ling-3.3-flash DSpark（MIT）+ DeepSeek-V4.1-Flash-1214 DSpark 组件（MIT） | MIT | `ported/adapters/speculative.py::DSparkMultiLayerDrafter` |
| 循环第二遍复用稀疏 top-k / Gated Progressive Updates | GLM-5.4（Z.ai，2026-12-23 开放权重） | GLM-5.4 License（自定义） | `modeling_fusion.py`（`loop_reuse_index`、`loop_progressive_gate`） |
| GroupClip 词嵌入与主干解耦梯度裁剪 | arXiv:2611.04449《Near-Zero Token Embeddings Silently Stall Training in Gated Sequence Models》 | 论文方法参考 | `ported/adapters/optim.py::group_clip_grad_norm_`、`Trainer`/`Distiller`/`--group-clip` |
| QSA 4-token 块索引官方细节对照 | Qwen4-35B-A3B（Apache-2.0） | Apache-2.0 | `modeling_fusion.py::DSIndexer._qsa_block_select` 无 mask 快速路径 |

仅记录未并入：Zen 7（Apache-2.0，Loop-LoRA/PLE overlay）、Theta 3B（MIT，权重空间编解码）、Molmo 3（Apache-2.0，3D pointing）、Tucano 3（Apache-2.0，葡萄牙语配方）。gpt-oss-safeguard（Apache-2.0，安全分类）已于 R27 以适配器并入。详见 [`ported/RESCREEN_MORE_OPEN_MODELS_2026-12-26_R2.md`](ported/RESCREEN_MORE_OPEN_MODELS_2026-12-26_R2.md)。


## 2026-12-26 R3 追加：Muse Glimmer 1.5 / Amazon Ergo / Mistral 5 / Nanbeige / Sage-Evolve

| 机制 | 来源 | 上游许可 | 本仓库落点 |
|---|---|---|---|
| 4:1 局部 SWA-2048 / 全局 NoPE 配比 | Muse Glimmer 1.5（Meta，2026-12-18） | Apache-2.0 | `modeling_fusion.py::muse_glimmer_attn_types`、`muse_glimmer_layer_windows`、`global_nope` |
| DFlash2 按批验证预算（15/7/3/1） | Muse Glimmer 1.5 / vLLM DFlash2 调度 | Apache-2.0（模型） | `ported/adapters/speculative.py::dflash2_verify_budget` |
| 3:1 SWA-512 / 全局 NoPE 配比 | Amazon Ergo（Amazon，2026-12-01） | Amazon Ergo Open-Weights License（机制参考） | `ergo_attn_types`、`ergo_layer_windows`、`global_nope` |
| 非门控 ReLU² 专家、每专家输出 RMSNorm+缩放 | Amazon Ergo | 同上 | `Expert(non_gated_relu2=...)`、`FusionConfig.moe_relu2`、`moe_expert_norm` |
| 逐头 Q/K RMSNorm | Amazon Ergo | 同上 | `FusionConfig.qk_norm_per_head`、`MLAttention.q_norm/k_norm` |
| Gated DeltaProduct（每 token 3 次更新） | Mistral 5 Nano/Flash preview（Mistral AI + NVIDIA，2026-12-17） | Mistral 5 Ecosystem（修改版 MIT） | `GatedDeltaProduct`、`gdp_steps`、`mistral5_attn_types` |
| On-Policy Distillation 响应/困难 turn 加权 | Nanbeige4.3-3B（Nanbeige Lab，2026-12-09） | Apache-2.0 | `ported/adapters/losses.py::on_policy_distill_loss` |
| 黑盒动态观测、能力矩阵、动态题库、实验树 | Sage-Evolve-35B（上海 AI Lab） | MIT | `ported/adapters/self_evolve.py` |

仅记录未并入：Nemotron-Labs Cascade-3（OpenMDW-1.1，仅配方）、ZAYA1.5-8B-Diffusion（Apache-2.0）、OpenEuroLLM Prelude 9B（Apache-2.0）、Bienenelfe-Mini（Apache-2.0）、Nemotron 3.5 Decision 8B（OpenMDW-1.1）、EmbeddingGemma for Biomedicine（HAI-DEF）、Ling-3.2-Flash（MIT，与 3.3 同族）。详见 [`ported/RESCREEN_MORE_OPEN_MODELS_2026-12-26_R3.md`](ported/RESCREEN_MORE_OPEN_MODELS_2026-12-26_R3.md)。

## 2026-12-29 R27 追加：gpt-oss / gpt-oss-safeguard + Ada 式持久运行时

| 机制 | 来源 | 上游许可 | 本仓库落点 |
|---|---|---|---|
| 交替 SWA-128/全局注意力、clamped SwiGLU、top-k softmax 路由 + router bias | gpt-oss-120b/20b（OpenAI，2025-08-05） | Apache-2.0 | `modeling_fusion.py`（`gpt_oss_attn_types`、`gpt_oss_layer_windows`、`gpt_oss_clamped_swiglu_activation`、`Expert(gpt_oss_swiglu=...)`、`MoE(gpt_oss_router_softmax/bias)`） |
| MXFP4 权重压缩（E2M1 4bit + block-32 E8M0 scale，4.25 bit/权重） | gpt-oss MoE 权重量化 | Apache-2.0（机制参考） | `ported/adapters/mxfp4.py`（`mxfp4_quantize/dequantize/roundtrip/storage_bytes`） |
| 政策即输入、低/中/高三档推理力度、结构化裁决与理由、审计轨迹 | gpt-oss-safeguard-120b/20b | Apache-2.0 | `ported/adapters/gpt_oss.py`（`GptOssSafeguardClassifier`） |
| 持久模式任务状态、checkpoint/resume、验证闭环、失败反思/重规划、预算熔断 | GPT-Ada 公开能力特征参考（闭源，非权重/内部实现复制） | 公开方向参考 | `ported/adapters/persistent.py`（`PersistentLongHorizonRuntime`） |

示范配置：`config_gpt_oss_4060_8g.json`。详见 [`ported/recipes/gpt_oss_ada_merge.json`](ported/recipes/gpt_oss_ada_merge.json)。
