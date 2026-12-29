# QW超级黄金AI（QW-Super-Golden-AI）

**一句话**：把九家开源模型最强的一项机制，装进同一个 **10T 总参 / 878B 激活 / 1.05M 上下文** 的骨架里（2026-12-20 把激活参数从 120B 升到 878B：top-7→top-87、专家中间维 8175→8200）。

> 重要：这不是“把九个权重平均/拼接”的产物。九家的注意力类型、专家数、词表、张量形状互不兼容，权重无法直接合并。这里是**架构级融合**：一套代码同时具备各家最强机制；当前**没有预训练权重，不能直接对话**，它是可训练、可蒸馏的参考实现。

## 1. 规模账

| 项目 | 数值 |
|---|---|
| 总参数 | **10,028.63B（约 10T）** |
| 每 token 激活（纯文本） | **877.99B（对外 878B）** |
| 每 token 激活（含视觉/音频/MTP） | 880.27B |
| 最大上下文 | **1,050,000（1.05M）** |
| 最大输出 | 128K |
| 4bit 权重 | **约 5TB** |
| 层数 | 96 层 = 24 MLA + 48 DeltaNet + 24 Mamba-2 |
| MoE | 1044 个路由专家，top-87 + 1 个共享专家 |
| 专家中间维 / latent | 8200 / 4096 |
| 词表 | 256,000 |
| Engram | 20M 词表 × 8 头 × 256 维，2 层 |
| 多模态 | ViT 28 层 / 1280 宽；音频 24kHz、128 mel、6 层 |
| MTP | 2 层 |

复现命令：

```bash
python3 count_params.py config.json
```

输出应为：

```
层构成：MLA 24 / DeltaNet 48 / Mamba-2 24 / MoE 94 / Dense 2
总参数：10028.63B
每 token 激活（纯文本）：877.99B
```

## 2. 九家怎么合并（2026-12-16 按 1214 复筛后的归属；2026-12-25 追加 GLM-5.4 / Hy4.1 flash 机制）

DeepSeek-V4.1-Flash-1214 升级后**不止顶替 1017**：它在 4 个原本属于别家的维度上已经反超，这 4 项在 QW 里改由 1214 供给；另有 4 家的最强项它抢不走。逐项证据见 [`ported/RESCREEN_1214.md`](ported/RESCREEN_1214.md)。

| 来源 | 最强项（复筛后） | 在 QW 里的落点 |
|---|---|---|
| **DeepSeek-V4.1-Flash-1214** | **终端并行工具 / 科学终端 Agent** + 端到端效率/每任务成本 + **长上下文 KV 显存** + 中文综合 | MLA 低秩 KV、CSA2 两级稀疏索引（SWA 128 + top-512 + candidate block）、FP4 KV cache（890 B/token）、Engram 只读 n-gram 记忆、Hyper-Connections、aux-free MoE 路由、DSpark 块投机、并行工具调用与 CUA Agent 轨迹；**代码编辑/PR 质量不再由它独占** |
| **Kimi-K3.1 Pro** | **开源智能上限 + 仓库级代码编辑/PR 质量** | 综合 AA 第一；Senior SWE-Bench tasteful pass@1 23.4% vs 1214 17.4%（Snorkel）、DeepSWE 77.9 > Ergo 74.2；Latent MoE（降维后进专家）、KDA 式全秩门控、超长上下文数据配比 |
| **GLM-5.3** | 网络安全第一（1214 抢不走：ExploitBench 12% vs 0.2%） | 跨层共享索引器、安全对齐数据阶段、Agent 轨迹数据 |
| **GLM-5.4**（2026-12-23 开放权重） | 长链推理/循环深度（AA 37，综合仍低于 Kimi K3.1 Pro 43） | **Loop Transformer**（中段 28 层执行两遍，不增权重；配置 `loop_start_layer/loop_end_layer/loop_passes`）、每 4 个 MLA 层共享一次 indexer top-k（`index_reuse_enabled`）、MTP + DFlash2 |
| **Hy-Memory 2.0**（腾讯混元，Apache-2.0） | **可写长期记忆 / 代码记忆**（四套记忆系统宏平均 55.49 > Opus5 54.62 > 1214 53.64；代码记忆 CodeMemoryBench 64.2 / SWE-ContextBench 28.3） | `ported/adapters/memory.py` 的 `HyMemoryLite`：chat L0-L7、working fact/experience、coding diff-chain；与 Engram 只读记忆互补 |
| **Muse Glimmer 1.5**（Meta，2026-12-18，Apache-2.0） | 单卡 1M 长上下文 / 本地编码（30B dense，DeepSWE 74.1，3×64k canary 100/100） | 3 层局部 SWA（2,048 窗口）+ 1 层全局重复 52 层的结构参考；`attn_types`/`swa_window`/`layer_windows` 可复现局部-全局配比；DFlash-2 参考；权重不合入 |
| **Amazon Ergo**（2026-12-01 开放权重） | 最快真实 SWE / 成本档（AI SWE 65.4 vs Kimi 58.6；14.3 分钟/任务，比 Kimi 快 50%） | 速度-成本档对照来源，不替换 Kimi/1214；详见能力复筛 |
| **Qwen4-35B-A3B**（2026-12-04，Apache-2.0） | 单卡可跑 + 1M（中文综合已被 1214 接管） | Gated DeltaNet 线性注意力（3:1 混合）、256k 词表、中文/多语语料配比；**QSA 块级稀疏索引**（`qsa_block_size/qsa_block_topk`）、**4 条残差流 + 门控残差**（`GatedResidualStreams`）、**PLE 每层 n-gram 嵌入**（`PerLayerEmbedding`）、**GateFloor + 嵌入行范数体检**（`gate_floor` / `audit_embedding_rows`） |
| **MiMo-V2.6** | 全模态第一（视觉/音频/视频，1214 无音频无视频） | ViT + 音频编码器 + 独立模态 token 路由 |
| **Hy4.1 flash**（2026-12-24 开放权重） | 办公/电脑操作与低成本 Agent（厂商 OSWorld 2.1 74.9%；暂无独立综合榜分） | **DFly2.1 零 KV 草稿器**（5 层 0.85B，复用目标 KV + indexer top-k，`DFly2Drafter`）、1:3 Sparse/SWA、LatentMoE、Engram n-gram |
| **Step-5** | 同智能最省输出 token（端到端效率/每任务成本已被 1214 接管） | head-wise attention gate、滑窗 128、fp32 残差、稀疏 indexer 预算控制 |
| **Nemotron-3.5** | Mamba-2 混合层 + 单机吞吐（长上下文 KV 显存已被 1214 接管） | Mamba-2 层（24/96），与 DeltaNet 组成 72:24 的线性:全注意力配比 |
| **Gemma-4-31B** | 单卡通用智能（1214 自部署需约 614GB 显存，抢不走） | 训练早期强数据清洗与小模型蒸馏策略（配方层面） |
| **OLMo-3.1** | 全流程可复现（1214 未公开训练数据与流程） | 全开源数据、每 10B token 存 checkpoint、训练日志与评测全公开 |
| **OpenAI gpt-oss / gpt-oss-safeguard**（Apache-2.0，2025-08-05；safeguard 2026-12） | 开放权重推理/政策护栏；交替 SWA-128/全注意力、clamped SwiGLU、top-k softmax 路由、MXFP4、政策即输入结构化裁决 | `modeling_fusion.py`：`gpt_oss_attn_types/layer_windows`、`gpt_oss_swiglu`、`gpt_oss_router_softmax/bias`；`ported/adapters/mxfp4.py`；`ported/adapters/gpt_oss.py`（`build_policy_prompt`、`GptOssSafeguardClassifier`）；不复制权重 |
| **INTELLECT-4**（2026-12-18，MIT） | 递归语言模型 / 长任务上下文自管理（284B/13B，1M） | `ported/adapters/recursive_agent.py`：`RecursiveContextManager`（摘要块 + 父链）、`PersistentKernel`（持久命名空间，默认不执行外部代码）、`RecursiveAgent`（code/subagent/answer） |
| **Hydra 1 Flash**（2026-12-16，MIT） | 异步多智能体共享消息板（321B，288 专家选 8） | `ported/adapters/multi_agent.py`：`SharedMessageBoard`、`Peer`、`HydraSwarm` 轮次协作与投票聚合 |
| **Nemotron-Labs Cascade-3-30B-A3B**（2026-12-18，OpenMDW-1.1） | 23 Mamba + 23 MoE + 6 attention 的 52 层配比（31.6B/3B，1M） | 仅配方记录：`ported/recipes/more_open_models_2026-12-26.json`；训练类 Cascade RL/MOPD 不并入 |
| **Inkling 2 Mini Base**（2026-11-20，Apache-2.0） | 中间层多遍循环 + 门控消息（26.4B/3.4B，3 pass 后 5.4B） | `loop_message_gate` 门控消息已接 FusionModel 调度，默认关闭不增参数 |
| **OLmicro**（2026-12-01，Ai2 全文开放） | 80% Gated DeltaNet + 20% 全注意力 + NoPE | `olmico_attn_types` 4:1 helper + `use_rope=False` NoPE 开关 |
| **Gemma 4 31B** | 5 局部 SWA : 1 全局层配比 | 追加 `gemma4_attn_pattern` / `gemma4_layer_windows` helper |

结构比例：**96 层 = 48 × Gated DeltaNet + 24 × Mamba-2 + 24 × MLA**；前 2 层 dense MLP，后 94 层 MoE（1044 专家，top-87，1 共享专家，latent 4096）。

2026-12-26 R3 追加（详见 [`ported/RESCREEN_MORE_OPEN_MODELS_2026-12-26_R3.md`](ported/RESCREEN_MORE_OPEN_MODELS_2026-12-26_R3.md)）：**Muse Glimmer 1.5** 4:1 局部 2,048 SWA/全局 NoPE 配比与 DFlash2 批验证预算、**Amazon Ergo** 3:1 SWA-512/全局 NoPE + 非门控 ReLU² 专家 + 每专家 RMSNorm + 逐头 Q/K RMSNorm、**Mistral 5** GatedDeltaProduct（每 token 3 次 delta 更新）与 Nano/Flash 块配比、**Nanbeige4.3** OPD 响应/困难 turn 加权损失、**Sage-Evolve** 能力矩阵/动态题库/实验树适配器；另记录 Cascade-3、ZAYA1.5-Diffusion、Prelude 9B、Bienenelfe-Mini、Nemotron 3.5 Decision、EmbeddingGemma Biomedicine、Ling-3.2-Flash 等待选模型。全部开关默认关闭，不改锁定 4060 参数。

2026-12-27 R15 能力开关（详见 [`ported/ACCELERATION.md`](ported/ACCELERATION.md) 与 [`ported/recipes/r15_capability_switches.json`](ported/recipes/r15_capability_switches.json)）：新增可选的 **mHC 风格 Sinkhorn 流形约束残差流**（`num_residual_streams=4, hc_sinkhorn_iters=20`）和 **MiMo 音频 4 帧 patch 压缩**（`audio_config.patch_frames=4`，25Hz→6.25Hz）；默认关闭，不改锁定 10T / 4060 配置与默认参数量。

2026-12-27 R16 能力启用（详见 [`ported/ACCELERATION.md`](ported/ACCELERATION.md)）：补齐 **CSA2 风格两级候选块稀疏索引**（`index_candidate_block_size=8, index_candidate_topk_blocks=2048`），并提供 10T 能力实验配置 `config_capability.json`（同时启用 mHC 4 流、音频 4 帧 patch、候选块索引；10028.65B 总参 / 878.01B 纯文本激活）。锁定 `config.json` 仍为 10028.63B / 877.99B，4060 配置与预算不变。

2026-12-27 R17 五档深度思考（详见 [`ported/ACCELERATION.md`](ported/ACCELERATION.md)）：支持 **低 / 中 / 高 / 极高 / 最高** 五档，`FusionModel.forward(..., thinking_level=...)` 与 `generate(..., thinking_level=...)` 可按次切换；档位通过 Loop Transformer 中段循环遍数 1–5 生效，并提供 1024/4096/16384/32768/65536 的 `thinking_budget_tokens` 口径。`config_capability.json` 已联动启用中段 Loop（32–64 层，loop_reuse_index），默认档位“中”。

2026-12-27 R18 降本增效（详见 [`ported/ACCELERATION.md`](ported/ACCELERATION.md)）：同能力纯代码优化，不改锁定配置与参数量——滑窗长 prefill 分块不再整块拼接 k/v（锁定 10T 配置每块 24 层少约 **2.91 GiB** 拷贝/临时分配，170,929 上下文共少约 **122 GiB**）；带 KV cache 的 `generate` 不再每步拼接整段 prompt；mHC 推理 Sinkhorn 原地归一化并复用分母缓冲。85 项单测全部通过，默认 tiny logits 与 R17 误差 **0.0**。

2026-12-27 R19 能力与降本（详见 [`ported/ACCELERATION.md`](ported/ACCELERATION.md)）：新增 **前缀 KV 缓存复用**能力（`KVCache.snapshot/from_snapshot`、`PrefixKVCache`、`FusionModel.prefill_prefix`、`generate(..., prefix_cache=...)`），重复长前缀只 prefill 后缀；**Mamba-2 缓存多 token 续写**改用分块并行 scan（合成后缀 T=512 提速约 **1.61×**）。88 项单测全部通过，默认 tiny logits 与 R18 误差 **0.0**，锁定配置与参数量不变。

2026-12-27 R20 能力与降本（详见 [`ported/ACCELERATION.md`](ported/ACCELERATION.md)）：`generate` 不再计算整段 prompt 的全词表 logits——`forward` 新增 `logits_to_keep`（`None` 全量 / `1` 仅末位 / `0` 跳过 `lm_head`），锁定配置下 T=170,929 的 prefill logits 从约 **81.5 GiB** 降到 **0.5 MB**；新增 `generate(..., prefill_chunk_size=...)` 分块 prefill，可与前缀缓存组合，候选激活峰值约降 **41×**；修复缓存短块 depthwise 卷积尾窗切片。91 项单测全部通过，默认 tiny logits 与 R19 误差 **0.0**。

2026-12-27 R21 降本（详见 [`ported/ACCELERATION.md`](ported/ACCELERATION.md)）：分块 prefill 按完整 prompt 容量预留 KV 缓冲（`KVCache.reserve_tokens`），锁定 10T 配置 T=170,929、chunk=4096 下把每层 41 次缓冲重分配降为一次，避免约 **2.54 TiB** 的历史 K/V/idx_k 重复拷贝；默认不启用分块时行为不变。92 项单测全部通过，默认 tiny logits 与 R20 误差 **0.0**。

2026-12-27 R22 降本（详见 [`ported/ACCELERATION.md`](ported/ACCELERATION.md)）：分块窗口长 prefill 直接把完整历史写入带余量的持久 KV 缓冲，首次增量解码不再重新分配并复制整段历史，锁定 10T 配置 T=170,929 下少约 **126.17 GiB（135.47 GB）** KV 拷贝，并消除约 **5.26 GiB** 单层瞬时峰值；同时修复 `_reserve_tokens` 元数据误判已有缓存的问题。93 项单测全部通过，默认 tiny logits 与 R21 误差 **0.0**。

2026-12-27 R23 能力增强（详见 [`ported/ACCELERATION.md`](ported/ACCELERATION.md)）：新增 **DeepSeek-V4.1 风格可选跨层 KV 复用** `kv_share_group_size`（默认 1 关闭；`config_capability.json` 设为 2）：24 个 MLA 层中 12 个为 KV 源层、12 个复用源层 K/V，不再重复 K/V 投影与缓存。锁定 10T 配置 T=170,929 下 MLA K/V cache 省 **62.60 GiB（67.21 GB）**，目标层少执行约 **1.01B** 参数量的 KV 投影（约 **346.3 TFLOP** prefill）。95 项单测全部通过，默认 tiny logits 与 R22 误差 **0.0**，参数量不变。

2026-12-27 R24 能力与降本（详见 [`ported/ACCELERATION.md`](ported/ACCELERATION.md)）：新增 **DeepSeek-V4.1 风格可选 FP4 KV cache**（`kv_cache_fp4=True, kv_fp4_group_size=16`，底层 E2M1 4bit packed uint8 + 每 16 通道 FP16 scale，读取时即时反量化；`idx_k` 与循环状态保持原精度，默认关闭逐位一致）和 **ZAYA1.5 式自投机解码**（`self_speculative_block_size>0` 时创建共享目标 `lm_head` 的块草稿头 `ZayaSelfSpeculativeHead`，不建独立 draft KV cache；`generate_self_speculative()` 精确贪心验证，输出与 greedy `generate` 一致）。`config_capability.json` 联动启用 FP4 KV；锁定 `config.json`、4060 配置与预算文件未改，参数量仍为 10028.63B / 877.99B / 880.27B（能力配置 10028.65B / 878.01B / 880.29B）。新增 2 项单测。

2026-12-27 R25 能力增强（详见 [`ported/ACCELERATION.md`](ported/ACCELERATION.md)）：接入 **DeepSeek-V4.1-Flash Single-Pass mHC**（`hc_single_pass=True`，本层输入消费上一层 `A_{l-1}`，写入时只对当前流做一次 `H(X_l)` 得 `B_l/C_l/A_l`，不增参数）、**Kimi K3 Block AttnRes**（`attn_res_block_size=12` 可选，深度维 RMSNorm softmax 残差，状态 O(Ld)→O(Nd)，与多流 mHC 互斥）、**SiTU-GLU**（`situ_glu=True, situ_beta_gate=4.0, situ_beta_up=25.0`，fp32 平滑有界激活 `|y|≤100`，不增参数）和 **Quantile Balancing**（`moe_quantile_balancing=True`，bias 只影响 top-k 选择、权重取原始分数，训练步后自动用余量 `(1-k/n)` 分位点刷新 `router_bias`）。`config_capability.json` 联动启用 Single-Pass mHC / SiTU-GLU / Quantile Balancing；锁定 `config.json` 与 4060 配置不变，参数量仍为 10028.63B / 877.99B / 880.27B（能力配置 10028.65B / 878.01B / 880.29B）。新增 4 项单测。

2026-12-27 R26 能力增强（详见 [`ported/ACCELERATION.md`](ported/ACCELERATION.md)）：接入 **Kimi K3 Normalized LatentMoE**（`moe_latent_norm=True`，路由专家聚合后的 latent 先经 RMSNorm 再上投影，能力配置已启用，每 MoE 层新增 `moe_latent_size` 个 RMSNorm 权重）和 **Kimi K3 KDA 通道级遗忘门**（`attn_types` 可用 `"kda"` 选择 `KimiDeltaAttention`：`alpha∈(0,1)^{Dk}` 通道级 decay，`-5·sigmoid(exp(A_log)·z+bias)` 参数化，`chunked_kda_rule` 分块参考实现，状态 `[B,H,Dk,Dv]` 进 KV cache；默认配置不启用、锁定参数量不变）。新增 3 项单测；`config_capability.json` 总参/激活仍显示为 10028.65B / 878.01B / 880.29B，锁定 `config.json` 仍为 10028.63B / 877.99B / 880.27B。

2026-12-29 R27 GPT 开源机制 + Ada 式持久能力（详见 [`ported/ACCELERATION.md`](ported/ACCELERATION.md)、[`ported/recipes/gpt_oss_ada_merge.json`](ported/recipes/gpt_oss_ada_merge.json)）：接入 **OpenAI gpt-oss-120b/20b** 的公开机制——交替带状 SWA-128/全局注意力（`gpt_oss_attn_types` / `gpt_oss_layer_windows`）、clamped SwiGLU（`gpt_oss_swiglu=True`，`gate≤7, up∈[-7,7], (up+1)·gate·σ(1.702·gate)`）、MoE top-k 原始 logits softmax 与可学习 router bias（`gpt_oss_router_softmax=True, gpt_oss_router_bias=True`）、**MXFP4** 权重压缩参考（`ported/adapters/mxfp4.py`，E2M1 + block-32 E8M0，4.25 bit/权重）；接 **gpt-oss-safeguard** 政策护栏适配器（`ported/adapters/gpt_oss.py`：政策即输入、developer/user 角色隔离、low/medium/high 推理力度、结构化裁决与审计）；并按 GPT-Ada 公开能力方向新增 **PersistentLongHorizonRuntime**（`ported/adapters/persistent.py`：持久任务状态、checkpoint/resume、plan→execute→verify→reflect/replan、步数/token 预算与失败熔断、可选接 `RecursiveContextManager`/`PersistentKernel`/`HyMemoryLite`），不复制闭源权重。新增 `config_gpt_oss_4060_8g.json` 示范配置；默认配置与锁定 10T/4060 参数/预算文件均未改。新增 6 项单测，累计 110 项通过。

2026-12-29 R28 性能/成本优化（详见 [`ported/ACCELERATION.md`](ported/ACCELERATION.md)）：**FP4 KV 反量化解码热路径**改为 16 项有符号 E2M1 查表 + 分组 scale 广播，去掉旧路径的 `int64` 索引、`torch.where` 符号张量与整份 `repeat_interleave` scale 缓冲，**位级一致**，CPU 同规模反量化基准 26.3 ms → 约 3.0 ms（约 8.9×）；**长上下文最终 RMSNorm 尾裁**：新增 `return_hidden_states=False` 与 `logits_to_keep` 配合，只对需要 logits 的尾部 token 做最终 norm（`logits_to_keep=0` 全跳过），`generate`/分块 prefill 全链路启用，避免为 `[B,T,D]` 整段 hidden/归一化张量多分配一次；**`prefill_prefix` 前缀缓存**跳过整段 `lm_head` 与前缀 norm（只产出 KV/状态快照），避免 `[B,T,V]` 巨型 logits 投影。默认调用与锁定 `config.json` / `config_capability.json` 参数与行为不变；新增 3 项 R28 单测，累计 **113 项**通过。

2026-12-29 R29 长上下文 FP4 KV 读取尾裁（详见 [`ported/ACCELERATION.md`](ported/ACCELERATION.md)）：新增 `kv_fp4_window_tail=True`（默认开启，可关闭做对照）；当 MLA/SWA 层处于纯滑窗快路径（无外部 mask/跨层稀疏复用，索引器可跳过）时，从 FP4 packed/scale 存储只反量化本次注意力真正可见的尾部窗口 `max_window + 当前块 token 数`，而不是每层每步反量化完整历史；底层 packed/scale 与 `k_fp4_len` 仍保留完整历史，**不改变 KV cache 形状/快照/前缀复用语义**。跨层 KV 共享源层把 `k_len`/`tail_start` 元数据传给目标层，并自动覆盖组内最大窗口；`index_reuse_enabled` 场景保守关闭尾裁以免非窗口 mask 路径缺历史。新增 1 项 R29 单测（共享/非共享两种分组均与完整反量化逐 logits 对照，且校验底层完整长度不变），累计 **114 项**通过；`bench_fast_paths.py` 新增 `fp4_kv_decode_tail_vs_full_ms` 对照。
2026-12-26 R2 追加（详见 [`ported/RESCREEN_MORE_OPEN_MODELS_2026-12-26_R2.md`](ported/RESCREEN_MORE_OPEN_MODELS_2026-12-26_R2.md)）：**Ling-3.3-flash** 7:1 KDA/CSA 配比 helper 与 DSpark 多层隐状态草稿器（`DSparkMultiLayerDrafter`）、**GLM-5.4** 循环索引复用（`loop_reuse_index`）与渐进门控（`loop_progressive_gate`）、**GroupClip** 解耦梯度裁剪（`group_clip_grad_norm_`，支持 `--group-clip`）、QSA 无 mask 快速路径；默认全部关闭，不改锁定 4060 参数。

2026-12-26 追加融合（详见 [`ported/RESCREEN_MORE_OPEN_MODELS_2026-12-26.md`](ported/RESCREEN_MORE_OPEN_MODELS_2026-12-26.md) 与 [`ported/recipes/more_open_models_2026-12-26.json`](ported/recipes/more_open_models_2026-12-26.json)）：**Qwen4 QSA / 四残差流 / PLE / GateFloor**、**NoPE**、**Gemma 4 5:1 与 OLmicro 4:1 配比 helper**、**Inkling loop message gate**，以及 **INTELLECT-4 递归上下文适配器**和 **Hydra 1 Flash 共享消息板适配器**；以上均为可选/默认关闭字段，不改锁定 4060 参数。

## 3. 代码行数

| 范围 | 行数 |
|---|---:|
| `modeling_fusion.py`（模型本体） | **3,948 行** |
| 核心 Python（模型 + 统计 + 测试入口 + `train/distill` + `ported/adapters/`，25 个文件） | **8,050 行** |
| 仓内 QW 自有文件（不含 `ported/vendor/` 与 `.git`，193 个文件） | **47,621 行** |

`ported/vendor/` 另有 113 个参考副本文件（其中 36 个 Python 文件共 21,720 行，含 DeepSeek-V4.1-Flash-1214 的 9 个 Python 文件 4,615 行），保留原许可，不计入 QW 主体行数。

## 4. 文件说明

| 文件 | 用途 |
|---|---|
| `config.json` | **10T 主配置**（默认，878B 激活 / 1.05M 上下文） |
| `config_10t.json` | 与 `config.json` 相同的 10T 配置，便于按名字取用 |
| `config_33b.json` | 33B 原型配置（用于小规模验证） |
| `config_4060_8g.json` | **RTX 4060 8GB 纯显存版**：7.77B 总参 / 0.89B 激活，4bit 约 4.37GB |
| `config_hybrid_4060_16g.json` | **RTX 4060 8GB + 16GB 内存混合版**：14.77B 总参 / 1.15B 激活，4bit 约 8.31GB；双下限方案：显存 ≥6.789GB（4.8GB 权重 + 0.8GB 预留 + 2.0GB KV ≈ 7.60GB）+ AI 自身内存 ≥10.234GB（3.509GB 权重 + 6.725GB KV = 10.234GB，152,152 tokens 上下文分层 KV）（详见 `ported/PLAN_4060_8GB.md`） |
| `config_gpt_oss_4060_8g.json` | **gpt-oss 机制示范配置**：24 层交替 SWA-128/全局 MLA、clamped SwiGLU、top-k softmax 路由 + router bias；7.55B 总参 / 0.67B 激活；不替换 4060 锁定配置 |
| `config_ollama_4060.json` | **Ollama Qwen3-Next 混合结构版（全指标追平/超越；GPU q8_0 KV / RAM f16 混合；显存7.89GB不增、内存10.2340GB）**：`qwen3next`（21 层 Gated DeltaNet + 7 层 Gated Attention，MoE 269 专家 top-6），14.789B 总参 / 1.234B 激活 / 4bit 8.319GB / 上下文 170,929 tokens；显存预算 7.89GB：4.8GB 权重 + 0.70GB 预留 + 1.6396GB GPU KV（53,820 tokens）；RAM KV 117,109 tokens/6.7154GB，AI 内存 10.2340GB；152K 预填充约 1039 TFLOP；`OLLAMA_GPU_KV_CACHE_TYPE=q8_0`、常驻/前缀复用、禁用集显、基准与层分配调优（详见 `ported/OLLAMA_PORT.md`） |
| `ollama_port.py` | Ollama 标准结构参数、KV、显存/内存预算与 GGUF metadata / Modelfile 生成 |
| `deploy_ollama_windows.ps1` | 本地 Windows 一键设置 Ollama 环境并创建模型（需先准备标准 GGUF 权重）；含 `CUDA_MODULE_LOADING=LAZY`、预热、高优先级与物理核心绑定 |
| `bench_ollama_windows.ps1` | 预热 + 多轮取中位数的 Ollama 性能/显存基准（默认 3 轮，避免单次噪声） |
| `tune_ollama_windows.ps1` | 同显存预算窗口扫 `num_gpu`；加 `-ApplyBest` 自动写回最优层切分并重建模型 |
| `optimize_ollama_windows.ps1` | 一键串联：可选高性能电源计划 → 自动调 `num_gpu` 并应用 → 多轮中位数基准 |
| `config_tiny.json` | 0.37M 验证配置（CPU 可跑） |
| `modeling_fusion.py` | 全部模型实现（单文件，纯 PyTorch） |
| `count_params.py` | 按公式统计参数量，不分配显存 |
| `vram_budget.py` | 按配置估算 4bit 权重、MLA KV 与各显卡最大上下文 |
| `test_forward.py` | 前向/反向/多模态注入/过拟合验证 |
| `train_tiny.py` | 原始 tiny 过拟合验证，产出 `train_log.csv` |
| `train_qw.py` | 移植层训练入口（WSD/checkpoint/数据/蒸馏组件） |
| `distill_qw.py` | **蒸馏版入口**：完整版教师冻结 -> 4060 混合学生（logits KD + CE + MTP），说明见 `ported/DISTILL.md`、配方 `ported/recipes/distill_4060.json` |
| `ported/` | 九家参考源码、适配器、训练配方与单测 |
| `ATTRIBUTION.md` | 每个机制的来源与许可说明 |
| `LICENSE` | Apache-2.0 |

## 5. 快速验证

```bash
# 1) 看 10T 参数账
python3 count_params.py config.json

# 2) 看 tiny 模型能否前向/反向
python3 test_forward.py

# 3) 看 tiny 模型能否学习
python3 train_tiny.py
```

`test_forward.py` 的预期输出：145 个参数张量有梯度，过拟合 30 步 loss 从 28.451 降到 0.000，纯文本/单图/单音频前向均 OK。

## 6. 训练与硬件

- 目标训练量：15–20T tokens；长上下文阶段 8K → 32K → 128K → 512K → 1.05M。
- 1000×H100（40% MFU）约 **10 个月**；10000×H100 约 **1 个月**。
- 权重约 5TB，1.05M KV cache 约 210GB（FP16，24 层 MLA），整机按 **5.2–5.5TB** 准备。
- 推理建议 **48–64 张 H200/B200**；普通电脑无法加载，适合做教师模型，再蒸馏到 8B/14B 学生。
- 本仓库同时含**完整版**（`config.json` 10T 教师骨架）与**蒸馏版**工具链（`distill_qw.py` + `ported/adapters/distill.py::Distiller` + `config_hybrid_4060_16g.json` 训练学生 + `config_ollama_4060.json` 锁定部署配置），详见 `ported/DISTILL.md`。

## 7. 移植层（ported/）

九家“能搬”的代码/配方已经落到 `ported/`，不是只写了个清单：

- `ported/vendor/`：DeepSeek（已升级到 2026-12-14 的 **V4.1-Flash-1214**，含 `inference/`、`encoding/`、`vision.py`）、Kimi（K3.1 Pro 多模态处理器 + K3 modeling）、GLM、Qwen、MiMo（Pro/Flash + `dflash/` 投机解码 + `audio_tokenizer/`）、Step、Nemotron、Gemma、OLMo 的源码/配置副本，每家带 `SOURCE.md`，能附许可的附了 `LICENSE`。
- `ported/adapters/`：WSD 调度、参数分组、原子 checkpoint、合成/packed 数据、蒸馏损失、aux-free 路由偏置、MoE 统计、token 预算、多模态采样、DFlash 风格块投机解码 + DSpark 草稿布局/Markov 偏置/置信度头（`speculative.py`）。
- `ported/recipes/`：数据配比、10T 训练模板、长上下文课程、多模态采样模板；`speculative.json` 记了 MiMo DFlash 与 DeepSeek 1214 DSpark 原值，`acceleration.json` 记了 31 条加速招数与 QW 状态。
- `ported/RESCREEN_1214.md`：1214 升级后从 Kimi / Step-5 / Nemotron / Qwen4 手里接管了哪 4 个维度、哪 4 家抢不走、证据与口径问题。
- `ported/RESCREEN_KIMI_K3_2_FLASH_2026-12-25.md`：Kimi K3.2 Flash 复核——权重尚未开放，不替换 Kimi-K3 / K3.1 Pro，开放后再评估。
- `ported/RESCREEN_OPEN_MODELS_2026-12-25.md`：2026-12-25 新开源复筛——GLM-5.4（Loop/IndexShare）、Hy4.1 flash + DFly2（零 KV 草稿）、Amazon Ergo；说明谁值得加、谁不整体替换。
- `ported/RESCREEN_CAPABILITIES_2026-12-25.md`：按能力选来源——代码编辑/PR 质量归 Kimi K3.1 Pro、终端 Agent 归 DeepSeek 1214、可写长期/代码记忆归 Hy-Memory 2.0、单卡长上下文参考 Muse Glimmer 1.5；并盘点国外四巨头开放权重与更多备选。
- `ported/recipes/hy4_1_flash_merge.json`：Hy4.1 flash 机制合入 QW 的字段映射（1:3 sparse/SWA、LatentMoE 512 选 16、Engram 4 层、DFly2.1 零 KV 草稿）。
- `ported/adapters/memory.py`：Hy-Memory 2.0 风格的轻量长期记忆适配器（chat/working/coding diff-chain，纯标准库，Apache-2.0 灵感）。
- `ported/LEARN_2026-12.md`：2026-12-20 开源模型学习清单，共三批——第一批谁在记忆力/推理/速度/节能上更强；第二批 18 条可借鉴设计（循环层三件套、LatentMoE、零计算专家、DFlash/DSpark/ZAYA 自投机、KV 分层、Granite Switch 路由等）；第三批工程系统与训练稳定性（DeepInfer、AgentENV、GateFloor/GroupClip、MuonClip、MXFP4 QAT、OmniSIFT、gpt-oss-safeguard 等）；文末 **§10 按「只排除需要训练的」筛除后的清单**（仅排除需重训/RL/扩词表等，其余工具、思路、权重未开模型的非训练可借鉴点全部保留）。
- `train_qw.py`：QW 的最小训练入口，CPU 上用 `config_tiny.json` 能真跑。

```bash
python3 ported/tests/test_ported.py
python3 ported/tests/test_fast_paths.py      # 优化路径等价性单测（7 项）
python3 ported/tests/test_4060_budget.py     # 4060 配置预算与显存占用 ≥6.789GB 检查
python3 ported/tests/test_ollama_port.py     # Ollama 标准结构参数/预算/元数据检查
python3 ollama_port.py --config config_ollama_4060.json   # 打印 Ollama 转换版预算与配置
python3 ported/bench_fast_paths.py           # CPU 微基准（可复现）
python3 ported/adapters/fp8_validation.py --config config_tiny.json
python3 vram_budget.py --config config_4060_8g.json --vram 8 --reserve 1.5
python3 vram_budget.py --config config_hybrid_4060_16g.json --vram 8 --ram 16 --reserve 1.5
python3 vram_budget.py --config config_4060_8g.json --vram 8 --reserve 0.8
python3 vram_budget.py --config config_hybrid_4060_16g.json --vram 8 --reserve 0.8 --gpu-weight 4.8 --ram 16 --reserve-ram 6.0
python3 vram_budget.py --config config_hybrid_4060_16g.json --vram 8 --ram 16 --reserve 0.8 --reserve-ram 0 --gpu-weight 4.8 --context 152152 --gpu-kv 2.0 --min-gpu 6.789 --min-ram-ai 10.234
python3 train_qw.py --config config_tiny.json --steps 20
```

### 同能力工程优化（2026-12-20，不降 878B / top-87 / 96 层 / 1.05M）

体积与参数量不变，只改执行方式；以下改动全部有 CPU 单测覆盖：

- **Mamba-2 分块 scan**：`chunked_mamba2_scan` 把 T 次 Python 循环改为 T/64 次分块向量化，数值等价；异常时自动回退逐 token 参考实现。
- **DeltaNet**：CUDA 且装有 FLA 时走 `chunk_gated_delta_rule` 核，CPU/无 FLA 时走原参考循环。
- **MoE**：`MoE._dispatch_grouped` 按专家 ID 排序后分组计算，只遍历本 batch 命中的专家（不再对 1044 个专家逐位比较），数学等价；接口留给 DeepGEMM/Triton grouped GEMM。
- **MLA 注意力**：`MLAttention` 默认改走 `scaled_dot_product_attention`（sink 并入额外 key 的 bias），可与手写 einsum 路径切换对照。
- **KV cache 增量解码**：`KVCache` 存 MLA 的 k/v + 索引器 idx_k、DeltaNet/Mamba-2 的循环状态与卷积尾窗、Engram 最近 n-gram token；`FusionModel(..., use_cache=True, past_key_values=cache)` 可用；同时把 Engram 的 `roll(-i)` 改为因果前 n-gram（不再看到未来 token），并补齐稀疏索引器的因果 top-k。
- **投机解码**：`ported/adapters/speculative.py` 新增 `draft_with_mtp` / `speculative_decode_step` / `speculative_generate`，用 2 层 MTP 草稿 + `speculative_verify` 精确验证，贪心结果与目标模型逐个解码一致。
- **FP8 数值验证**：`ported/adapters/fp8_validation.py` 在 CPU 上用 E4M3 逐行量化模拟权重/激活，输出 cosine / top-1 一致性门禁（tiny 随机模型：cosine 0.99976，top-1 1.0）。
- CPU 微基准（`bench_fast_paths.py`，仅证明方向正确，GPU 上核级加速更大）：Mamba 分块 1.17×、MoE 分组 1.33×、MLA SDPA 3.01×、KV cache 解码 16 token 5.32×。

默认拒绝构造 >2B 参数的配置，避免普通电脑 OOM；33B/10T 要加 `--force`，且实际需要多卡集群。详细说明见 `ported/README.md`。

## 8. 已知限制

- DeltaNet 在无 FLA/CUDA 的机器上仍是 Python 逐 token 参考循环（数学正确，但 CPU 上不快）；Mamba-2 已走分块 scan，CPU 也可用。
- KV cache 增量解码目前只支持纯文本输入（多模态输入仍走全序列前向）；索引器缓存按层存 `idx_k`，尚未做 KV 量化 / 分层 offload。
- FP8 目前只有 CPU 数值校验工具（`fp8_validation.py`），GPU 上真正的 FP8 TensorCore 训练/推理 kernel 需接 TransformerEngine / DeepGEMM，且尚未在 878B 配置验证。
- 没有预训练权重，不能直接对话；它是一份“可训练的架构”。
- `modeling_fusion.py` 与 `ported/adapters/` 为原创实现；`ported/vendor/` 是九家参考源码副本，保留原许可，不被主体 import。许可证为 Apache-2.0；Kimi、GLM 等为自定义许可，若要用其权重蒸馏，需先确认许可条款。

## 9. 名字

- 中文名：**QW超级黄金AI**
- 英文名：**QW-Super-Golden-AI**
- 代码仓库：`https://github.com/QW351784/QW-Super-Golden-AI`
