# 加速清单（2026-12-29 R29 更新：长上下文 FP4 KV 读取尾裁、只反量化滑窗可见尾部）

> 目标：给 QW超级黄金AI 收集“能搬的加速小招”。分为结构级 / 推理引擎级 / 量化与硬件级。
> 数字来自各家 README、论文与公开评测；标注“厂商口径”的未在本机复现。

## 9. 2026-12-29 R29 已落地：长上下文 FP4 KV 读取尾裁（只反量化滑窗可见尾部）

针对 `kv_cache_fp4=True` 的长上下文增量解码：此前每层每步都从 packed/scale 反量化**完整历史**，但配置中 MLA/SWA 层均走 `sliding_window=128` 的纯滑窗快路径，实际只需最近 `window + 当前块 token` 个 key/value。

| # | 优化 | 落点 | 效果与验证 |
|---|---|---|---|
| R29-1 | **FP4 读取尾裁** | `FusionConfig.kv_fp4_window_tail=True`（默认开启，可关闭对照）；`_cache_append_fp4(..., tail_tokens=None)` 支持只返回尾部 `[total-tail, total)` 的反量化读取视图；`_cache_append` 透传 | 底层 packed uint8/scale 缓冲与 `k_fp4_len` 仍写完整历史，cache 形状、snapshot/prefix 复用不变；单 token 解码 T=4096、window=128 时每层只反量化 129 个 token 而非 4096 个；CPU 微基准（`bench_fast_paths.py` 实测）完整历史 3.096 ms → 尾裁 0.523 ms（约 5.9×），上下文越长收益越大 |
| R29-2 | **位置偏移与共享 KV 元数据** | `MLAttention` 记录 `_last_k_len/_last_k_tail_start`；`FusionModel` 在共享 KV 源层→目标层传播 `k_len/tail_start`；`_attend_windowed` 使用局部 offset `position_offset - tail_start` | 跨层 KV 共享组内源层尾窗按组内最大窗口裁剪，目标层仍按完整历史位置索引；`index_reuse_enabled` 或窗口不一致/非滑窗路径自动保守关闭尾裁，避免非窗口 mask 缺历史 |
| R29-3 | **测试与基准** | `ported/tests/test_ported.py` 新增 `TestR29Fp4WindowTail`；`ported/bench_fast_paths.py` 新增 `fp4_kv_decode_tail_vs_full_ms` | 对 `kv_share_group_size=1` 与 `=2` 两种配置，开启/关闭尾裁在相同权重、相同 tokens 下逐 logits `allclose` 一致，校验尾裁 spy 调用参数 ≤ 6、底层 `k_fp4_len` 均为完整 15 token；累计 **114 项单测通过** |

**R29 验证**：`python3 -m unittest discover -s ported/tests -q` **114 项通过**；`python3 test_forward.py` 通过；`python3 ported/bench_fast_paths.py` 正常；`count_params.py` 参数不变（`config.json` 10028.63B/877.99B/880.27B，`config_capability.json` 10028.65B/878.01B/880.29B，`config_gpt_oss_4060_8g.json` 7.55B/0.67B/0.90B）。

## 8. 2026-12-29 R28 已落地：FP4 KV 反量化 LUT + 长上下文尾裁 final norm + prefill_prefix 跳过 lm_head

直接针对长上下文推理显存/带宽与延迟热路径，保持数学结果等价、默认输出语义不变、锁定配置参数量不变。

| # | 优化 | 落点 | 效果与验证 |
|---|---|---|---|
| R28-1 | **FP4 KV 反量化 LUT 热路径** | `modeling_fusion.py`：`_FP4_SIGNED_LEVELS` + `_fp4_tables(device)` 缓存；`fp4_dequantize()` 直接按低/高 nibble 查 16 项有符号 E2M1 表，按 group 维广播 scale | 移除旧实现的 `int64` 索引、正负号 `torch.where`、float32 多份中间量及整份 `repeat_interleave` scale；结果为位级一致；CPU 2×16×256×128 反量化 26.3 ms → 约 3.0 ms（约 8.9×），同时降低解码时临时显存峰值 |
| R28-2 | **最终 RMSNorm 只算 logits 尾部** | `FusionModel.forward` 新增 `return_hidden_states=True` 参数；当推理、`labels is None` 且显式 `return_hidden_states=False` 时，只对 `x[:, t-keep:]` 做 `norm` + `lm_head`；`logits_to_keep=0` 时 norm/lm_head 都跳过 | `generate`（缓存/无缓存/分块 prefill）全链路传 `return_hidden_states=False`；长 prompt prefill 的最终 norm 从整段 `[B,T,D]` 降为 `[B,keep,D]`，省整段输出缓冲与一次归约；默认调用仍返回完整 `hidden_states`，训练/`labels`（MTP 需整段 hidden）走原路径 |
| R28-3 | **前缀缓存跳过 lm_head/norm** | `FusionModel.prefill_prefix()` 固定传入 `logits_to_keep=0, return_hidden_states=False` | 前缀缓存只消费 KV/状态快照，不再计算整段 `[B,T,V]` 巨型 logits 与最终 norm；不改变快照内容与恢复语义 |
| R28-4 | **测试与基准** | `ported/tests/test_ported.py` 新增 `TestR28PerfCostOptimizations` 3 项；`ported/bench_fast_paths.py` 新增 `fp4_kv_dequantize_ms` | 验证 LUT 全部 16 nibble 精确值 + 分组 scale 广播、尾部 norm 与默认/完整输出等价、`prefill_prefix` 不调用 `lm_head`；累计 **113 项单测通过** |

**R28 验证**：`python3 -m unittest discover -s ported/tests -q` **113 项通过**；`python3 test_forward.py` 通过；`python3 ported/bench_fast_paths.py` 正常并输出 `fp4_kv_dequantize_ms`；`count_params.py` 三份配置与锁定参数不变（`config.json` 10028.63B/877.99B/880.27B，`config_capability.json` 10028.65B/878.01B/880.29B，`config_gpt_oss_4060_8g.json` 7.55B/0.67B/0.90B）。

## 7. 2026-12-29 R27 已落地：gpt-oss 开源机制 + gpt-oss-safeguard + Ada 式持久运行时

把 OpenAI gpt-oss 的开源机制与 gpt-oss-safeguard 政策护栏接进 QW；按 GPT-Ada 公开能力方向补一个持久长程运行时参考。**默认配置、锁定 10T / 4060 参数与预算文件不变**。

| # | 机制 | 落点 | 实现与结果 |
|---|---|---|---|
| R27-1 | **gpt-oss 注意力与 SwiGLU** | `gpt_oss_attn_types()` / `gpt_oss_layer_windows()`；`FusionConfig.gpt_oss_swiglu=False, gpt_oss_swiglu_alpha=1.702, gpt_oss_swiglu_limit=7.0`；`gpt_oss_clamped_swiglu_activation()`；`Expert` 稠密/MoE/共享专家接入 | 交替 SWA-128/全局 MLA；clamped SwiGLU：`gate=clamp(g,max=7), up=clamp(u,[-7,7]), (up+1)*gate*sigmoid(1.702*gate)`，不增参数；与 `situ_glu`/`moe_relu2` 互斥；默认关闭保持原逐位路径 |
| R27-2 | **gpt-oss MoE 路由** | `FusionConfig.gpt_oss_router_softmax=False, gpt_oss_router_bias=False`；`MoE` 路由线性层可选 bias；forward 与 `add_into_residual` 共用 top-k 原始 logits softmax 路径 | top-k 选择用 `logits + router_bias`，权重取被选原始 logits 的 softmax；启用 bias 时每 MoE 层新增 `n_routed_experts` 参数；与 Quantile Balancing 互斥 |
| R27-3 | **MXFP4 权重压缩参考** | `ported/adapters/mxfp4.py`：E2M1（0/0.5/1/1.5/2/3/4/6）+ block-32 E8M0 2 的幂 scale；`mxfp4_quantize/dequantize/roundtrip/storage_bytes` | 4bit codes 打包 uint8 + 1byte/32 scale = 4.25 bit/权重；随机 4×128 门禁 cosine≈0.9929、rel_L2≈0.1189；不改变默认权重 |
| R27-4 | **gpt-oss-safeguard 政策护栏** | `ported/adapters/gpt_oss.py`：`build_policy_prompt`、`build_safeguard_messages`、`parse_safeguard_verdict`、`GptOssSafeguardClassifier`、`SafeguardAuditRecord` | 政策四段（Instructions/Definitions/Violates+Safe/Examples）+ 输出格式重复；system Reasoning low/medium/high、developer 放政策、user 放内容；结构化 JSON 裁决 + 理由 + 可选条款/置信度 + 审计轨迹；不下载权重 |
| R27-5 | **Ada 式持久长程运行时** | `ported/adapters/persistent.py`：`PersistentTaskState`、`PersistentStep`、`PersistentLongHorizonRuntime`；可选接 `RecursiveContextManager`/`PersistentKernel`/`HyMemoryLite` | 持久任务状态（目标/验收/计划/步骤/工件/教训/五档思考级别）+ 原子 JSON checkpoint/resume；plan→execute→verify→reflect/replan 循环；步数/token 预算、连续失败熔断；每次验证失败写入教训并重规划；不复制闭源权重 |
| R27-6 | **配置与测试** | 新增 `config_gpt_oss_4060_8g.json`（24 层交替 SWA/MLA、clamped SwiGLU、softmax 路由+bias；7.55B/0.67B/0.90B）；`count_params.py` 支持 swa 层与可选 router bias；`ported/recipes/gpt_oss_ada_merge.json` | 新增 `TestR27GptOssAndAdaPersistent` 6 项：helpers/公式/Expert、路由 softmax+推理路径+参数量差、注意力模式 cache/no-cache+示范配置、safeguard 政策/解析/审计、MXFP4 roundtrip/存储、持久运行时 checkpoint/resume/失败重规划/熔断 |

**R27 验证**：`python3 -m unittest discover -s ported/tests -q` **110 项全部通过**；`python3 test_forward.py` 通过；`python3 ported/bench_fast_paths.py` 正常；`count_params.py config.json` → **10028.63B / 877.99B / 880.27B**，`config_capability.json` → **10028.65B / 878.01B / 880.29B**，`config_gpt_oss_4060_8g.json` → **7.55B / 0.67B / 0.90B**；未修改 `config.json`、`config_ollama_4060.json`、`config_4060_8g.json`、`config_hybrid_4060_16g.json`、`vram_budget.py`、`ollama_port.py`、`ported/tests/test_ollama_port.py`。

## 6. 2026-12-27 R26 已落地：Kimi K3 Normalized LatentMoE + KDA 通道级遗忘门

继续把 Kimi K3 的公开机制接成显式可选开关/注意力类型；**默认配置、锁定 10T / 4060 参数与预算文件不变**。

| # | 机制 | 落点 | 实现与结果 |
|---|---|---|---|
| R26-1 | **Kimi K3 Normalized LatentMoE** | `FusionConfig.moe_latent_norm=False`；`MoE.latent_norm = RMSNorm(moe_latent_size)`；`MoE.forward` 与推理专用 `MoE.add_into_residual` 在路由专家聚合为 `routed` 后、`up` 投影前应用 RMSNorm | 对应 `y = shared(x) + W_up(RMSNorm(sum_i p_i E_i(W_down x)))`；启用为每个 MoE 层新增 `moe_latent_size` 个 RMSNorm 权重（能力配置 +94×4096=385,024 参数），默认关闭不增参数且逐位保持；`count_params.py` 支持口径 |
| R26-2 | **Kimi K3 KDA 通道级遗忘门** | `chunked_kda_rule()` 分块参考实现（通道级累计 log 衰减 `G∈[B,H,T,Dk]`，块内 U/输出小循环展开避免 5D 衰减张量）；`KimiDeltaAttention` 新注意力类型，`attn_types` 中写 `"kda"` 启用；`FusionBlock` 分支接入 | 递推 `S_t = Diag(α_t)S_{t-1} + β_t k_t(v_t - (k_t⊙α_t)^T S_{t-1})^T, o_t=q_t^T S_t`；`α=-5·sigmoid(exp(A_log)·z+bias) ∈ (e^-5,1)`；保留 q/k/v 短卷积+Swish/L2Norm、输出 head RMSNorm+sigmoid gate；状态 `[B,H,Dk,Dv]`+conv 尾窗进 `KVCache`，无 O(T) KV 增量；单 token 走一步外积，多 token 走 chunked；默认 `attn_types` 不启用 KDA，锁定参数不变 |
| R26-3 | **配置与测试** | `config_capability.json` 追加 `moe_latent_norm=true`；`ported/recipes/r15_capability_switches.json` 更新至 R15–R26；`count_params.py` 支持 kda 层与 latent_norm 参数；`ported/tests/test_ported.py` 新增 `TestR26NormalizedLatentMoeAndKDA` | 3 项测试：Normalized LatentMoE 公式/forward-add_into_residual 等价/生成一致/反传、KDA chunk vs 逐 token 递推数值一致/通道 decay 非标量对照/单层缓存增量一致与反传、默认 GatedDeltaNet 不受影响 |

**R26 验证**：`python3 -m unittest discover -s ported/tests -q` **104 项全部通过**；`python3 test_forward.py` 通过；`python3 ported/bench_fast_paths.py` 正常；`count_params.py config.json` → **10028.63B / 877.99B / 880.27B**，`config_capability.json` → **10028.65B / 878.01B / 880.29B**（新增 385,024 参数投影后显示口径不变）；未修改 `config.json`、`config_ollama_4060.json`、`config_4060_8g.json`、`config_hybrid_4060_16g.json`、`vram_budget.py`、`ollama_port.py`、`ported/tests/test_ollama_port.py`。

## 5. 2026-12-27 R25 已落地：Single-Pass mHC + Block AttnRes + SiTU-GLU + Quantile Balancing

按“学习他们接上 AI 的代码”继续接入 DeepSeek-V4.1-Flash 与 Kimi K3 的下一批机制；**默认配置、锁定 10T / 4060 参数与预算文件不变**，全部为显式可选开关。

| # | 机制 | 落点 | 实现与结果 |
|---|---|---|---|
| R25-1 | **DeepSeek-V4.1 Single-Pass mHC** | `FusionConfig.hc_single_pass=False`；`GatedResidualStreams.read(..., coeff=...)`、`write_single_pass()`、`merge(..., coeff=...)`；`FusionModel.forward` 维护跨层 `mhc_coeff` | 按论文移位：本块输入用上一层 `A_{l-1}`，写入时只对当前流一次 `H(X_l)` 得 `B_l/C_l/A_l`，首块用 one-hot 取流 0，最终用最后 `A` 归并。一次 H 替代原先读/写两次，不增参数；要求 `num_residual_streams>1` 且 `hc_sinkhorn_iters>0`，默认关闭 |
| R25-2 | **Kimi K3 Block AttnRes** | `FusionConfig.attn_res_block_size=0`（推荐 12）、`attn_res_eps=1e-6`；`BlockAttnRes`（零初始化 per-layer pseudo-query + final_query，无权重 RMSNorm 深度 softmax）；`FusionModel` 维护 `[embedding, 已完成块摘要..., 当前 partial]` | 每 `block_size` 层把当前块部分和固化为摘要，深度状态从 O(L·d) 降到 O(N·d)（96 层/块 12 → 最多 9 个源）；与多流 mHC 互斥，当前仅支持 `loop_passes==1`；启用才新增 `(L+1)·d` 参数，默认关闭不增参数 |
| R25-3 | **Kimi K3 SiTU-GLU** | `situ_glu_activation()`；`FusionConfig.situ_glu=False, situ_beta_gate=4.0, situ_beta_up=25.0`；`Expert` 稠密/MoE/共享专家统一接入 | `β1 tanh(g/β1)σ(g) ⊙ β2 tanh(u/β2)`，fp32 计算再转回输入 dtype，输出有界 `|y|≤100`，原点附近近似 SwiGLU；不增参数，与 `moe_relu2` 互斥 |
| R25-4 | **Kimi K3 Quantile Balancing** | `FusionConfig.moe_quantile_balancing=False`；`MoE.forward` 用带 bias 分数选 top-k、用原始 sigmoid 分数算权重；缓存 `_qb_scores/_qb_cutoff`；`apply_quantile_balance()`、`quantile_balance_bias_update()`；`Trainer.train_step` 在优化器更新后调用 | 用 `headroom=scores-cutoff` 的 `1-k/n` 分位点取负并去均值直接解出 bias，下一步生效、推理冻结；不增参数。单测验证更新后 bias 均值为 0、零 bias 时与默认路由等价、训练步自动刷新 |
| R25-5 | **配置与测试** | `config_capability.json` 追加 `hc_single_pass=true, situ_glu=true, situ_beta_gate=4.0, situ_beta_up=25.0, moe_quantile_balancing=true`；`ported/recipes/r15_capability_switches.json` 新增 4 个开关条目；`count_params.py` 支持可选 AttnRes 参数 | 新增 `TestR25SinglePassAttnResKimi` 4 项：Single-Pass 移位/生成一致/与 mHC 联动、SiTU-GLU 公式/有界/互斥、Quantile Balancing 公式/路由/Trainer 接入、AttnRes 均匀深度混合/cache/no-cache 生成/反传/互斥 |

**R25 验证**：`python3 -m unittest discover -s ported/tests -q` **101 项全部通过**；`python3 test_forward.py` 通过（tiny 0.37M、145 个梯度参数、30 步 loss 31.709→0.000、多模态前向 OK）；`python3 ported/bench_fast_paths.py` 正常；`count_params.py config.json` → **10028.63B / 877.99B / 880.27B**，`config_capability.json` → **10028.65B / 878.01B / 880.29B**（新开关均不增参数；AttnRes 默认关闭）；未修改 `config.json`、`config_ollama_4060.json`、`config_4060_8g.json`、`config_hybrid_4060_16g.json`、`vram_budget.py`、`ollama_port.py`、`ported/tests/test_ollama_port.py`。

## 1. 结构级（模型自带，最值得搬）

| 招 | 代表 | 做法 | 公开收益 | QW 现状 |
|---|---|---|---|---|
| 线性注意力混合 | Kimi K3.1 Pro、Qwen4-35B、Nemotron-3.5 | KDA 69/93 层；Gated DeltaNet；Mamba-2 40/96 层 | 1M 上下文 KV 从 O(T) 降到常数状态；只有少数层存全量 KV | 已实现 DeltaNet + Mamba-2 + MLA 交替 |
| 滑动窗口注意力 SWA | MiMo-V2.6、Step-5 | 60/70 层窗口 128；MiMo DFlash draft 5 层 SWA window 1024 | 大量层只算局部窗口，长上下文便宜 | 代码已做因果 + 窗口 mask（`MLAttention.window`） |
| 稀疏索引注意力 | DeepSeek V4.1 DSA、GLM-5.3/5.4 IndexShare | top-k 选 token；GLM-5.4 每 4 个 MLA 层只跑一次完整 indexer，其余层复用其 top-k 掩码 | 每 token 只读 top-k KV；IndexShare 可省约 3/4 indexer 计算 | 已实现 DSIndexer + 4 层共享模块；`index_reuse_enabled` 开关让后 3 层复用 top-k（单测验证 4 层 MLA 只触发 1 次 indexer forward） |
| QSA 块级稀疏索引 | Qwen4-35B-A3B | 4-token 一组选 top-512 块再展开为 token keep，块内 max 打分 | Qwen4 论文：索引成本 -4×，1M 上下文仍可 512 块回溯 | `DSIndexer._qsa_block_select` 已实现，`qsa_block_size/qsa_block_topk` 可配，默认 0 关闭保持逐 token DSA |
| 四残差流 + 门控残差 | Qwen4-35B-A3B | 4 条残差流，门控叠加读、轮转写回 | 改善深层残差表达；参数量只多每层一个小线性门 | `GatedResidualStreams` 已实现；`num_residual_streams=1` 时不增参数逐位旁路 |
| PLE 每层 n-gram 嵌入 | Qwen4-35B-A3B | 每层 bigram/trigram 哈希查表（每 token 读 16 行），大表放 CPU/磁盘 | 把容量从 GPU 计算路径移走，降激活算力成本 | `PerLayerEmbedding` 已实现（多 head 查表 + 门控 + 因果短卷积），`ple_vocab_size=0` 关闭 |
| GateFloor + 嵌入行范数体检 | Qwen4-35B-A3B / 近零嵌入炸弹研究 | `(SiLU(w1x)+δ)*w3x`，δ=0.01–0.1；训练前查近零嵌入行 | 避免门控混合模型近零嵌入放大梯度 | `Expert.gate_floor` 与 `audit_embedding_rows` 已实现 |
| NoPE | Kimi Gated MLA、OLmicro | 关闭 RoPE，保留内容注意力；OLmicro 4:1 DeltaNet:全注意力 | 长上下文免位置外推/省旋转 | `MLAttention` 支持 `use_rope=False`；`olmico_attn_types` 4:1 helper |
| Gemma 4 5:1 层配比 | Gemma 4 31B | 5 层局部 SWA : 1 层全局 | 局部窗口便宜、全局层保留检索 | `gemma4_attn_pattern/gemma4_layer_windows` helper 已加 |
| 循环 pass 门控消息 | Inkling 2 Mini Base、GLM-5.4 | 同层重复执行时把上一遍输出按 sigmoid 门控送回 | 提升循环深度利用率，不增加存储层 | `loop_message_gate` 已接 FusionModel 调度，默认关闭不增参数 |
| 递归上下文压缩 + 持久 kernel | INTELLECT-4 | 长上下文压成 summary 块保留父链；持久命名空间；子 Agent 递归 | 长任务不爆上下文、工具状态跨轮保留 | `ported/adapters/recursive_agent.py` 参考实现，默认不执行外部代码 |
| 多 Peer 共享消息板 | Hydra 1 Flash | 共享板追加消息、按作者/标签检索、轮次投票聚合 | 多智能体共享证据、减少重复研究 | `ported/adapters/multi_agent.py` 参考实现（同步确定性版） |
| Ling 7:1 KDA/CSA 混合 | Ling-3.3-flash（MIT） | 72 层 = 63 KDA + 9 CSA；512 专家 top-8+1；索引压缩比 4/top-k 2048 | 长上下文线性注意力为主，仅 9 层保留精细检索 | `ling33_attn_types` + `recipes/ling33_merge.json`；不改默认配置 |
| DSpark 多层隐状态草稿 | Ling-3.3-flash DSpark | 读最后 3 个 CSA 层隐状态，一次并行提 5 token 再验证 | 草稿一次出多 token，无草稿 KV | `DSparkMultiLayerDrafter` 已实现，`extra_kv_cache_bytes()==0` |
| 循环第二遍复用稀疏索引 | GLM-5.4 | pass 2 复用 pass 1 的 top-k，不再重跑 indexer | 省一次完整稀疏索引计算 | `loop_reuse_index=True` 已实现；单测调用 5→3 |
| Gated Progressive Updates | GLM-5.4 | 重复 pass 输出按 `y=prev+g*(y-prev)` 混合 | 防止循环激活值越跑越大 | `loop_progressive_gate=True` 已实现，默认关闭 |
| GroupClip 解耦梯度裁剪 | arXiv:2611.04449 | 词嵌入与主干预分别裁剪；FP64 或 copy-free 重缩放 | 近零嵌入行 1e19 梯度不再把主干更新压没 | `group_clip_grad_norm_` + `--group-clip` 已接入 Trainer/Distiller |
| QSA 无 mask 快速路径 | Qwen4 细节 / QW | 无 mask 时跳过全尺寸 bool 张量分配 | 省一次 [B,H,T,S] 布尔分配 | `DSIndexer._qsa_block_select(keep=None)` 已优化 |
| Muse 4:1 局部/全局 + 全局 NoPE | Muse Glimmer 1.5 | 39 个 2,048 SWA + 13 个全局 NoPE，局部保留 RoPE | 只让全局层保留长程 KV；局部层位置编码更省 | `muse_glimmer_attn_types` / `muse_glimmer_layer_windows` + `global_nope` |
| Ergo 3:1 SWA-512/全局 + 逐头 QK-Norm | Amazon Ergo | 48 个 512 SWA(RoPE)+16 个全局 NoPE；逐头 Q/K RMSNorm | 1M 上下文只有 16 层存长程 KV，KV 约省 4× | `ergo_attn_types` / `ergo_layer_windows`、`global_nope`、`qk_norm_per_head` |
| 非门控 ReLU² + 每专家 RMSNorm | Amazon Ergo | 专家去掉 gate 分支，ReLU² 约半数为 0；每专家输出归一化+可学习缩放 | 便于稀疏内核跳过零行；防幅度大的专家支配加权和 | `moe_relu2`、`moe_expert_norm` 已实现 |
| Gated DeltaProduct | Mistral 5 | 每 token 连续 3 次 Householder/delta 更新再读一次状态 | 同等状态大小下提高循环记忆表达力 | `GatedDeltaProduct`（`attn_types="gdp"`、`gdp_steps=3`） |
| DFlash2 自适应验证预算 | Muse Glimmer 1.5 / vLLM | 批 1–7 验 15，8–31 验 7，32–128 验 3，更大批验 1 | 高并发时限制验证位置膨胀 | `dflash2_verify_budget` 已实现 |
| OPD 响应/困难 turn 加权 | Nanbeige4.3-3B | 逐 token KL + 响应级回报权重 + 困难 turn 加权 | 把蒸馏预算集中到关键/易错 turn | `on_policy_distill_loss` 已实现 |
| 黑盒动态观测 | Sage-Evolve-35B | 12×12 能力矩阵、平台期刷新题库、实验树记忆 | 减少静态评测饱和与过拟合 | `CapabilityMatrix` / `DynamicTaskBank` / `ExperimentTree` |
| Loop Transformer | GLM-5.4 | 78 层存储、中段 28 层执行两遍，共 106 层计算；不增加参数量 | 同参数量下提升循环深度/长链推理；代价是每 token 多约 1/3 层计算 | 已实现 `loop_start_layer/loop_end_layer/loop_passes` + `execution_schedule()`，含 KV cache 槽位；单测参数数不变、前向可用 |
| DFly2 / DFly2.1 零 KV 草稿 | Hy4.1 flash、Tencent AngelSpec（Apache-2.0） | 5 层 0.85B 草稿器；每层复用目标模型对应稀疏注意力层的 KV 与 indexer top-k（最多约 2K keys）；不建草稿 KV | 草稿器零额外 KV 内存；每个草稿 token 注意力成本与上下文长度无关；官方口径相对 DSpark Agentic 接收长度 +10.4%、最高单项 4.2×（H20 高并发 64K SWE 吞吐 +81%） | 参考实现 `DFly2DraftLayer` / `DFly2Drafter` 已加到 `ported/adapters/speculative.py`；`extra_kv_cache_bytes()==0`，单测验证 |
| 1:3 稀疏/SWA 交替 | Hy4.1 flash、Muse Glimmer 1.5（3 局部 SWA : 1 全局） | Hy4.1：12 层 IndexPool 稀疏 + 30 层 SWA（512 窗口）；Glimmer：52 层里 39 层 SWA（2,048 窗口）+ 13 层全局 | 多数层只算局部窗口，少数层做稀疏/全局检索；30B dense 可把 1M 上下文装进 32GB 消费卡 | 已实现 `attn_type="swa"`（无 indexer）+ `swa_window` + `layer_windows` 逐层窗口；可与 `mla` 稀疏层混排；MTP layer0 为 swa/mla 的 RoPE 问题已修 |
| 融合 RMSNorm | PyTorch 2.4+（工程优化） | `F.rms_norm` 单内核替代手写 float32 归约 | GPU 上减少 kernel 数与中间张量；不改数值口径 | `modeling_fusion.RMSNorm` 已优先走融合算子，CPU 对照误差 0 |
| CSA2 两级索引 + 跨层 KV 复用 | DeepSeek-V4.1-Flash-1214 | SWA 128 + Compressor/Indexer（top-512）+ candidate block（8×top-2048 块）；KV 源层 `[2,8,14,20]`，indexer 共享 8 层 | 官方论文：全局 KV cache 890 B/token（约 V4-Flash 的 1/4）；持久 KV 约 1/8（SWA Bounded Replay） | `DSIndexer` 已有单层 candidate block 两级选择（`index_candidate_block_size=8, index_candidate_topk_blocks=2048`，默认 0 关闭）；跨层 KV 复用与 FP4 KV 未实现 |
| Hyper-Connections | DeepSeek-V4.1-1214、GLM-5.3 mHC | `hc_mult=4`、20 轮 Sinkhorn 残差流 | 改善深层残差/训练稳定性 | `GatedResidualStreams` 增加可选 `hc_sinkhorn_iters=20` + `num_residual_streams=4` 流形约束混合矩阵，默认 0 关闭、不增参数 |
| 非对称 CED | DeepSeek-V4.1-1214 | prefill 激活 8B / decode 激活 16B | 长输入 Agent 负载更省算力 | QW 当前统一按 878B 激活口径，未区分阶段 |
| MLA 低秩 KV | DeepSeek V4.1、Kimi K3.1 Pro | kv_lora 512/4096 | KV cache 体积大幅压缩 | 已实现 |
| MoE 少激活 | 九家全部 | 16B / 3B / 12B / 18B / 42B 激活 | 算力只花在激活专家上 | 已实现 top-87 + 1 共享 |
| MTP / 草稿模型 | DeepSeek MTP、Qwen4 MTP-3、MiMo DFlash | 并行预测多个 token 再验证 | Qwen4 单 H100 单请求 222→270 tok/s（MTP-3） | 有 MTP 2 层；投机验证见 `adapters/speculative.py` |
| DFlash 块级投机 | MiMo V2.6 Pro | 5 层 SWA drafter，block 8，一次出 7 token | 接受长度 Coding 6.30 / Math 5.56 / Agent 4.29 | 适配器 + 配方已加 |
| DSpark 块级投机 | DeepSeek-V4.1-Flash-1214 | 3 层 draft、block 5、noise token 128799、目标层 `[37,38,39]`、Markov rank 256 + confidence head、draft 专家 128 选 3 | 官方称 1214 用并行工具调用 + 投机缩短端到端耗时，输出长度近似不变 | 配方已加；草稿 token 构造 / Markov 偏置 / 置信度头已搬进 `speculative.py` |
| 模态 token 压缩 | MiMo V2.6 | 音频 25Hz→6.25Hz（4 帧 1 patch）；视觉 2×2 merge | 音频/视频序列缩短 4 倍 | 视觉有 2×2 merge；`AudioConfig.patch_frames=4` 已实现 4 帧 patch 线性压缩（默认 1 关闭） |
| Engram n-gram 查表 | DeepSeek V4.1、Hy4.1 flash | n-gram 记忆查表代替部分计算；Hy4.1 用 64B bigram/trigram 参数、4 层（1/11/21/31） | 降低 MoE 激活开销；QW 静态容量 20M×8×256 最大 | 已实现 Engram；Hy4 的 4 层/512 专家 top-16/Latent 1536 均可配置，映射见 `recipes/hy4_1_flash_merge.json` |
| 可写长期/代码记忆（外挂） | Hy-Memory 2.0（Apache-2.0） | 聊天 L0-L7 分层、工作 fact/experience、代码 diff-chain；模型+框架+App 三层开源 | 四套记忆系统宏平均 55.49 > Opus5 54.62 > 1214 53.64；CodeMemoryBench 64.2%、SWE-ContextBench 28.3% | 已加 `ported/adapters/memory.py` 的 `HyMemoryLite`（纯标准库，三场景、搜索、版本链、JSON 持久化）；不重训模型 |
| FP8 权重与激活 | DeepSeek V4.1、MiMo V2.6 | FP8 训练；MoE 专家选择性 FP4 | Blackwell NVFP4 让 DeepInfra 成本 20c→5c/M | 已落 CPU 数值验证工具 `adapters/fp8_validation.py`；GPU kernel 待接 TransformerEngine / DeepGEMM |
| mHC 超连接 | GLM-5.3-Flash | 流形约束超连接 | 官方称提升 scaling 效率 | `GatedResidualStreams.hc_matrix` 用 Sinkhorn 迭代（默认 20）做双随机混合；`hc_sinkhorn_iters=0` 保持原门控残差，默认关闭 |
| head-wise gate / token 预算 | Step-5 | 每个 head 门控 + 稀疏预算 | 同智能更省 token | 配置有 gate，代码简化 |
| 前缀缓存 / 上下文缓存 | 各家 API | 重复前缀命中缓存 | 缓存命中价约 1–5 折（例：Qwen4 缓存 0.02 元 vs 0.4 元） | 已实现模型级 KV cache 增量解码（`KVCache`）；服务层前缀缓存/分页调度未实现 |

## 2. 推理引擎级（不改模型，改服务）

| 招 | 引擎/来源 | 要点 |
|---|---|---|
| Continuous batching + PagedAttention | vLLM、SGLang | 提高并发吞吐，几乎必开 |
| Chunked prefill | vLLM、SGLang | 长 prompt 分块，降 TTFT 抖动 |
| Prefill/Decode 分离（PD） | NVIDIA Dynamo、DeepEP | 两阶段独立扩缩容，长上下文更省 |
| DP attention + EP | SGLang（MiMo 部署示例：`--ep 16 --dp 2 --enable-dp-attention`） | MoE 大模型多卡并行标配 |
| EAGLE 投机解码 | SGLang `--speculative-algorithm EAGLE` | MiMo README 示例：3 步、topk 1、4 draft tokens |
| TokenSpeed | Kimi K3.1 Pro、GLM-5.3-Flash 官方推荐 | 第三方高吞吐推理引擎 |
| CUDA Graph / FlashMLA / FlashInfer / TensorRT-LLM | NVIDIA、DeepSeek | 内核级加速；TensorRT-LLM 两个月把 GPT-OSS-120B 成本降 5 倍 |
| KV cache 量化 | NVFP4/FP8 KV | Qwen4 论文：NVFP4 KV 下 40K 请求并发可到 73.5×（MTP-3）；DeepSeek-V4.1-1214 用 FP4 KV + CSA2 做到 890 B/token |
| N-gram / prompt lookup 投机 | 通用 | 无需训练 draft，重复文本场景免费加速 |
| 批处理 API | 各家 API | 离线任务通常 5 折（MiMo 批量价是实时价一半） |
| 并行工具调用 | DeepSeek-V4.1-Flash-1214 | 一次回复多个 tool call，减少“调一次等一次”的往返 | 输出长度近似不变，端到端任务耗时显著下降（官方 Pareto 图） | Agent 调度层特性，QW 推理代码不含工具循环 |

## 3. 量化与硬件级

| 招 | 数据 |
|---|---|
| Blackwell B200 上 GPT-OSS-120B | $0.02 / 百万 token（SemiAnalysis InferenceX，NVIDIA 引用） |
| GB300 NVL72 vs Hopper | 官方称每百万 token 成本降 35 倍、每兆瓦吞吐升 50 倍 |
| NVFP4 专家量化 | DeepInfra 把 MoE 推理从 20c 降到 10c，再 NVFP4 降到 5c / 百万 token |
| 消费级 4bit | Qwen4-35B-A3B 约 22GB 权重放 RTX 5090，带 MTP 约 217 tok/s（第三方实测） |
| Qwen4-35B-A3B 单 H100 | 270 tok/s 单请求；41 Wh / 百万输出 token；$0.31–0.47 / 百万输出 token |

## 4. 2026-12-27 R23 能力增强：可选跨层 KV 复用（DeepSeek-V4.1 风格，默认关闭；能力配置 g=2 减半 MLA KV cache 与投影计算）

> 补齐 DeepSeek-V4.1-Flash-1214 清单里此前未实现的“跨层 KV 复用”：把 MLA 层按每 N 层一组，同组后续层直接复用组内第一个 MLA 源层的 K/V，不再重复计算 `kv_a_proj/kv_b_proj`、`k_norm` 和 K 侧 RoPE，也不再写自己的 K/V cache；目标层仍保留自己的 Q 投影、注意力输出投影、门控和独立 `idx_k`（稀疏索引语义不变）。默认 `kv_share_group_size=1` 关闭，锁定配置 `config.json` 与 4060 配置不变；能力实验配置 `config_capability.json` 设为 `2`。

| 编号 | 能力项 | 实现 | 收益与验证 |
|---|---|---|---|
| R23-1 | **MLA 跨层 KV 复用开关** | `FusionConfig.kv_share_group_size: int = 1`（默认 1 关闭，>=1）；`FusionConfig.mla_kv_source(layer_idx)` 把 MLA 层按 `kv_share_group_size` 分组并返回源层号（源层返回自身，非 MLA/关闭返回 None）；`MLAttention` 标记 `kv_is_share_source / kv_share_source_layer / kv_share_enabled`。源层前向暴露本次 plain K/V（`_last_k_plain/_last_v_plain`），目标层通过 `FusionBlock(kv_source=...)` 读取源层 K/V，跳过自己的 `kv_a_proj/kv_b_proj/k_norm/K-RoPE` 与 K/V 写入；`idx_k` 仍在目标层自己的 cache 中按 `has_idx_cache` 独立追加/读取。无 cache 前向也支持训练反传（梯度经源层 K/V 回传到源层 KV 投影，目标层 KV 投影不参与计算），前向结束后清理源层 K/V 引用 | 能力配置 `kv_share_group_size=2`：24 个 MLA 层中 12 个为 KV 源层、12 个复用源层；锁定 10T 上下文 `T=170,929, 64 heads, head_dim=v_head_dim=128, fp16` 下 MLA K/V cache 从 **125.19 GiB → 62.60 GiB（省 62.60 GiB / 67.21 GB）**；目标层每 token 少读约 **84.4M** KV 投影参数（12 层合计约 **1.01B** 权重参数量的投影不执行，预填充少约 **346.3 TFLOP**）。总参数量口径不变（模块保留以兼容 state_dict），锁定量 **10028.65B / 878.01B / 880.29B**。target/source 映射、cache 无 K/V、训练梯度、prefix/chunked generate 与 cache/no-cache 一致性均覆盖 |
| R23-2 | **Loop 边界与兼容性防护** | `FusionConfig.__post_init__` 校验 `kv_share_group_size >= 1`；当启用 Loop 段且 `kv_share_group_size>1` 时，要求每个共享组的源/目标层不跨越 `loop_start_layer / loop_end_layer` 边界（否则第二遍目标层拿不到同遍源层 K/V 会明确抛 `ValueError`）。`kv_share_enabled` 的 MLA 层不走 `_forward_chunked_window`（该路径不保留可供同组目标读取的完整 K/V），其余路径保持原样 | 新增 `TestKvShareR23` 两项：映射/cache 结构/无 cache-prefill 与 chunked/prefix generate 一致性、无 cache 清理引用、训练梯度（源层 KV 梯度非空、目标层 KV 投影梯度为 None、目标层 Q 梯度正常）、非法分组大小与跨 Loop 边界报错、Loop 段内共享组 generate 一致、能力配置 12 个源层检查。单测总数 93 → **95**，全部通过；默认 tiny logits 与 R22 误差 **0.0**，state_dict 键集合一致；`test_forward.py`、`bench_fast_paths.py` 正常 |

**R23 验证**：95 项单测全部通过；`python3 test_forward.py` 通过（tiny 0.37M、145 个梯度张量、30 步 loss 31.709→0.000、多模态前向 OK）；`python3 ported/bench_fast_paths.py` 10 组基准正常；`count_params.py config.json` 输出 **10028.63B / 877.99B / 880.27B**，`count_params.py config_capability.json` 输出 **10028.65B / 878.01B / 880.29B**（能力配置新增 `kv_share_group_size=2`，不新增参数）；未修改 `config.json`、`config_ollama_4060.json`、`config_4060_8g.json`、`config_hybrid_4060_16g.json`、`vram_budget.py`、`ollama_port.py`、`ported/tests/test_ollama_port.py`。

## 4. 2026-12-27 R22 降本：分块窗口长 prefill 直接预分配 KV 缓冲，消除首次解码整段历史复制

> R21 的低容量预留解决了分块 prefill 追加，但长上下文**单次整段前向**（`generate` 未指定 `prefill_chunk_size` 时走 `_forward_chunked_window`）仍先分配刚好 T 长度的 `k/v/idx_k` 缓存，首次增量解码再在 `_cache_append` 里重新分配带余量缓冲并把整段历史复制一次；同时 R21 写入的 `_reserve_tokens` 元数据会让 `len(past)!=0` 误判为“已有缓存”，可能绕过首次分块窗口快路径。

| 编号 | 优化点 | 实现 | 收益 |
|---|---|---|---|
| R22-1 | **首次长 prefill 直接使用带余量的持久 KV 缓冲** | `MLAttention._forward_chunked_window` 在 `past is not None` 且为空缓存时：按 `cap = max(t + 256, reserve_tokens)` 预分配 `_k_buf/_v_buf`（含 sink 前置零槽）和 `_idx_k_buf`，把有效长度 `t` 作为视图 `past["k"]/past["v"]/past["idx_k"]`，各时间块直接写入视图；同时建立 `_k_aug/_v_aug`。后续首次解码 `_cache_append` 直接写入预留空间，不再重新分配+复制历史 | 锁定 10T 配置（`T=170,929, 24 个 MLA 层, 64 heads, head_dim=v_head_dim=128, idx_head_dim=128, fp16`）下，单次长 prefill→首次解码少复制 **126.17 GiB（135.47 GB）** 历史 KV（k+v 125.19 GiB、idx_k 0.98 GiB）；并避免单层重分配瞬间旧+新两份历史缓冲叠加的约 **5.26 GiB** 额外峰值；KV cache 形状/历史语义不变 |
| R22-2 | **元数据不误判为已有缓存** | `MLAttention.forward` 的 `fresh_past` 从 `len(past)==0` 改为“所有键以下划线开头（仅元数据）”，避免 `_reserve_tokens` 导致长 prompt 首次 prefill 绕过 `_forward_chunked_window` 快路径 | 设置 `KVCache.reserve_tokens` 时也能命中分块窗口路径；与 R21/R20 默认路径输出一致 |
| R22-3 | **验证覆盖** | 新增 `TestChunkedWindowCacheR22`：初始化带 `reserve_tokens` 的缓存触发分块窗口路径、`_k_buf/_v_buf/_idx_k_buf` 容量断言、首次解码缓冲对象身份不变（不重新分配）且 sink 前置零槽保持、输出与整段前向误差 0.0 | 单测总数 92 → **93**，全部通过；锁定 `config.json` 默认 tiny logits 与 R21 对照 **0.0**，state_dict 键集合一致；`test_forward.py`、`bench_fast_paths.py` 正常；锁定参数统计仍为 **10028.63B / 877.99B / 880.27B**，能力配置 **10028.65B / 878.01B / 880.29B** |

**R22 验证**：93 项单测全部通过；`python3 test_forward.py` 通过（tiny 0.37M、145 个梯度张量、30 步 loss 31.709→0.000、多模态前向 OK）；`python3 ported/bench_fast_paths.py` 10 组基准正常；`count_params.py` 输出与 R21 一致；未修改 `config.json`、`config_ollama_4060.json`、`vram_budget.py`、`ollama_port.py`、`ported/tests/test_ollama_port.py`，KV cache 仍保留完整历史形状与语义。

## 4. 2026-12-27 R21 降本：分块 prefill 的 KV 缓冲按总容量预留，消除历史 KV 反复重分配/整段复制

> R20 引入 `generate(..., prefill_chunk_size=...)` 后发现：`_cache_append` 默认缓冲只多留 `slack=256`，而分块 prefill 每个后缀块可达 4096 token，导致每次追加都会容量不足 → 重新 malloc 并把已有整段历史 K/V/idx_k 再复制一遍（O(块数²) 拷贝）。本轮按完整 prompt 总容量一次性预留，只改变分配策略，不改变 cache 形状/历史语义与输出。

| 编号 | 优化点 | 实现 | 收益 |
|---|---|---|---|
| R21-1 | **KVCache 总容量预留提示** | `KVCache` 新增 `reserve_tokens`（默认 0，保持按需扩容行为）；`FusionModel.forward` 将 `cache.reserve_tokens` 写入各层 `layer_past["_reserve_tokens"]`；`_cache_append` 分配缓冲时容量取 `max(new_len + slack, reserve)`；`generate` 在设置 `prefill_chunk_size` 时令 `cache.reserve_tokens = input_ids.shape[1] + 256`（在命中前缀缓存恢复后同样按完整输入长度预留） | 分块 prefill 的每个 MLA 层 `k/v/idx_k` 缓冲只分配一次，后续块直接写入预留空间；不再每块重新分配并复制全部历史。锁定 10T 配置（`T=170,929, chunk=4096, 24 个 MLA 层, 64 heads, head_dim=v_head_dim=128, idx_head_dim=128, fp16`）下，原路径 42 块需 **41 次**缓冲重分配（每块一次），累计重复复制历史约 **3,526,656 token/层**，按 24 层合计少约 **2.54 TiB（2,795 GB）** 的历史 K/V/idx_k 拷贝；实测单次分块 prefill 对每个键仅发生 1 次缓冲分配 |
| R21-2 | **验证覆盖** | `ported/tests/test_ported.py` 新增 `TestCacheReserveR21`：有/无 `reserve_tokens` 时 `_cache_append` 的缓冲对象复用与重分配对照、预留缓冲内容连续性、sink 前置零槽校验；既有分块 prefill 输出一致性测试继续通过 | 单测总数 91 → **92**，全部通过；锁定 `config.json` 默认 tiny logits 与 R20 对照误差 **0.0**，state_dict 键集合一致；`test_forward.py`、`bench_fast_paths.py` 正常；锁定参数统计仍为 **10028.63B / 877.99B / 880.27B**，能力配置 **10028.65B / 878.01B / 880.29B** |

**R21 验证**：92 项单测全部通过；`python3 test_forward.py` 通过（tiny 0.37M、145 个梯度张量、30 步 loss 31.709→0.000、多模态前向 OK）；`python3 ported/bench_fast_paths.py` 10 组基准正常；`count_params.py` 输出与 R20 一致；未修改 `config.json`、`config_ollama_4060.json`、`vram_budget.py`、`ollama_port.py`、`ported/tests/test_ollama_port.py`，KV cache 仍保留完整历史形状与语义。

## 4. 2026-12-27 R20 能力与降本：生成时按需输出 logits + 可配置分块 prefill + 缓存短块卷积修复

> 面向长 prompt 的 `FusionModel.generate`：不再为整段 prompt 计算 `[B,T,V]` 全词表 logits，并支持按 `prefill_chunk_size` 逐块推进 KV/状态；不改变默认 `forward` 行为、锁定配置、参数量与 KV cache 完整历史语义。

| 编号 | 优化/能力点 | 实现 | 收益 |
|---|---|---|---|
| R20-1 | **生成 prefill 只计算所需位置 logits** | `FusionModel.forward` 新增可选 `logits_to_keep: Optional[int] = None`：`None` 保持原全量 logits；`1` 只切片最后 1 个位置过 `lm_head`；`0` 跳过 `lm_head` 返回 `logits=None`（供分块 prefill 中间块使用）；与 `labels` 同用或负数抛 `ValueError`。`generate` 的 cache/非 cache 路径均改为 `logits_to_keep=1` | 锁定 10T 配置（hidden=8192、vocab=256,000、fp16）下，prefill 全量 logits 张量：T=4096 为 **1.95 GiB（2.10 GB）**、T=170,929 为 **81.5 GiB（87.5 GB）**（后者部署中根本不可落盘）；改后仅输出最后位置 `[1,1,V]` 约 **0.5 MB**。同时省掉 `lm_head` matmul：T=4096 约 **17.2 TFLOP**、T=170,929 约 **716.9 TFLOP**。默认 `forward` 调用仍返回全量 logits |
| R20-2 | **可配置分块 prefill** | `FusionModel.generate(..., prefill_chunk_size=4096)`：prompt 后缀按块送入完整层与 KV cache，中间块 `logits_to_keep=0`，最后一块 `logits_to_keep=1`，随后正常增量解码；可与 `prefix_cache` 组合（先命中前缀缓存，再分块处理新后缀）；`prefill_chunk_size<1` 抛 `ValueError` | 长上下文 prefill 的整段激活峰值按块有界：默认 170,929 上下文 fp16 `[1,T,8192]` 单份激活约 **2.61 GiB → 4096 块约 64 MiB（约 1/41）**；KV cache 仍保留完整历史形状/语义。合成验证：tiny 双层 batch=2、prompt=23、chunk=7 的 `generate` 输出与整段 prefill / no-cache 逐 token 一致；`forward` 调用长度为 `[7,7,7,2,1,1,1]` |
| R20-3 | **缓存短块 depthwise 卷积修复** | `_depthwise_causal_conv` 在已有 `conv_tail` 且当前块 `t < kernel_size-1` 时，尾窗更新由错误的 `tail[:, t:]` 改为 `tail[:, :, t:]`（正确沿时间维裁掉最旧 `t` 帧）；避免分块/后缀 prefill 末块较短时维度不匹配 | 缓存命中后的短后缀/分块 prefill（如 chunk 尾块 2 token、卷积 kernel=4）不再报错；与整段前向输出 `allclose(atol=1e-4)`；单测专门覆盖 |
| R20-4 | **验证覆盖** | `ported/tests/test_ported.py` 新增 `TestChunkedPrefillR20` 三项：`logits_to_keep` 切片/跳过/错误；分块 prefill 输出一致且调用长度符合预期；缓存短块卷积与前缀缓存+分块生成一致 | 单测总数 88 → **91**，全部通过；锁定 `config.json` 默认 tiny logits 与 R19 对照 **0.0**，state_dict 键集合一致；`test_forward.py`、`bench_fast_paths.py` 正常；锁定参数统计仍为 **10028.63B / 877.99B / 880.27B**，能力配置 **10028.65B / 878.01B / 880.29B** |

**R20 验证**：91 项单测全部通过；`python3 test_forward.py` 通过（tiny 0.37M、145 个梯度张量、30 步 loss 31.709→0.000、多模态前向 OK）；`python3 ported/bench_fast_paths.py` 10 组基准正常；`count_params.py` 输出与 R19 一致；未修改 `config.json`、`config_ollama_4060.json`、`vram_budget.py`、`ollama_port.py`、`ported/tests/test_ollama_port.py`，KV cache 仍保留完整历史形状与语义。

## 4. 2026-12-27 R19 能力与降本：前缀 KV 缓存复用 + Mamba-2 缓存续写分块 scan

> 本轮把“服务层前缀缓存/上下文缓存”从清单中的未实现项落成模型层参考实现，并把缓存命中后的 Mamba-2 多 token 后缀 prefill 从逐 token 循环改为分块并行 scan；不改变锁定配置、参数量、KV cache 完整历史语义与默认输出。

| 编号 | 优化/能力点 | 实现 | 收益 |
|---|---|---|---|
| R19-1 | **前缀 KV 缓存（Prefix Cache）能力** | `KVCache.snapshot()` 只复制有效键（k/v/idx_k/state/conv_tail/last_ids），跳过 `_k_buf/_v_buf/_idx_k_buf/_k_aug/_v_aug` 解码缓冲；`KVCache.from_snapshot()` 恢复独立可写缓存；新增 `PrefixKVCache(max_entries=8)`：`put(entry)`、`match(tokens, schedule, max_prefix)` 按所有 batch 行一致的最长公共前缀匹配、`restore(entry)`；新增 `FusionModel.prefill_prefix(input_ids, thinking_level=...)` 与 `generate(..., prefix_cache=PrefixKVCache)`（`use_cache=True` 时命中前缀只 prefill 后缀，至少保留 1 个 token 取 logits）；按 `execution_schedule()` 隔离不同五档思考/循环调度，避免错误复用 | 重复长系统提示词/共享上下文只需 prefill 一次；例如 10K token 共同前缀 + 1K 新后缀，命中后只 prefill 1K 后缀，省去共同前缀的投影/注意力/专家计算（KV 复制量仍为 O(前缀) 且完整历史形状不变）；与全量前缀+后缀前向输出 `allclose(atol=1e-4)`（实测约 7.6e-6），`generate` 命中/未命中输出逐 token 一致；默认 `prefix_cache=None` 行为不变 |
| R19-2 | **Mamba-2 缓存续写分块并行 scan** | `Mamba2Block.forward` 已有 `past["state"]` 且 `t>1` 时不再调用逐 token 的 `_scan_loop`：推理走 `chunked_mamba2_scan(..., state=past["state"], return_finite=True)`，非有限回退 `_scan_loop`；训练/求梯度也使用带初始 state 的分块 scan（数学等价） | 缓存命中后的后缀 prefill / 多 token 续写不再逐 token Python 循环；合成对照（hidden=256、T=512 后缀、Mamba 单块）耗时 **16.9 → 10.5 ms（约 1.61×）**；与整段前向输出误差 <1e-4；单 token 解码仍走一步递推快路径 |
| R19-3 | **验证覆盖** | `ported/tests/test_ported.py` 新增 `TestPrefixCacheR19` 三项：快照恢复/最长前缀匹配/不同调度隔离/多后缀互不污染；`generate(prefix_cache)` 跳过前缀且首步只送后缀；Mamba-2 缓存多 token 必须走分块 scan 且结果与整段一致 | 单测总数 85 → **88**，全部通过；锁定 `config.json` 默认 tiny logits 与 R18 对照误差 **0.0**，state_dict 键集合一致；`test_forward.py`、`bench_fast_paths.py` 正常；锁定参数统计仍为 **10028.63B / 877.99B / 880.27B**，能力配置 **10028.65B / 878.01B / 880.29B** |

**R19 验证**：88 项单测全部通过；`python3 test_forward.py` 通过（tiny 0.37M、145 个梯度张量、30 步 loss 31.709→0.000、多模态前向 OK）；`python3 ported/bench_fast_paths.py` 10 组基准正常；`count_params.py` 输出与 R18 一致；未修改 `config.json`、`config_ollama_4060.json`、`vram_budget.py`、`ollama_port.py`、`ported/tests/test_ollama_port.py`，KV cache 仍保留完整历史形状与语义。

## 4. 2026-12-27 R18 同能力纯代码优化（降本增效；零接口/零配置/零参数量变化）

> 目标：不改变模型结构、锁定配置、KV cache 语义与数值结果，只减少长 prefill / 增量生成 / mHC 推理中的冗余拷贝和临时分配。

| 编号 | 优化点 | 实现 | 收益 |
|---|---|---|---|
| R18-1 | **滑窗长 prefill 分块免整块 k/v 拼接** | `MLAttention._forward_chunked_window` 中，已有上一块尾窗且当前块 `L > window` 时，不再对整块做 `torch.cat([k_tail, k])` / `torch.cat([v_tail, v])`：只有前 `window` 个 query 用小缓冲 `[k_tail, k[:window]]` 单独算，剩余 `L-window` 个 query 直接读取当前块 k/v；下一块尾窗直接从当前 k/v 末尾切片。`L <= window` 或首块保持原拼接路径 | 锁定 10T 配置（window=128、chunk=4096、24 个 MLA 层、64 heads、head_dim=v_head_dim=128、fp16）下，每块每层少分配/拷贝 `(4096-128)*64*(128+128)*2 = 124 MiB`；24 层合计 **约 2.91 GiB/块**，170,929 上下文 42 块共少约 **122 GiB** 的拷贝与临时分配；输出与 R17 逐位一致（对照误差 **0.0**） |
| R18-2 | **带 KV cache 的 `generate` 不再每步拼接整段 prompt** | `FusionModel.generate` 的 cache 路径把每步新 token 收集到列表，结束后一次性 `torch.cat([input_ids, *generated])`；`use_cache=False` 仍按原路径每步重算全序列 | 长 prompt 增量生成时不再每 token 复制整段 `ids`（170,929 token、1000 步 int64 约省 **1.27 GiB（1.37 GB）** 拷贝/分配），输出与旧实现逐 token 一致 |
| R18-3 | **mHC 推理 Sinkhorn 原地归一化 + 门控首流免 cat** | `GatedResidualStreams._sinkhorn` 推理分支原地执行行/列归一化，并复用 `[B,T,S,1]`/`[B,T,1,S]` 两块小分母缓冲；`read` 推理分支用 `w[..., 0] = 1.0` 替代 `torch.cat([ones, w[...,1:]])`。训练/求梯度路径保持 out-of-place autograd 公式 | 20 轮 Sinkhorn 每层少分配约 40 份完整 `[B,T,S,S]` 临时矩阵（能力配置 `T=170,929, S=4, fp16` 约 **208.7 MiB（218.8 MB）/层** 的拷贝/分配），非 mHC 多流路径每层少一次 `[B,T,S]` cat；推理输出与梯度路径对照误差 **0.0** |
| R18-4 | **验证覆盖** | `ported/tests/test_ported.py` 新增 `TestOptimizationR18`：分块滑窗 split 尾窗路径逐位对照、cache/no-cache `generate` 一致性、mHC 推理原地读取与梯度路径一致性 | 单测总数 82 → **85**，全部通过；锁定 `config.json` 默认 tiny logits 与 R17 对照误差 **0.0**，state_dict 键集合一致；`test_forward.py`、`bench_fast_paths.py` 正常；锁定 param 统计仍为 **10028.63B / 877.99B / 880.27B**，能力配置 **10028.65B / 878.01B / 880.29B** |

**R18 验证**：85 项单测全部通过；`python3 test_forward.py` 通过（tiny 0.37M、145 个梯度张量、30 步 loss 31.709→0.000、多模态前向 OK）；`python3 ported/bench_fast_paths.py` 10 组基准正常；`count_params.py` 锁定/能力配置输出与 R17 一致。未修改 `config.json`、`config_ollama_4060.json`、`vram_budget.py`、`ollama_port.py`、`ported/tests/test_ollama_port.py`，KV cache 完整历史形状与语义保持不变。

## 4. 2026-12-27 R17 五档深度思考调节（低 / 中 / 高 / 极高 / 最高）

> 按客户端五档菜单实现 **低、中、高、极高、最高** 五档深度思考，支持中文档位名及 `low/medium/high/xhigh/max` 别名。默认档位为 **中**；默认锁定配置不启用 Loop 段，因此默认 tiny/锁定配置的输出不受影响；在 `config_capability.json` 中启用中段 Loop 后，档位会实际改变推理计算深度。

| # | 项 | 落点 | 五档映射与行为 |
|---|---|---|---|
| R17-1 | **五档思考常量与归一化** | `modeling_fusion.py` 新增 `THINKING_LEVELS=("低","中","高","极高","最高")`、`THINKING_LEVEL_ALIASES`、`THINKING_LEVEL_SPECS`、`normalize_thinking_level()`、`thinking_level_spec()` | 档位 rank 1–5，`loop_passes`（至少执行遍数）1/2/3/4/5，`thinking_budget_tokens` 1024/4096/16384/32768/65536；中文或英文别名均可解析，非法档位抛出 `ValueError` |
| R17-2 | **配置与运行时调度** | `FusionConfig.thinking_level="中"`；`thinking_spec()`、`loop_passes_for_thinking()`；`execution_schedule(loop_passes=...)`；`FusionModel.forward(..., thinking_level=None, thinking_budget_tokens=None)` 与 `generate(..., thinking_level=None, thinking_budget_tokens=None)` | 中段 Loop 已配置时，档位只提升循环遍数不降低配置值：低=1 遍、中=2、高=3、极高=4、最高=5；输出附带 `thinking_level / thinking_budget_tokens / loop_passes` 元数据；`generate` 每步增量解码沿用同一档位；预填充和解码换档导致 KV cache 长度不匹配时明确抛出 `ValueError` |
| R17-3 | **能力配置联动** | `config_capability.json` 增加 `loop_start_layer=32, loop_end_layer=64, loop_passes=1, loop_reuse_index=true, thinking_level="中"`（不增参数；锁定 `config.json` / 4060 配置未改） | 能力配置默认“中”=中段 32 层执行 2 遍；传 `thinking_level="最高"` 时中段执行 5 遍；`thinking_budget_tokens` 可作为服务层/思考 token 配方预算口径 |

**R17 验证**：82 项单测全部通过（新增 2 项：五档常量/别名/预算单调性、五档 Loop 调度/前向/反向/`generate`/KV cache 换档报错）；锁定 `config.json` 默认 tiny logits 与 R16 对照误差 **0.0**；`config_capability.json` 参数量仍为 **10028.65B**，纯文本激活 **878.01B**，含多模态 **880.29B**；`test_forward.py`、`bench_fast_paths.py` 正常。五档定义与示例已写入 `ported/recipes/r15_capability_switches.json`。

## 4. 2026-12-27 R16 能力增强（CSA2 两级候选块索引 + 10T 能力实验配置启用）

> 在 R15 可选能力开关基础上，补齐 `ACCELERATION.md` 里 CSA2 的 candidate block 项，并提供独立的 10T 能力实验配置 `config_capability.json`（不改锁定 `config.json` / 4060 配置 / 预算文件）。`config_capability.json` 启用 R15 的 mHC 4 流、音频 4 帧 patch，以及 R16 的候选块索引；默认配置仍保持原参数量与输出。

| # | 能力项 | 落点 | 开启方式与效果 |
|---|---|---|---|
| R16-1 | **CSA2 风格两级候选块稀疏索引** | `FusionConfig.index_candidate_block_size=0`、`index_candidate_topk_blocks=0`（默认关闭，须成对启用且块大小 >=2）；`DSIndexer._candidate_block_select` 先按每个 block 内最大分选 top-k 块，再在候选块内选 `index_topk` 个 token；`forward` 与 `step_keep` 共用同一两级逻辑，保持因果/窗口 mask 与缓存增量解码一致 | 设置 `index_candidate_block_size=8, index_candidate_topk_blocks=2048`：每 query 只保留候选块内 token 参与 top-k，长上下文稀疏检索先粗后精；单测与手动两级 top-k 逐位一致、`step_keep` 与全量 `forward` 一致、非法部分配置报错 |
| R16-2 | **独立 10T 能力实验配置** | 新增 `config_capability.json`：在 `config.json` 基础上启用 `num_residual_streams=4`、`hc_sinkhorn_iters=20`、`hc_eps=1e-6`、`index_candidate_block_size=8`、`index_candidate_topk_blocks=2048`、`audio_config.patch_frames=4`；`count_params.py` 补充统计 mHC 残差流与音频 patch 参数 | 参数量从 10028.63B 增到 **10028.65B**（多 19.92M：mHC/门控 15.73M + 音频 patch 4.19M），纯文本激活 **878.01B**、含多模态 **880.29B**；锁定 `config.json` 仍为 10028.63B / 877.99B / 880.27B；默认 tiny 推理 logits 与 R15 对照误差 **0.0** |

**R16 验证**：80 项单测全部通过（新增 2 项：CSA2 候选块手动对照/step_keep/非法配置、capability 配置开关与参数统计）；`test_forward.py`、`bench_fast_paths.py` 正常；`count_params.py config.json` 仍输出 10028.63B / 877.99B / 880.27B，`count_params.py config_capability.json` 输出 10028.65B / 878.01B / 880.29B；默认 tiny 参数、state_dict 与 R15 一致。`config_capability.json` 与 `ported/recipes/r15_capability_switches.json` 记录开启方式，可直接作为能力训练/评测的起点配置。

## 4. 2026-12-27 R15 能力增强（可选结构开关，默认关闭；不改锁定配置/参数量/预算）

> 本轮面向“提升能力”，把 Accelerate 清单里两个明确的未实现项落成代码：**mHC 风格流形约束残差流**与 **MiMo 音频 4 帧 patch 压缩**。两者均为显式可选开关，默认值保持关闭，`config.json`、锁定部署配置、预算口径、既有模型输出与默认参数量不变；开启后才新增对应参数与能力。锁定配置仍为 96 层 / 10028.63B 总参 / 877.99B 激活 / 1.05M 上下文。

| # | 能力项 | 落点 | 开启方式与效果 |
|---|---|---|---|
| R15-1 | **mHC 流形约束残差流（Hyper-Connections 风格）** | `FusionConfig.hc_sinkhorn_iters=0`、`hc_eps=1e-6`；`num_residual_streams>1` 且 `hc_sinkhorn_iters>0` 时，`GatedResidualStreams` 新增每层 `mix` 线性投影，输出 `[B,T,S,S]` 混合矩阵，经 `softmax` 后交替行/列归一化 `hc_sinkhorn_iters` 次，近似双随机；读取时用 `w_s × M[s,j]` 得到有效跨流系数。动态矩阵初始化为近单位阵，输入可梯度反传 | 设置 `num_residual_streams=4, hc_sinkhorn_iters=20`（相对默认单流 tiny 多 5,184 参数：4 流门控 1,024 + mHC `mix` 4,160）；单测验证矩阵非负、行/列和误差 <1e-4、前向/反向正常；`hc_sinkhorn_iters=0` 时与原 `GatedResidualStreams` 完全一致 |
| R15-2 | **音频 4 帧 patch 压缩（25Hz→6.25Hz）** | `AudioConfig.patch_frames=1`（默认关闭）；`AudioEncoder` 在两个 stride-2 卷积得到 25Hz 特征后，把连续 `patch_frames` 帧拼接并线性投影回原 hidden（4 帧时 `patch_proj` 为 `4*hidden -> hidden`），不足 4 帧时右侧补零后向上取整；随后走原有 Transformer blocks 与输出投影 | 设置 `audio_config.patch_frames=4`：音频 token 序列缩短 4 倍（示例 10 帧→3 token），减少后续音频 Transformer/融合序列长度；默认 `patch_frames=1` 不建 `patch_proj`、输出与原来一致；单测验证 shape、反向梯度与非法配置报错 |

**R15 验证**：78 项单测全部通过（新增 2 项：mHC 双随机矩阵/梯度/默认不变、音频 4 帧 patch shape/梯度/非法值）；`test_forward.py`、`count_params.py`（仍为总参 10028.63B / 纯文本 877.99B / 含多模态 880.27B）、`bench_fast_paths.py` 正常；默认配置参数数仍为 0.37M tiny（366,652 参数），默认 tiny 推理 logits 与 R14 对照最大误差 **0.0**、state_dict 键集合一致；未改 `config.json`、`config_ollama_4060.json`、`vram_budget.py`、`ollama_port.py`、`ported/tests/test_ollama_port.py`。可选开启方式见 `ported/recipes/r15_capability_switches.json`，无需改锁定配置即可在实验配置中覆盖。

## 4. 2026-12-27 R14 已落地（同能力、零接口变化；MoE 单遍 token 分块降峰值 + Delta 分块推理临时量原地复用）

> 仍保持锁定 `config.json`、参数量、对象、KV cache 完整历史语义与形状、显存/内存预算口径不变；没有新增内存/显存预算，也没有裁剪或改写 KV cache。训练与求梯度路径继续走原 out-of-place 自动微分，原地复用只在 `torch.no_grad()` 推理启用；`MoE.add_into_residual` 与 `chunked_gated_delta_rule` 接口保持不变。

| # | 项 | 落点 | 结果 |
|---|---|---|---|
| R14-1 | **MoE 推理残差改为单遍 token 分块，消除整段 z/routed/路由索引缓冲** | `MoE.add_into_residual` 新增 `_INFER_CHUNK_TOKENS=4096`：每块内完整走「norm → router/top-k → down latent → 路由专家 → 共享专家 → up → 原地加回 residual」；先算共享专家并释放归一化块，再算 up，避免三份 `[L,hidden]` 同时驻留；不再预分配整段 `z`、`routed`、`w_buf`、`idx_buf` | 默认 170,929 上下文、fp16、latent=4096、top-87 粗估：单层 MoE 临时工作区峰值由约 **2.89 GiB 降到约 0.22 GiB（约 -2.67 GiB/层）**，不再同时存在两份 `[T,4096]` latent（各约 **1.30 GiB**）、路由索引/权重缓冲及 dispatch 排序数组。合成对照（hidden=256、latent=128、16 专家 top-4、T=65536、fp32）：峰值 RSS 增量 **487.9 -> 382.4 MiB（-21.6%）**，耗时 **2261 -> 1398 ms（约 1.62×）**；与 `x + moe(norm(x))` 数值最大误差 **0** |
| R14-2 | **DeltaNet 分块推理块内临时矩阵原地复用** | `chunked_gated_delta_rule` 推理分支：`g` 原地 `clamp_min_/log_/cumsum_`；`g_prev` 用零张量直接拷贝前缀；`lmat`、`rhs`、`weights`、`out`、`scale` 均在新建块内缓冲上原地完成指数/缩放/加减；`lmat` 对角线原地 `+1` 后直接 `solve_triangular`（不再分配 `eye+lmat`）；state 由新算出的 `kw^T @ upd` 原地累加 `state*decay`。不修改调用方 q/k/v/beta/alpha/state，训练分支保持原公式 | 每 64-token 块少分配多份 `[B,H,L,L]` 与 `[B,H,L,Dv]` 级临时量（默认 H=32、L=64、Dv=128、fp16 约 **1.5–2 MiB/块**），48 个 Delta 层全部受益；合成 GatedDeltaNet 块（hidden=512、T=16384、fp32）峰值约 **348 -> 353 MiB**（噪声范围内）、耗时约 **1298 -> 1268 ms**，主要降低分配次数与瞬时峰值；单测验证推理输出与 grad 路径误差 <1e-5 且输入张量逐位未变 |

**R14 验证**：76 项单测全部通过（新增 2 项：MoE `add_into_residual` 分块与整块参考/反向路径对照且复用原缓冲、Delta 分块推理与 grad 路径对照并校验输入不变）；`test_forward.py` 通过（145 个参数张量有梯度、30 步 loss 31.709 -> 0.000、多模态前向 OK）；参数统计仍为总参 **10028.63B**、纯文本激活 **877.99B**、含视觉/音频/MTP **880.27B**；`ported/bench_fast_paths.py` 10 组基准正常。与 R13 参考源码 `/tmp/modeling_fusion_r13.py` 对照：训练/求梯度 logits、loss、全部参数梯度最大误差 **0**，`inputs_embeds` 未被修改；默认 tiny 推理 logits 最大误差 **1.53e-5**、cache 最大误差 **3.58e-7**、decode logits 误差 **1.91e-6**；长分块路径（T=300、chunk=64）logits 最大误差 **1.53e-5**、cache **8.34e-7**、decode **1.91e-6**；KV cache 形状/历史长度/锁定配置/预算口径均未改动。

## 4. 2026-12-27 R13 已落地（同能力、零接口变化；推理原地 scan/conv、分块 norm1 与残差缓冲复用）

> 仍保持锁定 `config.json`、参数量、对象、KV cache 完整历史语义与形状、显存/内存预算口径不变；没有新增内存/显存预算，也没有裁剪或改写 KV cache。原地/分块复用只在 `torch.no_grad()` 推理启用，训练与求梯度路径保持原 out-of-place 自动微分；`input_norm` 为可选参数，默认 `None` 完全兼容旧调用。

| # | 项 | 落点 | 结果 |
|---|---|---|---|
| R13-1 | **Mamba-2 scan 推理块内原地写回** | `chunked_mamba2_scan` 新增推理原地分支（`no_grad` 且各张量 dtype 一致）：`dt*xc` 后原地除 `P`，`cumsum` 结果直接 `add_(state)`、`mul_(P)`、`mul_(Cc)`；`D*xc` 直接写入预分配 `y` 切片再 `add_(st)`，去掉每块多份 `[B,C,H,P]` 临时量；块尾 `state` 仍独立 clone，训练/求梯度走原 out-of-place 分支 | 默认配置块 scan（B=1、C=64、H=64、P=256、fp16）每块少约 **2 MiB** 级中间量，输出/state 与训练路径及 R12 对照误差 **0**；单测覆盖输入/初始 state 不被原地修改与 state 独立存储 |
| R13-2 | **depthwise 因果卷积长块不再拼接 tail + 整段输入** | `_depthwise_causal_conv` 在已有 `conv_tail` 且 `t>1`、标准因果卷积时，先对块输入做左侧 padding 卷积，再只用 `tail + x 前缀` 重算前 `k-1` 个输出并直接构造新 tail；同时修复首块长度 `< k-1` 时 `conv_tail` 未左侧补零导致后续分块卷积形状错误的边界问题 | 默认 Mamba-2 层（d_inner=16384、4096 token、fp16）单次卷积不再同时保留拼接输入与卷积输出两份约 **128 MiB** 缓冲（峰值约少 **128 MiB**）；Delta 层（hidden=8192）约少 **64 MiB**。kernel=4/3/1、含 bias/无 bias、含 t=1 与短首块的任意分块对照误差 <1e-5 |
| R13-3 | **FusionBlock 推理把 norm1 下沉到注意力/序列层并按块归一化 + 复用注意力输出作残差缓冲** | `FusionBlock.forward` 推理不再先算整段 `self.norm1(x)`，而是把原始 `x` 与 `input_norm=self.norm1` 传给 `MLAttention` / `DeltaNet` / `GDP` / `Mamba2Block`；分块路径在块内对 `[B,chunk,H]` 归一化，非分块路径在入口归一化；注意力返回后执行 `attn_out.add_(x)`，直接复用注意力输出张量作为第一段残差结果，随后仍走 R12 的 MoE/Dense `add_into_residual` | 默认 170,929 上下文、fp16、hidden=8192 下，分块路径每层不再落整段 norm1 激活约 **2.61 GiB**，同时不再为 `x + attn_out` 分配新残差张量约 **2.61 GiB**（单层合计最多约 **5.22 GiB**；非分块路径仍省残差复用的一份）。合成对照（hidden=1024、T=16384、chunk=2048、fp32、sink+indexer）：MLA `norm_in` 峰值 RSS **435.2 -> 379.1 MiB（-12.9%）**、耗时 **1240 -> 909 ms（约 -27%）**；单测用 hook 验证分块推理时 norm1 输入长度均小于整段 T，且复用缓冲输出与参考一致 |
| R13-4 | **MLA 分块滑窗快路径：块内 norm + 单次 kv_b 投影 + 跨块共享窗口缓存** | `MLAttention._forward_chunked_window` 新增 `input_norm`，把 norm1 放进块循环；取消 `split_kv` 的两份按 head 权重复制（`wk/wv`），每块直接单次 `kv_b_proj`；`_attend_windowed(..., keep_cache, sdpa_cache)` 让 4096 块之间复用满块掩码、sink 偏置与带零槽 k/v 缓冲；缓存 idx_k 前保留 `xc`，完成后再释放 | 默认配置 fp16 下不再保留 `wk+wv` 临时权重约 **96 MiB**（kv_lora=4096、H=64、nope=64、v=128）；单块 4096 token 的 k/v 相关活跃由约 **224 MiB 降到 160 MiB（少约 64 MiB）**；跨块不再重复分配/清零窗口掩码与 sink 零槽缓冲。tiny 长分块对照 logits 最大误差 **5.72e-6**、缓存状态误差 0～**4.77e-7**、decode logits 误差 **1.91e-6** |
| R13-5 | **长序列模块统一 `input_norm` 接口** | `MLAttention.forward`、`GatedDeltaNet.forward/_forward_chunked_inference`、`GatedDeltaProduct.forward`、`Mamba2Block.forward/_forward_chunked_inference` 增加可选 `input_norm=None`；非分块/单 token 解码在入口应用，分块推理在每块先 norm 后卷积/投影，conv tail 仍保存上一块归一化输入尾部，数值语义不变 | 与 FusionBlock 联动避免各层整段 norm1；默认 tiny no_grad logits、grad logits、训练 loss、全部参数梯度、cache prefill/decode 输出及 cache k/v/idx_k/state/conv_tail 与 R12 误差均为 **0**；长分块路径误差见 R13-4 |

**R13 验证**：74 项单测全部通过（新增 4 项：Mamba scan 原地分支与 grad 路径对照、depthwise conv 分块 tail 与完整序列对照（含 kernel=1/3/4、bias、短首块）、MLA `input_norm` 分块与整段对照、FusionBlock norm1 分块 hook 与注意力输出缓冲复用）；`test_forward.py` 通过（145 个参数张量有梯度、30 步 loss 31.709 -> 0.000、多模态前向 OK）；参数统计仍为总参 **10028.63B**、纯文本激活 **877.99B**、含视觉/音频/MTP **880.27B**；`ported/bench_fast_paths.py` 10 组基准正常。R13 与 R12 参考源码 `/tmp/modeling_fusion_r12.py` 对照：默认 tiny 的 no_grad logits、启用梯度 logits、训练 loss、全部参数梯度、缓存 prefill/decode 输出及全部 cache 状态最大误差均为 **0**；长分块路径（T=300、chunk=64、window=12、sink=True）no-cache/cache logits 最大误差 **5.72e-6**、decode logits **1.91e-6**、各层 cache state/conv_tail/k/v/idx_k 误差 **0～4.77e-7**；`inputs_embeds` 未被原地修改。合成独立进程峰值 RSS（fp32）：Mamba-2 块（hidden=512、T=32768）约 **518 -> 492 MiB（-5%）**，DeltaNet（hidden=512、T=32768）约 **463 -> 411 MiB（-11%）**，MLA+norm（hidden=1024、T=16384、chunk=2048、sink+indexer）**435 -> 379 MiB（-13%）** 且耗时 -27%；KV cache 形状/历史长度/锁定配置/预算口径均未改动。

## 4. 2026-12-27 R12 已落地（同能力、零接口变化；推理残差融合 + 分块窗口 MLA prefill + RoPE 临时量压缩）

> 仍保持锁定 `config.json`、参数量、对象、KV cache 完整历史语义与形状、显存/内存预算口径不变；没有新增内存/显存预算，也没有裁剪或改写 KV cache。分块、原地累加与滚动尾窗只在 `torch.no_grad()` 推理启用，训练/求梯度保持原 out-of-place 自动微分路径。`inputs_embeds` 由调用方传入时仍先 clone 保护，不会被原地残差写回污染。

| # | 项 | 落点 | 结果 |
|---|---|---|---|
| R12-1 | **去掉 `input_ids` 推理路径的多余整段 embedding clone** | `FusionModel.forward` 用 `caller_embeds = inputs_embeds is not None` 记录来源，只对调用方直接传入且未被多模态注入替换的 `inputs_embeds` 做 clone；内部 `embed_tokens(input_ids)` 产生的张量直接进入残差流 | 默认 170,929 上下文 fp16 下，每次 `input_ids` 推理少 clone 一份 `[1,T,8192]` **2.61 GiB** 及一次整段拷贝；`test_r10_inputs_embeds_not_mutated_and_fp16_mla_rotary` 继续通过 |
| R12-2 | **稠密 Expert / MoE 推理输出分块原地累加进残差** | 新增 `Expert.add_into_residual` 与 `MoE.add_into_residual`，`FusionBlock` 推理在首段残差 `x` 上直接调用：稠密层逐 token 块计算 `norm2`+专家并原地加回；MoE 第一遍分块算 norm/router/topk/down（不落整份 norm），路由专家分组算完 `routed` 后第二遍分块重算 RMSNorm 并算 shared/up，直接按原加法顺序 `residual + (up + shared)` 原地写回 | 默认 170,929 上下文 fp16 粗估：MoE 单层不再保留整份 `[B,T,H]` 的 norm2、shared、up、MoE 输出（各约 **2.61 GiB**），单层峰值约 **6.65 -> 4.2 GiB**；2 个 Dense 层不再保留整份 norm2 与专家输出（每层共约 **5.2 GiB**）。合成对照（hidden=512、T=16384、fp32）：MoE 峰值 RSS 增量 **144.4 -> 70.3 MiB（-51%）**、耗时 **831 -> 548 ms（约 1.52×）**；Dense **130.8 -> 120.9 MiB（-8%）**、耗时 **1262.6 -> 1097.5 ms（约 -13%）** |
| R12-3 | **MLA 长 prefill 滑窗快路径按 4096 token 分块 + 滚动尾窗** | `MLAttention._forward_chunked_window`：逐块做 q/kv_a/kv_b/rope/qk-norm/窗口注意力/o_proj，只把上一块尾部 `window` 个 k/v 传下一块（局部 `position_offset` 复用 `_attend_windowed`），输出直接写入整段 out 缓冲；`past` 为空/空 dict 的首次 prefill 也支持，仍写出与原实现同形状的完整历史 `k`/`v`/`idx_k` 缓存；非空历史 cache、外部 mask、`reuse_sparse` 等继续走原路径 | 默认配置 24 个 MLA 层、window=128、index_topk=256 满足快路径条件；T=170,929 fp16 下不再同时展开整段 `q`/`k`/`v`/`out_bt`（各约 **2.61 GiB**）与 `kv_a`（约 **1.32 GiB**），块工作区约 **0.4–0.5 GiB**、滚动尾窗仅约 **4 MiB**；空 cache 首次 prefill 仍保留完整 k/v 缓存，后续增量解码语义不变。合成对照（hidden=512、heads=8、T=8192、window=128、fp32）：峰值 RSS 增量 **80.7 -> 69.3 MiB（-14%）**、耗时 **263.3 -> 254.6 ms**；tiny 分块等价单测误差 <1e-5，空 cache 预填缓存 k/v/idx_k 数值误差 **0**、logits 误差 7.6e-6 |
| R12-4 | **RoPE 原地旋转保持逐位运算顺序并压缩临时量** | `apply_rotary_inplace` 改为只保留一份 `x1` 旧值与一份 `x2*sin` 半尺寸临时量（两份半尺寸），其余乘/减/加全部原地完成，且保持与 `apply_rotary` 相同的乘法与加法顺序 | 与 `apply_rotary` 逐位相等（fp32 测试误差 **0**），整段 tiny logits/grad/cache 与 R11 对照误差 **0**；默认 170,929 fp16 下 `[1,64,T,32]` 半尺寸约 **0.652 GiB**，单次 q 或 k 旋转峰值临时量由约 **2.6 GiB** 降到约 **1.3 GiB**（少约 1.3 GiB/次），同时避免 `a/b` 两份结果及中间乘积拷贝 |
| R12-5 | **Mamba scan 尾状态 owned clone + Delta 块掩码原地清零** | `chunked_mamba2_scan` 的 `state = st[:, -1].clone()` 让返回/缓存状态不再作为 `[B,C,H,P]` 块缓冲视图；`chunked_gated_delta_rule` 两处 `torch.where(mask, value, zeros_like(kk))` 改为先算值再 `masked_fill_` 清零上三角 | 默认每层 Mamba state 只持 `[B,H,P]`（约 **32 KiB**），不再拖住 64-token 块缓冲（约 **2 MiB/层**，24 层约 **47 MiB**）；Delta 每块少两份 `[B,H,C,C]` 的 `zeros_like`/where 临时量。单测验证 state 存储独立且数值不变 |

**R12 验证**：70 项单测全部通过（新增 3 项：MoE/Dense 原地残差累加与 FusionModel 分块对照、MLA 分块滑窗及空 cache 首次 prefill 与缓存 k/v/idx_k 对照、RoPE 原地逐位相等与 Mamba state 独立存储）；`test_forward.py` 通过（145 个参数张量有梯度、30 步 loss 31.709 -> 0.000、多模态前向 OK）；参数统计仍为总参 **10028.63B**、纯文本激活 **877.99B**、含视觉/音频/MTP **880.27B**；`ported/bench_fast_paths.py` 10 组基准正常。与 R11 参考源码 `/tmp/modeling_fusion_r11.py` 逐项对照 tiny 模型：no_grad logits、启用梯度 logits、训练 loss、全部参数梯度、缓存增量输出最大误差均为 **0**；`inputs_embeds` 未被修改；KV cache 形状/历史长度/锁定配置/预算口径均未改动。

## 4. 2026-12-27 R11 已落地（同能力、零接口变化；长上下文分块推进 + 缓存尾状态去视图 + MLA 投影拆分）

> KV cache 仍保持完整历史语义与形状，未裁剪、未改写；配置、锁定预算口径、参数量、对象与模型能力不变。训练/求梯度路径继续走原 out-of-place 写法，分块与原位缓冲复用只在推理启用；`_attend_windowed` 的 sink 偏置/kv 缓冲复用也只在 `no_grad` 下启用，训练多块反传保持一次性临时张量。

| # | 项 | 落点 | 结果 |
|---|---|---|---|
| R11-1 | **修复 conv 尾状态缓存拖住整段缓冲的视图泄漏** | `_depthwise_causal_conv` 缓存 `past["conv_tail"]` 时改为 `tail.clone(memory_format=torch.contiguous_format)`，只保留 `[B,d,ks-1]` 的独立小张量 | 旧实现把切片视图放进 cache：默认 170,929 上下文 fp16 下，每个 Delta 层拖住 `norm1` 输入缓冲约 **2.61 GiB**（48 层约 125 GiB），每个 Mamba-2 层拖住整份 `in_proj` 缓冲 `[B,T,32960]` 约 **10.49 GiB**（24 层约 252 GiB），带 cache 的预填充根本放不下；修复后每层只保留 **KB 级** 尾状态，后续增量卷积数值不变 |
| R11-2 | **Mamba-2 长序列推理按时间块推进** | `chunked_mamba2_scan` 新增可选初始 `state`；`Mamba2Block._forward_chunked_inference` 以 4096 token 为块，conv 尾状态与 scan 状态跨块连续传递，块内直接投影/卷积/scan/norm/门控/输出；任一块非有限返回 `None` 交回原整段路径兜底；训练与缓存已存在 state 的增量解码保持原路径 | 单块不再展开整段 `proj/xc/y4/z/gate`；默认 170,929 上下文 fp16 单层块内活跃粗估由 R10 的 **20.93 GiB** 降到约 **5.7 GiB**（输出+输入 5.22 GiB + 4096-token 块工作区约 0.5 GiB）。合成对照（hidden=512、T=16384、fp32、B=1）：独立进程峰值 RSS 增量 **387.3 -> 220.9 MiB（-43%）**，前向耗时 **1770 -> 1172 ms（-34%）** |
| R11-3 | **Gated DeltaNet 长序列推理按时间块推进** | `GatedDeltaNet._forward_chunked_inference` 以 4096 token 为块连续传递 conv 尾状态与 delta state；推理块内投影/归一化/分块 delta rule/输出投影逐块完成；无 cache 且 CUDA 检测到 FLA 可用时仍优先整段 FLA 核，缓存已存在 state 的增量走原路径 | 不再同时展开整段 `xc` 与 `q/k/v`；默认 fp16 单层活跃粗估约 **6.52 -> 5.5 GiB**。合成对照（hidden=512、delta 512、T=16384、fp32）：峰值 RSS 增量 **196.5 -> 136.9 MiB（-30%）**，耗时 **1014 -> 721 ms（-29%）** |
| R11-4 | **Expert / Engram 长序列 token 分块** | `Expert.forward` 仅对 3D `[B,T,d]` 输入（shared/dense expert）按 4096 token 分块，分块 `w2` 直接 `matmul(..., out=slice)` 写入输出缓冲，路由专家 2D 小组保持原路径；`Engram.forward` 推理按 8192 token 查表并直接 `matmul(..., out=slice)` 投影 | 默认共享/稠密 Expert 的 `[B,T,8200]` 门控/中间激活由各约 **2.61 GiB** 降到每块约 **0.0625 GiB**；按 R10 同口径粗估 MoE 单层活跃约 **9.13 -> 6.65 GiB**，2 个 Dense 层单层中间量约 **10.43 -> 5.4 GiB**；Engram 少整段 `[B,T,2048]` 约 **0.65 GiB** 激活。合成对照：Expert 峰值 RSS 增量 **595.1 -> 227.0 MiB（-62%）**，耗时 **2198 -> 1940 ms（-12%）**；Engram 峰值 RSS 增量 **80.6 -> 64.8 MiB（-20%）**（2048 维/32K token 对照耗时 1453 -> 1259 ms，小尺寸合成因块数少约慢 5%） |
| R11-5 | **MLA 长 prefill 拆分 kv 投影 + 窗口 sink 偏置/缓冲复用 + 提前释放输入** | 推理 `t>=256` 时按 `kv_b_proj.weight` 的 head 分组拆成 nope/v 两次 `F.linear`，不再先落整份 `kv` 再让 v 视图拖住；解码仍保留单 GEMM 避免整理权重开销。`simple_window` 的 gate/idx_k 在 `kv_b_proj` 前计算并提前 `del x`；`_attend_window_block` 推理复用带零槽 k/v 缓冲与缓存 sink 偏置（`keep_key`/dtype 分组），训练回退 `_attend_sdpa` | 默认 fp16 MLA 层：不再分配整份 `kv_b_proj` 组合缓冲约 **3.91 GiB**，窗口局部活跃峰值粗估约 **13.06 -> 10.45 GiB**；154 块窗口不再每块分配/清零 4D bias 与复制拼接 k/v。合成对照（hidden=512、T=8192、window=128、fp32）：峰值 RSS 增量 **189.6 -> 145.6 MiB（-23%）**，耗时 **436 -> 389 ms（-11%）** |
| R11-6 | **MoE 调度临时量释放 + 缓存尾 token 去视图 + scan 续跑接口** | `_dispatch_grouped` 求完 `unique_consecutive` 后立即 `del order, sorted_e`，`MoE.forward` dispatch 后 `del z, idx, w`；`cache.last_ids` 改 clone 避免拖住整段 `input_ids`；`chunked_mamba2_scan(..., state=...)` 支持状态续跑 | 降低路由调度峰值临时占用（`order/sorted_e/sorted_idx/w` 级约数百 MiB）；预填充长序列后缓存不再持有输入 ids 视图；状态续跑单测误差 <1e-5 |

**R11 验证**：67 项单测全部通过（新增 6 项：conv 尾缓存独立小张量、Mamba/Delta 长序列分块等价与续解、scan 初始 state 续跑、Expert/Engram 分块等价、多块窗口训练梯度对照、缓存尾状态不拖整段缓冲）；`test_forward.py` 通过（145 个参数张量有梯度、30 步 loss 31.709 -> 0.000、多模态前向 OK）；参数统计仍为总参 **10028.63B**、纯文本激活 **877.99B**、含视觉/音频/MTP **880.27B**；`ported/bench_fast_paths.py` 10 组基准正常。与 R10 参考实现逐项对照：tiny 模型 no_grad logits、grad-enabled logits、训练 loss、全部参数梯度、缓存增量输出最大误差均为 **0**；长序列分块 fp32 对照 Mamba 2.4e-7、Delta 9.3e-9、Expert 1.0e-7、Engram 3.6e-7、MLA 拆分投影 **0**；所有 KV cache 形状/历史长度/锁定配置/预算口径均未改动。

## 4. 2026-12-26 R10 已落地（同能力、零接口变化；继续压缩 prefill / 推理活跃张量与拷贝）

> KV cache 仍保持完整历史语义与形状，未裁剪、未改写；配置、锁定预算口径、参数量与模型能力不变。R10 的原地分支只在 `torch.no_grad()` 推理下启用，训练/求梯度路径继续走原 out-of-place 写法。与 R9 逐项对照：no_grad logits、grad-enabled logits、训练 loss、全部参数梯度、预填充/增量 KV cache 最大误差均为 **0**。

| # | 项 | 落点 | 结果 |
|---|---|---|---|
| R10-1 | MLA 推理原地 RoPE + 提前释放输入 | 推理分支 `apply_rotary_inplace` 把旋转直接写回 `q[..., :rope_dim]` / `k[..., :rope_dim]`，不再 `cat` 新 q/k；cos/sin 对齐 q/k dtype；无 mask 窗口快路径在 q/kv 投影后提前算 gate 与缓存 idx_k 并 `del x` 释放 norm1 输入 | 默认 24 个 MLA 层、170,929 上下文按 fp16 计，单层不再分配新 q + 新 k 两份整段各 2.61 GiB（合计 **5.21 GiB**），并去掉每段 1.30 GiB 的旋转分量临时量；同时避免 fp16/bf16 下 RoPE 把 q/k 提升为 float32（此前 fp16 MLA 会因 dtype 不一致报错）。`del x` 再少一份 2.61 GiB 的输入激活常驻 |
| R10-2 | 滑窗注意力零拷贝输出布局 + 掩码复用 + 推理原地门控 | `_attend_windowed` 新增可选 `out_bt=[B,T,H,V]` 输出缓冲，块结果直接写入并 `reshape` 视图交给 `o_proj`；推理门控 `out.mul_(g)` 原地；块掩码按 `(ql,kspan,offset)` 复用；attention 完成后 `del q,k,v,k_all,v_all` 再进 `o_proj` | 去掉 `[B,H,T,V] -> [B,T,H*V]` 整份转置拷贝与门控新结果各 **2.61 GiB**（单 MLA 层共 5.21 GiB 分配）；`q/k/v` 局部引用提前释放，v 视图不再拖着整份 `kv_b_proj` 3.91 GiB 缓冲进入输出投影；长上下文 prefill 不再每块重建 `arange` 掩码 |
| R10-3 | Mamba-2 输入/投影缓冲释放、分段有限性检查、conv 原地 SiLU | 推理 `del x`；卷积后复制 `z/Cc/dt` 并 `del proj,xs` 释放整份 in_proj 输出（含未使用的 Bc）；scan 后 `del xc`、门控后 `del z,gate`；`chunked_mamba2_scan(..., return_finite=True)` 按 2048 token 分段检查有限性；`_depthwise_causal_conv` 推理时 `F.silu(..., inplace=True)` | 默认 24 个 Mamba-2 层、170,929 上下文 fp16、B=1 的活跃张量估算：单层峰值约 **31.36 -> 20.93 GiB（少约 10.43 GiB）**；不再生成整段 `[B,T,H,P]` 布尔有限性掩码 **2.61 GiB**（改为约 32 MiB 分段），conv SiLU 少一份 **5.21 GiB** 临时输出；输出/state 与 R9 误差 **0** |
| R10-4 | DeltaNet / GDP 输入与投影释放、原地归一化、零拷贝输出 | 推理 `del x`、`del xc`；`F.normalize(..., out=...)` 原地归一化 q/k；`sigmoid_` 原地 beta/alpha；`chunked_gated_delta_rule(out_layout="bthd")` 与 GDP `[B,T,H,Dv]` 输出缓冲让 `reshape` 给 `o_proj` 零拷贝；分块/循环后 `del q,k,v,beta,alpha`；conv 原地 SiLU | 每个 Delta 层少一份输入+一份 conv 激活各 **2.61 GiB**、少 q/k 归一化副本各 **1.30 GiB**、少输出转置拷贝 **1.30 GiB**、少 conv SiLU 副本 **2.61 GiB**；GDP 层额外少 q+k+v 合计 **9.13 GiB** 常驻及输出转置拷贝 **1.30 GiB**；默认 48 个 Delta 层全部受益 |
| R10-5 | MoE / Expert 推理内存链重排 | 推理 shared expert 先算（此时 routed 仍是 latent 1.30 GiB 而非 hidden 2.61 GiB），`del x`、`up(routed)` 后 `del routed` 再原地加 shared；`Expert` 推理 `F.silu(..., inplace=True)` / `relu+pow_` 原地、`gate.mul_(w3x)` 后 `del w3x,x`；专家循环每专家后 `del y` | 默认 94 个 MoE 层、170,929 上下文 fp16 估算，单层活跃张量峰值约 **13.05 -> 9.13 GiB（少约 3.91 GiB）**；Expert 中间量 [B,T,8200] 约 2.61 GiB 级副本不再叠加；输出与 R9 误差 **0** |
| R10-6 | 残差流写回原地 + 层循环局部引用释放 + CPU RMSNorm 融合 | 推理 `GatedResidualStreams.write` 单流 `streams.add_(y)`、多流 `streams[target].add_(y)`（训练仍 clone/out-of-place）；`del y,x_in` 防上一层输出拖到下一层 forward 返回；外部 `inputs_embeds` 未被替换成新张量时先 clone 保护调用方输入；`RMSNorm` 在 CPU/CUDA 均优先 `F.rms_norm` | 每层少分配一份 `[B,T,H]` 流结果 **2.61 GiB**（默认 96 层），并避免上一层 y 跨下一层常驻一份 **2.61 GiB**；多流 S>1 省整份 `[S,B,T,H]` clone；CPU 上 fp16/bf16 不再显式生成 float32 归一化中间量；R10 后 `test_r10_inputs_embeds_not_mutated...` 验证 API 输入不变 |

**R10 验证**：61 项单测全部通过（新增 3 项覆盖 `out_bt` 布局、`bthd`/`return_finite`、`inputs_embeds` 不变性与 fp16 MLA）；`test_forward.py` 通过；参数统计仍为总参 **10028.63B**、纯文本激活 **877.99B**、含视觉/音频/MTP **880.27B**；`ported/bench_fast_paths.py` 10 组基准正常。合成块独立进程峰值 RSS（hidden=512、T=8192、fp32）：MLA **239.3 -> 160.1 MiB（-33%）**、Mamba-2 **217.3 -> 177.1 MiB（-19%）**；同配置前向耗时 MLA 约 **221.7 -> 190.0 ms**、Mamba-2 约 **278.6 -> 264.1 ms**。

## 4. 2026-12-26 R9 已落地（同能力、零接口变化；只降 prefill/推理峰值内存与拷贝）

> KV cache 保持 R8 的完整历史语义与形状，未做任何裁剪、改写或缓存口径变化；R9 只释放临时张量、复用原地预算并消除重复分配，所有数值/梯度与 R8 逐位一致（对照误差 0）。

| # | 项 | 落点 | 结果 |
|---|---|---|---|
| R9-1 | Mamba-2 块内即时计算 a/b_term | `chunked_mamba2_scan` 把 `a_c = exp(dt_c*A)` 与 `b_c = dt_c*xc_c` 移到 chunk 循环内，不再先分配整段 `[B,T,H]` 与 `[B,T,H,P]` 中间量 | 默认 24 个 Mamba-2 层、170,929 上下文按 fp16 计，单层不再保留一份 **5.21 GiB** 的 `b_term` 全程中间量；输出/state 与 R8 误差 **0**，T=2048 微基准速度约 1.09× |
| R9-2 | MLA 及时释放投影/旧 QK 视图 | `MLAttention.forward` 在构造 k/v 后 `del kv_a/kv_c/k_rope/k_nope/kv`，RoPE 后 `del q_rot/q_pass/k_rot/k_pass` | 默认 24 个 MLA 层、170,929 上下文按 fp16 计，单层调用峰值少旧 q/k 两份各 2.61 GiB（合计 5.22 GiB）再加 `kv_a` 1.32 GiB，约 **6.54 GiB**；避免旧视图把张量拖到函数结束；输出/梯度与 R8 误差 **0** |
| R9-3 | MoE 路由/专家/输出链内存优化 | 推理分支：router `sigmoid_/add_` 原地执行、`topk` 后 `del logits`、`w.div_`、`dispatch` 后 `del z`、shared 输出 `out.add_`、专家 `gate.mul_(w3)` 与 `y.mul_(路由权重)` 原地乘法；训练分支保留原 out-of-place autograd 路径 | 默认配置 170,929 上下文按 fp16 计：路由 logits 少一份 0.33 GiB、latent `z` 在 up 前释放 1.30 GiB、hidden 结果少一份 2.61 GiB；shared expert 中间量少一份 2.61 GiB，routed expert 平均每组少约 0.22 GiB；推理与 grad-enabled 参考 logits/梯度误差 **0** |
| R9-4 | Mamba 门控与 FusionBlock 第二段残差原地累加 | 推理分支 Mamba `norm(y).mul_(silu(z))`、`FusionBlock` 第二段 `x.add_(moe_out)` 原地写回；训练/在计算图内仍走 out-of-place | Mamba 少一份 `[B,T,d_inner]` 峰值中间量（默认 170,929 上下文 fp16 约 **5.21 GiB**）；FusionBlock 每层第二次残差少一份 `[B,T,hidden]`（约 **2.61 GiB**）；58 项单测、`test_forward.py`、参数统计与基准全部通过 |

## 4. 2026-12-26 R8 已落地（回退 R7 有界缓存后的替代优化；同能力、零接口变化）

> R7（滑窗层有界 KV 缓存）因会改变 `past["k"]` 形状/历史语义已按用户要求回退（revert），KV cache 恢复完整历史语义。R8 改为完全不改缓存形状、配置与锁定口径的 prefill 激活/拷贝优化。

| # | 项 | 落点 | 结果 |
|---|---|---|---|
| R8-1 | Mamba-2 分块 scan 预分配输出 | `chunked_mamba2_scan` 直接写入预分配的 `[B,T,H,P]` 输出，去掉逐块 list 累积后再 `cat` 的整份输出二次拷贝；缺失项用 `new_empty` 整块写入 | 微基准 B=2/T=512/H=8/P=64：3.462ms → 1.453ms（**约 2.38×**），输出与块末 state 误差 **0**；默认 24 个 Mamba-2 层、170,929 上下文按 fp16 计，单层调用少一份约 **5.21 GiB** 的峰值输出拷贝 |
| R8-2 | Gated DeltaNet 分块预分配 + 三角掩码复用 | `chunked_gated_delta_rule` 预分配 `[B,H,T,Dv]` 输出并复用块内 `strict/tril_out` 掩码；`GatedDeltaProduct` 输出改为预分配写入；`Mamba2Block._scan_loop` 回退路径也预分配 | Delta 微基准：2.361ms → 2.052ms（约 **1.15×**），误差 **0**；默认 48 个 DeltaNet 层单层峰值少约 **1.30 GiB** fp16 输出拷贝；GDP 同理去掉 `torch.stack` 整份拷贝 |
| R8-3 | 滑窗分块注意力预分配输出 | `MLAttention._attend_windowed` 先分配 `[B,H,T,V]` 输出，再逐 query 块写入，去掉 list + `cat` 的输出二次拷贝与临时块输出累积 | 微基准 T=2048 / window=128：旧 list+cat 10.62ms → 5.75ms（约 **1.85×**），最大误差 **0**；默认 24 个 MLA 层、170,929 上下文按 fp16 计，单层峰值少约 **2.61 GiB** 输出拷贝；2D padding mask 路径同样受益 |
| R8-4 | Expert 默认 GateFloor=0 跳过多余加法 | `Expert.forward` 在 `gate_floor==0` 时直接 `silu(w1(x)) * w3(x)`，不再生成一次 `+0.0` 中间张量遍历 | 默认配置 gate_floor=0，所有 routed/shared expert 每次前向都省一次中间张量加法；有 gate_floor 时保持原式；57 项单测、`test_forward.py`、参数统计与基准全部通过 |

## 4. 2026-12-26 R6 已落地（同能力工程优化；不改任何锁定参数）

| # | 项 | 落点 | 结果 |
|---|---|---|---|
| R6-1 | 带 padding mask 的滑窗分块注意力 | `MLAttention.forward` 识别 2D key padding mask 与全 True 4D mask：2D mask 按窗口块切片参与 SDPA，不再展开 T×T 掩码；4D 全 True 直接走无 mask 快路径；共享 indexer 开启且 mask 非全 True 时保守回退 | 微基准 T=1024 / window=128 / 2D mask：全尺寸 mask 17.10ms → 分块 4.96ms（**3.45×**），输出误差 4.8e-7；带 padding 的 prefill/增量解码与手写全量路径误差 <1e-4 |
| R6-2 | 分块 DeltaNet 的 einsum 改 matmul | `chunked_gated_delta_rule` 内 `kk/qk/out/state` 四处 einsum 改为矩阵乘 | 微基准 T=256：5.17ms → 4.46ms（**约 1.16×**），数值误差 0；逐 token 对照与缓存等价单测通过 |
| R6-3 | Mamba-2 单 token 解码一步递推 | `Mamba2Block.forward` 在缓存 t==1 时直接更新 state 与输出，省去逐 token 循环的 list/stack | 仅消除 Python/分配开销，输出与 `_scan_loop` 等价；57 项单测、`test_forward.py` 与参数统计全部通过 |

## 4. 2026-12-26 R5 已落地（同能力工程优化；不改任何锁定参数）

| # | 项 | 落点 | 结果 |
|---|---|---|---|
| R5-1 | 滑窗分块 SDPA + 饱和索引器跳过 | `MLAttention._attend_windowed` / `indexer_fast_ok`；当窗口内可见位置数 ≤ indexer top-k（默认 128+1 ≤ 256）且无外部 mask/跨层复用风险时，跳过 q/score/topk，并按 query 块只计算可见 key 区间 | CPU 微基准 T=1024 / window=128：全量 mask 16.18ms → 5.11ms（**3.17×**）；单 token 解码 K=4096：0.269ms → 0.069ms（**3.92×**）；不再分配 T×T 全掩码，长上下文临时显存/内存显著下降 |
| R5-2 | sink 缓存前置槽 + 单次掩码写入 | `_cache_append(..., leading=1)` 在 K/V 缓冲区前置 1 个 value=0 sink 槽，SDPA 直接使用 `_k_aug/_v_aug` 视图；additive bias 原地 `masked_fill_`，无 sink 时直接传 bool mask | 每步解码少一次整段 K/V `torch.cat` 与一次 bias 分配；`past["k"]` 仍是真实 token 视图、形状语义不变；容量内 `data_ptr` 不变 |
| R5-3 | 单 token depthwise 因果卷积 | `_depthwise_causal_conv` 公共路径，DeltaNet / GDP / Mamba-2 单 token 解码改为窗口点积 + bias，多 token 仍走 F.conv1d | 微基准 0.054ms → 0.006ms（**8.65×**）；增量卷积与全量前向误差 <1e-4 |
| R5-4 | 其余零行为变化小优化 | DeltaNet/GDP 单步 rank-1 更新合并为一次外积；MoE 排序后 token 映射用 `order // k`；Engram/PLE n-gram 改用 `F.pad` 并向量化合 head 偏移；ViT 改用 SDPA | 微基准 decode16（KV cache vs 全量）34.96ms → 27.59ms（加速比 2.71× → **3.48×**）；56 项单测通过；`test_forward.py` 通过；总参 10028.63B / 激活 877.99B 不变 |

## 4. 2026-12-26 R4 已落地（同能力工程优化；不改任何锁定参数）

| # | 项 | 落点 | 结果 |
|---|---|---|---|
| R4-1 | Gated DeltaNet 分块并行 | `modeling_fusion.py::chunked_gated_delta_rule`，`GatedDeltaNet` 完整 prefill / 多 token 增量改走分块，单 token 增量走一步 matmul | 与逐 token 参考循环误差 <2e-7（含块间 state 续跑）；CPU 微基准 B=1/H=16/T=256/D=64：0.0320s → 0.0119s，**2.69×**；数学口径不变 |
| R4-2 | KV cache 预留缓冲追加 | `modeling_fusion.py::_cache_append`，MLA 的 k/v 与共享 indexer 的 idx_k 不再每步 `torch.cat` 复制整段历史，按 256 token slack 分段扩容 | CPU 512 步追加微基准：0.0083s → 0.0051s，**1.62×**；缓存前向/增量等价单测误差 <1e-4，容量内不重分配 |
| R4-3 | GDP / 短序列索引器小优化 | `GatedDeltaProduct` 内循环改广播外积 + matmul；`DSIndexer.forward` 在 `topk >= T` 时跳过 topk/scatter | 不改变输出；tiny 推理与 53 项单测全部通过 |

## 4. 2026-12-20 已落地（同能力工程优化，不改 878B / top-87 / 96 层 / 1.05M）

按“不降能力，只优化代码”完成并推送；`config.json` 参数一字节未动（总参 10028.63B / 激活 877.99B）：

| # | 项 | 落点 | 结果 |
|---|---|---|---|
| 1 | Mamba-2 分块 scan | `modeling_fusion.py::chunked_mamba2_scan`（chunk=64），异常自动回退循环 | CPU 单测误差 1e-7；微基准 1.17×（含投影/卷积/输出层） |
| 1b | DeltaNet CUDA 核 | `try_fla_gated_delta`：CUDA + 安装 FLA 时走 `chunk_gated_delta_rule`；CPU 保留循环 | 接口就绪，无 GPU 未实测 |
| 2 | MoE 分组调度 | `MoE._dispatch_grouped`：排序 + `unique_consecutive` 分组，只算命中专家 | 与逐专家 mask 误差 0；256 专家 top-8 微基准 1.33×；GPU 可把方法体换成 DeepGEMM/Triton grouped GEMM |
| 3 | MLA 注意力 | `MLAttention._attend_sdpa`：SDPA + additive mask（sink 作为额外 value=0 key） | 与手写实现误差 1e-5；CPU 微基准 3.01×；GPU 自动选可用 SDPA 后端 |
| 4 | KV cache 增量解码 | `KVCache` + MLA 缓存 k/v/idx_k、DeltaNet/Mamba-2 状态+卷积尾窗、Engram 尾 token；Engram 改因果 n-gram；索引器 top-k 加因果 mask | 12 token 全量 vs 7+5 增量最大误差 1.5e-5，argmax 一致；解码 16 token 5.32× |
| 5 | 投机解码 | `ported/adapters/speculative.py::draft_with_mtp / speculative_decode_step / speculative_generate` | 与逐 token 贪心生成完全一致（单测通过）；无训练权重因此暂为 1 token/步 |
| 7 | FP8 数值验证 | `ported/adapters/fp8_validation.py`（E4M3 逐行模拟，cosine/top-1 门禁） | tiny 随机模型：cosine 0.99976、top-1 1.0、相对 L2 2.2% |

测试：`test_forward.py`（过拟合 30 步 30.07→0.000，1.4s）、`test_ported.py` 12 项、`test_fast_paths.py` 7 项全部通过；`count_params.py` 复核总参 10028.63B / 激活 877.99B。

下一步（需要 GPU 或训练权重）：

1. GPU 上安装 FLA / mamba-ssm / FlashMLA / DeepGEMM，把 `try_fla_gated_delta`、`_dispatch_grouped`、`_attend_sdpa` 替换为融合内核并复测吞吐。
2. 服务层补 PagedAttention / 前缀缓存 / chunked prefill；KV 分层 offload（LMCache / Mooncake）与 FP8 KV。
3. `torch.compile` + CUDA Graph + continuous batching / PD 分离。
4. FP8 TensorCore kernel 接入（TransformerEngine），在 33B loss 曲线通过 `fp8_validation.py` 门禁后再谈 878B。
5. 训练出权重后 `draft_with_mtp` 才能真正提高接受长度（当前未训练模型接受率≈首 token）。


## 5. 2026-12-27 R24 已落地：FP4 KV cache + ZAYA 自投机

按 R23 后的下一批“降本 + 能力”方向，接入 DeepSeek-V4.1 的 FP4 主 KV 存储和 ZAYA1.5-8B-Diffusion 的自投机解码参考；**默认配置不变，锁定 10T / 4060 参数与预算文件未改**。

| # | 项 | 落点 | 结果 |
|---|---|---|---|
| R24-1 | **DeepSeek-V4.1 E2M1 FP4 主 KV cache** | `modeling_fusion.py::fp4_quantize/fp4_dequantize/_cache_append_fp4`；`FusionConfig.kv_cache_fp4=False, kv_fp4_group_size=16`；`KVCache(kv_fp4=..., kv_fp4_group_size=...)`；`_cache_append` 在 `_kv_fp4` 时只对 `k/v` 走 packed uint8 + 每 16 通道 FP16 scale，`idx_k`、DeltaNet/Mamba 状态保持原精度；读取时即时反量化 | 单组 4bit packed + FP16 scale 理论约 0.625 B/元素（相对 fp16 2 B 约 3.2× 存储缩减）；tiny 单测验证 `k_fp4_packed` 字节 + scale 小于同容量 fp16；`snapshot/from_snapshot` 保留紧凑存储（不复制整份反量化 k/v）；默认 `False` 时完全走原路径 |
| R24-2 | **ZAYA1.5 式自投机解码参考** | `ported/adapters/speculative.py::ZayaSelfSpeculativeHead`（mask 嵌入 + mix + rank-256 Markov 偏置，复用目标 `lm_head`；`uses_own_kv_cache=False, extra_kv_cache_bytes()==0`）；`FusionConfig.self_speculative_block_size=0`；`FusionModel.generate_self_speculative()` 使用同套目标权重草稿 + 精确贪心验证 | tiny 单测验证自投机输出与 `model.generate`（cache/no-cache）逐 token 一致；默认关闭不建草稿头、不增加参数；生产侧可把草稿槽并入同一前向的 masked-diffusion 内核，参考模型保持可 CPU 验证的两段前向 |
| R24-3 | **能力配置联动** | `config_capability.json` 增加 `kv_cache_fp4=true, kv_fp4_group_size=16`；`ported/recipes/r15_capability_switches.json` 增加 `fp4_kv_cache` 与 `zaya_self_speculative` 条目 | 参数量不变仍为 **10028.65B / 878.01B / 880.29B**（自投机草稿头只在 block_size>0 时按需创建，能力配置保持 0） |
| R24-4 | **测试** | `ported/tests/test_ported.py::TestR24Fp4KvAndSelfSpec` 2 项：FP4 量化往返/紧凑 cache/snapshot/前缀缓存；自投机与贪心生成逐 token 一致、默认关闭无头 | 新增 2 项单测通过；锁定 `config.json` 参数统计仍为 10028.63B / 877.99B / 880.27B |

**R24 验证**：`python3 -m unittest discover -s ported/tests -q` 97 项全部通过；`python3 test_forward.py` 通过（tiny 0.37M、145 个梯度参数、30 步 loss 31.709→0.000、多模态前向 OK）；`python3 ported/bench_fast_paths.py` 正常；`count_params.py config.json` → **10028.63B / 877.99B / 880.27B**，`config_capability.json` → **10028.65B / 878.01B / 880.29B**；未修改 `config.json`、`config_ollama_4060.json`、`config_4060_8g.json`、`config_hybrid_4060_16g.json`、`vram_budget.py`、`ollama_port.py`、`ported/tests/test_ollama_port.py`。

**R24 说明**：FP4 KV 参考实现优先保证可读、可测和接口一致；生产 GPU 路径可把 `fp4_quantize/fp4_dequantize` 换成 fused E2M1 内核。自投机参考在纯 PyTorch 模型里用两段前向模拟同一模型草稿+验证，保持与贪心输出严格一致，且不新增独立草稿 KV cache；后续可将草稿槽并入单次 masked-diffusion 前向。
