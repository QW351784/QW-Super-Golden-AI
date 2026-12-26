# 更多开源模型复筛与融合记录（2026-12-26）

口径：只吸收**参考架构 / 推理机制 / Agent 适配层**，不下载上游权重，不改锁定 4060 配置
（显存 7.89GB / GPU 总占用 7.1396GB / 内存 10.2340GB / 上下文 170,929 / 4bit 8.3185GB）。
所有落地项都在 `modeling_fusion.py`、`ported/adapters/` 与 `ported/tests/test_ported.py` 中，
`python3 -m unittest discover -s ported/tests -q` 全部通过。

## 1. 本轮扫描到的开放权重/开放代码模型

| 模型 | 发布时间 / 许可 | 规模 | 可借鉴机制 | QW 处理 |
|---|---|---|---|---|
| **Qwen4-35B-A3B** | 2026-12-04 / Apache-2.0 | 约 56B 含 20.5B PLE，激活约 3B，1M | QSA 块级稀疏索引（4 token/块选 512 块）；4 条残差流 + 门控残差；PLE 每层 n-gram 嵌入（每 token 读 16 行）；GateFloor + GroupClip | **已落地**：`qsa_block_size/qsa_block_topk`（`DSIndexer._qsa_block_select`）、`GatedResidualStreams`、`PerLayerEmbedding`、`Expert.gate_floor`、`audit_embedding_rows` |
| **INTELLECT-4** | 2026-12-18 / MIT | 284B/13B，1M | 原生递归语言模型（RLM）：持久 Python kernel、递归子 Agent、自动压缩上下文；技术报告 arXiv:2612.35428 | **适配器落地**：`ported/adapters/recursive_agent.py`（`RecursiveContextManager`、`PersistentKernel`、`RecursiveAgent`，默认不执行外部代码） |
| **Nemotron-Labs Cascade-3-30B-A3B** | 2026-12-18 / OpenMDW-1.1 | 31.6B/3B，1M，52 层（23 Mamba + 23 MoE + 6 attention） | Mamba-2/MoE/attention 23:23:6 配比；128 专家 top-6 + 1 shared；Cascade RL + MOPD；厂商自报 SWE-bench Verified 75.7、Terminal-Bench 2.1 85.3、DTSWEv1.1 55.4、NL2Repo 55.6、CyberGym 74.5 | **配方记录**：`recipes/more_open_models_2026-12-26.json` 的 `cascade3_layer_mix`，QW 已能用 `attn_types/moe_layers` 配出同构比例，不改默认 10T 配置 |
| **Hydra 1 Flash** | 2026-12-16 / MIT | 321B，288 专家选 8，1M | 异步多智能体 RL；同策略多 Peer 共享消息板 + JavaScript 沙箱网页研究 | **适配器落地**：`ported/adapters/multi_agent.py`（`SharedMessageBoard`、`Peer`、`HydraSwarm`）；多 Peer 共享黑板 / 轮次 / 投票聚合 |
| **Inkling 2 Mini Base** | 2026-11-20 / Apache-2.0 | 26.4B/3.4B 单 pass，3 passes 后 5.4B，24 层 | 中间 12 层（layers 6–17）跑 3 遍，每遍独立 KV + 上一遍门控消息；Block Attention Residuals；local/global hybrid | **部分落地**：`loop_message_gate` + `loop_gates`（同层重复执行时门控消息 m=σ(g·h_prev)·h_prev），默认关闭不增参数；Block Attention Residuals 只做记录 |
| **OLmicro** | 2026-12-01 / Ai2 全文开放 | 275M–2.7B | 80% Gated DeltaNet + 20% 全注意力（4:1）；NoPE 无位置编码，64K | **已落地**：`olmico_attn_types()` 4:1 配比 helper + `use_rope=False` NoPE 开关（默认 True，不改变现有输出） |
| **OpenEuroLLM Prelude 9B** | 2026-12-04 / Apache-2.0 | 9B dense，10T tokens，35 语言 | 完全开放（权重/checkpoint/数据/日志/代码）的 pre-training 复现样板 | **记录**：配方/复现规范参考，不并入架构 |
| **Bienenelfe-Mini** | 2026-12-12 / Apache-2.0 | 11.9B/0.65B，262K | 稀疏激活 + 长上下文小模型路线 | **记录**：仅作 4060 档位对照；锁定配置不动 |
| **Nanbeige4.3-3B** | 2026-12-10 | 3B | Looped Transformer + OPD（on-policy distillation） | **已覆盖**：Loop 调度已有；OPD 仅记录 |
| **Mistral 5 Nano / Flash** | 2026-12-17 / 修改版 MIT | 95.2B/6.7B、422.1B/24.1B，1M | 1M 上下文开放权重；Nano 1×H100、Flash 8×H100 | **记录**：长上下文部署档位对照；不改变 10T / 4060 配置 |
| **Gemma 4 31B** | 2026-12 / Gemma Terms | 31B | 5 局部 SWA : 1 全局层的层型配比 | **已落地 helper**：`gemma4_attn_pattern` / `gemma4_layer_windows` |

## 2. 已落地代码逐项说明

### 2.1 Qwen4 QSA 块级稀疏索引
- 配置：`qsa_block_size=4`、`qsa_block_topk=0`（0 关闭，保持逐 token DSA）。
- `DSIndexer._qsa_block_select`：把 key 维按块大小 padding 后取块内 max 分数，选 top-k 块后展开回 token 级 keep；
  纯 PyTorch，CPU 可测；`forward` 与 `step_keep` 都走同一逻辑。
- 单测：选块数 ≤ 块大小 × top-k；块内 token 选择一致；因果 mask 不越界。

### 2.2 Qwen4 四条残差流 + 门控残差
- 配置：`num_residual_streams=1`（默认关闭，不增任何参数）；设为 4 即启用。
- `GatedResidualStreams`：0 号流直通，其余流按 `sigmoid(gate)` 叠加；每层输出写回轮转目标流，结束求和合并。
- 默认 `num_residual_streams=1` 时逐位旁路，旧单测与参数量不变。

### 2.3 Qwen4 PLE 每层 n-gram 嵌入
- 配置：`ple_vocab_size`（0 关闭）、`ple_dim`、`ple_heads`（偶数）、`ple_layers` 层号列表。
- `PerLayerEmbedding`：bigram/trigram 哈希查表，多 head 拼接 -> 线性 -> 门控 -> 因果深度可分离短卷积。
- 单测覆盖前向与层注入；真实部署按 Qwen4 口径是 20.5B 大表放 CPU/磁盘，不占 GPU 常驻。

### 2.4 GateFloor 与嵌入行范数体检
- 配置：`gate_floor`（默认 0.0）；`Expert` 改为 `(SiLU(w1 x)+δ) * w3 x`。
- `audit_embedding_rows(model)`：输出近零行比例与最小行范数，供训练前体检（Qwen4 论文指出近零嵌入在门控混合模型会放大梯度）。

### 2.5 NoPE
- 配置：`use_rope=False` 关闭 MLA 的 RoPE，保留内容注意力；默认 True 保持原行为。

### 2.6 Inkling 2 Mini 循环 pass 门控消息
- 配置：`loop_message_gate=True`（默认 False，不增参数）；配合 `loop_start_layer/loop_end_layer/loop_passes`。
- 同一层被重复执行时，`x_in += sigmoid(g·h_prev) * h_prev`，只消费自己的上一遍输出。

### 2.7 Gemma 4 5:1 / OLmicro 4:1 配比 helper
- `gemma4_attn_pattern(12)` / `gemma4_layer_windows(12)`：5 层局部 SWA + 1 层全局；
- `olmico_attn_types(10)`：4 层 Gated DeltaNet + 1 层全注意力，配 `use_rope=False` 即 OLmicro 式 NoPE 混合。

## 3. 适配器层（不改模型权重）

### 3.1 INTELLECT-4 递归语言模型
- `RecursiveContextManager`：块级上下文、超限自动压缩为 summary 块并保留 `parent_id` 血缘；
- `PersistentKernel`：持久命名空间；默认拒绝执行外部代码，须调用方显式传 `executor`；
- `RecursiveAgent`：code / subagent / answer 三类动作，递归深度上限与自动压缩。

### 3.2 Hydra 1 Flash 多 Peer 共享消息板
- `SharedMessageBoard`：追加式消息板、按作者/标签/关键词检索、快照；
- `Peer` + `HydraSwarm`：同步轮次协作、每 Peer 研究函数写回共享板、按内容投票聚合；
- 同步实现便于离线单测，部署时可直接替换为异步任务队列。

## 4. 未并入项与原因

| 项 | 原因 |
|---|---|
| Cascade RL / MOPD / 3 遍循环训练 | 需要训练环境和权重，按“只排除需要训练的”原则仅保留配方 |
| Inkling Block Attention Residuals | 属于新残差结构，会改默认模型输出；仅记录，未在默认路径启用 |
| Hydra JavaScript 网页沙箱 | 真实执行需要浏览器/Node 沙箱与网络权限，仓库只做消息板与调度参考 |
| Qwen4 GroupClip | 属于优化器更新裁剪，默认训练器是 AdamW；`gate_floor` 与行范数体检已先落 |
| 新模型权重（284B/321B/95B 等） | 4060 与仓库都不适合携带权重；只吸收机制，不下载权重 |

## 5. 来源

- Qwen4-35B-A3B：https://vllm-project.github.io/2026/12/04/qwen4-35b-a3b.html ；https://arxiv.org/pdf/2612.17856
- INTELLECT-4：https://www.primeintellect.one/blog/intellect-4 ；https://arxiv.org/abs/2612.35428
- Nemotron-Labs Cascade-3-30B-A3B：https://research.nvidia.com/labs/nemotron/nemotron-cascade-3/
- Hydra 1 Flash：https://www.tao.media/perplexity-opens-hydra-1-flash-weights-for-ai-research-teams/
- Inkling 2 Mini：https://thinkingmachines.ai/news/inkling-2-mini/ ；https://vllm-project.github.io/2026/11/20/inkling2-mini
- OLmicro：https://studio.aisa.one/explore/en/items/20261201-7c3e9bf42cf9
- OpenEuroLLM Prelude 9B：https://www.ozercemkelahmet.com/articles/openeurollm-prelude-9b-fully-open-base-model
- Mistral 5 Nano/Flash：https://casrai.org/news/mistral-5-nano-flash-open-weight-previews-nvidia-2026
- 2026-12 开源清单：https://beevr.ai/blog/open-source-ai-models-december-2026