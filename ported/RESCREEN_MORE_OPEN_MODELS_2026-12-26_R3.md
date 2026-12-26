# 更多开源模型复筛与优化记录 R3（2026-12-26）

口径：只移植**可离线验证的参考机制/适配器**，不下载权重，不改 `config_ollama_4060.json` 锁定预算
（显存 7.89GB / GPU 总占用 7.1396GB / 内存 10.2340GB / 上下文 170,929 / 4bit 权重 8.3185GB）。
本轮继续扩大候选池，新增 14 个 2026-12 开放权重/开放框架条目（含同一系列多个尺寸）。

## 1. 本轮新发现与取舍

| 模型 | 发布 / 许可 | 规模与架构要点 | 移植判断 | 落点 |
|---|---|---|---|---|
| **Muse Glimmer 1.5**（Meta Superintelligence Labs） | 2026-12-18，Apache 2.0 | 29.6B 稠密多模态；52 层 = 39 局部 SWA（2,048 窗口）+ 13 全局，[局部×3, 全局]×13；GQA 32Q/2KV；注意力输出带学习门控；仅局部层 RoPE；1M 上下文；DFlash2 草稿约 2.8B/5 层，块并行提出，按批大小自适应验证预算 | **高，直接移植**：4:1 局部/全局 + 全局 NoPE 与现有 swa/mla 完全可组合；DFlash2 批预算可直接复用现有块草稿框架 | `muse_glimmer_attn_types` / `muse_glimmer_layer_windows`、`global_nope`、`rope_for_layer`、`dflash2_verify_budget`、`recipes/muse_glimmer_merge.json` |
| **Nemotron-Labs Cascade-3**（NVIDIA） | 2026-12-18，OpenMDW-1.1 | 31.58B 总参 / 3.2B 激活；52 层 = 23 Mamba-2 + 23 MoE + 6 注意力；128 路由专家 top-6 + 1 共享；32Q/2KV；注意力 NoPE；1M 上下文，BF16 全上下文 KV 约 6GiB（6 KiB/token）；Cascade RL + 多域 on-policy 蒸馏 MOPD | **中，机制已被覆盖**：Mamba+MoE+NoPE 均在现有骨架内；记录配方与 6 注意力层 KV 口径 | `recipes/nemotron_cascade3_merge.json`、本文件 |
| **Mistral 5 Nano（preview）**（Mistral AI + NVIDIA） | 2026-12-17，Mistral 5 Ecosystem（修改版 MIT，$1B 收入/MaaS 需单独协议） | 95.2B 总参 / 6.7B 激活；40 块 = 32 GDP 线性注意力 + 8 稀疏注意力；512 路由专家 top-10 + 1 共享；3 条残差流；1M 上下文 | **高，移植 GDP 与块配比**：Gated DeltaProduct 每 token 3 次 Householder 更新；稀疏注意力全查询头共享 indexer top-2048 | `mistral5_attn_types(40,8)`、`GatedDeltaProduct`（`attn_types="gdp"`、`gdp_steps=3`） |
| **Mistral 5 Flash（preview）** | 同上 | 422.1B 总参 / 24.1B 激活；52 块 = 40 GDP + 12 稀疏 MQA；其余同 Nano | **高，同一套机制** | `mistral5_attn_types(52,12)`、`recipes/mistral5_merge.json` |
| **Amazon Ergo**（Amazon Frontier Model Research） | 2026-12-01，Amazon Ergo Open-Weights License | 1.1T 总参 / 55B 激活；64 层 = 1 稠密 + 63 MoE；256 路由专家 top-8 + 1 共享；**非门控 ReLU²** 专家 + 每专家输出 RMSNorm 与可学习缩放；sigmoid 路由重归一；3:1 SWA-512（RoPE）/ 全局 NoPE；所有层逐头 Q/K RMSNorm；1M 上下文；约 3B DSpark 草稿 | **高，直接移植**：ReLU² 专家、每专家 RMSNorm、全局 NoPE、逐头 QK-Norm 均可开关复用 | `ergo_attn_types` / `ergo_layer_windows`、`moe_relu2`、`moe_expert_norm`、`qk_norm_per_head`、`global_nope`、`recipes/ergo_merge.json` |
| **OpenEuroLLM Prelude 9B** | 2026-12-04，Apache 2.0 | 稠密 Qwen3 风格 9B，10T token、35 语言；权重、检查点、数据目录、训练代码与日志全开放 | **低，仅记录**：无新架构，价值在完全开放训练数据/日志 | 本文件 |
| **Bienenelfe-Mini**（Aleph Alpha） | 2026-12-12，Apache 2.0 | 11.9B 总参 / 0.65B 激活英德 MoE；262K 上下文；四档 reasoning effort；开放预训练/SFT/RL 全阶段检查点；官方声明不作生产部署 | **低，仅记录**：小激活 MoE + 全阶段开源配方，架构细节待完整技术报告 | 本文件 |
| **Nanbeige4.3-3B**（BOSS 直聘南北阁） | 2026-12-09，Apache 2.0 | 约 3B 非嵌入（4.17B 总参）Looped Transformer，512K 上下文；用同族 33B 教师做 **On-Policy Distillation**：逐 token 对齐 + 响应级回报加权 + 聚焦关键/困难 turn | **高，移植 OPD 损失** | `ported/adapters/losses.py::on_policy_distill_loss` |
| **ZAYA1.5-8B-Diffusion**（Zyphra） | 2026-12-10，Apache 2.0 | 8.8B 总参 / 1.3B 激活（不含嵌入 0.75B）；40 层压缩卷积注意力 CCA + top-1 MoE（16 专家）；131K 上下文；同一套权重以一步 masked diffusion 草稿块、同一前向内自回归验证，不需要独立草稿模型 | **中，仅记录**：自投机扩散块与现有块草稿/验证结构同思路；自投机需与目标前向融合，暂不并入模型主体 | 本文件；参考 `BlockDraftHead` / `speculative_verify` |
| **Sage-Evolve-35B**（上海 AI Lab） | 2026-12-08 前后，MIT | 35B MoE / 3B 激活；自演化后训练框架：黑盒动态观测、12×12 能力矩阵、平台期刷新动态题库、实验树记忆、跨轮技能蒸馏 | **高，移植评估/实验管理适配器** | `ported/adapters/self_evolve.py::CapabilityMatrix`、`DynamicTaskBank`、`ExperimentTree` |
| **Nemotron 3.5 Decision 8B**（NVIDIA） | 2026-12-15，OpenMDW-1.1 | 8.49B 稠密 Ministral 3 骨干 + 双向注意力；在 readout token 上一次前向给候选选项打分/概率，不打字；Fast 一次读多题，Accurate 每题重读；128K 输入、最多 256 选项 | **低，仅记录**：专用决策头，不是通用语言模型生成架构 | 本文件 |
| **EmbeddingGemma for Biomedicine**（Google） | 2026-12-17，HAI-DEF 条款 | 270M / 440M / 740M 生物医学嵌入模型 | **低，仅记录**：检索嵌入模型，与生成骨架不同 | 本文件 |
| **Ling-3.2-Flash**（inclusionAI） | 2026-12-07，MIT | Ling-3.3 同族前一版本；R2 已按 3.3 的 7:1 KDA/CSA 与 DSpark 机制移植 | **无需重复实现**：同族机制已覆盖 | R2 记录 |

## 2. 本轮新增代码

### 2.1 Muse Glimmer 1.5 / Amazon Ergo 局部—全局混合
- `muse_glimmer_attn_types(n=52)`：每 4 层 3 个 `swa` + 1 个 `mla`（39/13）；`muse_glimmer_layer_windows(..., swa_window=2048)`：局部 2048、全局 0。
- `ergo_attn_types(n=64)`：48 个 `swa` + 16 个 `mla`；`ergo_layer_windows(..., swa_window=512)`：局部 512、全局 0。
- `FusionConfig.global_nope=True` + `rope_for_layer(layer_idx)`：局部 `swa` 保留 RoPE，全局 `mla` 走 NoPE；`MLAttention` 支持逐层 `use_rope` 覆盖。

### 2.2 Amazon Ergo MoE 与注意力稳定化
- `Expert(non_gated_relu2=True)`：省略 `w3` 门控分支，前向 `w2(relu(w1(x))²)`；`FusionConfig.moe_relu2` 开关。
- `FusionConfig.moe_expert_norm=True`：每个路由专家输出先做 RMSNorm，再乘 `expert_scale[e]`（形状 [n_routed_experts, moe_latent_size]）后参与加权和。
- `FusionConfig.qk_norm_per_head=True`：`MLAttention` 对每个头的 Q/K 做 RMSNorm 后再旋转。

### 2.3 Mistral 5 Gated DeltaProduct 与块配比
- `mistral5_attn_types(num_blocks=40, sparse_blocks=8)`：Nano 生成 32 `gdp` + 8 `mla`；`(52, 12)` 生成 Flash 的 40 `gdp` + 12 `mla`（稀疏块均匀分布）。
- `GatedDeltaProduct`：新增 `attn_types="gdp"` 线性注意力实现；每次读取状态前用独立 k/v/beta/alpha 投影连续做 `gdp_steps`（默认 3）次 delta 更新；无额外 KV cache，支持增量 `state`/`conv_tail`。
- Mistral 5 的“全查询头共享 indexer top-k”与“3 条残差流”由现有 `reuse = sparse.any(dim=1, keepdim=True)` 与 `num_residual_streams=3` 覆盖，无需新代码。

### 2.4 DFlash2 自适应验证预算
- `dflash2_verify_budget(batch_size)`：按 vLLM 公开调度，1–7 批验证 15 个草稿、8–31 验证 7 个、32–128 验证 3 个、更大批验证 1 个，避免“批量 × 15”验证位置爆炸。

### 2.5 Nanbeige4.3 OPD 损失
- `on_policy_distill_loss(...)`：逐 token KL + 响应级回报权重（标量或 [B]）+ token mask + 困难 turn 加权；按有效权重归一化。

### 2.6 Sage-Evolve 自演化适配器
- `CapabilityMatrix`：12×12 能力分数/覆盖率矩阵，支持 `weak_cells`、`saturated_cells`、`blind_cells`。
- `DynamicTaskBank`：连续 `plateau_patience` 轮无提升触发刷新，版本 +1、难度按 `difficulty_step` 上升；记录版本化历史。
- `ExperimentTree`：保存假设、父子关系、通过/拒绝状态与分数，支持取最佳已通过节点。

## 3. 验证

```bash
python3 -m unittest discover -s ported/tests -q   # 51 项全部通过
python3 test_forward.py
python3 distill_qw.py --teacher-config config_tiny.json --student-config config_tiny.json \
  --steps 1 --seq-len 8 --batch-size 2 --group-clip
python3 train_qw.py --config config_tiny.json --steps 1 --seq-len 8 --batch-size 2 --group-clip
```

## 4. 来源

- Muse Glimmer 1.5 模型卡：http://www.shturl.cc/91ba4cccbf0ee2b3f25badf3837f040c ；DFlash2 草稿配置：http://www.shturl.cc/1d2be338e6431fa68230b977f58255d9 ；vLLM 支持与验证预算：https://vllm-project.github.io/2026/12/21/muse-glimmer-1-5.html ；论文：https://arxiv.org/html/2610.24628v2
- Nemotron-Labs Cascade-3：https://dev.to/ai_maya_063fc568e157562fd/nemotron-labs-cascade-3-30b-a3b-6-attention-layers-out-of-52-a-1m-token-kv-cache-of-only-6-gib-232b ；https://aiwiki.ai/wiki/nemotron_labs_cascade_3_30b_a3b ；https://neurohive.io/en/news/nemotron-labs-cascade-3-nvidia-open-coding-model/
- Mistral 5：https://sebastianraschka.com/blog/2026/mistral-5-architecture-notes.html ；https://vllm.ai/blog/2026-12-01-amazon-ergo ；https://www.sglang.io/blog/mistral-5-support ；https://zharf.ai/en/blog/mistral-5-flash-nano-open-models-release
- Amazon Ergo：https://vllm-project.github.io/2026/12/01/amazon-ergo.html ；https://www.sglang.io/blog/amazon-ergo-day0-support ；https://developer.nvidia.com/blog/scale-coding-agents-with-amazon-ergo-on-nvidia-vera-rubin-and-nvidia-blackwell/
- OpenEuroLLM Prelude 9B：https://www.ozercemkelahmet.com/articles/openeurollm-prelude-9b-fully-open-base-model
- Bienenelfe-Mini：https://arxiv.org/html/2612.24263v1 ；https://ultrathink.ai/news/aleph-alpha-releases-bienenelfe-mini
- Nanbeige4.3-3B：http://www.shturl.cc/84755b8760a9a38b65e28415a42e6073 ；https://explainx.ai/blog/nanbeige-4-3-3b-looped-transformer-512k-apache-open-model-intelligence-index-december-2026
- ZAYA1.5-8B-Diffusion：http://www.shturl.cc/4d1f832607a3f4593bdfebe26eced1cb ；https://vllm-project.github.io/2026/12/10/zaya1.5-8b-diffusion.html
- Sage-Evolve-35B：http://www.shturl.cc/0cfc375fe7600ca57c140910863a1224 ；https://arxiv.org/pdf/2612.24800 ；https://hyper.ai/cn/papers/2612.24800
- Nemotron 3.5 Decision 8B：https://build.nvidia.com/nvidia/nemotron-3.5-decision-8b/modelcard ；https://developer.nvidia.cn/blog/nvidia-nemotron-3-5-decision-brings-fast-accurate-decisions-to-ai-agents/
- 12 月发布清单：https://beevr.ai/blog/open-source-ai-models-december-2026 ；https://limitdigest.com/guides/new-ai-models-december-2026/
- EmbeddingGemma Biomedicine：https://beevr.ai/blog/open-source-ai-models-december-2026
