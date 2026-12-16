# 1214 复筛：升级后抢走了谁的“最强项”

复筛时间：2026-12-16。对象：DeepSeek-V4.1-Flash-1214（2026-12-14 发布，MIT，552B 骨干 + 196B Engram ≈ 748B，prefill 8B / decode 16B 激活，1M 上下文，权重约 510GB）。

结论：**1214 不只是顶替 1017 的位置，它在 4 个原本属于别家的维度上已经反超**；另外 4 家（GLM-5.3、MiMo-V2.6、Gemma-4-31B、OLMo-3.1）的最强项 1214 抢不走。没有任何一家因此被整体删除。

## 1. 1214 接管过来的维度

| 原归属 | 原“最强项” | 1214 现在的成绩 | 判定 |
|---|---|---|---|
| **Kimi-K3.1 Pro** | 开源智能上限（笼统） | 编码与 Agent 执行全面反超：SWE-sweep 13.1 vs 2.9；OSWorld V2.1 83.3 vs 79.6；Code Arena WebDev 1701 vs 1682（开源第一，+19）；Terminal-Bench Science 46.5 vs 38.1；THU-ResearchMath 65.7 vs 53.9；DualEntry 会计 87.1% vs 86.1%、一致性 79.2% vs 73.3% | **拆分**：Kimi 只保留“综合智能指数 + 法律/长链推理 + KDA/Latent MoE”；“编码与 Agent 执行”改由 1214 供给 |
| **Step-5** | 同智能最省 token / 推理效率 | 端到端效率反超：Agent 任务 47 分钟 → 22 分钟；DeepSWE 低档 0.24h 追平 1017 满档 0.79h；DualEntry 14.6 秒/任务（比排在它前面的都快）；LiveBench 每个成功任务 $0.15；价格 $0.30/$1.20 vs Step 5 的 $1.00/$2.70；AA 智能指数 41 ≥ Step 5 的 40 | **拆分**：Step-5 保留“输出 token 最省（比 1017 少 2.6 倍）+ head-wise gate / token 预算”；“端到端效率与每任务成本”改由 1214 供给 |
| **Nemotron-3.5-Super-VL** | 长序列显存/吞吐 | 全局 KV cache **890 字节/token**（CSA2 跨层复用 + FP4 KV），持久 KV 降到 V4-Flash 的 1/8（SWA Bounded Replay）；第三方口径 Nemotron 约 128 KB/token | **拆分**：Nemotron 保留“Mamba-2 混合层 + 12B 激活单机 8×H100 可跑 + 吞吐”；“长上下文 KV 显存最省”改由 1214 供给 |
| **Qwen4-35B-A3B** | 中文 + 单卡 + 1M | 中文综合反超：猫榜（致知）极限 76.23 分（第三）、中位 64.19 分，整轮成本仅 11.74 元（Opus 5.5 需 122.95 元） | **拆分**：Qwen4 保留“单卡可跑（4bit 约 21–25GB）+ Apache-2.0 + Gated DeltaNet + 256k 词表”；“中文综合质量”改由 1214 供给 |

## 2. 1214 抢不走的维度（保留原归属）

| 归属 | 最强项 | 1214 的对照 | 判定 |
|---|---|---|---|
| **Kimi-K3.1 Pro** | 综合智能指数 | AA Intelligence Index 47 vs 41；BenchLeader Index 71.3 vs 66.4；Agent Arena 1155 vs 1152（但 Kimi $1.51/任务，1214 便宜约 90%）；Vals Index 法律 64.1% vs 44.9% | Kimi 仍是开源智能上限 |
| **GLM-5.3** | 网络安全第一 | Anthropic 红队：ExploitBench GLM-5.3 50/410（12%）vs DeepSeek V4.1-Flash 0.2%；二进制利用 4% vs 0% | 不替换 |
| **MiMo-V2.6** | 全模态（视觉/音频/视频） | 1214 只有文本 + 图像原生输入，没有音频与视频 | 不替换 |
| **Gemma-4-31B** | 单卡通用智能 | 1214 自部署约需 614GB 显存（Unsloth 1bit GGUF 也要 233–250GB SSD + 64GB 内存） | 不替换 |
| **OLMo-3.1-32B** | 全流程可复现 | 1214 未公开完整训练数据与训练流程 | 不替换 |

## 3. 需要注意的口径问题

- **Terminal-Bench 4.1 有两套数**：DeepSeek 模型卡写 Kimi K3.1 Pro 68.2、1214 61.1；但官方榜 Max 档是 GPT-6.3 Astra 68.2、Opus 5.5 65.8、GPT-6.2 Sol 61.5、Gemini 4 Neon 61.2、**1214 61.1**、Kimi K3.1 Pro 59.7、1017 38.5。模型卡里的 68.2 与官方榜 Astra 的分数相同，存在标注争议，**不作为“Kimi 终端更强”的唯一依据**。
- **Step 5 的“2.6 倍更省输出 token”是对 1017 测的**（12 月 4 日披露，早于 1214）。1214 官方说明“总输出长度与前代相近”，所以这条优势在 1214 上大概率仍成立，但**没有针对 1214 的重测数据**。
- **Step 5 正式版目前只有 API，没有开源权重**；QW 参考的是 Step-5-Preview 的 `model.py`。
- **Nemotron 的 128 KB/token 来自第三方（ApX）**，不是 NVIDIA 官方数字；1214 的 890 B/token 是官方论文数字。

## 4. 对 QW 融合表的修改

`README.md` 第 2 节、`ATTRIBUTION.md`、`ported/README.md`、`ported/recipes/transfer_manifest.json` 已按上表改写：

- DeepSeek-1214 一行新增：**编码与 Agent 执行、端到端效率与每任务成本、长上下文 KV 显存、中文综合**。
- Kimi / Step-5 / Nemotron / Qwen4 四行收窄为各自剩下的强项，并注明“已被 1214 接管”的部分。
- GLM-5.3 / MiMo-V2.6 / Gemma-4-31B / OLMo-3.1 保持不变。

## 5. 来源

- DeepSeek 官方更新日志：https://api-docs.deepseek.com/zh-cn/updates/
- DeepSeek-V4.1-Flash 论文（890 B/token、CSA2、FP4 KV、SWA Bounded Replay）：https://arxiv.org/pdf/2609.19969
- 官方基准对照表（含 Kimi/MiniMax/GPT/Opus 列）：https://mer.vin/news/deepseek-v4-1-flash-1214-open-weights-benchmarks-api-changes/
- 官方榜 Terminal-Bench 4.1 Max 档：https://m.weibo.cn/detail/5376384967115687
- Code Arena WebDev 1701（开源第一，+19 Kimi）：https://alphasignal.ai/news/deepseek-s-v4-1-flash-1214-tops-open-weight-web-dev-rankings-at-1-701-points
- Agent Arena 1152 vs Kimi 1155、唯一上 Pareto 前沿的开源模型：https://worldnl.com/deepseek-s-v4-1-flash-ranks-third-among-open-models-on-arena-s-agent-leaderboard-578493.html
- AA 智能指数 1214 = 41、Kimi = 47：https://senn-tech.com/en/blog/does-deepseek-v4-1-flash-1214-replace-opus-5-5
- BenchLeader Index 1214(max) 66.4 / Kimi 71.3：https://www.benchleader.com/zh/compare/deepseek-v4-1-flash-1017-vs-deepseek-v4-1-flash-1214
- Vals Index 1214 61.5% vs Kimi 61.1%（法律 44.9 vs 64.1）：https://www.vals.ai/benchmarks/vals_index?task=finance_agent
- DualEntry 会计 87.1%、$0.0034/任务、一致性 79.2%、14.6 秒/任务：https://www.businesswire.com/news/home/20261215160265/en/DeepSeek-V4.1-Flash-1214-Beats-Claude-Fable-5.1-on-the-DualEntry-Accounting-AI-Benchmark-at-About-1350th-of-the-Cost
- LiveBench 72.6、每成功任务 $0.15：https://www.vibecoding.cz/en/deepseek-v4-1-flash-1214-cheap-and-good-made-in-china/
- 猫榜极限 76.23 / 中位 64.19 / 成本 11.74 元：https://36kr.com/p/4112876825020166
- Agent 任务 47 → 22 分钟：https://alphasignal.ai/news/deepseek-s-v4-1-flash-1214-tops-open-weight-web-dev-rankings-at-1-701-points
- GLM-5.3 网络安全（ExploitBench 12% vs 0.2%）：https://www.anthropic.com/news/glm-5-3-and-the-spread-of-advanced-cyber-capabilities
- Step 5 效率（AA 40、2.6 倍更省 token、$1/$2.70、正式版无开源权重）：https://aicup.vip/news/2026-12-04-stepfun-step5-token-efficiency
- Nemotron 3.5 Super VL 规格（120B/12B、1M、NVFP4）：https://build.nvidia.com/nvidia/nemotron-3.5-super-vl-120b-a12b/modelcard
- Nemotron KV 速率 128 KB/token（第三方）：https://apxml.com/zh/models/nemotron-3-5-super-vl
- 1214 自部署约 614GB 显存 / Unsloth 1bit 233–250GB：https://www.radardigital.ai/en/articles/deepseek-v4-1-flash-local-execution/
