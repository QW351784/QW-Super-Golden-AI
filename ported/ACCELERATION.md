# 加速清单（2026-12-16 整理，已补 DeepSeek-V4.1-Flash-1214）

> 目标：给 QW超级黄金AI 收集“能搬的加速小招”。分为结构级 / 推理引擎级 / 量化与硬件级。
> 数字来自各家 README、论文与公开评测；标注“厂商口径”的未在本机复现。

## 1. 结构级（模型自带，最值得搬）

| 招 | 代表 | 做法 | 公开收益 | QW 现状 |
|---|---|---|---|---|
| 线性注意力混合 | Kimi K3.1 Pro、Qwen4-35B、Nemotron-3.5 | KDA 69/93 层；Gated DeltaNet；Mamba-2 40/96 层 | 1M 上下文 KV 从 O(T) 降到常数状态；只有少数层存全量 KV | 已实现 DeltaNet + Mamba-2 + MLA 交替 |
| 滑动窗口注意力 SWA | MiMo-V2.6、Step-5 | 60/70 层窗口 128；MiMo DFlash draft 5 层 SWA window 1024 | 大量层只算局部窗口，长上下文便宜 | 配置有 `sliding_window`，代码未做窗口 mask |
| 稀疏索引注意力 | DeepSeek V4.1 DSA、GLM-5.3 IndexShare | top-k 选 token；跨层共享 indexer | 每 token 只读 top-k KV | 已实现 DSIndexer + 4 层共享 |
| CSA2 两级索引 + 跨层 KV 复用 | DeepSeek-V4.1-Flash-1214 | SWA 128 + Compressor/Indexer（top-512）+ candidate block（8×top-2048 块）；KV 源层 `[2,8,14,20]`，indexer 共享 8 层 | 官方论文：全局 KV cache 890 B/token（约 V4-Flash 的 1/4）；持久 KV 约 1/8（SWA Bounded Replay） | DSIndexer 已有；candidate block 与 FP4 KV 未实现 |
| Hyper-Connections | DeepSeek-V4.1-1214、GLM-5.3 mHC | `hc_mult=4`、20 轮 Sinkhorn 残差流 | 改善深层残差/训练稳定性 | 未实现 |
| 非对称 CED | DeepSeek-V4.1-1214 | prefill 激活 8B / decode 激活 16B | 长输入 Agent 负载更省算力 | QW 当前统一按 878B 激活口径，未区分阶段 |
| MLA 低秩 KV | DeepSeek V4.1、Kimi K3.1 Pro | kv_lora 512/4096 | KV cache 体积大幅压缩 | 已实现 |
| MoE 少激活 | 九家全部 | 16B / 3B / 12B / 18B / 42B 激活 | 算力只花在激活专家上 | 已实现 top-87 + 1 共享 |
| MTP / 草稿模型 | DeepSeek MTP、Qwen4 MTP-3、MiMo DFlash | 并行预测多个 token 再验证 | Qwen4 单 H100 单请求 222→270 tok/s（MTP-3） | 有 MTP 2 层；投机验证见 `adapters/speculative.py` |
| DFlash 块级投机 | MiMo V2.6 Pro | 5 层 SWA drafter，block 8，一次出 7 token | 接受长度 Coding 6.30 / Math 5.56 / Agent 4.29 | 适配器 + 配方已加 |
| DSpark 块级投机 | DeepSeek-V4.1-Flash-1214 | 3 层 draft、block 5、noise token 128799、目标层 `[37,38,39]`、Markov rank 256 + confidence head、draft 专家 128 选 3 | 官方称 1214 用并行工具调用 + 投机缩短端到端耗时，输出长度近似不变 | 配方已加；草稿 token 构造 / Markov 偏置 / 置信度头已搬进 `speculative.py` |
| 模态 token 压缩 | MiMo V2.6 | 音频 25Hz→6.25Hz（4 帧 1 patch）；视觉 2×2 merge | 音频/视频序列缩短 4 倍 | 视觉有 2×2 merge，音频暂未实现 4 帧 patch |
| Engram n-gram 查表 | DeepSeek V4.1 | n-gram 记忆查表代替部分计算 | 降低 MoE 激活开销 | 已实现 Engram |
| FP8/FP4 权重与激活 | DeepSeek V4.1、MiMo V2.6 | FP8 训练；MoE 专家选择性 FP4 | Blackwell NVFP4 让 DeepInfra 成本 20c→5c/M | 未实现，待接 TransformerEngine |
| mHC 超连接 | GLM-5.3-Flash | 流形约束超连接 | 官方称提升 scaling 效率 | 未实现 |
| head-wise gate / token 预算 | Step-5 | 每个 head 门控 + 稀疏预算 | 同智能更省 token | 配置有 gate，代码简化 |
| 前缀缓存 / 上下文缓存 | 各家 API | 重复前缀命中缓存 | 缓存命中价约 1–5 折（例：Qwen4 缓存 0.02 元 vs 0.4 元） | 未实现 |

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

## 4. QW 下一步优先级

1. 把 `speculative_verify` 接进 `modeling_fusion.py` 的增量解码（目前 `use_cache` 是占位）；DSpark 的 block=5 草稿构造 + Markov 偏置 + confidence 头已在 `speculative.py` 备好。
2. 给 DeltaNet/Mamba 换 FLA / mamba-ssm CUDA 核（当前是 Python 逐 token 循环）。
3. SWA 窗口 mask + KV cache 压缩（FP8）落到代码。
4. FP8/FP4 量化接 TransformerEngine（先在 tiny 上做数值验证）。
5. 推理服务层用 vLLM/SGLang 跑通 QW-tiny，再上 33B 原型。
