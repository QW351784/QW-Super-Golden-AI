# 2026-12-25 复筛：还有哪些开放权重/开源机制可加进 QW

## 结论

截至 2026-12-25，**开放权重里综合智能仍没有超过 Kimi K3.1 Pro 的模型**（AA 开源榜 Kimi K3.1 Pro 第 1，DeepSeek V4.1-Flash-1214 第 2，GLM-5.4 第 3）。但最新开放了 3 个值得吸收的对象：

| 模型 / 项目 | 开放情况 | 能力/位置 | 可搬进 QW 的机制 | 处理 |
|---|---|---|---|---|
| **GLM-5.4** | 2026-12-23 开放权重（MXFP8，754B 总参 / ~32B 激活） | AA 37，低于 Kimi K3.1 Pro（43）与 1214（~40-41）；强在长链推理/循环深度 | **Loop Transformer**：78 层存储、中段 28 层执行两遍（共 106 层计算，不加权重）；**每 4 层共享 indexer top-k**；MTP + DFlash2 草稿 | 已加 Loop 调度与 IndexShare 复用开关；不替换 Kimi/1214 主归属 |
| **Hy4.1 flash**（腾讯混元） | 2026-12-24 开放权重（含 INT4；220B 总参含 64B Engram / 12B 激活，Tencent Hy License） | 暂无独立 AA 分数；厂商称 OSWorld 2.1 74.9%（Hy4 flash +6.8）；1M 上下文、原生图像输入 | **DFly2.1 零 KV 草稿器**：5 层 0.85B，复用目标层 KV 与 indexer top-k（≤2K）；**1:3 稀疏注意力 / SWA 交替**、LatentMoE、Engram n-gram | 已加 DFly2 参考实现；1:3 混合、LatentMoE、Engram 原有代码已具备可配置部件 |
| **Tencent DFly2 / AngelSpec** | 训练/推理代码 Apache-2.0；草稿权重按目标模型单独发布 | 适用于 DSA 类稀疏注意力长上下文；官方口径相对 DSpark Agentic 接收长度 +10.4%、最高单项 4.2×、64K SWE 吞吐 +81%（H20 高并发） | 复用目标 KV、不建草稿 KV；把长上下文投机解码成本压到常数 | 已加 `DFly2DraftLayer` / `DFly2Drafter` 到 `ported/adapters/speculative.py` |
| **Amazon Ergo** | 2026-12-01 开放权重（1.1T / 55B 激活） | AA 38；DeepSWE 74.2 vs Kimi 77.9，AI SWE 65.4 vs Kimi 58.6，属于“部分编码基准更强”，不是综合更强 | 暂未发现可独立搬运的独特结构；可作为编码/Agent 对照来源 | 只记录观察，不加入当前代码 |

## 为什么不全量替换

1. **Kimi K3.1 Pro 仍是开放权重综合第一**：GLM-5.4 AA 37、Amazon Ergo AA 38，均低于 Kimi K3.1 Pro 的 43；Hy4.1 flash 尚无独立榜分，且官方定位是成本/办公/电脑操作，不是综合上限。
2. **Kimi K3.2 Flash 权重未开放**：官方称未来几周开放，目前没有 config / modeling / 许可证可搬，不能进 vendor。
3. **新模型各有专长**：GLM-5.4 的 Loop Transformer 提升“同参数深度”，Hy4.1 flash/DFly2 提升“零 KV 投机+Agent 办公”，与 QW 的 4060 本地预算（显存 7.89GB、AI 内存 10.234GB、上下文 170,929 不变）方向一致。

## 已落到 QW 代码

- `modeling_fusion.py`
  - `FusionConfig.loop_start_layer / loop_end_layer / loop_passes` + `execution_schedule()`：GLM-5.4 式 Loop Transformer，重复执行中段层，**不增加任何参数/权重**（单测：参数数不变、前向可用）。
  - `FusionConfig.index_reuse_enabled` + `index_shared_every`：每 4 个 MLA 层只跑一次完整 `DSIndexer`，后续层复用 top-k 掩码；单测 4 层 MLA 只触发 1 次 indexer forward。
  - `RMSNorm` 优先走 PyTorch 2.4+ 融合算子 `F.rms_norm`，GPU 上单内核；数值与手写版误差 0。
- `ported/adapters/speculative.py`
  - `DFly2DraftLayer` / `DFly2Drafter`：草稿层没有 `k_proj` / `v_proj`，不维护 KV cache；直接读目标层 KV 与目标 indexer 的稀疏选择，`extra_kv_cache_bytes() == 0`。
- 运行时工具
  - `bench_ollama_windows.ps1`：预热 + 多轮（默认 3）取中位数，降低测量噪声。
  - `tune_ollama_windows.ps1 -ApplyBest`：找到最快且仍在显存预算窗口内的 `num_gpu` 后自动写回 Modelfile 并 `ollama create`。
  - `deploy_ollama_windows.ps1`：增加 `CUDA_MODULE_LOADING=LAZY`（缩短启动/预热；预热后内核驻留，不改稳态显存/内存）。

## 不做什么

- 不替换当前 9 家主归属，不下载/打包 GLM-5.4 或 Hy4.1 flash 权重（体积分别约 780GB / 220B 级，远超本机）。
- 不改变 Ollama 当前锁定值：显存预算 7.89GB、GPU 占用 7.1396GB、RAM 侧 AI 内存 10.2340GB、上下文 170,929、权重 8.3185GB、KV 类型与 `num_batch 256`。
- 不把未训练的参考模块说成“已上线性能提升”；Loop/DFly2 需要按上游配方做训练/校准后才能拿到真实模型收益，本仓库提供的是可直接复用的结构与单测。

## 来源

- ModelSage 开源榜（2026-12-25）：Kimi K3.1 Pro 第一，DeepSeek V4.1 Flash 第二，GLM-5.4 第三。
- GLM-5.4 权重与 vLLM Day-0（2026-12-23）：754B/~32B 激活、78 存储层/106 执行层、Loop Transformer、每 4 层共享 indexer、MTP+DFlash2、MXFP8。
- Hy4.1 flash 模型卡 / 发布（2026-12-24）：220B（64B Engram）/12B 激活、1:3 Sparse/SWA、LatentMoE、DFly2.1 5 层 0.85B 零 KV 草稿；Tencent Hy License。
- 腾讯 DFly2（2026-11-26 起开源）：Tencent/AngelSpec（Apache-2.0），复用目标稀疏 KV/index；最高单项 4.2×、相对 DSpark Agentic +10.4%/64K 吞吐 +81%（厂商/H20 口径）。
- Amazon Ergo（2026-12-01）：1.1T/55B，AA 38，AI SWE 65.4、DeepSWE 74.2 vs Kimi 77.9。