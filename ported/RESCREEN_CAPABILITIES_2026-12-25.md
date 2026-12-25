# 2026-12-25 按能力复筛：谁的代码编辑/记忆/上下文更强，能否合入 QW

用户要求：**不要只按“综合最强”选一家；哪个模型在代码编辑上强，就采用它的代码编辑；哪个在记忆力/上下文上强，就采用它的记忆。**  
结论：QW 改为**按能力 sourcing（按能力选来源）**，而不是把“代码/Agent”整块绑在某一家身上。

## 1. 按能力归属（截至 2026-12-25）

| 能力 | 当前/建议来源 | 证据 | 是否替换 |
|---|---|---|---|
| **仓库级代码编辑 / PR 质量** | **Kimi K3.1 Pro** | Snorkel Senior SWE-Bench：Kimi tasteful pass@1 **23.4%**、raw 49.5% vs DeepSeek 1214 **17.4%**、47.3%；Amazon 对比表 DeepSWE Kimi **77.9** > Ergo 74.2；Terminal-Bench 4.1 官方/模型卡有两套数，但 PR 级 tasteful 指标 Kimi 领先 | **改归 Kimi K3.1 Pro**（Kimi-K3.1 Pro 源码副本已在 `ported/vendor/Kimi-K3`） |
| **终端并行工具 / 科学终端 / 便宜 Agent** | **DeepSeek V4.1-Flash-1214** | SWE-sweep 13.1 vs Kimi 2.9；Terminal-Bench Science 0.1 46.5 vs 38.1；OSWorld 83.3 vs 79.6；并行 tool call、CUA 轨迹 | 保留 1214；只把“代码编辑质量”从 1214 拆给 Kimi |
| **最快真实 SWE / 每任务成本** | **Amazon Ergo** | AI SWE 65.4 vs Kimi 58.6；单任务 14.3 分钟，比 Kimi 快 50%，成本 1.41 美元低约 10%；但 DeepSWE 74.2 低于 Kimi 77.9 | 作为“速度成本档”来源，不替换 Kimi |
| **可写长期记忆 / 代码记忆** | **Hy-Memory 2.0 / Hy-Memory-30B-A3B（腾讯混元，Apache-2.0）** | 四套记忆系统宏平均 **55.49** > Opus5 54.62 > DeepSeek V4.1 Flash 53.64；LoCoMo 72.6%，token 1,159→703；代码记忆 CodeMemoryBench 64.2%、SWE-ContextBench 28.3%；聊天/工作/代码三类分开 | **新增合入**：`ported/adapters/memory.py` 的 `HyMemoryLite` |
| **模型内静态 n-gram 记忆** | **DeepSeek 1214 Engram** | 20M×8×256 静态容量；QW 已有 Engram；Hy-Memory 是可写外部记忆，两者互补 | 保留 |
| **长上下文 / KV 显存效率** | **DeepSeek 1214（890 B/token FP4 KV / SWA Bounded Replay）** + **Muse Glimmer 1.5（3 局部 SWA + 1 全局，1M 装 32GB 消费卡）** | 1214 官方 FP4 KV 890 B/token；Glimmer 1.5 50B 级以下 30B dense，1M 上下文在 32GB 卡可跑，3×64k canary 100/100 | 1214 继续供 KV 压缩；Glimmer 3:1 局部/全局模式作为长上下文结构参考（QW 已支持逐层窗口） |
| **综合智能上限** | **Kimi K3.1 Pro** | 开源第一（AA 43/47 两套口径均第一）；GLM-5.4 37、Amazon Ergo 38、Muse Glimmer 1.5 34（AA v5.0.2）；MiniMax M4 权重未发 | 保留 Kimi |
| **循环深度** | **GLM-5.4** | 中段 28 层执行两遍，参数不增；已加 Loop 调度与 IndexShare | 保留新增 |
| **零 KV 投机 / Agent 办公** | **Hy4.1 flash + DFly2.1** | 5 层 0.85B 草稿器复用目标 KV/indexer，0 额外 KV；OSWorld 2.1 74.9（厂商） | **新增合入机制** |
| **多模态** | **MiMo-V2.6 / Gemma 4 / Muse Glimmer 1.5** | MiMo 已有音频；Gemma 4 支持文本/图/视频/音频（E 系列）、256K；Glimmer 1.5 支持图/视频 | 保留 MiMo；Gemma 4 已在仓库 |

## 2. 国外“四巨头”开放权重盘点

按通常口径：**OpenAI / Google / Anthropic / Meta**（xAI 另列）：

| 厂商 | 当前开放权重 | 是否值得合入 |
|---|---|---|
| **OpenAI** | `gpt-oss-120b` / `gpt-oss-20b`，以及 2026-12 研究预览 `gpt-oss-safeguard-120b/20b`；Apache-2.0；最新 GPT-6 系列不开权重 | 非当前第一梯队；`gpt-oss-safeguard` 的安全分类思路可做安全路由参考，但不替换 QW 主体；权重不复制 |
| **Google** | **Gemma 4**（E2B/E4B/12B/26B-A4B/31B，Apache-2.0；256K；多模态；5 local : 1 global；MTP 草稿） | 仓库已有 Gemma-4-31B（数据/蒸馏配方）；无 Dec 2026 新开源超过 Kimi；不替换 |
| **Anthropic** | **没有开放权重模型**（Claude 系列闭源） | 无可合入权重/源码 |
| **Meta** | **Muse Spark Open**（816B/42B 激活，1M，AA 39，Muse Model License，有 $20M 营收条款）；**Muse Glimmer 1.5**（29.6B dense，Apache-2.0，1M，DeepSWE 74.1，3 层 SWA 2048 + 1 层全局重复 52 层，DFlash-2） | 合入 Glimmer 的 3:1 局部/全局窗口思想与 DFlash-2 参考；权重不合入（30B dense INT4 约 17.4GB，超 4060 预算） |
| **xAI（补充）** | 当前 Grok 4.6 闭源；历史 Grok-1 权重不具竞争力 | 无可合入 |

## 3. 还找到的其他开放权重/可借鉴对象

- **Mistral 5 Flash / Nano**（2026-12-17，开放权重，修改版 MIT）：422B/24B 激活、95B/7B 激活，约 1M 上下文、图像输入；AA 40.4/35.7，Flash 略低于 1214 的 40.6，不构成替换理由；可作欧洲开源备选观察。
- **MiniMax M4**：2.74T / 66B 激活，1M，MSA2 + MFlashKV；**权重截至 2026-12-25 未发布**；MFlashKV 本身 MIT 开源，可作 SSD KV 二级缓存参考（QW 当前 10.234GB 预算内不启用）。
- **Amazon Ergo**、**GLM-5.4**、**Hy4.1 flash**、**Muse Glimmer 1.5**：均已纳入上面的能力表；Amazon Ergo 偏速度/成本，GLM-5.4 偏循环深度，Hy4.1 flash 偏零 KV 投机与办公 Agent。
- **Kimi K3.2 Flash**：仍只有应用/API，权重未发；不替换。

## 4. 已合入代码

### Hy4.1 flash（混元 4.1 flash，机制合入，不合权重）

- `modeling_fusion.py`
  - 新增 `attn_type="swa"`：无 indexer、仅因果+窗口的 SWA 层；`swa_window=512`、`layer_windows` 可逐层覆盖；可与 `mla` 稀疏层按 1:3 混排（`n_routed_experts=512`、`num_experts_per_tok=16`、`moe_latent_size=1536`、`engram_layer_ids=[1,11,21,31]` 均可配置）。
  - 修复 `MTPModule` 在 layer 0 为 `swa/mla` 时缺少 RoPE cos/sin 的问题。
- `ported/adapters/speculative.py`：已有 `DFly2DraftLayer` / `DFly2Drafter`（0 KV 草稿，复用目标 KV + top-k）。
- `ported/recipes/hy4_1_flash_merge.json`：记录 Hy4.1 flash → QW 字段映射与“只合机制、不合 220B 权重”的决定。
- 不改当前锁定 Ollama 配置：显存 7.89GB / GPU 7.1396GB / AI 内存 10.2340GB / 上下文 170,929 不变。

### Hy-Memory 2.0（Apache-2.0）

- `ported/adapters/memory.py`：`HyMemoryLite` + `MemoryAtom`，只依赖标准库：
  - `chat`：L0-L7 分层记忆；
  - `working`：fact / experience；
  - `coding`：`parent_id + version` 的 diff-chain；
  - `search`（中英文轻量词项召回）、`update`（保留旧版）、`diff_chain`、JSON 持久化。
- 单测覆盖三场景、代码 diff 链、搜索和重载；不重训模型、不改 QW 权重。

### 代码编辑归属

- `README.md`/`ATTRIBUTION.md`：把“代码编辑/PR 质量”从 1214 独占改为 **Kimi K3.1 Pro**；
- 1214 保留：**终端并行工具 / OSWorld / 科学终端 / KV 压缩 / 中文 / Engram**；
- 新增 **Amazon Ergo** 作为速度/成本档参考；**Muse Glimmer 1.5** 作为单卡长上下文结构参考。

## 5. 不能合入的边界

- Hy4.1 flash 220B（64B Engram）、Muse Glimmer 1.5 30B dense INT4 17.4GB、Muse Spark Open 816B、Amazon Ergo 1.1T、Mistral 5 Flash 422B 均无法装进 RTX 4060 8GB+16GB；只取可复现结构/配方，不复制权重。
- Hy-Memory-30B-A3B 模型权重不塞进 QW；QW 合入的是记忆适配层/框架思想（Apache-2.0），可接外部 Hy-Memory 服务。
- 不把“厂商自报”当作已独立复现：Hy4.1 flash OSWorld、Mistral/GLM 等分数均标明厂商口径。

## 6. 来源

- Kimi K3.1 Pro vs 1214：Snorkel Senior SWE-Bench（2026-12-23，tasteful 23.4% vs 17.4%）；Amazon Ergo 官方对比表（DeepSWE 77.9 vs 74.2）；RESCREEN_1214 已记录 Terminal-Bench 两套口径争议。
- Amazon Ergo：官方发布（2026-12-01），AI SWE 65.4 vs Kimi 58.6，14.3 分钟/任务，$1.41。
- Hy-Memory 2.0：官网 `memory.hunyuan.tencent.com`（模型+框架+App 全开源，四系统均分 55.49）；arXiv 2610.22196。
- Muse Glimmer 1.5：vLLM Day-0（2026-12-21，29.6B dense、1M、3 local SWA 2048 + 1 global、DFlash-2）；Meta/凤凰科技（Apache-2.0，DeepSWE 74.1）。
- Gemma 4：Google 模型卡（Apache-2.0，256K，多模态，5 local : 1 global，MTP 草稿）。
- gpt-oss：OpenAI Help Center（Apache-2.0；gpt-oss-120b/20b；safeguard 120b/20b）。
- Hy4.1 flash：模型卡（220B/12B、512 experts top16、Engram 4 层、DFly2.1 5 层 0.85B）；DFly2/AngelSpec Apache-2.0。
- Mistral 5 Flash/Nano：Mistral 发布（2026-12-17，开放权重，修改版 MIT，AA 40.4/35.7）。
- MiniMax M4：技术报告/发布（2026-12-03）；权重未发；MFlashKV MIT（2026-12-07）。