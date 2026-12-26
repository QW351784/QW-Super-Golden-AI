# 更多开源模型复筛与优化记录 R2（2026-12-26）

口径：只移植**可离线验证的参考机制/适配器**，不下载权重，不改 `config_ollama_4060.json` 锁定预算
（显存 7.89GB / GPU 总占用 7.1396GB / 内存 10.2340GB / 上下文 170,929 / 4bit 权重 8.3185GB）。
本轮检索到的新开放权重/代码模型，按“是否值得移植、能否 CPU 单测”筛选如下。

## 1. 本轮新发现模型与取舍

| 模型 | 发布 / 许可 | 规模与架构要点 | 移植判断 | 落点 |
|---|---|---|---|---|
| **Ling-3.3-flash**（inclusionAI / Ant Group） | 2026-12-24，MIT | 560–564B 总参 / 25B 激活；72 层 = 63 KDA + 9 CSA（7:1）；512 路由专家 top-8 + 1 共享；隐藏 4096；1M 上下文；索引压缩比 4、top-k 2048、32 索引头；配套 DSpark 草稿器读最后 3 个 CSA 层隐状态、一次提 5 token | **高，直接移植**：7:1 混合配比与 DSpark 多层隐状态草稿器都能复用现有 DeltaNet/MLA+DSIndexer/投机框架 | `modeling_fusion.py::ling33_attn_types`、`ported/adapters/speculative.py::DSparkMultiLayerDrafter`、`ported/recipes/ling33_merge.json` |
| **GLM-5.4**（Z.ai） | 2026-12-23 开放权重，自定义许可 | 754B；78 存储层 / 106 计算层（26 前奏 + 28 循环 ×2 + 24 尾声）；第二遍复用第一遍稀疏 KV/top-k，只加 128-token 滑动窗口；Gated Progressive Updates（新状态 = 旧状态 + gate×(循环输出−旧状态)） | **高，补齐循环 pass 细节**：不增存储参数，第二遍省 indexer 计算 | `loop_reuse_index`（第二遍复用 top-k mask，默认关）、`loop_progressive_gate`（渐进门控，默认关） |
| **GroupClip**（arXiv:2611.04449，近零嵌入论文） | 2026-11 论文 | 词嵌入与主干预解耦裁剪；FP64 范数或 copy-free 重缩放，避免近零嵌入行 1e19 级梯度把全局 FP32 范数打成 inf、导致主干更新丢失 | **高，直接优化训练稳定性** | `ported/adapters/optim.py::group_clip_grad_norm_`、`Trainer`/`Distiller` 接入、`--group-clip` |
| **Zen 7**（Hanzo AI / Zoo Labs） | 2026-12-15，Apache-2.0 | 35B-A3B MoDE 家族 14 仓；PLE-Q8_0；Coder/Cyber 带 863-repo OSS PLE overlay（7,098 sparse buckets）；3 个 40MB Loop-LoRA 适配器；Null-Space Alignment | **中，仅记录**：PLE overlay/Loop-LoRA 公开细节不足，先记录配方与对照，不写不可验证代码 | 仅记录在本文件 |
| **Theta 3B**（Weight Space Labs / 圣加仑大学） | 2026-12-08，MIT | 200M/1B/3B 权重空间编码器-解码器；把网络权重压成一半 latent 再重建；ResNet-50 重建 60.4% vs 原始 76.3%，大 LLM 未验证 | **低，仅观察**：对 4060 推理收益未证实，暂不纳入 | 仅记录 |
| **Molmo 3**（Ai2） | 2026-12-03，Apache-2.0（部分训练数据研究限用） | 4B/8B 视觉语言模型；3D 深度/法线/多视角指向；特殊 point token + pointing head；SigLIP 2 视觉编码器 | **中，仅记录**：3D 几何头依赖专门数据与视觉塔，不并入通用 QW 骨架 | 仅记录 |
| **Tucano 3**（Polygl0t） | 2026-12-16，Apache-2.0 | 0.5B/1.5B/4B/35B-A3B 葡萄牙语系列；基于 Qwen3/Qwen3.6；32K/131K 上下文；32K 检索 11–38% → 69–85% | **低，仅记录**：语言适配数据配方，不是新架构 | 仅记录 |
| **gpt-oss-safeguard**（OpenAI） | 2026-12，Apache-2.0 | gpt-oss-120b/20b 安全分类微调；政策即输入、结构化裁决+理由、reasoning effort 三档 | **低，已有同思路记录**：可做外挂安全策略适配器，不改模型主体 | 记录于 LEARN |
| **Qwen4-35B-A3B 官方细节补充** | 2026-12-04，Apache-2.0 | 40 层 = 10×(3 Gated DeltaNet + 1 QSA)；QSA 索引器 4-token 块选 512 块 + 当前未满块；KV 仅 10 个 QSA 层存 1M 约 8GiB NVFP4；gated residuals 4 流 rank-256 | **中，已实现基础上优化**：QSA 无 mask 时去掉全尺寸 bool 分配；已有 QSA/PLE/4 残差流 | `DSIndexer._qsa_block_select(keep=None)` 快速路径 |

## 2. 本轮新增代码

### 2.1 Ling-3.3-flash 7:1 混合与 DSpark 多层草稿
- `ling33_attn_types(n=72)`：返回 63 个 `delta` + 9 个 `mla`；QW 用 GatedDeltaNet 对应 KDA、MLA+DSIndexer 对应 CSA。
- `DSparkMultiLayerDrafter`：读入最后 `context_layers=3` 个 CSA 层隐状态（每层 [B,H]），拼接投影到 `hidden_size`，加 block noise，经 `DSparkMarkovHead` 低秩偏置与 `DSparkConfidenceHead` 置信度头，输出 logits [B,K,V] 与 confidence [B,K]；`extra_kv_cache_bytes()==0`。
- 配方 `ported/recipes/ling33_merge.json`：72 层配比、512 专家 top-8+1、索引压缩比 4/top-k 2048、DSpark block_size=5/context_layers=3；不改默认 10T 或 4060 配置。

### 2.2 GLM-5.4 循环 pass 复用与渐进门控
- `loop_reuse_index=True`：同一层被循环第二遍执行时，直接复用第一遍的稀疏 top-k mask，不再重复跑 indexer；单测验证 4 层循环配置下 indexer 调用从 5 次降到 3 次（循环内 2 层第二遍复用，末尾 layer3 仍正常跑）。
- `loop_progressive_gate=True`：重复 pass 输出按 `y = prev + sigmoid(g·prev)·(y - prev)` 更新；默认关闭不增参数，开启时只多每层一个小线性门。
- 原有 `loop_message_gate`（Inkling 2 Mini）保持不变，默认关闭。

### 2.3 GroupClip（训练稳定性优化）
- `split_embedding_params(model)` 把 `embed_tokens` 与主干分开。
- `group_clip_grad_norm_(model, max_norm=1.0, use_fp64=True)`：
  - 主干走标准 `clip_grad_norm_`；
  - 词嵌入单独算 FP64 范数并按 `min(1, max_norm/norm)` 缩放；
  - `use_fp64=False` 走 copy-free 重缩放：先除 inf-norm 再乘 `min(inf_norm, max_norm/L2)`，不需要大 FP64 临时张量。
- `TrainConfig.group_clip` 开关接入 `Trainer` 与 `Distiller`；`train_qw.py` / `distill_qw.py` 增加 `--group-clip`。
- 单测构造 1e20 梯度行：FP64 与 copy-free 两条路径均保持有限、嵌入范数 ≤1、主干更新不被压没，两条路径结果 `rtol<=1e-4`。

### 2.4 QSA 快速路径
- `DSIndexer._qsa_block_select` 在无 mask 时不再创建 `[B,H,T,S]` 的全 true bool 张量；有 mask 时保持原逻辑。

## 3. 验证

```bash
python3 -m unittest discover -s ported/tests -q   # 46 项全部通过
python3 distill_qw.py --teacher-config config_tiny.json \
  --student-config config_tiny.json --steps 1 --seq-len 8 --batch-size 2 --group-clip
python3 train_qw.py --config config_tiny.json --steps 1 --seq-len 8 --batch-size 2 --group-clip
python3 test_forward.py
```

## 4. 来源

- Ling-3.3-flash 模型卡：http://www.shturl.cc/32fa789058843efd28d1190382e461ff ；https://mlq.ai/news/ant-releases-open-weight-ling-33-flash-a-560b-model-with-1m-context/ ；DSpark 草稿器：https://news.aibase.com/flash/451071328061514506
- GLM-5.4 权重与循环细节：https://flaviocopes.com/glm-5-4/ ；https://aitoolsreview.co.uk/insights/glm-5-4 ；https://nglobenews.com/en/article/china-zai-glm-5-4-open-weights-2026-12-23
- GroupClip 论文：https://arxiv.org/html/2611.04449v1
- Qwen4-35B-A3B 官方架构说明：http://www.shturl.cc/c459fd50d43df422d5bbeba1c4ce8d83 ；https://vllm-project.github.io/2026/12/04/qwen4-35b-a3b.html
- Zen 7：https://hanzo.ai/blog/zen-7-open-weights ；http://www.shturl.cc/1937387a4e5d0b293c494e18fc7de48f
- Theta 3B：https://mer.vin/news/theta-foundation-model-neural-network-weights/
- Molmo 3：https://tpsreport.news/news/molmo-3-open-vision-language-3d-grounding
- Tucano 3：http://www.shturl.cc/550eff476e0f45befddf7456de80d386
- gpt-oss-safeguard：http://www.shturl.cc/8cf0afd8b67711f0ee1c8e8f68083694