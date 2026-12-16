# DeepSeek-V4.1-Flash-1214 参考源码

- 来源：https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214
- commit：1589ebaad349c28fa53ee02584ff0b48c1728522（2026-12-14 发布）
- 原路径：`inference/`、`encoding/`、`config.json`、`chat_template.jinja`、`README.md`、`LICENSE`
- 许可：MIT（见本目录 `LICENSE`）
- 不含：模型权重（48 个 safetensors，FP8，总体积数百 GB）、`tokenizer.json`、示例图片
- 相对 1017 的变化：模型结构与 config 不变；`encoding/encoding.py` 大改（并行工具调用、工具结果排序、`tokenize_prompt`），`inference/generate.py` 改用 `tokenize_prompt` 并在结尾追加 eos，`inference/image_processor.py` 支持 Harmony `_Prompt`，新增 `inference/vision.py`、`run.sh`、`requirements.txt`。官方定位是“性能–耗时帕累托改进”，多项 Agent 基准提升（Terminal-Bench 4.1 39.2→61.1、OSWorld V2.1 74.9→83.3）。
- 可搬机制（来自 `inference/config.json` 与 `inference/model.py`）：
  - CSA2 两级稀疏注意力：SWA window 128 + Compressor/Indexer（`index_topk=512`）+ candidate block（block 8、top-2048 块），跨层共享 KV 源 `kv_source_layers=[2,8,14,20]`，indexer 共享层 `index_source_layers=[2,8,14,20,24,28,32,36]`
  - Hyper-Connections：`hc_mult=4`，20 轮 Sinkhorn
  - Engram：16M 词表，最大 4-gram，层 `[1,14]`，8 头 × 256 维
  - MoE：384 路由 + 1 共享，top-6，`sqrtsoftplus` 路由，`swiglu_limit=10`
  - DSpark 块级投机：`n_mtp_layers=3`，`block_size=5`，`noise_token_id=128799`，`target_layer_ids=[37,38,39]`，Markov rank 256 + confidence head，draft 专家 128 选 3
  - 量化：FP8 权重（32×32 block，ue8m0）+ FP4 专家（`expert_dtype=fp4`）
  - 视觉：32 层 ViT，dim 1024，patch 14，downsample 3，最多 1024 tokens
- 注意：`inference/model.py` 的 DSpark 只实现前向（`forward_embed` / `forward_head` 输出草稿 token、logits、confidence），没有内置投机接受循环；验证语义见 QW `ported/adapters/speculative.py`。
- 用途：QW 的 MLA/DSA/Engram/DFlash 式投机对照，以及 1214 的 DSpark、CSA2、Hyper-Connections 参考。QW 的 `modeling_fusion.py` 是独立实现，不直接 import 这些文件。