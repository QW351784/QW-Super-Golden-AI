# Kimi-K3 / K3.1 Pro 参考源码（含多模态处理链）

- 来源：https://huggingface.co/moonshotai/Kimi-K3
  - commit：0352df43ab9ad7b90c37b473adbcdda2d4a7a66b
- 许可：Kimi 自定义许可（见 `LICENSE`）
- `K3.1-Pro/`：`config.json`、`configuration_kimi_k3.py`、`encoding_k3.py`、`kimi_k3_processor.py`、`kimi_k3_vision_processing.py`、`media_utils.py`、`tokenization_kimi.py`、`README.md`、preprocessor/generation/tokenizer 配置
  - 原生多模态（文本 + 图像）：`kimi_k3_vision_processing.py` + `media_utils.py`（MoonViT 3D patch、navit_resize/patchify、patchmerger v2）
  - `encoding_k3.py`：XTML 聊天/工具调用编码
  - `config.json`：93 层 = 69 KDA 线性注意力 + 24 全注意力 MLA（`full_attn_layers`），896 专家 top-16 + 2 共享专家，1M 上下文，401M 视觉编码器
- `K3/`：K3 主仓库的 `modeling_kimi_k3.py`（含 MoonViT、PatchMergerV2、KimiK3ForConditionalGeneration）与 `modeling_kimi_linear.py`（KimiDeltaAttention、KimiMLAAttention、KimiSparseMoeBlock），K3.1 Pro 的模型实现可与它们对照。
- 未复制的大文件：`tiktoken.model`、`tokenizer.json` 等分词器大文件仍在九家源码包里。
- 注意：K3.1 Pro 的 `config.json` 中 `num_nextn_predict_layers=0`，没有 MTP 层；官方 README 推荐用第三方推理引擎 TokenSpeed 加速。
