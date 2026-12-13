# DeepSeek-V4.1 参考源码

- 来源：https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017
- commit：08c8657f02291e11b6f6b63e0e16014f8e748518
- 原路径：`inference/model.py`、`inference/engram.py`、`LICENSE`
- 许可：MIT（见本目录 `LICENSE`）
- 用途：对照 MLA 低秩 KV、DSA 稀疏索引、Engram n-gram 记忆的官方推理实现。QW 的 `modeling_fusion.py` 是独立实现，不直接 import 这些文件。
