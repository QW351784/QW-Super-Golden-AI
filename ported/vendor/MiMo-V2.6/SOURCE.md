# MiMo-V2.6 Pro / Flash 参考源码（含 DFlash 投机解码）

- 来源：https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-RL
  - commit：c8cea722e6b03e0358b9e0ae3684b6d9c6fa01e8
- 来源：https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL
- 许可：MIT（见 `_github-MiMo/LICENSE`）
- 原路径 -> 本目录：
  - `Pro/config.json`、`Pro/modeling_mimo_v2.py`、`Pro/configuration_mimo_v2.py`、`Pro/README.md`
  - `Pro/dflash/dflash.py`、`Pro/dflash/config.json` —— **DFlash 块级投机解码 draft 模型**（5 层 SWA、block_size 8、读取 5 个目标层隐状态）
  - `Pro/audio_tokenizer/*` —— 音频 tokenizer 配置（AudioTokenizer 308M + audio patch encoder 127M）
  - `Flash/*` 同上，对应 Flash（4096 hidden）
  - `_github-MiMo/registry/register_mimo_in_vllm.py` —— vLLM 注册脚本
- 未复制的大文件（仍在九家源码包 `开源大模型源码合集_筛选9家_最新版_2026-12.7z` 里）：`tokenizer.json`、`vocab.json`、`merges.txt`、`model.safetensors.index.json`（权重索引，不是代码）。

## 与“UltraSpeed 20 倍”的关系

- `MiMo-V2.6-Pro-UltraSpeed` 是小米 MiMo API / Desktop 的**加速服务模式**，不是另一个开源权重；官方声明最高 20 倍输出速度。
- 开放权重侧可搬的加速结构是 `dflash/`：5 层滑动窗口 MTP drafter（DFlash 风格），一次前向预测 7 个后续 token（`block_size=8`），并行验证；`target_layer_ids=[0,15,31,47,69]`（Pro，70 层）。
- QW 的适配实现在 `ported/adapters/speculative.py`；配方在 `ported/recipes/speculative.json`。
