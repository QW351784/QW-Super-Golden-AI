# 2026-12-25 复筛：Kimi K3.2 Flash（用户口述“Kimi T3.5 Flash”）

## 结论：暂不替换，等待开放权重

- 正确名称为 **Kimi K3.2 Flash**（月之暗面 2026-12-22 发布，首款 Flash 模型）；公开资料中未检索到“Kimi T3.5 Flash”这一型号。
- 官方博客明确：**API 与开放权重将在未来几周推出**；截至 2026-12-25，Hugging Face / ModelScope 公开检索未见 `Kimi-K3.2-Flash` 权重、`config.json`、modeling 源码或许可证。
- Kimi 官方同时说明：**K3.1 Pro 在更高难度任务上仍更强**，K3.2 Flash 与前沿模型仍有差距；K3.2 Flash 定位是高频、低延迟、成本的日常任务（1M 上下文、原生图像/视频输入、工具调用、流式输出）。
- 因此当前仓库中的 `Kimi-K3` 参考副本与 `Kimi-K3.1 Pro` 综合智能/结构归属**不替换**；没有可搬运的开放源码/config，也不能把 API 模型写进 vendor 源码副本。

## 后续开放权重时再检查

1. 是否有 `config.json` / modeling 源码 / LICENSE（确认是否仍为 Kimi K3 自定义许可）。
2. 架构是否沿用 KDA + Gated MLA / Stable LatentMoE，或新增 Flash 专用的层配比、KV/稀疏索引机制。
3. 1M 上下文 KV 占用与 4060 本地部署可借鉴的降本手段（Flash 档位、层混合、投机/草稿、缓存策略）。
4. 只有确认许可与源码可用后，才决定替换 `ported/vendor/kimi` 或更新 `ATTRIBUTION.md`。

## 来源

- Kimi 官方博客：Kimi K3.2 Flash，2026-12-22，明确“API access and open the model weights in the coming weeks”。
- 财新 / 36氪 / AI Pulse 等报道：K3.2 Flash 1M 上下文、原生图像/视频、速度与成本定位；K3.1 Pro 仍负责复杂重任务。