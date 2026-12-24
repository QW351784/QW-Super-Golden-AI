# QW 混合版 → Ollama Qwen3-Next 混合结构（4060 本地部署）

目标：**显存不增加（仍 7.89GB），通过 GPU 侧 KV 使用 q8_0 压低 GPU 占用，再把更多 KV 放进 GPU，使内存精确降到 10.234GB**——总参数 14.789B、每 token 激活 1.234B、4bit 权重 8.319GB、上下文 170,929 tokens、152K 预填充约 1039 TFLOP、`num_batch` 256 全部不变。

- GPU AI 占用：4.80GB 权重 + 0.70GB 预留 + **1.6396GB GPU KV（q8_0，53,820 tokens）** = **7.1396GB**（比 7.89GB 预算少 0.7504GB，显存没增加反而下降）
- RAM KV：保持 f16 56KB/token，117,109 tokens = **6.7154GB**
- AI 自身内存：3.5185GB 权重 + 6.7154GB KV = **10.2340GB**（精确停在 10.234GB 下限，不再往下）

> 重要前提：这是 **GPU 侧 q8_0 KV / CPU 侧 f16 KV 的混合精度**。Ollama 原生 `OLLAMA_KV_CACHE_TYPE` 是全局开关，不能只给 GPU 设 q8_0；需要运行时补丁读取 `OLLAMA_GPU_KV_CACHE_TYPE=q8_0`，GPU KV 用 q8_0、RAM KV 保持 f16。功能、上下文、对象不变，GPU 侧 KV 数值精度为 q8_0。

## 1. 结构与规格（不变）

| 项目 | 当前值 |
|---|---:|
| 架构 | `qwen3next`：21 层 Gated DeltaNet + 7 层 Gated Attention + MoE 269 专家 top-6 |
| 总参数 / 每 token 激活 | **14.789B / 1.234B** |
| 4bit 权重 | **8.319GB**（GPU 4.8GB + RAM 3.5185GB） |
| 上下文 | **170,929 tokens** |
| 全注意力 KV（RAM） | **f16，56KB/token** |
| 152K 预填充 | **1039.2 TFLOP** |
| `num_batch` | **256** |

## 2. 显存与内存账

| 项目 | 改前 | 改后 | 变化 |
|---|---:|---:|---:|
| 显存预算 | 7.89GB | **7.89GB（不增加）** | 0 |
| GPU 权重 | 4.80GB | 4.80GB | 不变 |
| GPU 预留 | 0.70GB | 0.70GB | 不变 |
| GPU KV | 2.39GB / 41,678 tokens（f16） | **1.6396GB / 53,820 tokens（q8_0）** | GPU 多放 12,142 tokens，占用反降 0.7504GB |
| GPU 总占用 | 7.89GB | **7.1396GB** | **-0.7504GB** |
| RAM KV | 7.4118GB / 129,251 tokens | **6.7155GB / 117,109 tokens** | **-0.6963GB** |
| AI 自身内存 | 10.9303GB | **10.2340GB** | **-0.6963GB，精确 10.234GB** |

- 权重、上下文、`num_batch`、模型结构全不动；只优化 GPU KV 存储并把 RAM KV 移入 GPU。
- GPU KV 每 token：`q8_0 = 30,464B`（7 层 × 8 KV 头 × 2 × 256/32 块 × 34B）；RAM KV 仍 `f16 = 57,344B`。

## 3. 路径与部署

```powershell
python .\ollama_port.py --config .\config_ollama_4060.json
.\deploy_ollama_windows.ps1 -Gguf .\qw-hybrid-4060-ollama.gguf
ollama ps
ollama run qw-hybrid-4060-ollama
```

- 环境变量新增：`OLLAMA_GPU_KV_CACHE_TYPE=q8_0`（混合 KV 补丁读取）；RAM 仍 `OLLAMA_KV_CACHE_TYPE=f16`、`OLLAMA_CONTEXT_LENGTH=170929`、`OLLAMA_GPU_OVERHEAD=700000000`、`OLLAMA_IGPU_ENABLE=0`、`OLLAMA_KEEP_ALIVE=30m`。
- 显存预算 7.89GB；`ollama ps` 超出就调小 `num_gpu`。
- 目标 AI 内存 **10.2340GB**。
- 性能/成本基准：`.\bench_ollama_windows.ps1 -ModelName qw-hybrid-4060-ollama`
- 同预算层分配调优：`.\tune_ollama_windows.ps1 -ModelName qw-hybrid-4060-ollama`

## 4. 同资源性能与推理成本优化（保留）

- `OLLAMA_KEEP_ALIVE=30m`：模型常驻，避免重复加载并启用前缀 KV 复用。
- 固定 `SYSTEM` 前缀：系统提示/工具定义/对话前缀命中 KV，不重算。
- `num_thread=CPU 物理核心数`：降低 CPU 侧线程争抢。
- `OLLAMA_NUM_PARALLEL=1`、`OLLAMA_FLASH_ATTENTION=1`：不复制 KV，减少临时缓冲。
- 部署后自动预热：模型加载 + 固定 SYSTEM 前缀预填充一次，首个用户请求不再付冷启动/系统前缀重算成本；预热后把 Ollama 进程设为高优先级，不增加显存/内存。
- CPU 物理核心亲和绑定：在 4c8t 等超线程机器上把 Ollama 绑定到前 N 个物理核心（N=物理核心数），避免与超线程兄弟核心争抢缓存/算力。
- 可选高性能电源计划：`deploy_ollama_windows.ps1 -SetHighPerformance` 调用 `powercfg /setactive SCHEME_MIN`，稳定 CPU/GPU 频率；不加开关不会改系统设置。
- 显存不增加、内存 10.2340GB、GPU q8_0 KV 仅影响 GPU 侧 KV 精度；权重/上下文/功能对象不变。