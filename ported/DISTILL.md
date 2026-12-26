# QW 完整版与蒸馏版说明（2026-12-26）

本仓库同时提供**完整版**与**蒸馏版**两套口径；两者共享同一份源码，区别在配置、入口与用途。

## 1. 两版对照

| 项目 | 完整版 | 蒸馏版 |
|---|---|---|
| 定位 | 10T 参考骨架，作为教师或架构基线 | 从教师蒸馏出的 4060 可部署学生方案 |
| 模型配置 | `config.json`（10028.63B 总参 / 877.99B 激活 / 1.05M 上下文） | 训练学生：`config_hybrid_4060_16g.json`（14.77B / 1.15B）；部署目标：`config_ollama_4060.json`（14.789B / 1.234B） |
| 入口 | `count_params.py`、`train_qw.py` | `distill_qw.py` + `ported/adapters/distill.py::Distiller` |
| 损失 | 普通 LM loss + MTP | `alpha * CE + (1-alpha) * KL(教师||学生, T=τ) + mtp_weight * MTP` |
| 权重 | 当前仓库**不含预训练权重** | 当前仓库**不含蒸馏后权重**，需用教师运行蒸馏产出 |
| 4060 锁定预算 | 不适用（10T 需 48–64 张 H200/B200 级） | 显存 7.89GB、GPU 总占用 7.1396GB、AI 内存 10.2340GB、上下文 170,929、4bit 权重 8.3185GB，均不改 |

> 关键区分：`config_ollama_4060.json` 是 Ollama/llama.cpp 的标准 Qwen3Next 部署配置（含 `architectures` 字段），
> 不能直接交给 `FusionModel` 构造；`distill_qw.py` 的训练学生用 `config_hybrid_4060_16g.json`，
> 训练完成/导出后再按锁定部署配置运行 `ollama_port.py` 的流程。不要把部署配置当作训练配置使用。

## 2. 蒸馏流程

1. 先训练或准备完整版教师（`config.json`），或任何**同词表**（256000）的教师 checkpoint。
2. 用 `distill_qw.py` 训练学生：教师冻结 eval、不建梯度；学生接收 CE + KL + MTP。
3. 推荐课程：文本 logits KD（seq 8192）→ 长上下文（8K→32K→128K）→ 视觉/音频。
4. 仅保存学生 checkpoint；部署仍按 `config_ollama_4060.json` 的锁定 4060 预算。
5. 若用 Kimi/GLM/Step 等第三方权重做教师，先确认其许可条款允许蒸馏与再分发。

## 3. 命令

```bash
# CPU 烟雾测试（教师/学生都用 tiny，同词表）
python3 distill_qw.py --teacher-config config_tiny.json \
  --student-config config_tiny.json --steps 2 --seq-len 16 --batch-size 2

# 真实 10T 教师 -> 4060 混合学生（需多卡，--force 允许构造 >2B）
python3 distill_qw.py --teacher-config config.json \
  --student-config config_hybrid_4060_16g.json \
  --data tokens.bin --seq-len 8192 --batch-size 1 --grad-accum 256 \
  --lr 1e-4 --temperature 2.0 --alpha 0.5 --mtp-weight 0.1 \
  --checkpoint-dir ckpt_distill --checkpoint-every 500 --force
```

日志 CSV 字段：`step,loss,kd,ce,lr`。加 `--group-clip` 可启用 GroupClip（词嵌入与主干预解耦裁剪，防近零嵌入梯度溢出）。
单测覆盖：教师参数不变、无梯度；学生参数被更新；loss/kd 有限。

## 4. 配方与测试

- 配方：`ported/recipes/distill_4060.json`
- 适配器：`ported/adapters/distill.py`（`Distiller`，继承 `Trainer` 复用 WSD/checkpoint/梯度累积）
- 单测：`python3 -m unittest discover -s ported/tests -q`（含 `test_distiller_freezes_teacher_and_updates_student`）
- 当前仓库不包含任何教师或学生权重。

### 可选 OPD 响应/困难 turn 加权（Nanbeige4.3-3B 参考）

`ported.adapters.losses.on_policy_distill_loss` 在逐 token KL 基础上叠加响应级回报权重、token mask 与困难 turn 加权，可在自定义蒸馏循环中替换裸 KL；不改变默认 `Distiller` 行为。
