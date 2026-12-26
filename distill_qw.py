"""QW 蒸馏入口：完整版教师 -> 蒸馏版学生。

典型用法：
  # 4060 混合学生（FusionModel 训练配置；部署端仍用锁定 config_ollama_4060.json）
  python3 distill_qw.py --teacher-config config.json \
      --student-config config_hybrid_4060_16g.json --data tokens.bin --force

  # CPU smoke test（教师/学生都用 tiny）
  python3 distill_qw.py --teacher-config config_tiny.json \
      --student-config config_tiny.json --steps 2 --seq-len 16 --batch-size 2

说明：
- 教师冻结 eval，不更新参数；只有学生写 checkpoint；
- 教师/学生词表必须一致（QW 的 config.json 与 config_hybrid_4060_16g.json 均为 256000）；
- config_ollama_4060.json 是 Ollama/llama.cpp 部署配置，不是 FusionModel 训练配置；
  本脚本不修改它，训练学生用 config_hybrid_4060_16g.json；
- 真实 10T 教师 + 14.789B 学生需要多卡集群，单机默认拒绝构造 >2B 模型。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from count_params import count
from modeling_fusion import FusionConfig, FusionModel
from ported.adapters import (
    Distiller,
    PackedTokenDataset,
    SyntheticTokenDataset,
    TrainConfig,
    make_dataloader,
)


def parse_args():
    p = argparse.ArgumentParser(description="QW Super Golden AI distillation entry")
    p.add_argument("--teacher-config", default="config.json")
    p.add_argument("--student-config", default="config_hybrid_4060_16g.json")
    p.add_argument("--data", default=None, help="packed uint16/uint32 token .bin；不填用合成数据")
    p.add_argument("--dtype", default="uint16", choices=["uint16", "uint32"])
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--seq-len", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--stable", type=int, default=0)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--clip-grad", type=float, default=1.0)
    p.add_argument("--group-clip", action="store_true", help="启用 GroupClip：词嵌入/主干解耦裁剪")
    p.add_argument("--temperature", type=float, default=2.0)
    p.add_argument("--alpha", type=float, default=0.5, help="CE 权重；KL 权重 = 1-alpha")
    p.add_argument("--mtp-weight", type=float, default=0.1)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--checkpoint-dir", default=None)
    p.add_argument("--checkpoint-every", type=int, default=0)
    p.add_argument("--csv", default="distill_qw_log.csv")
    p.add_argument("--force", action="store_true", help="允许构造 >2B 教师/学生（需多卡环境）")
    return p.parse_args()


def _build(cfg: FusionConfig, name: str, force: bool) -> FusionModel:
    total, active, _, _, _ = count(cfg)
    print(f"{name}: 总参 {total/1e9:.2f}B | 激活 {active/1e9:.2f}B | 上下文 {cfg.max_position_embeddings}")
    if total > 2e9 and not force:
        raise SystemExit(
            f"拒绝在本机构造 >2B 的 {name}（{total/1e9:.2f}B）。"
            "CPU smoke test 请用 config_tiny.json；多卡环境再加 --force。"
        )
    return FusionModel(cfg)


def main():
    args = parse_args()
    for label, path in (("teacher", args.teacher_config), ("student", args.student_config)):
        import json as _json
        with open(path, "r", encoding="utf-8") as _f:
            _d = _json.load(_f)
        if "architectures" in _d:
            raise SystemExit(
                f"{label} 配置 {path} 是 Ollama/llama.cpp 部署配置（含 architectures），"
                "不能直接构造 FusionModel。训练教师用 config.json，训练 4060 学生用 "
                "config_hybrid_4060_16g.json；部署目标 config_ollama_4060.json 保持锁定不变。"
            )
    teacher_cfg = FusionConfig.from_json(args.teacher_config)
    student_cfg = FusionConfig.from_json(args.student_config)
    if teacher_cfg.vocab_size != student_cfg.vocab_size:
        raise SystemExit(
            f"教师/学生词表不一致：{teacher_cfg.vocab_size} vs {student_cfg.vocab_size}；"
            "logits 蒸馏要求同一词表。"
        )
    teacher = _build(teacher_cfg, "teacher", args.force)
    student = _build(student_cfg, "student", args.force)

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.data:
        dataset = PackedTokenDataset(args.data, seq_len=args.seq_len, dtype=args.dtype)
    else:
        dataset = SyntheticTokenDataset(
            vocab_size=student_cfg.vocab_size,
            seq_len=args.seq_len,
            size=max(args.steps * args.batch_size * args.grad_accum * 2, 64),
            seed=args.seed,
            multimodal=False,
            image_token_id=student_cfg.image_token_id,
            audio_token_id=student_cfg.audio_token_id,
            image_size=student_cfg.vision_config.image_size,
            mel_bins=student_cfg.audio_config.mel_bins,
        )
    loader = make_dataloader(dataset, batch_size=args.batch_size, shuffle=not args.data)
    if len(loader) == 0:
        raise SystemExit("dataloader 为空：请增大数据量或减小 batch_size")

    train_cfg = TrainConfig(
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup,
        stable_steps=args.stable,
        total_steps=args.steps,
        grad_accum=args.grad_accum,
        clip_grad=args.clip_grad,
        group_clip=args.group_clip,
        log_every=max(1, args.steps // 10),
        checkpoint_dir=args.checkpoint_dir,
        checkpoint_every=args.checkpoint_every,
        device=device,
        seed=args.seed,
        csv_path=args.csv,
    )
    distiller = Distiller(
        student, teacher, loader, train_cfg,
        temperature=args.temperature, alpha=args.alpha, mtp_weight=args.mtp_weight,
    )
    history = distiller.fit()
    first, last = history[0]["loss"], history[-1]["loss"]
    print(f"完成：loss {first:.4f} -> {last:.4f}；仅保存学生权重；日志 {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())