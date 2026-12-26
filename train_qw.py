"""QW 训练入口（移植层）。

用法：
  python3 train_qw.py --config config_tiny.json --steps 20
  python3 train_qw.py --config config_tiny.json --steps 20 --multimodal
  python3 train_qw.py --config config_tiny.json --data tokens.bin --seq-len 512

注意：默认只允许 <= 2B 参数的配置在本机训练；10T/33B 配置需要先
`--force`，且实际需要多卡集群，不是单机脚本能跑完的。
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
    PackedTokenDataset,
    SyntheticTokenDataset,
    TrainConfig,
    Trainer,
    make_dataloader,
)


def parse_args():
    p = argparse.ArgumentParser(description="QW Super Golden AI training entry")
    p.add_argument("--config", default="config_tiny.json")
    p.add_argument("--data", default=None, help="packed uint16/uint32 token .bin；不填用合成数据")
    p.add_argument("--dtype", default="uint16", choices=["uint16", "uint32"])
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--stable", type=int, default=0)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--clip-grad", type=float, default=1.0)
    p.add_argument("--group-clip", action="store_true", help="启用 GroupClip：词嵌入/主干解耦裁剪，防近零嵌入梯度溢出")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--multimodal", action="store_true")
    p.add_argument("--checkpoint-dir", default=None)
    p.add_argument("--checkpoint-every", type=int, default=0)
    p.add_argument("--csv", default="train_qw_log.csv")
    p.add_argument("--force", action="store_true", help="允许构造 >2B 参数配置（仍可能 OOM）")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = FusionConfig.from_json(args.config)
    total, active, active_all, _, _ = count(cfg)
    print(f"config={args.config} | 总参 {total/1e9:.2f}B | 激活 {active/1e9:.2f}B | 上下文 {cfg.max_position_embeddings}")
    if total > 2e9 and not args.force:
        print("拒绝在本机直接构造 >2B 参数模型。若是做参数账/语法检查，请用 config_tiny.json；")
        print("若确实有多卡环境，再加 --force。")
        return 2

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.data:
        dataset = PackedTokenDataset(args.data, seq_len=args.seq_len, dtype=args.dtype)
    else:
        dataset = SyntheticTokenDataset(
            vocab_size=cfg.vocab_size,
            seq_len=args.seq_len,
            size=max(args.steps * args.batch_size * args.grad_accum * 2, 64),
            seed=args.seed,
            multimodal=args.multimodal,
            image_token_id=cfg.image_token_id,
            audio_token_id=cfg.audio_token_id,
            image_size=cfg.vision_config.image_size,
            mel_bins=cfg.audio_config.mel_bins,
        )
    loader = make_dataloader(dataset, batch_size=args.batch_size, shuffle=not args.data)
    if len(loader) == 0:
        raise SystemExit("dataloader 为空：请增大数据量或减小 batch_size")

    model = FusionModel(cfg)
    print(f"模型已构造，参数量 {sum(p.numel() for p in model.parameters())/1e6:.3f}M")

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
    trainer = Trainer(model, loader, train_cfg)
    history = trainer.fit()
    first, last = history[0]["loss"], history[-1]["loss"]
    print(f"完成：loss {first:.4f} -> {last:.4f}；日志 {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
