"""QW 的最小训练循环。

搬的是 OLMo 的 trainer 组织方式：WSD 调度、梯度累积、梯度裁剪、
原子 checkpoint、日志；模型仍是 QW 的 FusionModel。
"""

from __future__ import annotations

import csv
import dataclasses
import math
import random
from pathlib import Path
from typing import Optional

import torch

from .checkpoint import CheckpointManager
from .optim import create_optimizer, group_clip_grad_norm_
from .scheduler import WSDScheduler


@dataclasses.dataclass
class TrainConfig:
    lr: float = 3e-4
    weight_decay: float = 0.1
    warmup_steps: int = 10
    stable_steps: int = 0
    total_steps: int = 100
    min_lr_ratio: float = 0.1
    grad_accum: int = 1
    clip_grad: float = 1.0
    # GroupClip（arXiv:2611.04449）：词嵌入与主干预解耦裁剪，防近零嵌入梯度溢出
    group_clip: bool = False
    log_every: int = 1
    checkpoint_dir: Optional[str] = None
    checkpoint_every: int = 0
    keep_last_n: int = 2
    device: str = "cpu"
    seed: int = 0
    csv_path: Optional[str] = None

    def __post_init__(self):
        self.grad_accum = max(1, int(self.grad_accum))
        self.total_steps = max(1, int(self.total_steps))
        self.warmup_steps = max(0, min(int(self.warmup_steps), self.total_steps))
        self.checkpoint_every = max(0, int(self.checkpoint_every))


class Trainer:
    def __init__(self, model: torch.nn.Module, train_loader, cfg: TrainConfig):
        self.model = model
        self.train_loader = train_loader
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.model.to(self.device)
        self.optimizer = create_optimizer(
            self.model,
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
        )
        self.scheduler = WSDScheduler(
            self.optimizer,
            warmup_steps=cfg.warmup_steps,
            total_steps=cfg.total_steps,
            stable_steps=cfg.stable_steps,
            min_lr_ratio=cfg.min_lr_ratio,
        )
        self.checkpoint_manager = (
            CheckpointManager(cfg.checkpoint_dir, keep_last_n=cfg.keep_last_n)
            if cfg.checkpoint_dir
            else None
        )
        self.global_step = 0
        self.history = []
        self._set_seed(cfg.seed)

    @staticmethod
    def _set_seed(seed: int):
        random.seed(int(seed))
        torch.manual_seed(int(seed))

    def _to_device(self, obj):
        if torch.is_tensor(obj):
            return obj.to(self.device)
        if isinstance(obj, dict):
            return {k: self._to_device(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return type(obj)(self._to_device(v) for v in obj)
        return obj

    def _next_batch(self, iterator):
        try:
            return next(iterator)
        except StopIteration:
            return next(iter(self.train_loader))

    def train_step(self, iterator):
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for _ in range(self.cfg.grad_accum):
            batch = self._to_device(self._next_batch(iterator))
            out = self.model(**batch)
            loss = out["loss"]
            (loss / self.cfg.grad_accum).backward()
            loss_sum += float(loss.detach())
        if self.cfg.clip_grad and self.cfg.clip_grad > 0:
            if getattr(self.cfg, "group_clip", False):
                group_clip_grad_norm_(self.model, max_norm=self.cfg.clip_grad, use_fp64=True)
            else:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.clip_grad)
        self.optimizer.step()
        # Kimi K3 Quantile Balancing：若模型启用 QB，用本步缓存的余量分布刷新路由 bias
        for module in self.model.modules():
            update_bias = getattr(module, "apply_quantile_balance", None)
            if update_bias is not None:
                update_bias()
        self.scheduler.step(self.global_step)
        lr = self.scheduler.get_last_lr()[0]
        avg_loss = loss_sum / self.cfg.grad_accum
        self.global_step += 1
        record = {"step": self.global_step, "loss": avg_loss, "lr": lr}
        self.history.append(record)
        return record

    def fit(self):
        iterator = iter(self.train_loader)
        for _ in range(self.cfg.total_steps):
            record = self.train_step(iterator)
            if self.cfg.log_every and record["step"] % self.cfg.log_every == 0:
                print(f"step {record['step']:>5} | loss {record['loss']:.4f} | lr {record['lr']:.3e}")
            if (
                self.checkpoint_manager is not None
                and self.cfg.checkpoint_every
                and record["step"] % self.cfg.checkpoint_every == 0
            ):
                path = self.checkpoint_manager.save(
                    self.model, self.optimizer, self.scheduler, record["step"],
                    extra={"config": dataclasses.asdict(self.cfg)},
                )
                print(f"checkpoint -> {path}")
        if self.checkpoint_manager is not None:
            self.checkpoint_manager.save(
                self.model, self.optimizer, self.scheduler, self.global_step,
                extra={"config": dataclasses.asdict(self.cfg)},
            )
        if self.cfg.csv_path:
            self.write_csv(self.cfg.csv_path)
        return self.history

    def write_csv(self, path: str):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["step", "loss", "lr"])
            w.writeheader()
            w.writerows(self.history)

    @torch.no_grad()
    def evaluate(self, loader):
        self.model.eval()
        total, n = 0.0, 0
        for batch in loader:
            batch = self._to_device(batch)
            out = self.model(**batch)
            total += float(out["loss"])
            n += 1
        return total / max(1, n)
