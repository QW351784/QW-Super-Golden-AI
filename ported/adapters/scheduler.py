"""Warmup-Stable-Decay 学习率调度。

搬自 OLMo/DeepSeek 常用的 WSD 训练节奏：
- warmup：线性升到 base_lr
- stable：保持 base_lr
- decay：余弦降到 base_lr * min_lr_ratio

只依赖标准库，CPU 上也能单测。
"""

from __future__ import annotations

import math
from typing import List, Optional


class WSDScheduler:
    def __init__(
        self,
        optimizer,
        warmup_steps: int,
        total_steps: int,
        stable_steps: Optional[int] = None,
        min_lr_ratio: float = 0.1,
    ):
        if total_steps <= 0:
            raise ValueError("total_steps must be positive")
        if warmup_steps < 0:
            raise ValueError("warmup_steps must be >= 0")
        self.optimizer = optimizer
        self.warmup_steps = int(warmup_steps)
        self.total_steps = int(total_steps)
        self.stable_steps = int(stable_steps if stable_steps is not None else max(0, total_steps - warmup_steps) // 2)
        self.min_lr_ratio = float(min_lr_ratio)
        self.base_lrs: List[float] = [float(g["lr"]) for g in optimizer.param_groups]
        self.last_step = -1
        self.step(0)

    def lr_at(self, step: int) -> List[float]:
        step = max(0, min(int(step), self.total_steps))
        if self.warmup_steps > 0 and step < self.warmup_steps:
            scale = (step + 1) / float(self.warmup_steps)
        elif step < self.warmup_steps + self.stable_steps:
            scale = 1.0
        else:
            decay_start = self.warmup_steps + self.stable_steps
            decay_steps = max(1, self.total_steps - decay_start)
            progress = min(1.0, max(0.0, (step - decay_start) / float(decay_steps)))
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            scale = self.min_lr_ratio + (1.0 - self.min_lr_ratio) * cosine
        return [base * scale for base in self.base_lrs]

    def step(self, step: Optional[int] = None):
        if step is None:
            step = self.last_step + 1
        self.last_step = int(step)
        for group, lr in zip(self.optimizer.param_groups, self.lr_at(step)):
            group["lr"] = lr
        return self.last_step

    def get_last_lr(self) -> List[float]:
        return [float(g["lr"]) for g in self.optimizer.param_groups]

    def state_dict(self) -> dict:
        return {
            "warmup_steps": self.warmup_steps,
            "total_steps": self.total_steps,
            "stable_steps": self.stable_steps,
            "min_lr_ratio": self.min_lr_ratio,
            "base_lrs": self.base_lrs,
            "last_step": self.last_step,
        }

    def load_state_dict(self, state: dict):
        for k in ("warmup_steps", "total_steps", "stable_steps", "min_lr_ratio", "base_lrs", "last_step"):
            if k in state:
                setattr(self, k, state[k])
        self.step(self.last_step)
