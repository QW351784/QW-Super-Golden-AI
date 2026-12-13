"""断点保存/恢复。

搬自 OLMo 的 trainer state 思路：模型、优化器、调度器、step 一起存，
先写临时文件再原子替换，避免训练中断留下半个 checkpoint。
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Optional

import torch


def _atomic_torch_save(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler=None,
    step: int = 0,
    extra: Optional[dict] = None,
):
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "step": int(step),
        "extra": extra or {},
    }
    _atomic_torch_save(payload, Path(path))


def load_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler=None,
    map_location="cpu",
) -> dict:
    payload = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(payload["model"])
    if optimizer is not None and payload.get("optimizer") is not None:
        optimizer.load_state_dict(payload["optimizer"])
    if scheduler is not None and payload.get("scheduler") is not None:
        scheduler.load_state_dict(payload["scheduler"])
    return payload


class CheckpointManager:
    def __init__(self, directory: str, keep_last_n: int = 2):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.keep_last_n = int(keep_last_n)

    def save(self, model, optimizer=None, scheduler=None, step: int = 0, extra=None):
        path = self.dir / f"step_{step:08d}.pt"
        save_checkpoint(str(path), model, optimizer, scheduler, step, extra)
        _atomic_torch_save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict() if optimizer is not None else None,
                "scheduler": scheduler.state_dict() if scheduler is not None else None,
                "step": int(step),
                "extra": extra or {},
            },
            self.dir / "latest.pt",
        )
        self._cleanup()
        return str(path)

    def _cleanup(self):
        if self.keep_last_n <= 0:
            return
        files = sorted(self.dir.glob("step_*.pt"), key=lambda p: p.name)
        for old in files[: max(0, len(files) - self.keep_last_n)]:
            try:
                old.unlink()
            except OSError:
                pass

    def latest(self) -> Optional[str]:
        p = self.dir / "latest.pt"
        return str(p) if p.exists() else None
