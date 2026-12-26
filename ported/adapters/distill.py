"""完整版教师 -> 蒸馏版学生的 logits 蒸馏参考实现（无第三方依赖）。

用途：
- 教师（如 10T 参考骨架或任意同词表教师）冻结、eval、不建梯度；
- 学生（如锁定 4060 的 14.789B/1.234B 配置）只更新自己的参数；
- 损失 = alpha * 学生 CE + (1-alpha) * KL(教师||学生, T=τ) + mtp_weight * 学生 MTP 损失。

注意：教师/学生必须使用同一词表（logits 最后一维相同）；QW 的 config.json 与
config_ollama_4060.json 均为 vocab_size=256000，可直接配对。本模块不携带任何权重。
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

from .losses import distillation_loss
from .optim import group_clip_grad_norm_
from .trainer import TrainConfig, Trainer


class Distiller(Trainer):
    """学生训练循环的蒸馏扩展：复用 WSD、checkpoint、CSV 与梯度累积。"""

    def __init__(
        self,
        student: torch.nn.Module,
        teacher: torch.nn.Module,
        train_loader,
        cfg: TrainConfig,
        temperature: float = 2.0,
        alpha: float = 0.5,
        mtp_weight: float = 0.1,
    ):
        super().__init__(student, train_loader, cfg)
        if temperature <= 0:
            raise ValueError("temperature must be > 0")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        self.teacher = teacher.to(self.device)
        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.temperature = float(temperature)
        self.alpha = float(alpha)
        self.mtp_weight = float(mtp_weight)

    def _teacher_logits(self, batch: dict) -> torch.Tensor:
        inputs = {k: v for k, v in batch.items() if k != "labels"}
        with torch.no_grad():
            out = self.teacher(**inputs)
        return out["logits"]

    def train_step(self, iterator):
        self.model.train()
        self.teacher.eval()
        self.optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        kd_sum = 0.0
        ce_sum = 0.0
        for _ in range(self.cfg.grad_accum):
            batch = self._to_device(self._next_batch(iterator))
            teacher_logits = self._teacher_logits(batch)
            out = self.model(**batch)
            student_logits = out["logits"]
            if student_logits.shape != teacher_logits.shape:
                raise ValueError(
                    "teacher/student logits shape mismatch: "
                    f"{tuple(teacher_logits.shape)} vs {tuple(student_logits.shape)}；"
                    "请确认词表大小与序列长度一致"
                )
            if "lm_loss" in out:
                ce = out["lm_loss"]
            else:
                labels = batch.get("labels")
                if labels is None:
                    raise ValueError("distillation batch requires labels or model lm_loss")
                ce = F.cross_entropy(
                    student_logits[:, :-1].float().reshape(-1, student_logits.shape[-1]),
                    labels[:, 1:].reshape(-1),
                    ignore_index=-100,
                )
            kd = distillation_loss(
                student_logits, teacher_logits, labels=None,
                temperature=self.temperature, alpha=1.0,
            )
            loss = self.alpha * ce + (1.0 - self.alpha) * kd
            if self.mtp_weight and "mtp_loss" in out:
                loss = loss + self.mtp_weight * out["mtp_loss"]
            (loss / self.cfg.grad_accum).backward()
            loss_sum += float(loss.detach())
            kd_sum += float(kd.detach())
            ce_sum += float(ce.detach())
        if self.cfg.clip_grad and self.cfg.clip_grad > 0:
            if getattr(self.cfg, "group_clip", False):
                group_clip_grad_norm_(self.model, max_norm=self.cfg.clip_grad, use_fp64=True)
            else:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.clip_grad)
        self.optimizer.step()
        self.scheduler.step(self.global_step)
        lr = self.scheduler.get_last_lr()[0]
        n = max(1, self.cfg.grad_accum)
        self.global_step += 1
        record = {
            "step": self.global_step,
            "loss": loss_sum / n,
            "kd": kd_sum / n,
            "ce": ce_sum / n,
            "lr": lr,
        }
        self.history.append(record)
        return record

    def write_csv(self, path: str):
        """蒸馏日志比普通训练多 kd/ce 两列。"""
        import csv
        from pathlib import Path

        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["step", "loss", "kd", "ce", "lr"])
            w.writeheader()
            for row in self.history:
                w.writerow({k: row.get(k, 0.0) for k in w.fieldnames})