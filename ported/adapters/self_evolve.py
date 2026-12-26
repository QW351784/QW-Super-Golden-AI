"""Sage-Evolve（Shanghai AI Lab，MIT）黑盒动态观测机制的最小可测实现。

只搬评估/实验管理逻辑，不改模型主体：
- ``CapabilityMatrix``：细粒度能力矩阵，定位盲区与饱和格，计算覆盖率；
- ``DynamicTaskBank``：能力提升进入平台期时刷新题库版本并抬升难度；
- ``ExperimentTree``：保存诊断→计划→训练→验证的实验树记忆，可取最佳节点。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch


class CapabilityMatrix:
    """rows × cols 能力矩阵：分数 0~1，coverage 标记是否已观测。"""

    def __init__(self, rows: int = 12, cols: int = 12):
        if rows <= 0 or cols <= 0:
            raise ValueError("matrix dimensions must be positive")
        self.rows, self.cols = int(rows), int(cols)
        self.scores = torch.zeros(self.rows, self.cols)
        self.coverage = torch.zeros(self.rows, self.cols, dtype=torch.bool)

    def update(self, row: int, col: int, score: float):
        self.scores[row, col] = float(score)
        self.coverage[row, col] = True

    @property
    def coverage_ratio(self) -> float:
        return float(self.coverage.float().mean())

    def _masked_values(self, mask: torch.Tensor) -> List[Tuple[int, int, float]]:
        idx = mask.nonzero(as_tuple=False).tolist()
        return [(int(r), int(c), float(self.scores[r, c])) for r, c in idx]

    def weak_cells(self, threshold: float = 0.5) -> List[Tuple[int, int, float]]:
        mask = self.coverage & (self.scores < float(threshold))
        return sorted(self._masked_values(mask), key=lambda x: x[2])

    def saturated_cells(self, threshold: float = 0.9) -> List[Tuple[int, int, float]]:
        mask = self.coverage & (self.scores >= float(threshold))
        return sorted(self._masked_values(mask), key=lambda x: -x[2])

    def blind_cells(self) -> List[Tuple[int, int]]:
        return [(int(r), int(c)) for r, c in (~self.coverage).nonzero(as_tuple=False).tolist()]


@dataclass
class _TaskState:
    score: float = 0.0
    version: int = 1
    stale_rounds: int = 0


class DynamicTaskBank:
    """平台期触发的动态题库：连续 patience 轮没有提升就 refresh，版本+1、难度上升。"""

    def __init__(self, size: int = 16, plateau_patience: int = 2, difficulty_step: float = 0.15):
        if size <= 0 or plateau_patience <= 0:
            raise ValueError("size and plateau_patience must be positive")
        self.size = int(size)
        self.plateau_patience = int(plateau_patience)
        self.difficulty_step = float(difficulty_step)
        self.state = _TaskState()
        self.history: List[Dict[str, float]] = []
        self.refreshes = 0

    @property
    def version(self) -> int:
        return self.state.version

    @property
    def difficulty(self) -> float:
        return 1.0 + self.difficulty_step * (self.state.version - 1)

    def record(self, score: float) -> Optional[int]:
        """记录一轮平均分；若触发刷新返回新版本号，否则返回 None。"""
        score = float(score)
        prev_best = self.state.score
        self.history.append({"version": self.version, "score": score, "difficulty": self.difficulty})
        if score > prev_best + 1e-9:
            self.state.score = score
            self.state.stale_rounds = 0
            return None
        self.state.stale_rounds += 1
        if self.state.stale_rounds >= self.plateau_patience:
            self.state.version += 1
            self.state.stale_rounds = 0
            self.state.score = 0.0
            self.refreshes += 1
            return self.state.version
        return None


@dataclass
class ExperimentNode:
    node_id: int
    hypothesis: str
    score: float = 0.0
    parent_id: Optional[int] = None
    status: str = "open"
    children: List[int] = field(default_factory=list)


class ExperimentTree:
    """实验树记忆：记录假设/结果，支持回滚到最佳已通过节点。"""

    def __init__(self):
        self.nodes: Dict[int, ExperimentNode] = {}
        self._next_id = 0

    def add(self, hypothesis: str, parent_id: Optional[int] = None) -> int:
        if parent_id is not None and parent_id not in self.nodes:
            raise KeyError(parent_id)
        nid = self._next_id
        self._next_id += 1
        node = ExperimentNode(nid, str(hypothesis), parent_id=parent_id)
        if parent_id is not None:
            self.nodes[parent_id].children.append(nid)
        self.nodes[nid] = node
        return nid

    def finish(self, node_id: int, score: float, passed: bool = True):
        node = self.nodes[node_id]
        node.score = float(score)
        node.status = "passed" if passed else "rejected"

    def best_passed(self) -> Optional[ExperimentNode]:
        passed = [n for n in self.nodes.values() if n.status == "passed"]
        if not passed:
            return None
        return max(passed, key=lambda n: n.score)
