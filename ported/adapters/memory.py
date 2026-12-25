"""Hy-Memory 2.0 风格的外部长时记忆参考实现（无第三方依赖）。

来源：腾讯混元 Hy-Memory 2.0（Apache-2.0，模型/框架/App 全开源）。
这里不复制上游代码，只按公开架构做一个轻量适配层，方便 QW 本地 Agent 在不重训模型的前提下
获得“聊天分层记忆 / 工作事实与经验 / 代码版本 diff 链”三类记忆能力：
- chat：分层 L0-L7 结构化记忆；
- working：fact / experience 两类可复用记忆；
- coding：按 parent_id + version 串成 diff-chain，可追溯某文件/模块为什么改过。

QW 的 Engram 仍是模型内的只读 n-gram 查表；本模块是模型外的可写长期记忆，两者互补。
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


SCENES = {"chat", "working", "coding"}
CHAT_LAYERS = {f"L{i}" for i in range(8)}
WORKING_KINDS = {"fact", "experience"}
CODING_KINDS = {"diff", "fact", "experience"}


def _terms(text: str) -> List[str]:
    """中英文混合的轻量分词：英文/数字按词，中文按单字 + 相邻双字。"""
    text = text.lower()
    words = re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]", text)
    cjk = re.findall(r"[\u4e00-\u9fff]+", text)
    bigrams: List[str] = []
    for run in cjk:
        bigrams.extend(run[i:i + 2] for i in range(max(0, len(run) - 1)))
    return words + bigrams


@dataclass
class MemoryAtom:
    id: int
    scene: str
    kind: str
    text: str
    tags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    version: int = 1
    parent_id: Optional[int] = None
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "MemoryAtom":
        return cls(**d)


class HyMemoryLite:
    """三场景可写长期记忆参考层：chat / working / coding。"""

    def __init__(self, path: Optional[str | os.PathLike[str]] = None):
        self.path = Path(path) if path is not None else None
        self.atoms: List[MemoryAtom] = []
        self._next_id = 1
        if self.path is not None and self.path.exists():
            self.load()

    # ---- write ----
    def _normalise_kind(self, scene: str, kind: Optional[str], parent_id: Optional[int]) -> str:
        if scene not in SCENES:
            raise ValueError(f"scene must be one of {sorted(SCENES)}")
        if kind is None:
            if scene == "chat":
                return "L0"
            if scene == "coding":
                return "diff" if parent_id is not None else "fact"
            return "fact"
        if scene == "chat" and kind not in CHAT_LAYERS:
            raise ValueError("chat kind must be L0..L7")
        if scene == "working" and kind not in WORKING_KINDS:
            raise ValueError("working kind must be fact or experience")
        if scene == "coding" and kind not in CODING_KINDS:
            raise ValueError("coding kind must be diff, fact or experience")
        return kind

    def add(self, text: str, scene: str = "working", kind: Optional[str] = None,
            tags: Optional[Iterable[str]] = None, metadata: Optional[Dict[str, Any]] = None,
            parent_id: Optional[int] = None) -> MemoryAtom:
        kind = self._normalise_kind(scene, kind, parent_id)
        parent = self.get(parent_id) if parent_id is not None else None
        if parent_id is not None and parent is None:
            raise KeyError(f"parent_id {parent_id} not found")
        if parent is not None:
            if parent.scene != scene:
                raise ValueError("parent scene must match child scene")
            version = parent.version + 1
            if kind == parent.kind and scene == "coding":
                kind = "diff"
        else:
            version = 1
        atom = MemoryAtom(
            id=self._next_id, scene=scene, kind=kind, text=str(text),
            tags=[str(t) for t in (tags or [])], metadata=dict(metadata or {}),
            version=version, parent_id=parent_id,
        )
        self._next_id += 1
        self.atoms.append(atom)
        if self.path is not None:
            self.save()
        return atom

    def update(self, atom_id: int, text: str, tags: Optional[Iterable[str]] = None,
               metadata: Optional[Dict[str, Any]] = None) -> MemoryAtom:
        """生成新版本并串上 parent_id；旧版本保留，形成 diff-chain。"""
        old = self.get(atom_id)
        if old is None:
            raise KeyError(f"atom {atom_id} not found")
        merged_meta = dict(old.metadata)
        if metadata:
            merged_meta.update(metadata)
        return self.add(
            text=text, scene=old.scene, kind=old.kind,
            tags=list(tags) if tags is not None else old.tags,
            metadata=merged_meta, parent_id=old.id,
        )

    # ---- read ----
    def get(self, atom_id: int) -> Optional[MemoryAtom]:
        for atom in self.atoms:
            if atom.id == int(atom_id):
                return atom
        return None

    def diff_chain(self, atom_id: int) -> List[MemoryAtom]:
        """从根到当前版本的完整链路；用于代码记忆追溯。"""
        chain: List[MemoryAtom] = []
        seen = set()
        cur = self.get(atom_id)
        while cur is not None and cur.id not in seen:
            seen.add(cur.id)
            chain.append(cur)
            cur = self.get(cur.parent_id) if cur.parent_id is not None else None
        return list(reversed(chain))

    def search(self, query: str, scene: Optional[str] = None, kind: Optional[str] = None,
               limit: int = 5) -> List[MemoryAtom]:
        q = set(_terms(query))
        if not q:
            return []
        scored = []
        for atom in self.atoms:
            if scene is not None and atom.scene != scene:
                continue
            if kind is not None and atom.kind != kind:
                continue
            hay = _terms(atom.text + " " + " ".join(atom.tags))
            overlap = len(q & set(hay))
            if overlap <= 0:
                continue
            score = overlap / max(1, len(q))
            scored.append((score, atom.version, atom.created_at, atom.id, atom))
        scored.sort(key=lambda x: (-x[0], -x[1], -x[2], -x[3]))
        return [x[4] for x in scored[:max(0, int(limit))]]

    def stats(self) -> Dict[str, Any]:
        by_scene: Dict[str, int] = {}
        by_kind: Dict[str, int] = {}
        for atom in self.atoms:
            by_scene[atom.scene] = by_scene.get(atom.scene, 0) + 1
            by_kind[atom.kind] = by_kind.get(atom.kind, 0) + 1
        return {"total": len(self.atoms), "by_scene": by_scene, "by_kind": by_kind}

    # ---- persistence ----
    def to_dict(self) -> Dict[str, Any]:
        return {"version": 1, "next_id": self._next_id, "atoms": [a.to_dict() for a in self.atoms]}

    def save(self, path: Optional[str | os.PathLike[str]] = None) -> None:
        target = Path(path) if path is not None else self.path
        if target is None:
            raise ValueError("no path configured")
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, target)

    def load(self, path: Optional[str | os.PathLike[str]] = None) -> "HyMemoryLite":
        source = Path(path) if path is not None else self.path
        if source is None:
            raise ValueError("no path configured")
        data = json.loads(source.read_text(encoding="utf-8"))
        self.atoms = [MemoryAtom.from_dict(d) for d in data.get("atoms", [])]
        self._next_id = int(data.get("next_id", max((a.id for a in self.atoms), default=0) + 1))
        return self
