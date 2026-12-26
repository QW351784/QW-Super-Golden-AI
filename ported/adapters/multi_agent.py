"""Hydra 1 Flash 风格异步多智能体共享消息板适配层（无第三方依赖）。

来源：Perplexity Hydra 1 Flash（MIT，2026-12-16，321B 总参 / 288 专家选 8，1M 上下文）。
公开要点：同策略多 Peer 共享消息板 + JavaScript 沙箱网页研究 + 多轮 peer 协作。

本文件只实现可离线测试的参考机制：
- ``SharedMessageBoard``：带序号、可按作者/标签/关键词检索的消息板；
- ``Peer``：带私有草稿区与公告能力的 Agent 句柄；
- ``HydraSwarm``：同步轮次调度（不依赖 asyncio 也能确定性复现多 Peer 协作），
  每轮让各 Peer 读共享板、执行研究函数、把结论写回共享板，支持黑板投票聚合。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional


@dataclass
class BoardMessage:
    id: int
    author: str
    content: str
    tags: List[str] = field(default_factory=list)
    round: int = 0
    parent_id: Optional[int] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class SharedMessageBoard:
    """线程内共享消息板：所有 Peer 共享、只追加、支持检索与快照。"""

    def __init__(self):
        self._messages: List[BoardMessage] = []
        self._next_id = 1

    def post(self, author: str, content: str, tags: Optional[List[str]] = None,
             round: int = 0, parent_id: Optional[int] = None,
             meta: Optional[Dict[str, Any]] = None) -> BoardMessage:
        msg = BoardMessage(self._next_id, author, content, list(tags or []),
                           round, parent_id, dict(meta or {}))
        self._next_id += 1
        self._messages.append(msg)
        return msg

    def all(self) -> List[BoardMessage]:
        return list(self._messages)

    def get(self, message_id: int) -> Optional[BoardMessage]:
        for m in self._messages:
            if m.id == message_id:
                return m
        return None

    def search(self, keyword: str = "", author: Optional[str] = None,
               tag: Optional[str] = None, limit: int = 0) -> List[BoardMessage]:
        kw = keyword.lower()
        out = [m for m in self._messages
               if (not kw or kw in m.content.lower())
               and (author is None or m.author == author)
               and (tag is None or tag in m.tags)]
        return out[:limit] if limit > 0 else out

    def snapshot(self, limit: int = 0) -> List[Dict[str, Any]]:
        msgs = self._messages[-limit:] if limit > 0 else self._messages
        return [m.to_dict() for m in msgs]

    def __len__(self) -> int:
        return len(self._messages)


@dataclass
class Peer:
    name: str
    role: str = "researcher"
    scratchpad: List[str] = field(default_factory=list)

    def remember(self, text: str) -> None:
        self.scratchpad.append(text)


class HydraSwarm:
    """同步多 Peer 协作：每轮共享板读 -> 各自研究 -> 写回 -> 可选投票。"""

    def __init__(self, peers: Iterable[Peer], board: Optional[SharedMessageBoard] = None):
        self.peers: List[Peer] = list(peers)
        self.board = board or SharedMessageBoard()
        if not self.peers:
            raise ValueError("HydraSwarm requires at least one peer")
        self.rounds_done = 0

    def run_round(self, research_fn: Callable[[Peer, str, SharedMessageBoard], str],
                  round_idx: Optional[int] = None) -> List[BoardMessage]:
        r = self.rounds_done if round_idx is None else int(round_idx)
        posted: List[BoardMessage] = []
        for peer in self.peers:
            # 每个 Peer 看到的是本轮开始前的共享板 + 本轮前面 Peer 的写入（确定性顺序）
            query = peer.name
            result = research_fn(peer, query, self.board)
            if result is None:
                continue
            msg = self.board.post(
                author=peer.name,
                content=str(result),
                tags=[peer.role, f"round-{r}"],
                round=r,
            )
            peer.remember(str(result))
            posted.append(msg)
        self.rounds_done += 1
        return posted

    def run(self, research_fn: Callable[[Peer, str, SharedMessageBoard], str],
            rounds: int = 1) -> List[BoardMessage]:
        if rounds < 1:
            raise ValueError("rounds must be >= 1")
        last: List[BoardMessage] = []
        for _ in range(rounds):
            last = self.run_round(research_fn)
        return last

    def aggregate(self, tag: Optional[str] = None) -> List[Dict[str, Any]]:
        """黑板投票：统计内容/标签出现次数，按票数降序。"""
        counts: Dict[str, int] = {}
        evidence: Dict[str, List[int]] = {}
        for m in self.board.all():
            if tag is not None and tag not in m.tags:
                continue
            key = m.content.strip()
            counts[key] = counts.get(key, 0) + 1
            evidence.setdefault(key, []).append(m.id)
        ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        return [{"content": k, "votes": v, "message_ids": evidence[k]} for k, v in ranked]