"""INTELLECT-4 风格递归语言模型（RLM）适配层（无第三方依赖）。

来源：Prime Intellect INTELLECT-4（MIT，2026-12-18，技术报告 arXiv:2612.35428）。
公开架构要点：
- 模型本身不是只做单轮 next-token，而是在持久 Python kernel 中循环运行；
- 可调用工具、把长上下文交给递归子 Agent，并把结果回填；
- 上下文接近窗口上限时自动压缩，保留可回溯的压缩层级。

本文件是 QW 外部 Agent 适配层，不复制上游代码、不执行不可信代码：
- ``RecursiveContextManager``：分层块存储 + 自动压缩，保留 parent_id 链；
- ``PersistentKernel``：持久命名空间，执行由调用方传入的 ``executor``（默认拒绝执行）；
- ``RecursiveAgent``：主循环（压缩 -> 执行/派生子 Agent -> 记录消息），可完全离线单测。
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional


@dataclass
class ContextBlock:
    id: int
    text: str
    tokens: int
    kind: str = "message"          # message / tool / summary / code
    parent_id: Optional[int] = None
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def estimate_tokens(text: str) -> int:
    """保守估算：英文按 4 字符 1 token，CJK 按 1 字 1 token。"""
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    rest = len(text) - cjk
    return max(1, cjk + (rest + 3) // 4)


class RecursiveContextManager:
    """长上下文块管理：超过上限时把最旧的一批块压成摘要块，父链可追溯。"""

    def __init__(self, max_tokens: int = 4096, keep_recent: int = 3,
                 summarizer: Optional[Callable[[List[ContextBlock]], str]] = None):
        self.max_tokens = int(max_tokens)
        self.keep_recent = max(1, int(keep_recent))
        self.summarizer = summarizer
        self.blocks: List[ContextBlock] = []
        self._next_id = 1
        self.compressions = 0

    def _default_summary(self, blocks: List[ContextBlock]) -> str:
        # 不依赖模型：截取每块前 120 字符并标注来源 id，保证确定性
        parts = []
        for b in blocks:
            snippet = b.text.replace("\n", " ")[:120]
            parts.append(f"[#{b.id}/{b.kind}] {snippet}")
        return "递归上下文摘要：\n" + "\n".join(parts)

    @property
    def total_tokens(self) -> int:
        return sum(b.tokens for b in self.blocks)

    def add(self, text: str, kind: str = "message",
            parent_id: Optional[int] = None, compress: bool = True) -> ContextBlock:
        block = ContextBlock(self._next_id, text, estimate_tokens(text), kind, parent_id)
        self._next_id += 1
        self.blocks.append(block)
        if compress and self.total_tokens > self.max_tokens:
            self.compress()
        return block

    def compress(self) -> Optional[ContextBlock]:
        """压缩最旧的非摘要块（至少保留 keep_recent 个最新块）。"""
        if len(self.blocks) <= self.keep_recent:
            return None
        cut = len(self.blocks) - self.keep_recent
        old = self.blocks[:cut]
        if not old:
            return None
        if self.summarizer is not None:
            text = self.summarizer(old)
        else:
            text = self._default_summary(old)
        parent = old[-1].id
        summary = ContextBlock(self._next_id, text, estimate_tokens(text), "summary", parent)
        self._next_id += 1
        self.blocks = [summary] + self.blocks[cut:]
        self.compressions += 1
        return summary

    def render(self) -> str:
        return "\n".join(b.text for b in self.blocks)

    def lineage(self, block_id: int) -> List[int]:
        """返回某个块沿 parent_id 向前的 id 链，用于审计压缩历史。"""
        by_id = {b.id: b for b in self.blocks}
        chain: List[int] = []
        cur = by_id.get(block_id)
        seen = set()
        while cur is not None and cur.id not in seen:
            chain.append(cur.id)
            seen.add(cur.id)
            cur = by_id.get(cur.parent_id) if cur.parent_id is not None else None
        return chain


class PersistentKernel:
    """持久 Python 命名空间（RLM 的“持久 REPL”）。

    安全边界：默认不执行任何代码；只有调用方显式提供 ``executor`` 才委托执行，
    本模块只负责保留/传递命名空间，不内置 exec/eval。
    """

    def __init__(self, executor: Optional[Callable[[str, Dict[str, Any]], Dict[str, Any]]] = None):
        self.namespace: Dict[str, Any] = {}
        self.executor = executor
        self.history: List[Dict[str, Any]] = []

    def run(self, code: str) -> Dict[str, Any]:
        if self.executor is None:
            record = {"code": code, "ok": False, "error": "executor_not_configured",
                      "output": None, "namespace_keys": sorted(self.namespace)}
            self.history.append(record)
            return record
        try:
            result = self.executor(code, self.namespace) or {}
            if isinstance(result, dict) and "namespace" in result:
                self.namespace.update(result["namespace"])
            record = {"code": code, "ok": True, "output": result.get("output"),
                      "namespace_keys": sorted(self.namespace)}
        except Exception as exc:  # 用户回调的异常由本层记录，不向上炸掉 Agent 循环
            record = {"code": code, "ok": False, "error": f"{type(exc).__name__}: {exc}",
                      "output": None, "namespace_keys": sorted(self.namespace)}
        self.history.append(record)
        return record

    def get(self, key: str, default: Any = None) -> Any:
        return self.namespace.get(key, default)

    def set(self, key: str, value: Any) -> None:
        self.namespace[key] = value


@dataclass
class RecursiveTurn:
    task: str
    action: str
    output: Any
    compressed: bool
    tokens_after: int


class RecursiveAgent:
    """RLM 最小参考循环。

    ``planner(task, context_text)`` 返回动作字典：
      - {"type": "code", "code": ...}            -> 持久 kernel 执行
      - {"type": "subagent", "task": ..., "handler": callable} -> 递归子 Agent
      - {"type": "answer", "text": ...}           -> 结束
    """

    def __init__(self, context: Optional[RecursiveContextManager] = None,
                 kernel: Optional[PersistentKernel] = None,
                 planner: Optional[Callable[[str, str], Dict[str, Any]]] = None,
                 max_depth: int = 3):
        self.context = context or RecursiveContextManager()
        self.kernel = kernel or PersistentKernel()
        self.planner = planner
        self.max_depth = max_depth
        self.turns: List[RecursiveTurn] = []

    def _planner(self, task: str, ctx: str) -> Dict[str, Any]:
        if self.planner is not None:
            return self.planner(task, ctx)
        return {"type": "answer", "text": f"未配置 planner：{task}"}

    def run(self, task: str, depth: int = 0) -> Dict[str, Any]:
        self.context.add(f"任务：{task}", kind="message")
        if depth > self.max_depth:
            return {"answer": "达到递归深度上限，已停止派生", "turns": self.turns}

        action = self._planner(task, self.context.render())
        kind = action.get("type", "answer")
        if kind == "code":
            result = self.kernel.run(action.get("code", ""))
            self.context.add(f"代码：{action.get('code', '')}\n结果：{result.get('output')}",
                             kind="tool")
            turn = RecursiveTurn(task, "code", result.get("output"),
                                 self.context.compressions > 0, self.context.total_tokens)
            self.turns.append(turn)
            return {"answer": result.get("output"), "turns": self.turns,
                    "context": self.context}

        if kind == "subagent":
            sub_task = action.get("task", "")
            handler = action.get("handler")
            if callable(handler):
                sub_out = handler(sub_task)
            else:
                sub = RecursiveAgent(
                    RecursiveContextManager(self.context.max_tokens,
                                            self.context.keep_recent),
                    PersistentKernel(self.kernel.executor),
                    self.planner, self.max_depth,
                )
                sub_out = sub.run(sub_task, depth + 1).get("answer")
            self.context.add(f"子 Agent({sub_task})：{sub_out}", kind="message")
            turn = RecursiveTurn(task, "subagent", sub_out,
                                 self.context.compressions > 0, self.context.total_tokens)
            self.turns.append(turn)
            return {"answer": sub_out, "turns": self.turns, "context": self.context}

        text = action.get("text", "")
        self.context.add(f"回答：{text}", kind="message")
        turn = RecursiveTurn(task, "answer", text,
                             self.context.compressions > 0, self.context.total_tokens)
        self.turns.append(turn)
        return {"answer": text, "turns": self.turns, "context": self.context}