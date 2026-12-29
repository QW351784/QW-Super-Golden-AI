"""GPT-Ada 公开能力特征启发：持久化长程任务运行时（参考实现，无权重依赖）。

不宣称复刻 GPT-Ada 的内部实现；只把公开可见的能力方向落成可测的外层 Agent 运行时：
- Persistent mode：目标/计划/步骤/工件/教训落盘，跨轮次 checkpoint/resume；
- 长程执行：plan -> execute -> verify -> reflect/replan 闭环，带步数/token 预算与失败熔断；
- 自验证：每个步骤由 verifier 检查，失败不静默通过，记录反思并允许重规划；
- 与 QW 外部适配层互操作：可选接 RecursiveContextManager（上下文压缩）、
  PersistentKernel（持久命名空间）、HyMemoryLite（可写长期记忆）；
- 五档思考口径与主模型一致，供 planner 在每次规划时读取。
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .recursive_agent import PersistentKernel, RecursiveContextManager


THINKING_LEVELS = ("低", "中", "高", "极高", "最高")
THINKING_ALIASES = {
    "low": "低", "min": "低",
    "medium": "中", "mid": "中",
    "high": "高",
    "xhigh": "极高", "very_high": "极高", "very-high": "极高", "extreme": "极高",
    "max": "最高", "maximum": "最高", "highest": "最高",
}


def normalize_persistent_thinking_level(level: str) -> str:
    key = str(level).strip()
    if key in THINKING_LEVELS:
        return key
    alias = THINKING_ALIASES.get(key.lower())
    if alias is None:
        raise ValueError(f"thinking_level must be one of {THINKING_LEVELS}")
    return alias


@dataclass
class PersistentStep:
    index: int
    action: str
    payload: Any = None
    observation: Any = None
    ok: bool = True
    verified: bool = False
    verifier_note: str = ""
    tokens_used: int = 0
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "PersistentStep":
        return cls(**d)


@dataclass
class PersistentTaskState:
    task_id: str
    goal: str
    acceptance_criteria: str = ""
    status: str = "running"       # running / paused / done / failed
    step_count: int = 0
    max_steps: int = 50
    token_budget: int = 200000
    tokens_used: int = 0
    thinking_level: str = "高"
    plan: List[str] = field(default_factory=list)
    steps: List[PersistentStep] = field(default_factory=list)
    artifacts: List[Any] = field(default_factory=list)
    lessons: List[str] = field(default_factory=list)
    consecutive_failures: int = 0
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def __post_init__(self):
        if not str(self.task_id).strip():
            raise ValueError("task_id is required")
        if not str(self.goal).strip():
            raise ValueError("goal is required")
        if self.max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        if self.token_budget < 1:
            raise ValueError("token_budget must be >= 1")
        self.thinking_level = normalize_persistent_thinking_level(self.thinking_level)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["steps"] = [s.to_dict() for s in self.steps]
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "PersistentTaskState":
        data = dict(d)
        data["steps"] = [PersistentStep.from_dict(s) for s in data.get("steps", [])]
        return cls(**data)


# 回调类型：均允许返回 dict；executor/verifier 也可返回 bool/simple value
PlannerFn = Callable[[Dict[str, Any], str], Dict[str, Any]]
ExecutorFn = Callable[[str, Any, Dict[str, Any]], Dict[str, Any]]
VerifierFn = Callable[[Dict[str, Any], Dict[str, Any], Dict[str, Any]], Any]


class PersistentLongHorizonRuntime:
    """带落盘/恢复、验证闭环与预算控制的持久长程运行时。"""

    def __init__(
        self,
        state: PersistentTaskState,
        planner: Optional[PlannerFn] = None,
        executor: Optional[ExecutorFn] = None,
        verifier: Optional[VerifierFn] = None,
        context: Optional[RecursiveContextManager] = None,
        memory: Any = None,
        kernel: Optional[PersistentKernel] = None,
        checkpoint_path: Optional[str | os.PathLike[str]] = None,
        max_consecutive_failures: int = 3,
        save_every_step: bool = True,
    ):
        self.state = state
        self.planner = planner
        self.executor = executor
        self.verifier = verifier
        self.context = context or RecursiveContextManager()
        self.memory = memory
        self.kernel = kernel or PersistentKernel()
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else None
        self.max_consecutive_failures = max(1, int(max_consecutive_failures))
        self.save_every_step = bool(save_every_step)
        self._last_error: Optional[str] = None

    # ---- persistence ----
    def save(self, path: Optional[str | os.PathLike[str]] = None) -> Path:
        target = Path(path) if path is not None else self.checkpoint_path
        if target is None:
            raise ValueError("checkpoint_path is not configured")
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "state": self.state.to_dict(),
            "kernel_namespace_keys": sorted(self.kernel.namespace.keys()),
        }
        fd, tmp = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp", dir=str(target.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, target)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        return target

    @classmethod
    def from_checkpoint(
        cls,
        path: str | os.PathLike[str],
        planner: Optional[PlannerFn] = None,
        executor: Optional[ExecutorFn] = None,
        verifier: Optional[VerifierFn] = None,
        **kwargs: Any,
    ) -> "PersistentLongHorizonRuntime":
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        state = PersistentTaskState.from_dict(payload["state"])
        return cls(state, planner=planner, executor=executor, verifier=verifier,
                   checkpoint_path=path, **kwargs)

    # ---- logging helpers ----
    def _remember(self, text: str, *, kind: str = "experience", tags: Optional[List[str]] = None,
                  metadata: Optional[Dict[str, Any]] = None) -> None:
        if self.memory is not None and hasattr(self.memory, "add"):
            self.memory.add(
                text, scene="working", kind=kind,
                tags=tags or ["persistent", self.state.task_id],
                metadata=metadata or {},
            )

    def _record_artifact(self, item: Any) -> None:
        self.state.artifacts.append(dict(item) if isinstance(item, dict) else item)

    # ---- main loop ----
    def run(
        self,
        max_steps: Optional[int] = None,
        token_budget: Optional[int] = None,
    ) -> Dict[str, Any]:
        """推进任务直到 done / failed / 预算耗尽（paused）。可反复调用或从 checkpoint 恢复。

        planner(state_dict, context_text) -> {"action": str, "payload": ...,
            "plan": [...], "tokens": int, "finish": bool}
        executor(action, payload, state_dict) -> {"ok": bool, "output": ...,
            "artifacts": [...], "tokens": int}
        verifier(state_dict, step_dict, result) -> bool | {"passed": bool,
            "done": bool, "reason": str}
        """
        if self.planner is None or self.executor is None:
            raise ValueError("planner and executor are required")
        if self.state.status == "done":
            return self.summary()
        if self.state.status in ("paused", "running"):
            self.state.status = "running"
        if self.state.status == "failed":
            # 允许调用方显式恢复失败任务
            self.state.status = "running"
            self.state.consecutive_failures = 0

        step_limit = self.state.max_steps if max_steps is None else int(max_steps)
        token_limit = self.state.token_budget if token_budget is None else int(token_budget)
        if step_limit < 0 or token_limit < 0:
            raise ValueError("max_steps and token_budget must be >= 0")

        while self.state.status == "running":
            if self.state.step_count >= step_limit:
                self.state.status = "paused"
                break
            if self.state.tokens_used >= token_limit:
                self.state.status = "paused"
                break
            state_dict = self.state.to_dict()
            try:
                action_obj = self.planner(state_dict, self.context.render()) or {}
            except Exception as exc:
                self._last_error = f"planner: {type(exc).__name__}: {exc}"
                self.state.lessons.append(self._last_error)
                self.state.consecutive_failures += 1
                self.state.status = ("failed" if self.state.consecutive_failures >= self.max_consecutive_failures
                                     else "paused")
                break

            if not isinstance(action_obj, dict):
                action_obj = {"action": "raw", "payload": action_obj}
            action = str(action_obj.get("action", "step"))
            payload = action_obj.get("payload")
            if action_obj.get("plan") is not None:
                self.state.plan = [str(x) for x in action_obj.get("plan") or []]
            planned_tokens = int(action_obj.get("tokens", 0) or 0)

            result: Dict[str, Any]
            try:
                raw_result = self.executor(action, payload, state_dict)
                if isinstance(raw_result, dict):
                    result = raw_result
                else:
                    result = {"ok": True, "output": raw_result}
            except Exception as exc:
                result = {"ok": False, "output": None,
                          "error": f"{type(exc).__name__}: {exc}"}
            ok = bool(result.get("ok", True))
            obs = result.get("output", result.get("error"))
            tokens = planned_tokens + int(result.get("tokens", 0) or 0)

            step = PersistentStep(
                index=self.state.step_count,
                action=action,
                payload=payload,
                observation=obs,
                ok=ok,
                tokens_used=tokens,
            )

            passed = ok
            done = bool(action_obj.get("finish", False))
            note = ""
            if ok and self.verifier is not None:
                try:
                    verify = self.verifier(state_dict, step.to_dict(), result)
                except Exception as exc:
                    verify = {"passed": False, "reason": f"verifier: {type(exc).__name__}: {exc}"}
                if isinstance(verify, dict):
                    passed = bool(verify.get("passed", True))
                    done = bool(done or verify.get("done", False))
                    note = str(verify.get("reason", ""))
                else:
                    passed = bool(verify)
            step.verified = bool(passed)
            step.verifier_note = note
            self.state.steps.append(step)
            self.state.step_count += 1
            self.state.tokens_used += tokens
            self.state.updated_at = time.time()

            # 记录工件/上下文/长期记忆
            arts = result.get("artifacts") if isinstance(result, dict) else None
            if arts is not None:
                if isinstance(arts, (list, tuple)):
                    for a in arts:
                        self._record_artifact(a)
                else:
                    self._record_artifact(arts)
            self.context.add(
                f"[step {step.index}] action={action} ok={ok} verified={passed} "
                f"note={note} observation={str(obs)[:500]}",
                kind="tool" if action not in ("answer", "finish") else "message",
            )

            if not passed:
                self.state.consecutive_failures += 1
                lesson = f"step {step.index} failed/verification: {note or result.get('error') or obs}"
                self.state.lessons.append(lesson)
                self.context.add(f"反思：{lesson}", kind="message")
                self._remember(lesson, kind="experience",
                               metadata={"step": step.index, "failed": True})
                if self.state.consecutive_failures >= self.max_consecutive_failures:
                    self.state.status = "failed"
                else:
                    self.state.status = "paused" if self.state.step_count >= step_limit else "running"
            else:
                self.state.consecutive_failures = 0
                if done:
                    self.state.status = "done"
                elif self.state.step_count >= step_limit:
                    self.state.status = "paused"
                elif self.state.tokens_used >= token_limit:
                    self.state.status = "paused"
                self._remember(
                    f"step {step.index}: {action} -> {str(obs)[:300]}",
                    kind="fact",
                    metadata={"step": step.index, "verified": True},
                )
            if self.save_every_step and self.checkpoint_path is not None:
                self.save()
            if self.state.status != "running":
                break

        if self.checkpoint_path is not None:
            self.save()
        return self.summary()

    def summary(self) -> Dict[str, Any]:
        return {
            "task_id": self.state.task_id,
            "goal": self.state.goal,
            "status": self.state.status,
            "step_count": self.state.step_count,
            "max_steps": self.state.max_steps,
            "tokens_used": self.state.tokens_used,
            "token_budget": self.state.token_budget,
            "thinking_level": self.state.thinking_level,
            "plan": list(self.state.plan),
            "artifacts": list(self.state.artifacts),
            "lessons": list(self.state.lessons),
            "steps": [s.to_dict() for s in self.state.steps],
            "last_error": self._last_error,
        }
