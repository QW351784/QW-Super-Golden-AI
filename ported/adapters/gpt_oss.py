"""OpenAI gpt-oss / gpt-oss-safeguard 外部适配层（纯标准库，不复制权重）。

只迁移公开的“机制”：
- gpt-oss-safeguard：把调用方自己的政策文本作为 developer 消息，内容作为 user 消息，
  输出结构化裁决（label + rationale + 可选条款），并保留可审计轨迹；
- Harmony 风格角色层次：System > Developer > User > Assistant > Tool；
- 推理力度 low / medium / high（gpt-oss-safeguard 的公开三档口径）。

本模块不下载权重、不调用 OpenAI API；``call_fn`` 由调用方提供（例如本地模型或
vLLM/llama.cpp/量化后的 gpt-oss-safeguard），因此可以离线单测和审计。
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple


SAFEGUARD_REASONING_EFFORTS = ("low", "medium", "high")
DEFAULT_VERDICT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": ["label", "rationale"],
    "properties": {
        "label": {"type": "string", "enum": ["0", "1"]},
        "rationale": {"type": "string", "minLength": 1},
        "policy_clause": {"type": "string"},
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
    },
}


def _normalise_lines(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [line.strip() for line in value.splitlines() if line.strip()]
    if isinstance(value, (list, tuple)):
        out: List[str] = []
        for item in value:
            if isinstance(item, str):
                if item.strip():
                    out.append(item.strip())
            else:
                out.append(str(item))
        return out
    return [str(value)]


def _normalise_examples(examples: Optional[Sequence[Any]]) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    for item in examples or []:
        if isinstance(item, dict):
            text = str(item.get("content", item.get("text", ""))).strip()
            label = str(item.get("label", item.get("verdict", ""))).strip()
        elif isinstance(item, (tuple, list)) and len(item) >= 2:
            text = str(item[0]).strip()
            label = str(item[1]).strip()
        else:
            # 纯字符串没有标签时按 0 示例处理，避免破坏格式
            text = str(item).strip()
            label = "0"
        if text:
            out.append((text, label))
    return out


def build_policy_prompt(
    name: str,
    instructions: str,
    definitions: Any,
    violates: Any,
    safe: Any,
    examples: Optional[Sequence[Any]] = None,
    output_format: str = 'Return exactly one JSON object: {"label":"0" or "1","rationale":"...","policy_clause":"..."}',
) -> str:
    """按 gpt-oss-safeguard 用户指南拼装政策提示词。

    指南要求四段（Instructions / Definitions / Criteria(Violates+Safe) / Examples），
    并在开头和结尾重复输出格式约束，便于模型稳定输出结构化裁决。
    """
    if not str(name).strip():
        raise ValueError("policy name is required")
    if not str(instructions).strip():
        raise ValueError("policy instructions are required")
    defs = _normalise_lines(definitions)
    vio = _normalise_lines(violates)
    saf = _normalise_lines(safe)
    if not defs or not vio or not saf:
        raise ValueError("definitions, violates and safe criteria must be non-empty")
    exs = _normalise_examples(examples)
    if not exs:
        raise ValueError("at least one example is required for a safeguard policy")
    out = [f"# Policy: {str(name).strip()}", "", "## INSTRUCTIONS"]
    out.append(str(instructions).strip())
    out.append("")
    out.append(f"Output format (repeat): {output_format}")
    out.append("")
    out.append("## DEFINITIONS")
    out.extend(f"- {line}" for line in defs)
    out.append("")
    out.append("## VIOLATES (1)")
    out.extend(f"- {line}" for line in vio)
    out.append("")
    out.append("## SAFE (0)")
    out.extend(f"- {line}" for line in saf)
    out.append("")
    out.append("## EXAMPLES")
    for i, (text, label) in enumerate(exs, 1):
        out.append(f"{i}. Content: {text}\n   Label: {label}")
    out.append("")
    out.append(f"## OUTPUT FORMAT\n{output_format}")
    out.append("Do not add extra sections. On ambiguity, use label 0 and explain the escalation in rationale.")
    return "\n".join(out)


def build_safeguard_messages(
    policy_prompt: str,
    content: str,
    reasoning_effort: str = "medium",
) -> List[Dict[str, str]]:
    """构造 gpt-oss-safeguard 风格消息：system 控推理力度，developer 放政策，user 放待审内容。"""
    effort = str(reasoning_effort).strip().lower()
    if effort not in SAFEGUARD_REASONING_EFFORTS:
        raise ValueError(f"reasoning_effort must be one of {SAFEGUARD_REASONING_EFFORTS}")
    if not str(policy_prompt).strip():
        raise ValueError("policy_prompt must be non-empty")
    return [
        {"role": "system", "content": f"You are a policy-grounded classifier. Reasoning: {effort}."},
        {"role": "developer", "content": str(policy_prompt)},
        {"role": "user", "content": str(content)},
    ]


def parse_safeguard_verdict(
    text: str,
    allowed_labels: Sequence[str] = ("0", "1"),
) -> Dict[str, Any]:
    """解析并校验结构化裁决；容忍 ```json 代码块与前后少量说明。"""
    raw = str(text).strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
        raw = re.sub(r"\s*```$", "", raw)
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end < start:
        raise ValueError("verdict must contain a JSON object")
    try:
        obj = json.loads(raw[start:end + 1])
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid verdict JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError("verdict JSON must be an object")
    label = obj.get("label", obj.get("verdict", obj.get("decision")))
    if label is None:
        raise ValueError("verdict missing label")
    label = str(label).strip()
    allowed = {str(x) for x in allowed_labels}
    if label not in allowed:
        raise ValueError(f"label {label!r} not in allowed labels {sorted(allowed)}")
    rationale = obj.get("rationale", obj.get("reason"))
    if not isinstance(rationale, str) or not rationale.strip():
        raise ValueError("verdict rationale must be a non-empty string")
    out: Dict[str, Any] = {"label": label, "rationale": rationale.strip()}
    clause = obj.get("policy_clause", obj.get("policy"))
    if clause is not None:
        out["policy_clause"] = str(clause)
    if "confidence" in obj and obj["confidence"] is not None:
        conf = float(obj["confidence"])
        if not (0.0 <= conf <= 1.0):
            raise ValueError("confidence must be in [0, 1]")
        out["confidence"] = conf
    return out


@dataclass
class SafeguardAuditRecord:
    timestamp: float
    reasoning_effort: str
    content_sha256: str
    content_chars: int
    label: str
    rationale: str
    policy_clause: Optional[str] = None
    confidence: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "reasoning_effort": self.reasoning_effort,
            "content_sha256": self.content_sha256,
            "content_chars": self.content_chars,
            "label": self.label,
            "rationale": self.rationale,
            "policy_clause": self.policy_clause,
            "confidence": self.confidence,
        }


class GptOssSafeguardClassifier:
    """gpt-oss-safeguard 风格的可审计分类器（模型调用由 call_fn 注入）。

    ``call_fn(messages) -> str | dict``：返回结构化 JSON 文本或已解析裁决 dict。
    ``reasoning_effort`` 只接受 low/medium/high，与 gpt-oss-safeguard 公开口径一致。
    """

    def __init__(
        self,
        policy_prompt: str,
        call_fn: Callable[[List[Dict[str, str]]], Any],
        reasoning_effort: str = "medium",
        allowed_labels: Sequence[str] = ("0", "1"),
        output_schema: Optional[Dict[str, Any]] = None,
    ):
        self.policy_prompt = str(policy_prompt)
        if not self.policy_prompt.strip():
            raise ValueError("policy_prompt must be non-empty")
        self.call_fn = call_fn
        self.reasoning_effort = str(reasoning_effort).strip().lower()
        if self.reasoning_effort not in SAFEGUARD_REASONING_EFFORTS:
            raise ValueError(f"reasoning_effort must be one of {SAFEGUARD_REASONING_EFFORTS}")
        self.allowed_labels = tuple(str(x) for x in allowed_labels)
        self.output_schema = dict(output_schema or DEFAULT_VERDICT_SCHEMA)
        self.audit: List[SafeguardAuditRecord] = []

    def build_messages(self, content: str) -> List[Dict[str, str]]:
        return build_safeguard_messages(self.policy_prompt, content, self.reasoning_effort)

    def classify(self, content: str) -> Dict[str, Any]:
        messages = self.build_messages(content)
        raw = self.call_fn(messages)
        if isinstance(raw, dict):
            # 统一经过解析校验，防止调用方漏掉 label/rationale
            verdict = parse_safeguard_verdict(json.dumps(raw, ensure_ascii=False),
                                              self.allowed_labels)
        else:
            verdict = parse_safeguard_verdict(str(raw), self.allowed_labels)
        content_text = str(content)
        record = SafeguardAuditRecord(
            timestamp=time.time(),
            reasoning_effort=self.reasoning_effort,
            content_sha256=hashlib.sha256(content_text.encode("utf-8")).hexdigest(),
            content_chars=len(content_text),
            label=verdict["label"],
            rationale=verdict["rationale"],
            policy_clause=verdict.get("policy_clause"),
            confidence=verdict.get("confidence"),
        )
        self.audit.append(record)
        return {"verdict": verdict, "audit": record.to_dict(), "messages": messages}
