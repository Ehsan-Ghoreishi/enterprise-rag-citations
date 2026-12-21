"""LLM judge with a fixed rubric: correct (binary) x completeness (fraction of reference facts present)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError

PROMPT = Path(__file__).resolve().parents[2] / "prompts" / "judge_v1.txt"
DEFAULT_MODEL = "claude-sonnet-5-5"


class Verdict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    correct: bool
    facts_present: list[bool]
    reasoning: str


def facts_list(v) -> list[str]:
    """answer_facts may arrive as a list, a JSON string or a newline-separated string."""
    if v is None:
        return []
    if isinstance(v, str):
        try:
            v = json.loads(v)
        except json.JSONDecodeError:
            v = [x.strip("-• \t") for x in v.splitlines()]
    if isinstance(v, dict):
        v = list(v.values())
    return [str(x).strip() for x in v if str(x).strip()]


def completeness(v: Verdict, n_facts: int) -> float:
    if n_facts == 0:
        return 1.0 if v.correct else 0.0
    present = list(v.facts_present)[:n_facts] + [False] * max(0, n_facts - len(v.facts_present))
    return sum(present) / n_facts


def score(v: Verdict, n_facts: int) -> float:
    return float(v.correct) * completeness(v, n_facts)


@dataclass
class Judged:
    verdict: Verdict | None = None
    error: str | None = None
    usage: dict = field(default_factory=dict)


def judge(question: str, gold_answer: str, facts: list[str], candidate: str, client, model: str = DEFAULT_MODEL,
          retries: int = 1) -> Judged:
    from anthropic import transform_schema

    fl = "\n".join(f"{i + 1}. {f}" for i, f in enumerate(facts)) or "(none)"
    content = (f"Question:\n{question}\n\nReference answer:\n{gold_answer}\n\nReference facts ({len(facts)}):\n{fl}\n\n"
               f"Candidate answer:\n{candidate or '(empty: the system declined to answer)'}")
    messages = [{"role": "user", "content": content}]
    schema = transform_schema(Verdict)
    usage = {"input_tokens": 0, "output_tokens": 0}
    for attempt in range(1, retries + 2):
        try:
            resp = client.messages.create(model=model, max_tokens=4000, system=PROMPT.read_text(),
                                          output_config={"effort": "medium", "format": {"type": "json_schema", "schema": schema}},
                                          messages=messages)
        except Exception as e:
            return Judged(error=f"api:{type(e).__name__}:{e}", usage=usage)
        usage["input_tokens"] += resp.usage.input_tokens
        usage["output_tokens"] += resp.usage.output_tokens
        block = next((b for b in resp.content if getattr(b, "type", "") == "text"), None)
        if block is None or getattr(resp, "stop_reason", None) in ("refusal", "max_tokens"):
            return Judged(error=f"stop:{getattr(resp, 'stop_reason', None)}", usage=usage)
        try:
            v = Verdict.model_validate(json.loads(block.text))
        except (json.JSONDecodeError, ValidationError) as e:
            if attempt > retries:
                return Judged(error=f"invalid:{str(e)[:300]}", usage=usage)
            messages = messages + [{"role": "assistant", "content": block.text},
                                   {"role": "user", "content": f"Invalid JSON: {str(e)[:500]}\nReturn the corrected JSON."}]
            continue
        if len(v.facts_present) != len(facts) and attempt <= retries:
            messages = messages + [{"role": "assistant", "content": block.text},
                                   {"role": "user", "content": f"facts_present must have exactly {len(facts)} entries; it has {len(v.facts_present)}. Return the corrected JSON."}]
            continue
        return Judged(verdict=v, usage=usage)
    raise AssertionError("unreachable")
