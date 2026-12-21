"""Answer generation with forced, code-verified citations."""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError

PROMPT_DIR = Path(__file__).resolve().parents[2] / "prompts"
PROMPT = PROMPT_DIR / "answer_v1.txt"   # default; scripts can pass another file name
ABSTAIN_TEXT = "The retrieved documents do not contain enough information to answer this question."
DEFAULT_MODEL = "claude-sonnet-5-5"


class Claim(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str
    source: str   # "S1", "S2", ...
    quote: str


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    answered: bool
    answer: str
    claims: list[Claim]


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    return re.sub(r"\s+", " ", s).strip().casefold()


def quote_in(quote: str, passage_norm: str) -> bool:
    """True if every fragment of the quote (split on '...' or an ellipsis) occurs in order in the passage."""
    pos, seen = 0, False
    for frag in re.split(r"\.{3,}|\u2026", quote):
        frag = norm(frag)
        if not frag:
            continue
        i = passage_norm.find(frag, pos)
        if i < 0:
            return False
        pos, seen = i + len(frag), True
    return seen


def check_claims(ans: Answer, passages: dict[str, str]) -> dict[int, str]:
    """{claim index: reason} for claims whose source label or quote is invalid."""
    pn = {k: norm(v) for k, v in passages.items()}
    bad = {}
    for i, c in enumerate(ans.claims):
        if c.source not in pn:
            bad[i] = f"unknown source {c.source!r}"
        elif not quote_in(c.quote, pn[c.source]):
            bad[i] = f"quote not found verbatim in {c.source}"
    return bad


def build_messages(question: str, passages: dict[str, str], docs: dict[str, str] | None = None) -> list[dict]:
    """Passages are shown as <passage id="S1" doc="..."> (the doc id is context only; quotes are checked against the text)."""
    parts = []
    for k, t in passages.items():
        d = f" doc=\"{docs[k]}\"" if docs and k in docs else ""
        parts.append(f"<passage id=\"{k}\"{d}>\n{t}\n</passage>")
    return [{"role": "user", "content": "\n\n".join(parts) + f"\n\nQuestion: {question}"}]


@dataclass
class Outcome:
    answer: Answer | None = None
    error: str | None = None
    usage: dict = field(default_factory=dict)
    attempts: int = 1
    dropped: dict = field(default_factory=dict)
    supported: bool = False   # answered with >=1 valid claim, or abstained
    raw_claims: int = 0       # claims in the final attempt, before invalid ones were dropped


def generate(question: str, passages: dict[str, str], client, model: str = DEFAULT_MODEL, retries: int = 1,
             docs: dict[str, str] | None = None, prompt: str = "answer_v1.txt") -> Outcome:
    from anthropic import transform_schema

    system = (PROMPT_DIR / prompt).read_text()
    messages = build_messages(question, passages, docs)
    schema = transform_schema(Answer)
    usage = {"input_tokens": 0, "output_tokens": 0}
    for attempt in range(1, retries + 2):
        last = attempt == retries + 1
        try:
            resp = client.messages.create(
                model=model, max_tokens=8000, system=system,
                output_config={"effort": "medium", "format": {"type": "json_schema", "schema": schema}},
                messages=messages)
        except Exception as e:
            return Outcome(error=f"api:{type(e).__name__}:{e}", usage=usage, attempts=attempt)
        usage["input_tokens"] += resp.usage.input_tokens
        usage["output_tokens"] += resp.usage.output_tokens
        if getattr(resp, "stop_reason", None) in ("refusal", "max_tokens"):
            return Outcome(error=f"stop:{resp.stop_reason}", usage=usage, attempts=attempt)
        block = next((b for b in resp.content if getattr(b, "type", "") == "text"), None)
        if block is None:
            return Outcome(error="no_text_block", usage=usage, attempts=attempt)
        try:
            ans = Answer.model_validate(json.loads(block.text))
        except (json.JSONDecodeError, ValidationError) as e:
            if last:
                return Outcome(error=f"invalid:{str(e)[:300]}", usage=usage, attempts=attempt)
            messages = messages + [{"role": "assistant", "content": block.text},
                                   {"role": "user", "content": f"The JSON was invalid: {str(e)[:800]}\nReturn the complete corrected JSON."}]
            continue
        bad = check_claims(ans, passages) if ans.answered else {}
        if ans.answered and not ans.claims:
            bad = {-1: "answered=true without any claim"}
        if bad and not last:
            lines = "\n".join(f"- claim {i + 1}: {why}" for i, why in bad.items() if i >= 0) or "- no claims given"
            messages = messages + [{"role": "assistant", "content": block.text},
                                   {"role": "user", "content": "These claims failed the citation check:\n" + lines +
                                    "\nReturn the complete JSON again. Copy quotes exactly from the cited passage; "
                                    "if the passages do not support the statement, remove it or set answered=false."}]
            continue
        raw = len(ans.claims)
        if bad:
            ans = ans.model_copy(update={"claims": [c for i, c in enumerate(ans.claims) if i not in bad]})
            if not ans.claims:
                ans = Answer(answered=False, answer="", claims=[])
        supported = (not ans.answered) or bool(ans.claims)
        return Outcome(answer=ans, usage=usage, attempts=attempt, dropped=bad, supported=supported, raw_claims=raw)
    raise AssertionError("unreachable")
