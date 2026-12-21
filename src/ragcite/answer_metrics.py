"""Aggregate metrics over judged answer rows (one dict per question)."""
from __future__ import annotations

import random
import statistics

# price per million tokens (USD), claude-sonnet-5-5
PRICE_IN, PRICE_OUT = 2.0, 10.0


def cost(usage: dict) -> float:
    return (usage.get("input_tokens", 0) * PRICE_IN + usage.get("output_tokens", 0) * PRICE_OUT) / 1e6


def boot(xs: list[float], n: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    rng = random.Random(seed)
    m = statistics.fmean(xs)
    bs = sorted(statistics.fmean(rng.choices(xs, k=len(xs))) for _ in range(n))
    return m, bs[int(0.025 * n)], bs[int(0.975 * n) - 1]


def summarize_answers(rows: list[dict]) -> dict:
    """rows: type, error, judge_error, score, correct, completeness, answered, supported, raw_claims, n_dropped, attempts."""
    ok = [r for r in rows if not r.get("error") and not r.get("judge_error")]
    out = {"n": len(rows), "n_scored": len(ok), "n_errors": len(rows) - len(ok), "by_type": {}}

    def block(rs: list[dict]) -> dict:
        if not rs:
            return {"n": 0}
        ans = [r for r in rs if r["answered"]]
        raw = sum(r["raw_claims"] for r in rs)
        return {"n": len(rs), "overall": statistics.fmean(r["score"] for r in rs),
                "correct": statistics.fmean(float(r["correct"]) for r in rs),
                "completeness": statistics.fmean(r["completeness"] for r in rs),
                "answered_share": len(ans) / len(rs),
                "citation_validity": (1 - sum(r["n_dropped"] for r in rs) / raw) if raw else None,
                "supported_share": statistics.fmean(float(r["supported"]) for r in rs),
                "retry_share": statistics.fmean(float(r["attempts"] > 1) for r in rs)}

    out["all"] = block(ok)
    if ok:
        out["overall_ci"] = boot([r["score"] for r in ok])
    for t in sorted({r["type"] for r in ok}):
        out["by_type"][t] = block([r for r in ok if r["type"] == t])
    return out
