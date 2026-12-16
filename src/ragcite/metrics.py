"""Retrieval metrics at document level."""
from __future__ import annotations

import random
from collections import defaultdict


def dedupe_docs(ranked_base_ids: list[str]) -> list[str]:
    """Chunk hits -> documents in rank order of first appearance."""
    seen, out = set(), []
    for d in ranked_base_ids:
        if d not in seen:
            seen.add(d)
            out.append(d)
    return out


def recall_at_k(docs: list[str], gold: set[str], k: int) -> float:
    return len(set(docs[:k]) & gold) / len(gold)


def precision_at_k(docs: list[str], gold: set[str], k: int) -> float:
    top = docs[:k]
    return len(set(top) & gold) / k if top else 0.0


def summarize(per_question: list[dict], ks=(5, 10, 20, 50)) -> dict:
    """per_question: [{type, docs, gold}] -> mean Recall@k, Precision@5 and counts, overall and by question type."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for q in per_question:
        groups["ALL"].append(q)
        groups[q["type"]].append(q)
    out = {}
    for name, qs in groups.items():
        row = {"n": len(qs)}
        for k in ks:
            row[f"recall@{k}"] = sum(recall_at_k(q["docs"], set(q["gold"]), k) for q in qs) / len(qs)
        row["precision@5"] = sum(precision_at_k(q["docs"], set(q["gold"]), 5) for q in qs) / len(qs)
        out[name] = row
    return out


def bootstrap_ci(values: list[float], n_boot: int = 2000, seed: int = 42, alpha: float = 0.05) -> tuple[float, float, float]:
    """Mean and percentile bootstrap interval over questions."""
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return sum(values) / n, means[int(n_boot * alpha / 2)], means[int(n_boot * (1 - alpha / 2)) - 1]


def paired_diff_ci(a: list[float], b: list[float], n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    """Mean of (a - b) per question with a bootstrap interval; if the interval contains 0 the difference is not established."""
    return bootstrap_ci([x - y for x, y in zip(a, b)], n_boot, seed)


def per_question_recall(per_question: list[dict], k: int) -> list[float]:
    return [recall_at_k(q["docs"], set(q["gold"]), k) for q in per_question]
