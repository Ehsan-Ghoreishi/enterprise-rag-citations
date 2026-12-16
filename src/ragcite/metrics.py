"""Retrieval metrics at document level."""
from __future__ import annotations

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
