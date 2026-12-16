"""Stage 1: questions, the document subset and the dev/test split for EnterpriseRAG-Bench.

Schema (from the dataset card): questions have question_id, question_type, source_types, question, expected_doc_ids,
gold_answer, answer_facts; documents have doc_id, source_type, title, content.
"""
from __future__ import annotations

import random
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


def load_questions(path: str | Path) -> list[dict]:
    return pq.read_table(path).to_pylist()


def gold_ids(questions: list[dict]) -> set[str]:
    return {d for q in questions for d in (q.get("expected_doc_ids") or [])}


def doc_index(docs_path: str | Path) -> tuple[list[str], list[str]]:
    """Read only doc_id and source_type (column projection keeps memory small for a 1.4 GB file)."""
    t = pq.read_table(docs_path, columns=["doc_id", "source_type"])
    return t.column("doc_id").to_pylist(), t.column("source_type").to_pylist()


def _largest_remainder(total: int, weights: dict[str, int]) -> dict[str, int]:
    """Split `total` over keys proportionally to weights, integers that sum to total (never above the weight)."""
    s = sum(weights.values())
    if s == 0 or total <= 0:
        return {k: 0 for k in weights}
    total = min(total, s)
    raw = {k: total * w / s for k, w in weights.items()}
    out = {k: min(int(v), weights[k]) for k, v in raw.items()}
    left = total - sum(out.values())
    for k in sorted(raw, key=lambda k: (raw[k] - int(raw[k]), k), reverse=True):
        if left <= 0:
            break
        if out[k] < weights[k]:
            out[k] += 1
            left -= 1
    return out


def pick_subset(ids: list[str], sources: list[str], gold: set[str], n_docs: int, seed: int = 42) -> tuple[set[str], dict]:
    """All gold documents plus randomly sampled distractors, stratified by source type in proportion to the full corpus.
    Random (not BM25-selected) distractors on purpose: hard negatives chosen with one retriever would bias the comparison."""
    present_gold = gold & set(ids)
    by_source: dict[str, list[str]] = defaultdict(list)
    seen: set[str] = set()
    for i, s in zip(ids, sources):
        if i not in present_gold and i not in seen:     # duplicate doc_ids would make rng.sample pick one id twice
            seen.add(i)
            by_source[s].append(i)
    quota = _largest_remainder(n_docs - len(present_gold), {s: len(v) for s, v in by_source.items()})
    rng = random.Random(seed)
    keep = set(present_gold)
    for s in sorted(by_source):
        pool = sorted(by_source[s])
        keep.update(rng.sample(pool, quota[s]))
    info = {"gold_in_corpus": len(present_gold), "gold_missing": sorted(gold - present_gold),
            "distractors_per_source": quota, "corpus_rows": len(ids), "corpus_unique_ids": len(set(ids)), "subset_docs": len(keep)}
    return keep, info


def write_subset(docs_path: str | Path, keep: set[str], out_path: str | Path, batch_size: int = 5000) -> dict:
    """Stream the big parquet file in batches and write only the kept documents, one row per doc_id.
    Returns counts, including repeated doc_ids in the source (identical content or conflicting content)."""
    pf = pq.ParquetFile(docs_path)
    keep_arr = pa.array(sorted(keep))
    seen: dict[str, int] = {}
    stats = {"written": 0, "identical_duplicates": 0, "conflicting_duplicates": 0, "conflicting_ids": []}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with pq.ParquetWriter(out_path, pf.schema_arrow) as w:
        for batch in pf.iter_batches(batch_size=batch_size):
            tbl = pa.Table.from_batches([batch])
            sub = tbl.filter(pc.is_in(tbl.column("doc_id"), value_set=keep_arr))
            if not sub.num_rows:
                continue
            ids = sub.column("doc_id").to_pylist()
            contents = sub.column("content").to_pylist()
            take = []
            for k, (i, c) in enumerate(zip(ids, contents)):
                h = hash(c)
                if i in seen:
                    if seen[i] == h:
                        stats["identical_duplicates"] += 1
                    else:
                        stats["conflicting_duplicates"] += 1
                        stats["conflicting_ids"].append(i)
                    continue
                seen[i] = h
                take.append(k)
            if take:
                w.write_table(sub.take(take))
                stats["written"] += len(take)
    return stats


def length_stats(path: str | Path) -> dict:
    """Characters per document by source type: needed to choose chunk sizes."""
    t = pq.read_table(path, columns=["source_type", "content"])
    lens = pc.utf8_length(t.column("content")).to_pylist()
    by: dict[str, list[int]] = defaultdict(list)
    for s, n in zip(t.column("source_type").to_pylist(), lens):
        by[s].append(n)
    out = {}
    for s, v in sorted(by.items()):
        v.sort()
        out[s] = {"docs": len(v), "median_chars": v[len(v) // 2], "p90_chars": v[int(len(v) * 0.9)], "max_chars": v[-1]}
    return out


def make_split(questions: list[dict], n_dev: int, seed: int = 42) -> dict[str, list[str]]:
    """Dev/test split of question ids, stratified by question_type (same proportions in both parts)."""
    by_type: dict[str, list[str]] = defaultdict(list)
    for q in questions:
        by_type[q["question_type"]].append(q["question_id"])
    quota = _largest_remainder(n_dev, {t: len(v) for t, v in by_type.items()})
    rng = random.Random(seed)
    dev: list[str] = []
    test: list[str] = []
    for t in sorted(by_type):
        ids = sorted(by_type[t])
        rng.shuffle(ids)
        dev += ids[: quota[t]]
        test += ids[quota[t]:]
    return {"dev": sorted(dev), "test": sorted(test)}


def no_gold_by_type(questions: list[dict]) -> dict[str, int]:
    return dict(Counter(q["question_type"] for q in questions if not q["expected_doc_ids"]))


def type_counts(questions: list[dict], ids: list[str]) -> dict[str, int]:
    want = set(ids)
    return dict(Counter(q["question_type"] for q in questions if q["question_id"] in want))
