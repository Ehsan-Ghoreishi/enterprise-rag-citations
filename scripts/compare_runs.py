"""Paired comparison of two methods inside saved runs at several cutoffs (dev split by default).

  uv run python scripts/compare_runs.py runs/rerank_bge.json hybrid_cand rerank
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ragcite.data import base_id, load_questions  # noqa: E402
from ragcite.metrics import paired_diff_ci, precision_at_k, recall_at_k  # noqa: E402

path, a, b = sys.argv[1:4]
run = json.load(open(path))
qpath = run["args"].get("questions", "data/raw/data/questions/test.parquet")
gold = {q["question_id"]: {base_id(d) for d in q["expected_doc_ids"]} for q in load_questions(qpath) if q["expected_doc_ids"]}
ids = [q for q in run["rankings"][a] if q in gold]
print(f"{len(ids)} questions; {b} minus {a}, 95% bootstrap interval of the paired difference")
for k in (5, 10, 20):
    x = [recall_at_k(run["rankings"][b][q]["docs"], gold[q], k) for q in ids]
    y = [recall_at_k(run["rankings"][a][q]["docs"], gold[q], k) for q in ids]
    d, lo, hi = paired_diff_ci(x, y)
    print(f"  recall@{k:<3} {d:+.3f}  [{lo:+.3f}, {hi:+.3f}]")
x = [precision_at_k(run["rankings"][b][q]["docs"], gold[q], 5) for q in ids]
y = [precision_at_k(run["rankings"][a][q]["docs"], gold[q], 5) for q in ids]
d, lo, hi = paired_diff_ci(x, y)
print(f"  precision@5 {d:+.3f}  [{lo:+.3f}, {hi:+.3f}]")
