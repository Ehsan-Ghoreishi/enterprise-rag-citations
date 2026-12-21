"""Paired comparison of two judged runs (per-question score difference with a bootstrap interval).

  uv run python scripts/compare_answers.py dev_v1 dev_v2          # reads runs/judged_<name>.jsonl
Also reports how often the 'correct' verdict flips, which for the same answers judged twice measures the judge's repeatability.
"""
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from ragcite.answer_metrics import boot  # noqa: E402

a, b = sys.argv[1:3]
load = lambda n: {r["question_id"]: r for r in map(json.loads, open(Path("runs") / f"judged_{n}.jsonl"))}  # noqa: E731
A, B = load(a), load(b)
ids = [q for q in A if q in B and not A[q].get("error") and not B[q].get("error") and not A[q].get("judge_error") and not B[q].get("judge_error")]
print(f"{len(ids)} questions with a valid result in both runs; {b} minus {a}")
for name, sel in [("all", ids), ("without info_not_found", [q for q in ids if A[q]["type"] != "info_not_found"])]:
    d = [B[q]["score"] - A[q]["score"] for q in sel]
    m, lo, hi = boot(d)
    print(f"  {name:<24} n={len(sel):<4} mean {statistics.fmean(B[q]['score'] for q in sel):.3f} vs {statistics.fmean(A[q]['score'] for q in sel):.3f}  "
          f"diff {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  better {sum(x > 0 for x in d)}, worse {sum(x < 0 for x in d)}, equal {sum(x == 0 for x in d)}")
print(f"  'correct' differs in {sum(A[q]['correct'] != B[q]['correct'] for q in ids)} of {len(ids)} questions")
