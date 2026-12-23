"""Stage 5: where do the points go? Classifies every judged answer; optional --show prints cases of one type.

  uv run python scripts/error_analysis.py --run dev_v1
  uv run python scripts/error_analysis.py --run dev_v1 --show project_related --max 4
Prints question text and answers to the terminal only; nothing from the benchmark is written to files.
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from ragcite.data import base_id, load_questions  # noqa: E402
from ragcite.judge import facts_list  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--tag", default="")
ap.add_argument("--show", default=None, help="question type to print in detail")
ap.add_argument("--category", default=None, help="with --show: only this category")
ap.add_argument("--max", type=int, default=4)
ap.add_argument("--questions", default="data/raw/data/questions/test.parquet")
args = ap.parse_args()

gold = {q["question_id"]: q for q in load_questions(args.questions)}
rows = [json.loads(l) for l in open(Path("runs") / f"judged_{args.run}{args.tag}.jsonl")]


def category(r) -> str:
    g = gold[r["question_id"]]
    gdocs = {base_id(d) for d in g["expected_doc_ids"]}
    seen = {base_id(d) for d in r["docs"].values()}
    if not gdocs:
        return "no_gold: abstained" if not r["answered"] else "no_gold: answered"
    hit = bool(gdocs & seen)
    r["_hit"] = hit
    if not r["answered"]:
        return "abstained, gold doc in context" if hit else "abstained, gold doc not in context"
    if not r["correct"]:
        return "wrong, gold doc in context" if hit else "wrong, gold doc not in context"
    return "correct, complete" if r["completeness"] >= 0.999 else "correct, incomplete"


for r in rows:
    r["_cat"] = category(r)
cats = Counter(r["_cat"] for r in rows)
print(f"{len(rows)} answers")
for c, n in sorted(cats.items(), key=lambda x: -x[1]):
    print(f"  {n:>4}  {c}")
by = defaultdict(Counter)
for r in rows:
    by[r["type"]][r["_cat"]] += 1
print("\nby type:")
for t in sorted(by):
    print(f"  {t}: " + "; ".join(f"{c} {n}" for c, n in by[t].most_common()))
gh = [r for r in rows if "_hit" in r]
print(f"\ngold doc among the passages (questions with gold): {sum(r['_hit'] for r in gh)}/{len(gh)}")
print(f"mean score when the gold doc was in the passages: {sum(r['score'] for r in gh if r['_hit']) / max(1, sum(r['_hit'] for r in gh)):.3f}; "
      f"when not: {sum(r['score'] for r in gh if not r['_hit']) / max(1, sum(not r['_hit'] for r in gh)):.3f}")

if args.show:
    shown = 0
    for r in rows:
        if r["type"] != args.show or (args.category and args.category not in r["_cat"]):
            continue
        g = gold[r["question_id"]]
        print(f"\n=== {r['question_id']} [{r['_cat']}] score={r['score']:.2f} n_facts={r['n_facts']}")
        print("Q:", r["question"])
        print("GOLD:", g["gold_answer"][:600])
        for f in facts_list(g["answer_facts"])[:6]:
            print("  fact:", f[:200])
        print("ANSWER:", (r["answer"] or "(abstained)")[:600])
        print("JUDGE:", r["reasoning"][:400])
        print("gold docs:", [base_id(d) for d in g["expected_doc_ids"]], "| passages:", r["docs"])
        shown += 1
        if shown >= args.max:
            break
