"""Stage 5: judge answers (correct x completeness) and print the summary; writes runs/judged_<run>.jsonl.

  uv run python scripts/judge_answers.py --run dev_v1
"""
import argparse
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from ragcite.answer_metrics import cost, summarize_answers  # noqa: E402
from ragcite.data import load_questions  # noqa: E402
from ragcite.judge import DEFAULT_MODEL, completeness, facts_list, judge, score  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--tag", default="", help="suffix for the output file (e.g. a second judging pass)")
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--model", default=DEFAULT_MODEL)
ap.add_argument("--questions", default="data/raw/data/questions/test.parquet")
args = ap.parse_args()
if not os.environ.get("ANTHROPIC_API_KEY"):
    sys.exit("ANTHROPIC_API_KEY is not set. Set it in this shell: export ANTHROPIC_API_KEY=...")

import anthropic  # noqa: E402

gold = {q["question_id"]: q for q in load_questions(args.questions)}
rows = [json.loads(l) for l in open(Path("runs") / f"answers_{args.run}.jsonl")]
first = gold[rows[0]["question_id"]]
print("answer_facts of the first question (check the format):", repr(first["answer_facts"])[:300], "->", facts_list(first["answer_facts"])[:3])
client = anthropic.Anthropic()
lock = threading.Lock()
gen_usage = {"input_tokens": sum(r["usage"].get("input_tokens", 0) for r in rows), "output_tokens": sum(r["usage"].get("output_tokens", 0) for r in rows)}
jusage = {"input_tokens": 0, "output_tokens": 0}


def work(r):
    g = gold[r["question_id"]]
    facts = facts_list(g["answer_facts"])
    r["n_facts"] = len(facts)
    r["judge_error"], r["correct"], r["completeness"], r["score"], r["reasoning"] = None, False, 0.0, 0.0, ""
    if r["error"]:
        return r
    j = judge(r["question"], g["gold_answer"], facts, r["shown"] if "shown" in r else (r["answer"] if r["answered"] else ""), client, model=args.model)
    with lock:
        for k in jusage:
            jusage[k] += j.usage.get(k, 0)
    if j.error:
        r["judge_error"] = j.error
        return r
    r["correct"], r["completeness"], r["score"], r["reasoning"] = j.verdict.correct, completeness(j.verdict, len(facts)), score(j.verdict, len(facts)), j.verdict.reasoning
    return r


with ThreadPoolExecutor(args.workers) as ex:
    judged = list(ex.map(work, rows))
out = Path("runs") / f"judged_{args.run}{args.tag}.jsonl"
out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in judged))
s = summarize_answers(judged)
if not s["n_scored"]:
    sys.exit(f"nothing scored: {s['n_errors']} errors, e.g. {next((r.get('error') or r.get('judge_error') for r in judged if r.get('error') or r.get('judge_error')), '')}")
print(f"\n{s['n']} answers, {s['n_scored']} scored, {s['n_errors']} errors")
if s.get("overall_ci"):
    m, lo, hi = s["overall_ci"]
    print(f"overall = mean(correct x completeness): {m:.3f}  [{lo:.3f}, {hi:.3f}]  (95% bootstrap over questions)")
hdr = f"{'type':<26}{'n':>4}{'overall':>9}{'correct':>9}{'compl.':>8}{'answered':>10}{'cit.valid':>10}{'retried':>9}"
print(hdr)
for name, b in [("ALL", s["all"])] + list(s["by_type"].items()):
    cv = "-" if b["citation_validity"] is None else f"{b['citation_validity']:.3f}"
    print(f"{name:<26}{b['n']:>4}{b['overall']:>9.3f}{b['correct']:>9.3f}{b['completeness']:>8.3f}{b['answered_share']:>10.3f}{cv:>10}{b['retry_share']:>9.3f}")
print(f"\ncost: generation ${cost(gen_usage):.2f}, judge ${cost(jusage):.2f}")
print(f"wrote {out}")
