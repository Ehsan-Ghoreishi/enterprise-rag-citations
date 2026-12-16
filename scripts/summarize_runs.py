"""Turn saved runs (runs/*.json from eval_retrieval.py) into markdown tables for the docs.

  uv run python scripts/summarize_runs.py runs/retrieval_w60_dev.json runs/retrieval_w100_dev.json runs/retrieval_w150_dev.json
Recall@20 intervals are recomputed from the saved top-50 document rankings and the gold documents.
"""
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from ragcite.data import base_id, load_questions  # noqa: E402
from ragcite.metrics import bootstrap_ci, paired_diff_ci, recall_at_k  # noqa: E402

qs = {q["question_id"]: q for q in load_questions("data/raw/data/questions/test.parquet")}
for path in sys.argv[1:]:
    run = json.load(open(path))
    a = run["args"]
    methods = list(run["results"])
    print(f"\n### {Path(path).stem}: window {a['size']} words, {a['split']}, efSearch {a['ef_search']}, query prefix {a.get('query_prefix', 'bge')}, "
          f"{run['results'][methods[0]]['ALL']['n']} questions\n")
    print("| method | R@5 | R@10 | R@20 | R@50 | P@5 | R@20 95% CI | minus " + methods[0] + " (95% CI) |\n|---|---|---|---|---|---|---|---|")
    base = None
    for m in methods:
        r = run["results"][m]["ALL"]
        per = [recall_at_k(v["docs"], {base_id(d) for d in qs[qid]["expected_doc_ids"]}, 20) for qid, v in run["rankings"][m].items()]
        mean, lo, hi = bootstrap_ci(per)
        if base is None:
            base, diff = per, "-"
        else:
            d, dlo, dhi = paired_diff_ci(per, base)
            diff = f"{d:+.3f} [{dlo:+.3f}, {dhi:+.3f}]"
        print(f"| {m} | {r['recall@5']:.3f} | {r['recall@10']:.3f} | {r['recall@20']:.3f} | {r['recall@50']:.3f} | {r['precision@5']:.3f} "
              f"| [{lo:.3f}, {hi:.3f}] | {diff} |")
    if "dense" in run["rankings"] and "dense_exact" in run["rankings"]:
        ov = [len(set(v["chunks"]) & set(run["rankings"]["dense_exact"][q]["chunks"])) / max(1, len(run["rankings"]["dense_exact"][q]["chunks"]))
              for q, v in run["rankings"]["dense"].items()]
        print(f"\nHNSW vs exact, overlap of the top-50 chunks: {statistics.fmean(ov):.3f}")
    print("\np50 latency (ms): " + "; ".join(f"{m}: " + ", ".join(f"{k} {v['p50_ms']:.1f}" for k, v in t.items()) for m, t in run["timings"].items()))
