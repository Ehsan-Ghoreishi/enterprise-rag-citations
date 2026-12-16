"""Stage 3: retrieval metrics (document level) for BM25, dense (HNSW), dense exact and hybrid on one window size.

  uv run python scripts/eval_retrieval.py --size 100 --split dev
Each method retrieves the top 200 chunks; chunks are mapped to documents (rank order, first appearance); Recall@k and
Precision@5 are averaged over the questions that have gold documents. The test split needs --allow-test (run it once, at the end).
"""
import faulthandler

faulthandler.enable()          # a hard crash (segfault) prints where it happened instead of dying silently

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")   # one query at a time: no parallelism to gain, no thread contention in latency numbers
# (set through the environment: calling faiss.omp_set_num_threads here initializes libomp and torch then aborts with OMP Error #15)

import argparse
import json
import statistics
import sys
from pathlib import Path

import faiss  # noqa: E402,F401  imported first, same order as build_index.py (two OpenMP runtimes are loaded: faiss, then torch)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from ragcite.data import base_id, load_questions  # noqa: E402
from ragcite.index import QUERY_PREFIX  # noqa: E402
from ragcite.metrics import bootstrap_ci, dedupe_docs, paired_diff_ci, per_question_recall, summarize  # noqa: E402
from ragcite.retrieval import Retriever  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--size", type=int, required=True)
ap.add_argument("--split", choices=["dev", "test"], default="dev")
ap.add_argument("--allow-test", action="store_true")
ap.add_argument("--methods", default="bm25,dense,dense_exact,hybrid")
ap.add_argument("--n-chunks", type=int, default=200, help="chunks retrieved per method")
ap.add_argument("--ef-search", type=int, default=64)
ap.add_argument("--model", default="BAAI/bge-small-en-v1.5")
ap.add_argument("--reranker", default="BAAI/bge-reranker-base", help="cross-encoder used by the rerank method")
ap.add_argument("--candidates", type=int, default=50, help="hybrid candidates passed to the reranker")
ap.add_argument("--query-prefix", choices=["bge", "none"], default="bge", help="retrieval instruction in front of the question (ablation)")
ap.add_argument("--questions", default="data/raw/data/questions/test.parquet")
ap.add_argument("--run", default=None, help="name of the output file in runs/")
args = ap.parse_args()
if args.split == "test" and not args.allow_test:
    sys.exit("The test split is run once, at the end. Add --allow-test if this is that run.")

from sentence_transformers import SentenceTransformer  # noqa: E402
import torch  # noqa: E402

model = SentenceTransformer(args.model, device="mps" if torch.backends.mps.is_available() else "cpu")
enc = lambda texts: model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)  # noqa: E731
score = None
if "rerank" in args.methods:
    from sentence_transformers import CrossEncoder  # noqa: E402
    ce = CrossEncoder(args.reranker, max_length=512, device="mps" if torch.backends.mps.is_available() else "cpu")
    score = lambda pairs: [float(x) for x in ce.predict(pairs, batch_size=16, show_progress_bar=False)]  # noqa: E731
r = Retriever(f"data/index/w{args.size}", enc, args.ef_search, exact="dense_exact" in args.methods,
              query_prefix=QUERY_PREFIX if args.query_prefix == "bge" else "", candidates=args.candidates, score=score)
r.embed_query("warm up")
if score:
    score([("warm up", "warm up")])

split_ids = set(json.load(open("data/split.json"))[args.split])
qs = [q for q in load_questions(args.questions) if q["question_id"] in split_ids and q["expected_doc_ids"]]
print(f"{len(qs)} {args.split} questions with gold documents, window {args.size} words")
methods = args.methods.split(",")
results, timings, saved, perq = {}, {}, {}, {}
for m in methods:
    print(f"running {m} ...", flush=True)
    per, tm = [], {}
    saved[m] = {}
    for q in qs:
        ids, t = r.run(m, q["question"], args.n_chunks)
        docs = dedupe_docs(r.docs(ids))
        per.append({"type": q["question_type"], "docs": docs, "gold": sorted({base_id(d) for d in q["expected_doc_ids"]})})
        saved[m][q["question_id"]] = {"chunks": ids[:50], "docs": docs[:50]}
        for k, v in t.items():
            tm.setdefault(k, []).append(v)
    results[m] = summarize(per)
    perq[m] = per
    timings[m] = {k: {"p50_ms": statistics.median(v), "mean_ms": statistics.fmean(v)} for k, v in tm.items()}

ks = ["recall@5", "recall@10", "recall@20", "recall@50", "precision@5"]
print(f"\n{'method':<12}" + "".join(f"{k:>12}" for k in ks))
for m in methods:
    print(f"{m:<12}" + "".join(f"{results[m]['ALL'][k]:>12.3f}" for k in ks))
if "dense" in methods and "dense_exact" in methods:
    a = [len(set(saved['dense'][q]['chunks']) & set(saved['dense_exact'][q]['chunks'])) / max(1, len(saved['dense_exact'][q]['chunks']))
         for q in saved["dense"]]
    print(f"\nHNSW (M=32, efSearch={args.ef_search}) vs exact: overlap of the top 50 chunks = {statistics.fmean(a):.3f}")
print("\nRecall@20 with 95% bootstrap interval over questions, and paired difference to the first method:")
base = per_question_recall(perq[methods[0]], 20)
for m in methods:
    mean, lo, hi = bootstrap_ci(per_question_recall(perq[m], 20))
    line = f"  {m:<12} {mean:.3f}  [{lo:.3f}, {hi:.3f}]"
    if m != methods[0]:
        d, dlo, dhi = paired_diff_ci(per_question_recall(perq[m], 20), base)
        line += f"   minus {methods[0]}: {d:+.3f}  [{dlo:+.3f}, {dhi:+.3f}]"
    print(line)
print("\nRecall@20 by question type:")
types = sorted(results[methods[0]], key=lambda t: (t != "ALL", t))
print(f"{'type':<28}{'n':>4}" + "".join(f"{m:>13}" for m in methods))
for t in types:
    print(f"{t:<28}{results[methods[0]][t]['n']:>4}" + "".join(f"{results[m][t]['recall@20']:>13.3f}" for m in methods))
print("\nlatency per query (ms, p50): " + "; ".join(f"{m}: " + ", ".join(f"{k} {v['p50_ms']:.1f}" for k, v in timings[m].items()) for m in methods))
Path("runs").mkdir(exist_ok=True)
out = Path("runs") / f"{args.run or f'retrieval_w{args.size}_{args.split}'}.json"
out.write_text(json.dumps({"args": vars(args), "results": results, "timings": timings, "rankings": saved}, indent=1))
print(f"\nwrote {out}")
