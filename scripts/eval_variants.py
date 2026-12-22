"""Stage 6: retrieval depth and BM25 term pruning, measured on the context the generator really sees (top K chunks).

  uv run python scripts/eval_variants.py --size 100 --k 10
For every dev question with gold documents: Recall of gold documents inside the top-K fused chunks (K=10 is what the answer step uses),
and the BM25 time per query. Variants (registered in docs/07-latency-plan.md):
  full_d200   BM25 and dense lists 200 deep, full OR query (what docs/02 evaluated)
  full_d10    lists only K deep (what scripts/run_answers.py did in the first dev runs)
  prune5_d200 / prune1_d200   terms that occur in more than 5% / 1% of all chunks are dropped from the BM25 query
"""
import faulthandler

faulthandler.enable()

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import faiss  # noqa: E402,F401

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from ragcite.data import base_id, load_questions  # noqa: E402
from ragcite.index import QUERY_PREFIX, bm25_search, pruned_query, rrf  # noqa: E402
from ragcite.metrics import bootstrap_ci, dedupe_docs, paired_diff_ci  # noqa: E402
from ragcite.retrieval import Retriever  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--size", type=int, default=100)
ap.add_argument("--k", type=int, default=10)
ap.add_argument("--split", choices=["dev"], default="dev")
ap.add_argument("--questions", default="data/raw/data/questions/test.parquet")
ap.add_argument("--run", default="variants")
args = ap.parse_args()

from sentence_transformers import SentenceTransformer  # noqa: E402
import torch  # noqa: E402

model = SentenceTransformer("BAAI/bge-small-en-v1.5", device="mps" if torch.backends.mps.is_available() else "cpu")
enc = lambda texts: model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)  # noqa: E731
r = Retriever(f"data/index/w{args.size}", enc, 512, exact=False, query_prefix=QUERY_PREFIX, candidates=50)
r.embed_query("warm up")
n_chunks = len(r.base_ids)
split_ids = set(json.load(open("data/split.json"))[args.split])
qs = [q for q in load_questions(args.questions) if q["question_id"] in split_ids and q["expected_doc_ids"]]
print(f"{len(qs)} dev questions with gold, {n_chunks:,} chunks, K={args.k}", flush=True)

VARIANTS = {"full_d200": (None, 200), "full_d10": (None, args.k), "prune5_d200": (0.05, 200), "prune1_d200": (0.01, 200)}
cache: dict[str, int] = {}
for q in qs:                       # df of every term once, outside the timing (in production this is a cache that fills up)
    pruned_query(r.con, q["question"], n_chunks, 0.05, cache)

rec = {v: [] for v in VARIANTS}
tim = {v: [] for v in VARIANTS}
for q in qs:
    gold = {base_id(d) for d in q["expected_doc_ids"]}
    qv = r.embed_query(q["question"])
    dense = {200: r.dense(qv, 200), args.k: r.dense(qv, args.k)}
    for name, (frac, depth) in VARIANTS.items():
        t0 = time.perf_counter()
        query = None if frac is None else pruned_query(r.con, q["question"], n_chunks, frac, cache)
        b = bm25_search(r.con, q["question"], depth, query=query)
        tim[name].append((time.perf_counter() - t0) * 1000)
        top = rrf([dense[depth], b], k=60, top=args.k)
        docs = set(dedupe_docs(r.docs(top)))
        rec[name].append(len(gold & docs) / len(gold))

print(f"\nRecall of gold documents inside the top {args.k} chunks, 95% bootstrap interval, paired difference to full_d200:")
print(f"{'variant':<14}{'recall':>8}   {'interval':<18}{'diff to full_d200':<30}{'BM25 ms p50':>12}{'p95':>8}{'p99':>8}")
for name in VARIANTS:
    m, lo, hi = bootstrap_ci(rec[name])
    d = ""
    if name != "full_d200":
        dm, dlo, dhi = paired_diff_ci(rec[name], rec["full_d200"])
        d = f"{dm:+.3f} [{dlo:+.3f}, {dhi:+.3f}]"
    t = sorted(tim[name])
    pct = lambda p: t[min(len(t) - 1, int(p * len(t)))]  # noqa: E731
    print(f"{name:<14}{m:>8.3f}   [{lo:.3f}, {hi:.3f}]  {d:<30}{statistics.median(t):>12.1f}{pct(0.95):>8.1f}{pct(0.99):>8.1f}")
Path("runs").mkdir(exist_ok=True)
Path("runs", f"{args.run}.json").write_text(json.dumps({"args": vars(args), "recall": rec, "bm25_ms": tim}))
