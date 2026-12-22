"""Stage 6: latency per pipeline stage (retrieval part), p50/p95/p99 over many queries.

  uv run python scripts/profile_latency.py --repeat 2 --run latency_full
  uv run python scripts/profile_latency.py --repeat 2 --prune 0.05 --run latency_prune5
Uses the dev questions only for their text (no labels, no answers). Stages: query embedding, HNSW search, BM25, fusion, fetching the K chunk
texts. Generation is timed separately (field gen_seconds of scripts/run_answers.py rows). Close other programs and keep the Mac awake and idle.
"""
import faulthandler

faulthandler.enable()

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import sys
import time
from pathlib import Path

import faiss  # noqa: E402,F401

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from ragcite.data import load_questions  # noqa: E402
from ragcite.index import QUERY_PREFIX, bm25_search, pruned_query, rrf  # noqa: E402
from ragcite.retrieval import Retriever  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--size", type=int, default=100)
ap.add_argument("--k", type=int, default=10)
ap.add_argument("--depth", type=int, default=200)
ap.add_argument("--repeat", type=int, default=2, help="rounds over the dev questions (round 2 has warm caches; both are reported)")
ap.add_argument("--prune", type=float, default=None, help="BM25 term pruning: drop terms in more than this share of chunks")
ap.add_argument("--tune-sqlite", action="store_true", help="PRAGMA mmap_size and cache_size (quality-neutral)")
ap.add_argument("--questions", default="data/raw/data/questions/test.parquet")
ap.add_argument("--run", default="latency")
args = ap.parse_args()

from sentence_transformers import SentenceTransformer  # noqa: E402
import torch  # noqa: E402

model = SentenceTransformer("BAAI/bge-small-en-v1.5", device="mps" if torch.backends.mps.is_available() else "cpu")
enc = lambda texts: model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)  # noqa: E731
r = Retriever(f"data/index/w{args.size}", enc, 512, exact=False, query_prefix=QUERY_PREFIX, candidates=50)
for w in ("warm up", "latency check of the first query"):
    r.embed_query(w)
if args.tune_sqlite:
    r.con.execute("PRAGMA mmap_size=8589934592")
    r.con.execute("PRAGMA cache_size=-2000000")
n_chunks = len(r.base_ids)
split_ids = set(json.load(open("data/split.json"))["dev"])
texts = [q["question"] for q in load_questions(args.questions) if q["question_id"] in split_ids]
print(f"{len(texts)} questions x {args.repeat} rounds, K={args.k}, depth {args.depth}, pruning {args.prune}", flush=True)

STAGES = ["embed", "dense", "bm25", "fusion", "fetch", "total"]
rounds: list[dict[str, list[float]]] = []
cache: dict[str, int] = {}
for rd in range(args.repeat):
    res = {s: [] for s in STAGES}
    for question in texts:
        t_all = time.perf_counter()
        t0 = time.perf_counter()
        qv = r.embed_query(question)
        res["embed"].append((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter()
        d = r.dense(qv, args.depth)
        res["dense"].append((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter()
        query = None if args.prune is None else pruned_query(r.con, question, n_chunks, args.prune, cache)
        b = bm25_search(r.con, question, args.depth, query=query)
        res["bm25"].append((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter()
        top = rrf([d, b], k=60, top=args.k)
        res["fusion"].append((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter()
        r.texts(top)
        res["fetch"].append((time.perf_counter() - t0) * 1000)
        res["total"].append((time.perf_counter() - t_all) * 1000)
    rounds.append(res)
    print(f"round {rd + 1} done", flush=True)


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))]


def table(name, res):
    print(f"\n{name} ({len(res['total'])} queries), ms")
    print(f"{'stage':<8}{'p50':>9}{'p95':>9}{'p99':>9}{'max':>9}")
    for s in STAGES:
        print(f"{s:<8}{pct(res[s], .5):>9.1f}{pct(res[s], .95):>9.1f}{pct(res[s], .99):>9.1f}{max(res[s]):>9.1f}")


table("round 1 (cold caches)", rounds[0])
if len(rounds) > 1:
    table("last round (warm)", rounds[-1])
    table("all rounds", {s: [x for rd in rounds for x in rd[s]] for s in STAGES})
Path("runs").mkdir(exist_ok=True)
Path("runs", f"{args.run}.json").write_text(json.dumps({"args": vars(args), "rounds": rounds}))
