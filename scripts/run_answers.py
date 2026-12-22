"""Stage 5: retrieve (hybrid candidates, top K chunks) and generate cited answers; resumable, writes runs/answers_<run>.jsonl.

  export ANTHROPIC_API_KEY=...        # in the shell only
  uv run python scripts/run_answers.py --run dev_v1 --limit 5      # smoke test first
  uv run python scripts/run_answers.py --run dev_v1                # all dev questions (finished ones are skipped)
Dev questions without gold documents (info not found, high level) are included. The test split needs --allow-test.
"""
import faulthandler

faulthandler.enable()

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import faiss  # noqa: E402,F401

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from ragcite.answer import ABSTAIN_TEXT, DEFAULT_MODEL, generate  # noqa: E402
from ragcite.data import load_questions  # noqa: E402
from ragcite.index import QUERY_PREFIX  # noqa: E402
from ragcite.retrieval import Retriever  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--size", type=int, default=100)
ap.add_argument("--split", choices=["dev", "test"], default="dev")
ap.add_argument("--allow-test", action="store_true")
ap.add_argument("--k", type=int, default=5, help="chunks given to the model")
ap.add_argument("--depth", type=int, default=200, help="chunks per retriever list before fusion (the first dev runs used --depth equal to K by mistake)")
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--model", default=DEFAULT_MODEL)
ap.add_argument("--prompt", default="answer_v1.txt", help="file in prompts/")
ap.add_argument("--abstain-text", action="store_true", help="show a fixed sentence when the system abstains (stored in the field shown)")
ap.add_argument("--questions", default="data/raw/data/questions/test.parquet")
args = ap.parse_args()
if args.split == "test" and not args.allow_test:
    sys.exit("The test split is run once, at the end. Add --allow-test if this is that run.")
if not os.environ.get("ANTHROPIC_API_KEY"):
    sys.exit("ANTHROPIC_API_KEY is not set. Set it in this shell: export ANTHROPIC_API_KEY=...")

out = Path("runs") / f"answers_{args.run}.jsonl"
out.parent.mkdir(exist_ok=True)
prev = [json.loads(l) for l in out.open()] if out.exists() else []
good = [r for r in prev if not r.get("error")]
if len(good) != len(prev):      # rows that ended in an API error are redone, not skipped
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in good))
    print(f"{len(prev) - len(good)} earlier rows with errors removed; they will be generated again")
done = {r["question_id"] for r in good}

split_ids = set(json.load(open("data/split.json"))[args.split])
qs = [q for q in load_questions(args.questions) if q["question_id"] in split_ids and q["question_id"] not in done]
if args.limit:
    qs = qs[: args.limit]
print(f"{len(qs)} questions to answer ({len(done)} already done), K={args.k}, window {args.size}", flush=True)
if not qs:
    sys.exit(0)

from sentence_transformers import SentenceTransformer  # noqa: E402
import torch  # noqa: E402

model = SentenceTransformer("BAAI/bge-small-en-v1.5", device="mps" if torch.backends.mps.is_available() else "cpu")
enc = lambda texts: model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)  # noqa: E731
r = Retriever(f"data/index/w{args.size}", enc, 512, exact=False, query_prefix=QUERY_PREFIX, candidates=50)
r.embed_query("warm up")

jobs = []
for q in qs:
    ids, _ = r.run("hybrid_cand", q["question"], args.depth)
    ids = ids[: args.k]
    texts = r.texts(ids)
    labels = {f"S{i + 1}": c for i, c in enumerate(ids)}
    jobs.append((q, {k: texts[c] for k, c in labels.items()}, {k: r.docs([c])[0] for k, c in labels.items()}))
print("retrieval done; generating ...", flush=True)

import anthropic  # noqa: E402

client = anthropic.Anthropic()
lock = threading.Lock()
abort = threading.Event()
fh = out.open("a")


def work(job):
    q, passages, docs = job
    if abort.is_set():
        return
    t_gen = time.perf_counter()
    o = generate(q["question"], passages, client, model=args.model, docs=docs, prompt=args.prompt)
    if o.error and ("credit balance" in o.error or "authentication" in o.error.lower() or "invalid x-api-key" in o.error.lower()):
        if not abort.is_set():
            print(f"STOP: {o.error[:200]}", flush=True)
        abort.set()
        return
    row = {"question_id": q["question_id"], "type": q["question_type"], "question": q["question"], "passages": passages, "docs": docs,
           "error": o.error, "usage": o.usage, "attempts": o.attempts, "raw_claims": o.raw_claims,
           "n_dropped": sum(1 for i in o.dropped if i >= 0), "supported": o.supported,
           "answered": bool(o.answer and o.answer.answered), "answer": o.answer.answer if o.answer else "", "gen_seconds": round(time.perf_counter() - t_gen, 2), "prompt": args.prompt, "k": args.k, "depth": args.depth,
           "claims": [c.model_dump() for c in o.answer.claims] if o.answer else []}
    if args.abstain_text:
        row["shown"] = row["answer"] if row["answered"] else ABSTAIN_TEXT
    with lock:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()
        print(f"  {q['question_id']} {q['question_type']:<24} answered={row['answered']} claims={len(row['claims'])} "
              f"dropped={row['n_dropped']} attempts={o.attempts} {o.error or ''}", flush=True)


with ThreadPoolExecutor(args.workers) as ex:
    list(ex.map(work, jobs))
print(f"wrote {out}")
