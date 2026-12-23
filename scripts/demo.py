"""Show every step of the pipeline for one question.

  uv run python scripts/demo.py "your question"                 # retrieval only, free
  uv run python scripts/demo.py --answer "your question"        # also asks Claude (needs ANTHROPIC_API_KEY, about 2 cents)
  uv run python scripts/demo.py --list 5                        # example dev questions
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import sys
import textwrap
from pathlib import Path

import faiss  # noqa: E402,F401  (import before torch)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from ragcite.answer import generate, norm, quote_in  # noqa: E402
from ragcite.data import base_id, load_questions  # noqa: E402
from ragcite.index import QUERY_PREFIX, fts_query, rrf  # noqa: E402
from ragcite.retrieval import Retriever  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("question", nargs="?")
ap.add_argument("--answer", action="store_true")
ap.add_argument("--list", type=int, default=0)
ap.add_argument("--questions", default="data/raw/data/questions/test.parquet")
args = ap.parse_args()

dev = set(json.load(open("data/split.json"))["dev"])
questions = [q for q in load_questions(args.questions) if q["question_id"] in dev]
if args.list:
    for q in questions[:: max(1, len(questions) // args.list)][: args.list]:
        print(f"[{q['question_type']}] {q['question']}\n")
    sys.exit(0)
if not args.question:
    sys.exit("give a question, or --list 5")
if args.answer and not os.environ.get("ANTHROPIC_API_KEY"):
    sys.exit("ANTHROPIC_API_KEY is not set")

from sentence_transformers import SentenceTransformer  # noqa: E402
import torch  # noqa: E402

model = SentenceTransformer("BAAI/bge-small-en-v1.5", device="mps" if torch.backends.mps.is_available() else "cpu")
enc = lambda t: model.encode(t, normalize_embeddings=True, show_progress_bar=False)  # noqa: E731
r = Retriever("data/index/w100", enc, 512, exact=False, query_prefix=QUERY_PREFIX)
match = next((q for q in questions if q["question"] == args.question), None)
gold = {base_id(d) for d in match["expected_doc_ids"]} if match else set()


def show(title, ids):
    print(f"\n=== {title}")
    texts = r.texts(ids)
    for n, (i, d) in enumerate(zip(ids, r.docs(ids)), 1):
        mark = " [GOLD]" if d in gold else ""
        print(f"{n:>2}. {d[:16]}{mark}  {textwrap.shorten(texts[i], 110)}")


print("Question:", args.question)
print("\nStep 1. BM25 keyword query:", fts_query(args.question))
bm = r.bm25(args.question, 10)
show("Step 2. BM25 top 10 (exact words)", bm)
vec = r.embed_query(args.question)
print(f"\nStep 3. The question as a vector: {len(vec)} numbers, first five {[round(float(x), 3) for x in vec[:5]]}")
de = r.dense(vec, 10)
show("Step 4. Dense top 10 (meaning, FAISS HNSW)", de)
fused = rrf([de, bm], k=60, top=10)
show("Step 5. Hybrid: rank fusion of both lists, score = sum of 1/(60+rank). These 10 passages go to Claude", fused)
print(f"\nIn both lists: {len(set(bm) & set(de))} chunks")

if args.answer:
    import anthropic

    texts, docs = r.texts(fused), r.docs(fused)
    passages = {f"S{n + 1}": texts[i] for n, i in enumerate(fused)}
    o = generate(args.question, passages, anthropic.Anthropic(), docs={f"S{n + 1}": d for n, d in enumerate(docs)}, prompt="answer_v2.txt")
    if o.error:
        sys.exit(f"error: {o.error}")
    print("\n=== Step 6. Claude's answer")
    print(textwrap.fill(o.answer.answer or "(abstains: not enough information)", 100))
    print("\n=== Step 7. The code checks every quote against its passage")
    for c in o.answer.claims:
        ok = quote_in(c.quote, norm(passages[c.source]))
        print(f"{'OK  ' if ok else 'FAIL'} {c.source}: \"{textwrap.shorten(c.quote, 100)}\"")
    print(f"\nattempts {o.attempts}, dropped claims {sum(1 for i in o.dropped if i >= 0)}, tokens {o.usage}")
if match:
    print("\nReference answer from the benchmark:")
    print(textwrap.fill(match["gold_answer"], 100))
