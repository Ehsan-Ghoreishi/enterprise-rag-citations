"""Stage 2, step 1: measure before deciding. How fast does a local embedding model run on this machine, how many chunks
does each window size create, and are chunks cut by the model's input limit?

  uv pip install -e ".[dev,ml]"
  uv run python scripts/benchmark_embedding.py --model BAAI/bge-small-en-v1.5
"""
import argparse
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import pyarrow.parquet as pq  # noqa: E402

from ragcite.chunking import chunk_document, window_starts  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--docs", default="data/subset/documents.parquet")
ap.add_argument("--model", default="BAAI/bge-small-en-v1.5")
ap.add_argument("--sizes", default="100,200,350")
ap.add_argument("--sample-docs", type=int, default=300, help="documents used for the speed test")
ap.add_argument("--batch-size", type=int, default=32)
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()
sizes = [int(x) for x in args.sizes.split(",")]

t = pq.read_table(args.docs, columns=["doc_id", "title", "content"])
rows = t.to_pylist()
print(f"{len(rows):,} documents")
print("\nchunks per window size (20% overlap), all documents:")
counts = {}
for size in sizes:
    counts[size] = sum(len(window_starts(len(r["content"].split()), size)) for r in rows)
    print(f"  {size:4d} words: {counts[size]:>9,} chunks")

from sentence_transformers import SentenceTransformer  # noqa: E402
import torch  # noqa: E402

device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
model = SentenceTransformer(args.model, device=device)
print(f"\nmodel {args.model} on {device}, max_seq_length {model.max_seq_length}")
sample = random.Random(args.seed).sample(rows, min(args.sample_docs, len(rows)))
for size in sizes:
    texts = [c["text"] for r in sample for c in chunk_document(r["doc_id"], r["title"], r["content"], size)]
    lens = sorted(len(x) for x in model.tokenizer(texts, add_special_tokens=True, truncation=False)["input_ids"])
    over = sum(1 for n in lens if n > model.max_seq_length)
    t0 = time.time()
    model.encode(texts, batch_size=args.batch_size, normalize_embeddings=True, show_progress_bar=False)
    dt = time.time() - t0
    rate = len(texts) / dt
    print(f"\nwindow {size} words: {len(texts)} chunks sampled, median {lens[len(lens)//2]} tokens, p95 {lens[int(len(lens)*.95)]}, "
          f"max {lens[-1]}; over the {model.max_seq_length}-token limit: {over} ({100*over/len(texts):.1f}%)")
    print(f"  speed {rate:.0f} chunks/s -> estimated {counts[size]/rate/60:.0f} min for all {counts[size]:,} chunks")
