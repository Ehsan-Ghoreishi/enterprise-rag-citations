"""Stage 2: chunk the subset, build the BM25 index, embed every chunk, build the HNSW index. Resumable.

  nice uv run python scripts/build_index.py --size 100
Writes data/index/w<size>/{chunks.sqlite, emb/*.npy, hnsw.faiss}. About 20 to 25 minutes of embedding per window size
(measured with scripts/benchmark_embedding.py). Safe to stop and start again: finished steps and embedding shards are kept.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import faiss  # noqa: E402

from ragcite.index import build_chunk_db, build_hnsw, embed_db, load_embeddings  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--size", type=int, required=True, help="window size in words (60, 100 or 150)")
ap.add_argument("--docs", default="data/subset/documents.parquet")
ap.add_argument("--model", default="BAAI/bge-small-en-v1.5")
ap.add_argument("--m", type=int, default=32, help="HNSW links per node")
ap.add_argument("--ef-construction", type=int, default=200)
ap.add_argument("--batch", type=int, default=2048)
args = ap.parse_args()

root = Path("data/index") / f"w{args.size}"
db = root / "chunks.sqlite"
t0 = time.time()
if not db.exists():
    n = build_chunk_db(args.docs, args.size, db)
    print(f"chunk table and BM25 index: {n:,} chunks in {time.time() - t0:.0f}s")
else:
    print(f"{db} exists, keeping it")

from sentence_transformers import SentenceTransformer  # noqa: E402
import torch  # noqa: E402

device = "mps" if torch.backends.mps.is_available() else "cpu"
model = SentenceTransformer(args.model, device=device)
t1 = time.time()
total = embed_db(db, lambda texts: model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False),
                 root / "emb", batch=args.batch)
print(f"embeddings done ({total:,} chunks) in {time.time() - t1:.0f}s")

idx_path = root / "hnsw.faiss"
if not idx_path.exists():
    t2 = time.time()
    emb = load_embeddings(root / "emb")
    assert len(emb) == total, (len(emb), total)
    index = build_hnsw(emb, args.m, args.ef_construction)
    faiss.write_index(index, str(idx_path))
    print(f"HNSW index (M={args.m}, efConstruction={args.ef_construction}) built in {time.time() - t2:.0f}s -> {idx_path}")
else:
    print(f"{idx_path} exists, keeping it")
