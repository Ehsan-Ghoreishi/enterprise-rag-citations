"""Run the local API (127.0.0.1 only).

  export ANTHROPIC_API_KEY=...
  uv pip install -e ".[dev,ml,api]"
  uv run python scripts/serve.py            # then: curl -s localhost:8000/ask -H 'content-type: application/json' -d '{"question": "..."}'
"""
import faulthandler

faulthandler.enable()

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import sys
from pathlib import Path

import faiss  # noqa: E402,F401

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from ragcite.api import create_app  # noqa: E402
from ragcite.index import QUERY_PREFIX  # noqa: E402
from ragcite.pipeline import Pipeline, Settings  # noqa: E402
from ragcite.retrieval import Retriever  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--size", type=int, default=100)
ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--k", type=int, default=10)
ap.add_argument("--depth", type=int, default=10)
args = ap.parse_args()
if not os.environ.get("ANTHROPIC_API_KEY"):
    sys.exit("ANTHROPIC_API_KEY is not set. Set it in this shell: export ANTHROPIC_API_KEY=...")

import anthropic  # noqa: E402
import torch  # noqa: E402
import uvicorn  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

model = SentenceTransformer("BAAI/bge-small-en-v1.5", device="mps" if torch.backends.mps.is_available() else "cpu")
enc = lambda texts: model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)  # noqa: E731
r = Retriever(f"data/index/w{args.size}", enc, 512, exact=False, query_prefix=QUERY_PREFIX)
r.embed_query("warm up")
app = create_app(Pipeline(r, anthropic.Anthropic(), Settings(k=args.k, depth=args.depth)))
uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
