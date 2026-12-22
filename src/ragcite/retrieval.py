"""Stage 3: the four retrievers over one window size: BM25, dense (HNSW), dense exact, hybrid (RRF)."""
from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Callable

import numpy as np

from .index import QUERY_PREFIX, bm25_search, build_exact, dense_search, load_embeddings, rrf


class Retriever:
    def __init__(self, root: str | Path, encode: Callable[[list[str]], np.ndarray], ef_search: int = 64, exact: bool = True,
                 query_prefix: str = QUERY_PREFIX, candidates: int = 50,
                 score: Callable[[list[tuple[str, str]]], list[float]] | None = None):
        import faiss

        root = Path(root)
        self.con = sqlite3.connect(root / "chunks.sqlite", check_same_thread=False)   # a server calls it from worker threads; Pipeline serializes the calls
        self.hnsw = faiss.read_index(str(root / "hnsw.faiss"))
        self.exact = build_exact(load_embeddings(root / "emb")) if exact else None
        self.base_ids = [r[0] for r in self.con.execute("SELECT base_id FROM chunks ORDER BY id")]
        self.encode = encode
        self.ef_search = ef_search
        self.query_prefix = query_prefix
        self.candidates = candidates
        self.score = score

    def embed_query(self, question: str) -> np.ndarray:
        return self.encode([self.query_prefix + question])[0]

    def bm25(self, question: str, k: int) -> list[int]:
        return bm25_search(self.con, question, k)

    def dense(self, qvec: np.ndarray, k: int) -> list[int]:
        return dense_search(self.hnsw, qvec, k, self.ef_search)

    def dense_exact(self, qvec: np.ndarray, k: int) -> list[int]:
        return dense_search(self.exact, qvec, k)

    def run(self, method: str, question: str, k: int) -> tuple[list[int], dict]:
        """Chunk ids in rank order and timings in milliseconds per stage."""
        t: dict[str, float] = {}
        if method == "bm25":
            t0 = time.perf_counter()
            ids = self.bm25(question, k)
            t["bm25"] = (time.perf_counter() - t0) * 1000
            return ids, t
        t0 = time.perf_counter()
        qv = self.embed_query(question)
        t["embed"] = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        if method == "dense":
            ids = self.dense(qv, k)
            t["dense"] = (time.perf_counter() - t0) * 1000
            return ids, t
        if method == "dense_exact":
            ids = self.dense_exact(qv, k)
            t["dense_exact"] = (time.perf_counter() - t0) * 1000
            return ids, t
        if method == "hybrid":
            d = self.dense(qv, k)
            t["dense"] = (time.perf_counter() - t0) * 1000
            t0 = time.perf_counter()
            b = self.bm25(question, k)
            t["bm25"] = (time.perf_counter() - t0) * 1000
            t0 = time.perf_counter()
            ids = rrf([d, b], k=60, top=k)
            t["fusion"] = (time.perf_counter() - t0) * 1000
            return ids, t
        if method in ("hybrid_cand", "rerank"):
            d = self.dense(qv, k)
            b = self.bm25(question, k)
            cand = rrf([d, b], k=60, top=self.candidates)
            t["retrieve"] = (time.perf_counter() - t0) * 1000
            if method == "hybrid_cand":
                return cand, t
            t0 = time.perf_counter()
            texts = self.texts(cand)
            t["fetch"] = (time.perf_counter() - t0) * 1000
            t0 = time.perf_counter()
            scores = self.score([(question, texts[i]) for i in cand])
            t["rerank"] = (time.perf_counter() - t0) * 1000
            order = sorted(range(len(cand)), key=lambda j: (-scores[j], j))
            return [cand[j] for j in order], t
        raise ValueError(method)

    def texts(self, ids: list[int]) -> dict[int, str]:
        rows = self.con.execute(f"SELECT id, text FROM chunks WHERE id IN ({','.join('?' * len(ids))})", ids).fetchall()
        return dict(rows)

    def docs(self, chunk_ids: list[int]) -> list[str]:
        return [self.base_ids[i] for i in chunk_ids]
