"""Stage 2/3: chunk database (SQLite + FTS5 BM25), embeddings (resumable shards) and a FAISS HNSW index.

Row id i in the `chunks` table is also row i of the embedding matrix and of the FAISS index, so a hit from any
retriever is just an integer.
"""
from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Callable, Iterator

import numpy as np
import pyarrow.parquet as pq

from .chunking import chunk_document
from .data import base_id

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "   # bge models; passages get no prefix
_WORD = re.compile(r"[A-Za-z0-9]+")
_STOP = frozenset("a an and are as at be but by for from has have how in is it its of on or that the this to was were what when "
                  "where which who whom why will with would do does did i we you they he she not no if then than so can could "
                  "should about into over after before".split())


def iter_chunks(docs_path: str | Path, size: int, overlap: float = 0.2, batch_rows: int = 2000) -> Iterator[dict]:
    pf = pq.ParquetFile(docs_path)
    for batch in pf.iter_batches(batch_size=batch_rows, columns=["doc_id", "title", "content"]):
        for r in batch.to_pylist():
            for c in chunk_document(r["doc_id"], r["title"] or "", r["content"] or "", size, overlap):
                c["base_id"] = base_id(c["doc_id"])
                yield c


def build_chunk_db(docs_path: str | Path, size: int, db_path: str | Path, overlap: float = 0.2) -> int:
    """Create the chunk table and the BM25 (FTS5, porter stemming) index. Returns the number of chunks."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    con = sqlite3.connect(db_path)
    con.execute("CREATE TABLE chunks (id INTEGER PRIMARY KEY, chunk_id TEXT, doc_id TEXT, base_id TEXT, n INTEGER, text TEXT)")
    buf, n = [], 0
    for c in iter_chunks(docs_path, size, overlap):
        buf.append((n, c["chunk_id"], c["doc_id"], c["base_id"], c["n"], c["text"]))
        n += 1
        if len(buf) >= 20000:
            con.executemany("INSERT INTO chunks VALUES (?,?,?,?,?,?)", buf)
            buf = []
    if buf:
        con.executemany("INSERT INTO chunks VALUES (?,?,?,?,?,?)", buf)
    con.execute("CREATE VIRTUAL TABLE fts USING fts5(text, content='chunks', content_rowid='id', tokenize='porter unicode61')")
    con.execute("INSERT INTO fts(fts) VALUES('rebuild')")
    con.execute("CREATE INDEX chunks_base ON chunks(base_id)")
    con.commit()
    con.close()
    return n


def fts_query(question: str) -> str:
    """Natural-language question -> FTS5 OR query of its content words (stop words dropped)."""
    toks = []
    for t in _WORD.findall(question.lower()):
        if len(t) > 1 and t not in _STOP and t not in toks:
            toks.append(t)
    return " OR ".join(f'"{t}"' for t in toks)


def query_terms(question: str) -> list[str]:
    toks: list[str] = []
    for t in _WORD.findall(question.lower()):
        if len(t) > 1 and t not in _STOP and t not in toks:
            toks.append(t)
    return toks


def term_df(con: sqlite3.Connection, term: str, cache: dict[str, int]) -> int:
    """Number of chunks matching one (stemmed) term; cached, because the same common words come back in every question."""
    if term not in cache:
        cache[term] = con.execute("SELECT COUNT(*) FROM fts WHERE fts MATCH ?", (f'"{term}"',)).fetchone()[0]
    return cache[term]


def pruned_query(con: sqlite3.Connection, question: str, n_chunks: int, max_df_frac: float, cache: dict[str, int],
                 min_terms: int = 3) -> str:
    """FTS5 OR query without the terms that occur in more than max_df_frac of all chunks (they cost the most to rank and carry
    little weight in BM25); at least min_terms terms are kept (the rarest ones)."""
    toks = query_terms(question)
    dfs = {t: term_df(con, t, cache) for t in toks}
    keep = [t for t in toks if dfs[t] <= max_df_frac * n_chunks]
    if len(keep) < min_terms:
        keep = sorted(toks, key=lambda t: dfs[t])[:min_terms]
        keep = [t for t in toks if t in keep]
    return " OR ".join(f'"{t}"' for t in keep)


def bm25_search(con: sqlite3.Connection, question: str, k: int = 50, query: str | None = None) -> list[int]:
    q = fts_query(question) if query is None else query
    if not q:
        return []
    return [r[0] for r in con.execute("SELECT rowid FROM fts WHERE fts MATCH ? ORDER BY bm25(fts) LIMIT ?", (q, k))]


def embed_db(db_path: str | Path, encode: Callable[[list[str]], np.ndarray], out_dir: str | Path, batch: int = 2048,
             log: Callable[[str], None] = print) -> int:
    """Encode every chunk text in id order into shards `NNNNNNNNN.npy`; finished shards are skipped, so a stopped run resumes."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    total = con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    for start in range(0, total, batch):
        f = out / f"{start:09d}.npy"
        if f.exists():
            continue
        texts = [r[0] for r in con.execute("SELECT text FROM chunks WHERE id >= ? AND id < ? ORDER BY id", (start, start + batch))]
        emb = np.asarray(encode(texts), dtype=np.float32)
        tmp = out / f"{start:09d}.tmp.npy"
        np.save(tmp, emb)
        tmp.rename(f)
        if (start // batch) % 10 == 0:
            log(f"embedded {min(start + batch, total):,} / {total:,}")
    con.close()
    return total


def load_embeddings(out_dir: str | Path) -> np.ndarray:
    shards = sorted(Path(out_dir).glob("[0-9]*.npy"))
    shards = [s for s in shards if ".tmp" not in s.name]
    return np.concatenate([np.load(s) for s in shards]) if shards else np.zeros((0, 0), dtype=np.float32)


def build_hnsw(emb: np.ndarray, m: int = 32, ef_construction: int = 200):
    import faiss

    index = faiss.IndexHNSWFlat(emb.shape[1], m, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = ef_construction
    index.add(emb)
    return index


def build_exact(emb: np.ndarray):
    import faiss

    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    return index


def dense_search(index, qvec: np.ndarray, k: int = 50, ef_search: int | None = None) -> list[int]:
    if ef_search is not None and hasattr(index, "hnsw"):
        index.hnsw.efSearch = ef_search
    _, ids = index.search(np.asarray(qvec, dtype=np.float32).reshape(1, -1), k)
    return [int(i) for i in ids[0] if i >= 0]


def rrf(rankings: list[list[int]], k: int = 60, top: int | None = None) -> list[int]:
    """Reciprocal rank fusion: score(d) = sum over rankings of 1 / (k + rank), rank starting at 1."""
    score: dict[int, float] = {}
    for r in rankings:
        for rank, d in enumerate(r, 1):
            score[d] = score.get(d, 0.0) + 1.0 / (k + rank)
    out = sorted(score, key=lambda d: (-score[d], d))
    return out[:top] if top else out
