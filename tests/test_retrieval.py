import hashlib
import re

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import faiss
from ragcite.index import QUERY_PREFIX, build_chunk_db, build_hnsw, embed_db, load_embeddings
from ragcite.metrics import bootstrap_ci, dedupe_docs, paired_diff_ci, precision_at_k, recall_at_k, summarize
from ragcite.retrieval import Retriever


def _enc(texts):
    out = np.zeros((len(texts), 64), dtype=np.float32)
    for i, t in enumerate(texts):
        for w in re.findall(r"[a-z0-9]+", t.lower().replace(QUERY_PREFIX.lower(), "")):
            out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


def _build(tmp_path):
    topics = {"d1": "multipart upload limit megabytes file size request", "d2": "stream timebox finalized metric sessions",
              "d3": "recruiting plan hiring quarter budget", "d4": "invoice payment terms vendor net thirty"}
    rows = [(k, k.upper(), (v + " ") * 30) for k, v in topics.items()] + [("d2~v2", "D2", "stream timebox finalized new version " * 20)]
    pq.write_table(pa.table({"doc_id": [r[0] for r in rows], "title": [r[1] for r in rows], "content": [r[2] for r in rows],
                             "source_type": ["x"] * len(rows)}), tmp_path / "docs.parquet")
    root = tmp_path / "w50"
    build_chunk_db(tmp_path / "docs.parquet", 50, root / "chunks.sqlite")
    embed_db(root / "chunks.sqlite", _enc, root / "emb", batch=16, log=lambda s: None)
    faiss.write_index(build_hnsw(load_embeddings(root / "emb"), m=8, ef_construction=40), str(root / "hnsw.faiss"))
    return root


def test_all_methods_find_the_right_document_and_map_variants(tmp_path):
    r = Retriever(_build(tmp_path), _enc, ef_search=32)
    for method in ("bm25", "dense", "dense_exact", "hybrid"):
        ids, t = r.run(method, "what is the multipart upload limit for a file", 20)
        assert dedupe_docs(r.docs(ids))[0] == "d1", method
        assert t
    ids, _ = r.run("hybrid", "which sessions are finalized by the stream timebox metric", 20)
    docs = dedupe_docs(r.docs(ids))
    assert docs[0] == "d2" and "d2~v2" not in docs            # variants are reported under the base id


def test_metrics():
    docs = ["a", "b", "c", "d", "e", "f"]
    assert recall_at_k(docs, {"a", "z"}, 5) == 0.5 and recall_at_k(docs, {"a", "f"}, 5) == 0.5 and recall_at_k(docs, {"a", "f"}, 6) == 1
    assert precision_at_k(docs, {"a", "b"}, 5) == 0.4
    assert dedupe_docs(["x", "y", "x", "z", "y"]) == ["x", "y", "z"]
    s = summarize([{"type": "basic", "docs": ["a"], "gold": ["a"]}, {"type": "semantic", "docs": ["b"], "gold": ["a"]}], ks=(5,))
    assert s["ALL"]["recall@5"] == 0.5 and s["basic"]["recall@5"] == 1 and s["semantic"]["n"] == 1


def test_bootstrap_intervals():
    m, lo, hi = bootstrap_ci([1.0] * 50 + [0.0] * 50)
    assert m == 0.5 and 0.38 < lo < 0.5 < hi < 0.62
    d, dlo, dhi = paired_diff_ci([1.0] * 100, [0.0] * 100)
    assert d == dlo == dhi == 1.0
    d, dlo, dhi = paired_diff_ci([1.0, 0.0] * 50, [0.0, 1.0] * 50)
    assert dlo < 0 < dhi                                        # no established difference


def test_rerank_reorders_candidates_and_keeps_the_candidate_set(tmp_path):
    root = _build(tmp_path)
    q = "which sessions are finalized by the stream timebox metric"

    def reverse_scorer(pairs):                                   # prefers the LAST candidate: proves the order comes from the scorer
        return [float(i) for i in range(len(pairs))]
    r = Retriever(root, _enc, ef_search=32, candidates=8, score=reverse_scorer)
    cand, _ = r.run("hybrid_cand", q, 20)
    rer, t = r.run("rerank", q, 20)
    assert len(cand) == 8 and sorted(rer) == sorted(cand) and rer == list(reversed(cand))
    assert {"retrieve", "fetch", "rerank"} <= set(t)
    word_overlap = lambda pairs: [len(set(a.lower().split()) & set(b.lower().split())) for a, b in pairs]  # noqa: E731
    r2 = Retriever(root, _enc, ef_search=32, candidates=8, score=word_overlap)
    ids, _ = r2.run("rerank", q, 20)
    assert dedupe_docs(r2.docs(ids))[0] in ("d2", "d2~v2".split("~")[0])
