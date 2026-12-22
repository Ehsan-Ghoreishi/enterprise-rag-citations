import sqlite3

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ragcite.index import (bm25_search, build_chunk_db, build_exact, build_hnsw, dense_search, embed_db, fts_query,
                           load_embeddings, rrf)


def _docs(tmp_path):
    rows = [("d1", "Upload limits", "the multipart upload limit is ten megabytes per file " + "filler " * 150),
            ("d2", "Streaming metrics", "stream timebox finalized metric counts sessions ended by the time limit " + "other " * 150),
            ("d2~v2", "Streaming metrics v2", "stream timebox finalized metric new version " + "other " * 50),
            ("d3", "Hiring", "recruiting plan for the quarter " + "words " * 40)]
    t = pa.table({"doc_id": [r[0] for r in rows], "title": [r[1] for r in rows], "content": [r[2] for r in rows],
                  "source_type": ["x"] * len(rows)})
    pq.write_table(t, tmp_path / "docs.parquet")
    return tmp_path / "docs.parquet"


def test_chunk_db_bm25_and_base_id(tmp_path):
    n = build_chunk_db(_docs(tmp_path), 50, tmp_path / "c.sqlite")
    con = sqlite3.connect(tmp_path / "c.sqlite")
    assert n == con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] > 4
    assert [r[0] for r in con.execute("SELECT id FROM chunks ORDER BY id")] == list(range(n))
    hits = bm25_search(con, "What is the multipart upload limit for files?", 5)
    assert hits and con.execute("SELECT doc_id FROM chunks WHERE id=?", (hits[0],)).fetchone()[0] == "d1"
    assert con.execute("SELECT base_id FROM chunks WHERE doc_id='d2~v2' LIMIT 1").fetchone()[0] == "d2"
    stems = bm25_search(con, "which sessions finalize the timeboxed metric", 5)           # porter stemming: finalize ~ finalized
    assert stems and con.execute("SELECT base_id FROM chunks WHERE id=?", (stems[0],)).fetchone()[0] == "d2"


def test_fts_query_drops_stop_words_and_quotes():
    assert fts_query("What is the stream.timebox_finalized metric?") == '"stream" OR "timebox" OR "finalized" OR "metric"'
    assert fts_query("the of a") == ""


def test_embed_resumes_and_hnsw_matches_exact(tmp_path):
    build_chunk_db(_docs(tmp_path), 50, tmp_path / "c.sqlite")
    calls = []

    def enc(texts):
        calls.append(len(texts))
        rng = np.random.default_rng(len(texts[0]))
        v = rng.normal(size=(len(texts), 16)).astype(np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    total = embed_db(tmp_path / "c.sqlite", enc, tmp_path / "emb", batch=3, log=lambda s: None)
    first = len(calls)
    assert first == -(-total // 3)
    (tmp_path / "emb" / "000000003.npy").unlink()                    # simulate an interrupted run
    embed_db(tmp_path / "c.sqlite", enc, tmp_path / "emb", batch=3, log=lambda s: None)
    assert len(calls) == first + 1
    emb = load_embeddings(tmp_path / "emb")
    assert emb.shape == (total, 16)
    hnsw, exact = build_hnsw(emb, m=8, ef_construction=40), build_exact(emb)
    for i in range(total):
        assert dense_search(exact, emb[i], 3)[0] == i
        assert dense_search(hnsw, emb[i], 3, ef_search=32)[0] == i


def test_rrf():
    assert rrf([[1, 2, 3], [3, 2, 9]], k=60)[:2] == [3, 2]            # 1/63+1/61 (3rd and 1st) beats 1/62+1/62 (2nd and 2nd)
    assert rrf([[5, 6]], k=60, top=1) == [5]
    assert rrf([[1], [1]]) == [1]


def test_pruned_query_drops_common_terms_and_keeps_minimum(tmp_path):
    from ragcite.index import pruned_query

    n = build_chunk_db(_docs(tmp_path), 50, tmp_path / "c.sqlite")
    con = sqlite3.connect(tmp_path / "c.sqlite")
    cache: dict[str, int] = {}
    pruned_query(con, "multipart upload limit filler other", n, 1.0, cache)
    assert cache["other"] > cache["multipart"] >= 1               # 'other' fills many chunks, 'multipart' one
    frac = (cache["other"] + cache["multipart"]) / 2 / n
    q = pruned_query(con, "multipart upload limit filler other", n, frac, cache)
    assert '"multipart"' in q and '"other"' not in q
    few = pruned_query(con, "filler other", n, 0.0, cache, min_terms=1)
    assert few.count("OR") == 0 and few                           # never empty: the rarest term is kept
    hits = bm25_search(con, "x", 5, query=q)
    assert hits and con.execute("SELECT doc_id FROM chunks WHERE id=?", (hits[0],)).fetchone()[0] == "d1"
