"""Question -> retrieval -> cited answer, with per-stage timings. The retriever is injected so tests can use a fake one."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass

from .answer import ABSTAIN_TEXT, generate
from .index import bm25_search, rrf


@dataclass
class Settings:
    k: int = 10                    # chunks given to the model (decided on dev, docs/06)
    depth: int = 10                # list depth before fusion (the configuration measured on dev, docs/07)
    model: str = "claude-sonnet-5-5"
    prompt: str = "answer_v2.txt"


class Pipeline:
    def __init__(self, retriever, client, settings: Settings | None = None):
        self.r, self.client, self.s = retriever, client, settings or Settings()
        self._lock = threading.Lock()   # one retrieval at a time: the SQLite connection, FAISS and the encoder are shared; generation runs outside the lock

    def _retrieve(self, question: str, t: dict) -> tuple[list[int], dict, list[str]]:
        s, r = self.s, self.r
        t_wait = time.perf_counter()
        with self._lock:
            t["lock_wait_ms"] = (time.perf_counter() - t_wait) * 1000
            t0 = time.perf_counter()
            qv = r.embed_query(question)
            t["embed_ms"] = (time.perf_counter() - t0) * 1000
            t0 = time.perf_counter()
            d = r.dense(qv, s.depth)
            t["dense_ms"] = (time.perf_counter() - t0) * 1000
            t0 = time.perf_counter()
            b = bm25_search(r.con, question, s.depth)
            t["bm25_ms"] = (time.perf_counter() - t0) * 1000
            t0 = time.perf_counter()
            ids = rrf([d, b], k=60, top=s.k)
            texts = r.texts(ids)
            docs = r.docs(ids)
            t["fuse_fetch_ms"] = (time.perf_counter() - t0) * 1000
        return ids, texts, docs

    def ask(self, question: str) -> dict:
        s, t = self.s, {}
        t_all = time.perf_counter()
        ids, texts, docs = self._retrieve(question, t)
        labels = [f"S{i + 1}" for i in range(len(ids))]
        passages = {lab: texts[c] for lab, c in zip(labels, ids)}
        doc_of = dict(zip(labels, docs))
        t0 = time.perf_counter()
        o = generate(question, passages, self.client, model=s.model, docs=doc_of, prompt=s.prompt)
        t["generate_ms"] = (time.perf_counter() - t0) * 1000
        t["total_ms"] = (time.perf_counter() - t_all) * 1000
        if o.error or o.answer is None:
            return {"ok": False, "error": o.error or "no answer", "timings": t}
        a = o.answer
        return {
            "ok": True,
            "answered": a.answered,
            "answer": a.answer if a.answered else ABSTAIN_TEXT,
            "citations": [{"claim": c.text, "source": c.source, "doc_id": doc_of[c.source], "quote": c.quote} for c in a.claims],
            "citations_dropped": sum(1 for i in o.dropped if i >= 0),
            "attempts": o.attempts,
            "context_docs": sorted(set(docs)),
            "usage": o.usage,
            "timings": {k: round(v, 1) for k, v in t.items()},
        }
