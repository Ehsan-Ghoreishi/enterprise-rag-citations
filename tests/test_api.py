import json
from types import SimpleNamespace as NS

import numpy as np
from fastapi.testclient import TestClient

from ragcite.api import create_app
from ragcite.pipeline import Pipeline, Settings


class FakeCon:  # bm25_search is monkeypatched in the test below
    pass


class FakeRetriever:
    con = FakeCon()

    def embed_query(self, q):
        return np.zeros(3, dtype=np.float32)

    def dense(self, qv, k):
        return [0, 1, 2][:k]

    def texts(self, ids):
        return {0: "The refund window is 72 hours.", 1: "Other text.", 2: "More text."}

    def docs(self, ids):
        return [f"doc{i}" for i in ids]


class FakeClient:
    def __init__(self, payload):
        self.payload, self.messages = payload, self

    def create(self, **kw):
        return NS(content=[NS(type="text", text=json.dumps(self.payload))], usage=NS(input_tokens=50, output_tokens=10), stop_reason="end_turn")


def make(monkeypatch, payload):
    monkeypatch.setattr("ragcite.pipeline.bm25_search", lambda con, q, k: [0, 2][:k])
    return TestClient(create_app(Pipeline(FakeRetriever(), FakeClient(payload), Settings(k=3, depth=3))))


def test_ask_returns_verified_citation_with_doc_id(monkeypatch):
    c = make(monkeypatch, {"answered": True, "answer": "72 hours.", "claims": [{"text": "window", "source": "S1", "quote": "refund window is 72 hours"}]})
    r = c.post("/ask", json={"question": "What is the refund window?"})
    assert r.status_code == 200
    j = r.json()
    assert j["answered"] and j["citations"][0]["doc_id"] == "doc0" and j["citations_dropped"] == 0
    assert set(j["timings"]) >= {"embed_ms", "dense_ms", "bm25_ms", "generate_ms", "total_ms"}


def test_abstain_uses_fixed_sentence(monkeypatch):
    c = make(monkeypatch, {"answered": False, "answer": "", "claims": []})
    j = c.post("/ask", json={"question": "Unknown thing?"}).json()
    assert not j["answered"] and "do not contain enough information" in j["answer"] and j["citations"] == []


def test_invalid_quote_is_dropped_not_returned(monkeypatch):
    c = make(monkeypatch, {"answered": True, "answer": "x", "claims": [{"text": "t", "source": "S1", "quote": "96 hours"}]})
    j = c.post("/ask", json={"question": "What is the refund window?"}).json()
    assert not j["answered"] and j["citations"] == [] and j["citations_dropped"] >= 1


def test_validation_and_health(monkeypatch):
    c = make(monkeypatch, {"answered": False, "answer": "", "claims": []})
    assert c.get("/health").json() == {"status": "ok"}
    assert c.post("/ask", json={"question": "x"}).status_code == 422
    assert c.post("/ask", json={}).status_code == 422


def test_concurrent_requests_do_not_overlap_in_retrieval(monkeypatch):
    import threading
    import time

    state = {"inside": 0, "max": 0}

    class Slow(FakeRetriever):
        def embed_query(self, q):
            state["inside"] += 1
            state["max"] = max(state["max"], state["inside"])
            time.sleep(0.02)
            state["inside"] -= 1
            return super().embed_query(q)

    monkeypatch.setattr("ragcite.pipeline.bm25_search", lambda con, q, k: [0, 2][:k])
    payload = {"answered": False, "answer": "", "claims": []}
    p = Pipeline(Slow(), FakeClient(payload), Settings(k=3, depth=3))
    out = []
    threads = [threading.Thread(target=lambda: out.append(p.ask("What is the refund window?"))) for _ in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(out) == 6 and all(o["ok"] for o in out) and state["max"] == 1
