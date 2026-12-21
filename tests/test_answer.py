import json
from types import SimpleNamespace as NS

from ragcite.answer import Answer, Claim, check_claims, generate, norm, quote_in

P = {"S1": "The refund window is 72 hours.\n\nApproved by Dana Lee on 3 May.", "S2": "Unrelated text."}


def test_norm_and_quote():
    assert norm("  A\u2019s   B ") == "a's b"
    assert quote_in("refund window is 72 hours", norm(P["S1"]))
    assert quote_in("refund ... Dana Lee", norm(P["S1"]))
    assert not quote_in("Dana Lee ... refund", norm(P["S1"]))   # order matters
    assert not quote_in("", norm(P["S1"]))
    assert not quote_in("5 business days", norm(P["S1"]))


def test_check_claims():
    a = Answer(answered=True, answer="x", claims=[Claim(text="t", source="S1", quote="72 hours"),
                                                  Claim(text="t", source="S2", quote="72 hours"),
                                                  Claim(text="t", source="S9", quote="x")])
    assert set(check_claims(a, P)) == {1, 2}


class Fake:
    def __init__(self, outs):
        self.outs, self.calls = list(outs), 0
        self.messages = self

    def create(self, **kw):
        self.calls += 1
        t = json.dumps(self.outs.pop(0)) if not isinstance(self.outs[0], str) else self.outs.pop(0)
        return NS(content=[NS(type="text", text=t)], usage=NS(input_tokens=10, output_tokens=5), stop_reason="end_turn")


def good(q="72 hours"):
    return {"answered": True, "answer": "72 hours.", "claims": [{"text": "window", "source": "S1", "quote": q}]}


def test_generate_ok():
    c = Fake([good()])
    o = generate("q", P, c)
    assert o.supported and o.attempts == 1 and o.answer.answered


def test_generate_retry_then_ok():
    c = Fake([good("96 hours"), good()])
    o = generate("q", P, c)
    assert o.attempts == 2 and o.supported and not o.dropped


def test_generate_drops_after_retry():
    c = Fake([good("96 hours"), good("96 hours")])
    o = generate("q", P, c)
    assert not o.answer.answered and o.dropped and o.supported   # downgraded to abstention


def test_abstain_and_no_claims():
    ab = {"answered": False, "answer": "", "claims": []}
    assert generate("q", P, Fake([ab])).answer.answered is False
    nc = {"answered": True, "answer": "x", "claims": []}
    o = generate("q", P, Fake([nc, nc]))
    assert not o.answer.answered


def test_invalid_json_then_error():
    o = generate("q", P, Fake(["not json", "still not"]))
    assert o.error and o.error.startswith("invalid")
