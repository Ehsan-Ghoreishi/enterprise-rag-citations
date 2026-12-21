import json
from types import SimpleNamespace as NS

from ragcite.answer_metrics import cost, summarize_answers
from ragcite.judge import Verdict, completeness, facts_list, judge, score


def test_facts_list():
    assert facts_list(["a", " b "]) == ["a", "b"]
    assert facts_list('["x","y"]') == ["x", "y"]
    assert facts_list("- x\n- y\n") == ["x", "y"]
    assert facts_list(None) == []


def test_scores():
    v = Verdict(correct=True, facts_present=[True, False, True, True], reasoning="")
    assert completeness(v, 4) == 0.75 and score(v, 4) == 0.75
    assert score(Verdict(correct=False, facts_present=[True], reasoning=""), 1) == 0.0
    assert completeness(Verdict(correct=True, facts_present=[True], reasoning=""), 3) == 1 / 3   # padded with False
    assert score(Verdict(correct=True, facts_present=[], reasoning=""), 0) == 1.0


class Fake:
    def __init__(self, outs):
        self.outs, self.messages = list(outs), self

    def create(self, **kw):
        return NS(content=[NS(type="text", text=json.dumps(self.outs.pop(0)))], usage=NS(input_tokens=100, output_tokens=20), stop_reason="end_turn")


def test_judge_retries_on_wrong_length():
    bad = {"correct": True, "facts_present": [True], "reasoning": "r"}
    good = {"correct": True, "facts_present": [True, False], "reasoning": "r"}
    j = judge("q", "g", ["a", "b"], "c", Fake([bad, good]))
    assert j.verdict.facts_present == [True, False] and j.usage["input_tokens"] == 200


def row(t, sc, ans=True, raw=2, dropped=0, att=1, err=None):
    return {"type": t, "error": err, "judge_error": None, "score": sc, "correct": sc > 0, "completeness": sc, "answered": ans,
            "supported": True, "raw_claims": raw, "n_dropped": dropped, "attempts": att}


def test_summary():
    s = summarize_answers([row("a", 1.0), row("a", 0.5, dropped=1, att=2), row("b", 0.0, ans=False, raw=0), row("b", 1, err="x")])
    assert s["n"] == 4 and s["n_scored"] == 3 and s["n_errors"] == 1
    assert abs(s["all"]["overall"] - 0.5) < 1e-9
    assert abs(s["all"]["citation_validity"] - 0.75) < 1e-9
    assert s["by_type"]["b"]["answered_share"] == 0
    assert abs(cost({"input_tokens": 1_000_000, "output_tokens": 100_000}) - 3.0) < 1e-9
