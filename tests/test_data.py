import pyarrow as pa
import pyarrow.parquet as pq

from ragcite.data import (doc_index, gold_ids, length_stats, load_questions, make_split, pick_subset, type_counts,
                          write_subset)


def _corpus(tmp_path):
    srcs = ["slack"] * 600 + ["jira"] * 300 + ["confluence"] * 100
    ids = [f"d{i:04d}" for i in range(1000)]
    docs = pa.table({"doc_id": ids, "source_type": srcs, "title": ["t"] * 1000,
                     "content": ["x" * (10 + i % 50) for i in range(1000)]})
    pq.write_table(docs, tmp_path / "docs.parquet", row_group_size=128)
    types = ["basic"] * 20 + ["semantic"] * 10 + ["info_not_found"] * 4
    qs = pa.table({"question_id": [f"q{i}" for i in range(34)], "question_type": types,
                   "source_types": [["slack"]] * 34, "question": ["?"] * 34,
                   "expected_doc_ids": [[ids[i * 7]] if t != "info_not_found" else [] for i, t in enumerate(types)],
                   "gold_answer": ["a"] * 34, "answer_facts": [["f"]] * 34})
    pq.write_table(qs, tmp_path / "q.parquet")
    return tmp_path / "docs.parquet", tmp_path / "q.parquet"


def test_subset_keeps_gold_is_stratified_and_deterministic(tmp_path):
    dp, qp = _corpus(tmp_path)
    qs = load_questions(qp)
    gold = gold_ids(qs)
    assert len(gold) == 30
    ids, srcs = doc_index(dp)
    keep, info = pick_subset(ids, srcs, gold, 200, seed=1)
    assert len(keep) == 200 and gold <= keep and not info["gold_missing"]
    again, _ = pick_subset(ids, srcs, gold, 200, seed=1)
    assert keep == again
    other, _ = pick_subset(ids, srcs, gold, 200, seed=2)
    assert keep != other
    per = info["distractors_per_source"]
    assert per["slack"] > per["jira"] > per["confluence"] and sum(per.values()) == 170
    n = write_subset(dp, keep, tmp_path / "sub.parquet", batch_size=100)
    assert n["written"] == 200 and set(pq.read_table(tmp_path / "sub.parquet").column("doc_id").to_pylist()) == keep
    st = length_stats(tmp_path / "sub.parquet")
    assert set(st) == {"slack", "jira", "confluence"} and st["slack"]["docs"] + st["jira"]["docs"] + st["confluence"]["docs"] == 200


def test_missing_gold_is_reported(tmp_path):
    dp, _ = _corpus(tmp_path)
    ids, srcs = doc_index(dp)
    keep, info = pick_subset(ids, srcs, {"d0001", "nope"}, 50)
    assert info["gold_missing"] == ["nope"] and "d0001" in keep and len(keep) == 50


def test_split_is_stratified_disjoint_and_complete(tmp_path):
    _, qp = _corpus(tmp_path)
    qs = load_questions(qp)
    sp = make_split(qs, 17, seed=3)
    assert len(sp["dev"]) == 17 and len(sp["test"]) == 17 and not set(sp["dev"]) & set(sp["test"])
    assert set(sp["dev"]) | set(sp["test"]) == {q["question_id"] for q in qs}
    d = type_counts(qs, sp["dev"])
    assert d == {"basic": 10, "semantic": 5, "info_not_found": 2}
    assert sp == make_split(qs, 17, seed=3)


def test_repeated_doc_ids_identical_skipped_different_kept_as_variant(tmp_path):
    from ragcite.data import base_id
    docs = pa.table({"doc_id": ["a", "b", "b", "c", "c", "d"], "source_type": ["s"] * 6, "title": ["t"] * 6,
                     "content": ["1", "2", "2", "3", "3-changed", "4"]})
    pq.write_table(docs, tmp_path / "d.parquet")
    ids, srcs = doc_index(tmp_path / "d.parquet")
    keep, info = pick_subset(ids, srcs, {"a"}, 4)
    assert len(keep) == 4 and info["corpus_rows"] == 6 and info["corpus_unique_ids"] == 4
    st = write_subset(tmp_path / "d.parquet", keep, tmp_path / "o.parquet")
    assert st["written"] == 5 and st["identical_duplicates"] == 1 and st["variants_kept"] == ["c~v2"]
    out = pq.read_table(tmp_path / "o.parquet").to_pylist()
    assert sorted(r["doc_id"] for r in out) == ["a", "b", "c", "c~v2", "d"]
    assert {r["doc_id"]: r["content"] for r in out}["c~v2"] == "3-changed"
    assert base_id("c~v2") == "c" and base_id("c") == "c"
