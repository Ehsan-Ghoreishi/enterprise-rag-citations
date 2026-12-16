import json

from ragcite.inspect_data import describe_file


def test_describe_jsonl(tmp_path):
    f = tmp_path / "docs.jsonl"
    f.write_text("\n".join(json.dumps({"id": i, "text": "x" * 1000}) for i in range(5)))
    s = describe_file(f)
    assert "records: 5" in s and "keys of first record: id, text" in s and "[1000 chars]" in s


def test_describe_json_list_and_dict(tmp_path):
    a = tmp_path / "a.json"
    a.write_text(json.dumps([{"q": "why?", "gold": ["d1", "d2"]}] * 3))
    assert "list of 3 items" in describe_file(a)
    b = tmp_path / "b.json"
    b.write_text(json.dumps({"questions": [1, 2, 3], "meta": "m"}))
    assert "dict keys: questions, meta" in describe_file(b)
