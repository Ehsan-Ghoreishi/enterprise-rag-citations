"""Look at an unfamiliar dataset file before writing any loader: structure, sizes, one sample record."""
from __future__ import annotations

import json
from pathlib import Path

MAX_STR = 300


def _short(x, depth: int = 0):
    """Truncate long strings and big containers so a record fits on a screen."""
    if isinstance(x, str):
        return x if len(x) <= MAX_STR else x[:MAX_STR] + f"... [{len(x)} chars]"
    if isinstance(x, dict):
        return {k: _short(v, depth + 1) for k, v in list(x.items())[:30]}
    if isinstance(x, list):
        head = [_short(v, depth + 1) for v in x[:3]]
        return head + ([f"... [{len(x)} items]"] if len(x) > 3 else [])
    return x


def describe_file(path: str | Path, n: int = 2) -> str:
    """Return a readable description of a .jsonl, .json or .parquet file (first n records)."""
    p = Path(path)
    suf = p.suffix.lower()
    out = [f"file: {p.name}  size: {p.stat().st_size:,} bytes"]
    if suf == ".jsonl":
        recs, count = [], 0
        with p.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                count += 1
                if len(recs) < n:
                    recs.append(json.loads(line))
        out.append(f"records: {count:,}")
        out.append("keys of first record: " + ", ".join(recs[0].keys() if recs and isinstance(recs[0], dict) else []))
        out += [json.dumps(_short(r), ensure_ascii=False, indent=2) for r in recs]
    elif suf == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, list):
            out.append(f"list of {len(data):,} items")
            out += [json.dumps(_short(r), ensure_ascii=False, indent=2) for r in data[:n]]
        elif isinstance(data, dict):
            out.append("dict keys: " + ", ".join(list(data.keys())[:50]))
            out.append(json.dumps(_short(data), ensure_ascii=False, indent=2))
        else:
            out.append(repr(data)[:MAX_STR])
    elif suf == ".parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError:
            return "\n".join(out + ["parquet needs pyarrow: uv run --with pyarrow ..."])
        t = pq.ParquetFile(p)
        out.append(f"rows: {t.metadata.num_rows:,}  columns: {', '.join(t.schema_arrow.names)}")
        batch = next(t.iter_batches(batch_size=n), None)
        if batch is not None:
            out += [json.dumps(_short(r), ensure_ascii=False, indent=2, default=str) for r in batch.to_pylist()]
    else:
        out.append(_short(p.read_text(encoding="utf-8", errors="replace")[:2000]))
    return "\n".join(out)
