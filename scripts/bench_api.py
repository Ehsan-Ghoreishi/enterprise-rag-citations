"""End-to-end latency of the running local API over the dev questions (needs scripts/serve.py running; costs about 2 cents per query).

  uv run python scripts/bench_api.py --n 150 --run api_bench
"""
import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from ragcite.answer_metrics import cost  # noqa: E402
from ragcite.data import load_questions  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=150)
ap.add_argument("--url", default="http://127.0.0.1:8000/ask")
ap.add_argument("--questions", default="data/raw/data/questions/test.parquet")
ap.add_argument("--run", default="api_bench")
args = ap.parse_args()

dev = set(json.load(open("data/split.json"))["dev"])
qs = [q["question"] for q in load_questions(args.questions) if q["question_id"] in dev][: args.n]
rows, errors, usage = [], 0, {"input_tokens": 0, "output_tokens": 0}
for i, q in enumerate(qs):
    req = urllib.request.Request(args.url, json.dumps({"question": q}).encode(), {"content-type": "application/json"})
    t0 = time.perf_counter()
    try:
        res = json.load(urllib.request.urlopen(req, timeout=300))
    except Exception as e:
        errors += 1
        if errors <= 3:
            body = getattr(e, "read", lambda: b"")()[:300]
            print(f"error on query {i + 1}: {type(e).__name__}: {e} {body!r}", flush=True)
        if errors == 5 and not rows:
            sys.exit("first 5 requests failed; check that scripts/serve.py is running and its terminal output")
        continue
    res["client_ms"] = (time.perf_counter() - t0) * 1000
    rows.append(res)
    for k in usage:
        usage[k] += res["usage"].get(k, 0)
    if (i + 1) % 25 == 0:
        print(f"{i + 1}/{len(qs)}", flush=True)


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))]


print(f"\n{len(rows)} ok, {errors} errors; ms (server-side stages, and the client's full round trip)")
print(f"{'stage':<14}{'p50':>9}{'p95':>9}{'p99':>9}")
for s in ["embed_ms", "dense_ms", "bm25_ms", "fuse_fetch_ms", "generate_ms", "total_ms"]:
    v = [r["timings"][s] for r in rows]
    print(f"{s:<14}{pct(v, .5):>9.0f}{pct(v, .95):>9.0f}{pct(v, .99):>9.0f}")
v = [r["client_ms"] for r in rows]
print(f"{'client_ms':<14}{pct(v, .5):>9.0f}{pct(v, .95):>9.0f}{pct(v, .99):>9.0f}")
print(f"answered {sum(r['answered'] for r in rows) / len(rows):.3f}; mean tokens in/out {usage['input_tokens'] / len(rows):.0f}/{usage['output_tokens'] / len(rows):.0f}; "
      f"cost per query ${cost(usage) / len(rows):.4f}")
Path("runs").mkdir(exist_ok=True)
Path("runs", f"{args.run}.json").write_text(json.dumps([{k: v for k, v in r.items() if k not in ("answer", "citations")} for r in rows]))
