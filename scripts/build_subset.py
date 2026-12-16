"""Stage 1: build the document subset and the dev/test question split. Run once; the rules are in docs/01-plan.md.

  uv run python scripts/build_subset.py
Writes data/subset/documents.parquet, data/split.json, data/subset/stats.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from ragcite.data import (doc_index, gold_ids, length_stats, load_questions, make_split, pick_subset,  # noqa: E402
                          type_counts, write_subset, no_gold_by_type)

ap = argparse.ArgumentParser()
ap.add_argument("--docs", default="data/raw/data/documents/test.parquet")
ap.add_argument("--questions", default="data/raw/data/questions/test.parquet")
ap.add_argument("--n-docs", type=int, default=50_000, help="subset size including all gold documents")
ap.add_argument("--n-dev", type=int, default=150)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--out", default="data/subset")
args = ap.parse_args()

qs = load_questions(args.questions)
gold = gold_ids(qs)
print(f"{len(qs)} questions, {len(gold)} distinct gold documents, {sum(1 for q in qs if not q['expected_doc_ids'])} questions without gold documents")
ids, sources = doc_index(args.docs)
print(f"corpus: {len(ids):,} documents")
keep, info = pick_subset(ids, sources, gold, args.n_docs, args.seed)
if info["gold_missing"]:
    print(f"WARNING: {len(info['gold_missing'])} gold ids are not in the corpus, e.g. {info['gold_missing'][:3]}")
w = write_subset(args.docs, keep, Path(args.out) / "documents.parquet")
print(f"corpus rows {info['corpus_rows']:,}, unique doc_ids {info['corpus_unique_ids']:,}; wrote {w['written']:,} documents "
      f"(kept ids {len(keep):,}); repeated doc_ids: {w['identical_duplicates']} identical (skipped), {len(w['variants_kept'])} with different content (kept as {w['variants_kept']})")
print("questions without gold documents by type:", no_gold_by_type(qs))
split = make_split(qs, args.n_dev, args.seed)
Path("data").mkdir(exist_ok=True)
Path("data/split.json").write_text(json.dumps(split, indent=1))
stats = {"selection": info, "write": w, "no_gold_by_type": no_gold_by_type(qs), "lengths": length_stats(Path(args.out) / "documents.parquet"),
         "dev_types": type_counts(qs, split["dev"]), "test_types": type_counts(qs, split["test"]),
         "seed": args.seed, "n_dev": len(split["dev"]), "n_test": len(split["test"])}
Path(args.out, "stats.json").write_text(json.dumps(stats, indent=1))
print(json.dumps({k: stats[k] for k in ("lengths", "dev_types", "test_types", "n_dev", "n_test")}, indent=1))
