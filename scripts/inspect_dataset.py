"""Step 1 of the project: look at the dataset before writing code for it.

  # list files with sizes (no download):
  uv run python scripts/inspect_dataset.py --repo SJChen02/EnterpriseRAG-Bench
  # download ONE file and print its structure and a sample record:
  uv run python scripts/inspect_dataset.py --repo SJChen02/EnterpriseRAG-Bench --peek path/in/repo.jsonl
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from ragcite.inspect_data import describe_file  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default="SJChen02/EnterpriseRAG-Bench", help="Hugging Face dataset id")
ap.add_argument("--peek", default=None, help="path of one file inside the repo to download and describe")
ap.add_argument("--max-list", type=int, default=60)
args = ap.parse_args()

from huggingface_hub import HfApi, hf_hub_download  # noqa: E402

api = HfApi()
if args.peek:
    local = hf_hub_download(args.repo, args.peek, repo_type="dataset", local_dir="data/peek")
    print(describe_file(local))
    sys.exit(0)

files = [f for f in api.list_repo_tree(args.repo, repo_type="dataset", recursive=True) if hasattr(f, "size")]
by_dir: dict[str, int] = defaultdict(int)
for f in files:
    by_dir[f.path.split("/")[0] if "/" in f.path else "."] += f.size or 0
print(f"{len(files):,} files, {sum(f.size or 0 for f in files) / 1e9:.2f} GB total\n")
print("size per top-level folder:")
for k, v in sorted(by_dir.items(), key=lambda kv: -kv[1]):
    print(f"  {v / 1e6:10.1f} MB  {k}")
print(f"\nlargest files (first {args.max_list}):")
for f in sorted(files, key=lambda f: -(f.size or 0))[: args.max_list]:
    print(f"  {(f.size or 0) / 1e6:10.1f} MB  {f.path}")
