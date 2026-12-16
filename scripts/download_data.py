"""Download the two parquet files (about 1.4 GB, once) into data/raw/.

  uv run python scripts/download_data.py                       # official id from the dataset card
  uv run python scripts/download_data.py --repo SJChen02/EnterpriseRAG-Bench   # the mirror that was checked first
"""
import argparse

from huggingface_hub import hf_hub_download

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default="onyx-dot-app/EnterpriseRAG-Bench")
args = ap.parse_args()
for f in ("data/questions/test.parquet", "data/documents/test.parquet"):
    print("->", hf_hub_download(args.repo, f, repo_type="dataset", local_dir="data/raw"))
