# enterprise-rag-citations

Question answering over a simulated company's internal data (Slack messages, Jira tickets, Confluence pages) where **every claim must carry a citation that code verifies** against the retrieved text.
The project measures, not demos: which chunk size, retrieval strategy (keyword, semantic, hybrid) and reranking actually help, on a public benchmark, and what each costs in latency.

**Status: stage 0, scaffold.** No results yet. The plan and the rules fixed in advance are in [docs/01-plan.md](docs/01-plan.md).

## Data
[EnterpriseRAG-Bench](https://arxiv.org/pdf/2605.05253) (Hugging Face). The full corpus is about 500,000 documents; this project uses a subset sized for one laptop, built in stage 1.

## Planned pipeline
chunking -> local embeddings -> Qdrant (HNSW) + BM25 -> hybrid fusion -> cross-encoder rerank -> Claude answer with citations -> citation check -> evaluation and latency.

## Setup
```bash
uv venv --python 3.12
uv pip install -e ".[dev]"
uv run pytest -q
```

## Stage 1: look at the data first
```bash
# list files and sizes without downloading anything
uv run python scripts/inspect_dataset.py --repo SJChen02/EnterpriseRAG-Bench
# download one file and print its structure and a sample record
uv run python scripts/inspect_dataset.py --repo SJChen02/EnterpriseRAG-Bench --peek <path/in/repo>
```
If the repo id is not found, check the dataset link in the paper (another id, `onyx-dot-app/EnterpriseRAG-Bench`, also appeared in search results).

## Privacy and keys
The API key is set in the shell only (`export ANTHROPIC_API_KEY=...`), never in files. The benchmark is simulated data; do not index real confidential documents with an external API.

## License
MIT, see LICENSE.
