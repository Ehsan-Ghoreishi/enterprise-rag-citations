# enterprise-rag-citations

Question answering over a simulated company's internal data (Slack messages, Jira tickets, Confluence pages) where **every claim must carry a citation that code verifies** against the retrieved text.
The project measures, not demos: which chunk size, retrieval strategy (keyword, semantic, hybrid) and reranking actually help, on a public benchmark, and what each costs in latency.

**Status: retrieval and reranking decided on dev ([docs/02](docs/02-retrieval-dev.md), [docs/03](docs/03-rerank.md)); answers with enforced citations evaluated on dev, final configuration fixed ([docs/06](docs/06-answers-dev-results.md)); no test-split results yet.** The plan and the rules fixed in advance are in [docs/01-plan.md](docs/01-plan.md).

## Data
[EnterpriseRAG-Bench](https://arxiv.org/pdf/2605.05253) (Hugging Face). The full corpus is about 500,000 documents; this project uses a subset sized for one laptop, built in stage 1.

## Planned pipeline
chunking -> local embeddings -> FAISS HNSW + SQLite BM25 -> hybrid fusion -> cross-encoder rerank -> Claude answer with citations -> citation check -> evaluation and latency.

## Setup
```bash
uv venv --python 3.12
uv pip install -e ".[dev]"
uv run pytest -q
```

## Stage 1: data
```bash
# 1. look first: files and sizes without downloading
uv run python scripts/inspect_dataset.py --repo onyx-dot-app/EnterpriseRAG-Bench
# 2. download the two parquet files (1.4 GB, once) into data/raw/
uv run python scripts/download_data.py
# 3. build the 50,000-document subset and the dev/test split (rules in docs/01-plan.md)
uv run python scripts/build_subset.py
```
`data/` is git-ignored. If the official id is not found, `SJChen02/EnterpriseRAG-Bench` is a copy with the same files (`--repo`).
The subset is about 10% of the corpus: retrieval here is easier than on the full benchmark, so scores are not comparable with the public leaderboard.

## Stage 2: index (about 20 to 25 minutes of embedding per window size, resumable)
```bash
uv pip install -e ".[dev,ml]"
uv run python scripts/benchmark_embedding.py --sizes 60,100,150      # speed and truncation check (already done, see docs/01-plan.md)
nice uv run python scripts/build_index.py --size 100
nice uv run python scripts/build_index.py --size 60
nice uv run python scripts/build_index.py --size 150
```

## Stage 3: retrieval evaluation (dev split; test only once, at the end)
```bash
uv run python scripts/eval_retrieval.py --size 100 --split dev
```
Methods: BM25, dense (HNSW), dense exact, hybrid (reciprocal rank fusion). Metrics at document level: Recall@5/10/20/50, Precision@5, by question type, plus latency per stage.

## Where we stopped / next
1. Done: reranking compared on dev, dropped (not significant, 4x latency), see docs/03.
2. Done: Stage 5 on dev. v1 0.373, v2 prompt with abstention sentence 0.407, v2 with 10 chunks 0.499 (overall = mean(correct x completeness), our Claude judge, 10% of the corpus: not comparable with the leaderboard). Citation validity 0.996. See docs/04 to docs/06.
3. Done: Stage 6. Retrieval p50 about 160 ms (BM25 is 92% of it); BM25 pruning rejected (recall loss); end-to-end through the local API p50 5.0 s, p95 12.6 s, p99 20.5 s, generation is 97% of it, $0.018 per query (docs/07, docs/08).
4. Next: the single run on the test split with the configuration fixed in docs/06 and docs/08, then the final write-up.

## Local API
```bash
uv pip install -e ".[dev,ml,api]"
export ANTHROPIC_API_KEY=...
uv run python scripts/serve.py      # 127.0.0.1:8000, no authentication
curl -s localhost:8000/ask -H 'content-type: application/json' -d '{"question": "..."}'
```
The response has the answer, citations (claim, passage label, document id, verbatim quote), dropped-citation count and per-stage timings.

## Privacy and keys
The API key is set in the shell only (`export ANTHROPIC_API_KEY=...`), never in files. The benchmark is simulated data; do not index real confidential documents with an external API.

## License
MIT, see LICENSE.
