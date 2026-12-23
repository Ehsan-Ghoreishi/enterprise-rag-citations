# enterprise-rag-citations

Question answering over a simulated company's internal data (Slack messages, Jira tickets, Confluence pages) where **every claim must carry a citation that code verifies** against the retrieved text.
The project measures, not demos: which chunk size, retrieval strategy (keyword, semantic, hybrid) and reranking actually help, on a public benchmark, and what each costs in latency.

## Results (test split, 350 questions, one run)

| | |
|---|---|
| overall = mean(correct x completeness) | **0.545** [0.494, 0.597] |
| citation validity (quote found verbatim in the cited passage) | 0.996 |
| gold document among the 10 passages | 0.833 |
| latency through the local API (dev questions) | p50 5.0 s, p95 12.6 s, p99 20.5 s (97% generation) |
| cost per question (generation) | about $0.018 |

Claude as generator and judge, 10% of the corpus: not comparable with the public leaderboard. Details and error analysis: [docs/10](docs/10-test-results.md).

### What the measurements said
- **BM25 beats the small embedding model by a wide margin**, and hybrid did not improve on BM25. On test hybrid is slightly worse at Recall@20 (-0.029 [-0.058, -0.003]); it was chosen on dev, where the two could not be separated ([docs/02](docs/02-retrieval-dev.md), [docs/10](docs/10-test-results.md)).
- Cross-encoder reranking: no established gain, about 4x the retrieval latency. Dropped ([docs/03](docs/03-rerank.md)).
- 10 context chunks instead of 5: +0.09 on dev, the largest single improvement ([docs/06](docs/06-answers-dev-results.md)).
- Dropping common words makes BM25 up to 5x faster and loses recall. Rejected ([docs/08](docs/08-latency-results.md)).
- Weakest question types: paraphrased (`semantic`, retrieval misses) and multi-document (`project_related`, `completeness`).

The plan and the rules fixed in advance: [docs/01-plan.md](docs/01-plan.md).

## Data
[EnterpriseRAG-Bench](https://arxiv.org/pdf/2605.05253) (Hugging Face). The full corpus is about 500,000 documents; this project uses a subset sized for one laptop, built in stage 1.

## Pipeline
chunking (100 words) -> local embeddings (bge-small) -> FAISS HNSW + SQLite BM25 -> reciprocal rank fusion -> top 10 chunks -> Claude answer with citations -> verbatim-quote check in code.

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

## Stage 5 and 6: answers, evaluation, latency
```bash
export ANTHROPIC_API_KEY=...     # shell only
uv run python scripts/run_answers.py --run dev --prompt answer_v2.txt --abstain-text --k 10 --depth 10
uv run python scripts/judge_answers.py --run dev
uv run python scripts/error_analysis.py --run dev
uv run python scripts/profile_latency.py --repeat 2
```

## Limitations
- The judge is an LLM of the same family as the generator and was not validated against human labels.
- A 10% subset of the corpus, one laptop, sequential requests; no throughput test, no authentication.
- Citation checking proves a quote exists in the passage, not that the claim follows from it.
- The test split has been used; further tuning needs new held-out questions.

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
