# Stage 4: reranking on dev (141 questions with gold documents, window 100 words, efSearch 512)

Rule registered in [01-plan.md](01-plan.md) before running: keep reranking only if the paired Recall@5 difference to the baseline is positive with an interval above 0, or if it is within noise and cheap enough to justify. Baseline: the same 50 candidates without reranking (`hybrid_cand`).

## Results

| method | R@5 | R@10 | R@20 | P@5 | extra p50 latency |
|---|---|---|---|---|---|
| hybrid_cand | 0.769 | 0.832 | 0.864 | 0.217 | 0 |
| + bge-reranker-base | 0.786 | 0.865 | 0.875 | 0.223 | +569 ms |
| + MiniLM-L-6 | 0.767 | 0.817 | 0.868 | 0.214 | +108 ms |

Paired difference to `hybrid_cand`, 95% bootstrap interval over questions (`scripts/compare_runs.py`):

| | R@5 | R@10 | R@20 | P@5 |
|---|---|---|---|---|
| bge-reranker-base | +0.017 [-0.035, +0.074] | +0.033 [-0.004, +0.075] | +0.011 [-0.018, +0.043] | +0.006 [-0.011, +0.024] |
| MiniLM-L-6 | -0.001 [-0.055, +0.050] | -0.015 [-0.058, +0.029] | +0.004 [-0.032, +0.043] | -0.003 [-0.017, +0.011] |

Runs: `runs/rerank_bge.json`, `runs/rerank_minilm.json` (not committed).

## Decision: reranking is dropped from the default pipeline

- Neither reranker has a Recall@5 interval above 0. The registered criterion for keeping is not met.
- MiniLM has no effect at any cutoff.
- bge points in the positive direction at every cutoff (R@10 interval [-0.004, +0.075] is close to excluding 0), but the data do not establish a gain. On `semantic` it moved Recall@20 from 0.658 to 0.684 (38 questions, descriptive only).
- The cost is not small: the median retrieval is about 163 ms, reranking adds 569 ms on this laptop (about 4 times the latency). "Within noise and cheap" is not satisfied.
- Same pattern as hybrid versus BM25: a small positive point estimate that the 141 dev questions cannot separate from zero.

The code stays (`Retriever.rerank`, `--reranker`). The generator will use the top 5 chunks of `hybrid_cand`. A larger question set or the answer-level metric could change the verdict; the test split is not used to revisit this.

## Limits

141 questions give wide intervals; effects of about 0.02 to 0.03 cannot be detected. Latency was measured on one laptop (Apple mps), not an isolated server.
