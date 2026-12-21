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

## Decision: no reranker in the default pipeline

I registered the rule before running anything: a reranker stays only if it improves Recall@5 over the plain hybrid candidates with a confidence interval that excludes zero, or if the gain is within noise and the cost is trivial. Neither reranker meets that.

MiniLM does nothing measurable. Its differences sit around zero at every cutoff and are slightly negative at 5 and 10.

bge-reranker-base is more interesting. Its point estimate is positive at every cutoff, and at Recall@10 the interval (-0.004 to +0.075) just touches zero. That is a hint, not a result. With 141 dev questions, a gain of two or three points is smaller than the noise. On the semantic questions, the weakest group, Recall@20 went from 0.658 to 0.684, but that is 38 questions and I treat it as a note, not evidence.

The price is the deciding factor. Retrieval takes about 163 ms at the median; bge adds about 569 ms on this laptop, so each query takes roughly four times as long for a gain I cannot demonstrate. That is not "cheap".

So the generator will read the top 5 chunks of the hybrid candidates. The reranking code and the `--reranker` flag stay in the repository, so the experiment can be repeated. If the answer-level metrics later show that retrieval order matters, I can revisit it on dev. I will not use the test split to reopen this decision.

## Limits

141 questions give wide intervals; effects of about 0.02 to 0.03 cannot be detected. Latency was measured on one laptop (Apple mps), not an isolated server.
