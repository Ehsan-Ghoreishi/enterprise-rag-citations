# Stage 6: retrieval latency and BM25 pruning results (dev, window 100, 430,880 chunks, MacBook, mps)

Rules in [07](07-latency-plan.md), fixed before measuring.

## Where the time goes (`profile_latency.py`, 150 dev questions x 2 rounds, K=10, depth 200)

| stage | p50 ms | p95 | p99 |
|---|---|---|---|
| query embedding (bge-small, mps) | 11.0 | 12.6 | 13.0 |
| HNSW search (efSearch 512) | 1.8 | 2.3 | 2.4 |
| BM25 (SQLite FTS5) | 146.0 | 258.6 | 293.7 |
| fusion + chunk text fetch | 0.2 | 0.2 | 0.2 |
| **retrieval total** | **158.5** | **272.3** | **309.0** |

300 timings. Cold and warm rounds differ by about 1 ms, so the operating system cache was warm either way. BM25 is about 92% of the retrieval time at p50. The vector part (embedding plus HNSW) takes about 13 ms. Generation (an API round trip) is measured separately in the end-to-end benchmark.

## BM25 pruning and depth (`eval_variants.py`, 141 dev questions with gold)

Recall of gold documents inside the top 10 fused chunks (the generator's context), paired interval against `full_d200`:

| variant | recall | difference | BM25 p50 / p95 ms |
|---|---|---|---|
| full_d200 (as in docs/02) | 0.799 | | 147.6 / 270.2 |
| full_d10 (as in the dev answer runs) | 0.819 | +0.019 [-0.013, +0.055] | 148.1 / 268.0 |
| prune5_d200 (terms in more than 5% of chunks dropped) | 0.750 | -0.050 [-0.092, -0.015] | 26.7 / 61.3 |
| prune1_d200 | 0.690 | -0.109 [-0.160, -0.062] | 4.0 / 10.1 |

## Decisions (by the rule in 07)
- **Depth:** list depth 10 is not worse than 200 (point estimate +0.019, interval includes 0), and costs the same BM25 time. The dev answer runs used depth 10 and their numbers stand for that configuration. The final pipeline keeps **depth = K = 10**; no dev rerun is needed.
- **Pruning rejected.** The 5% variant is 5.4x faster at p50 and 4.2x at p95, but loses 5 points of context recall, with an interval entirely below 0 and a lower end (-0.092) far outside the allowed -0.03. The 1% variant loses 11 points. Common words matter for this corpus (short chats and tickets, where the question's wording is shared with many chunks). BM25 stays unpruned.
- Result: retrieval p50 about 160 ms, p95 about 270 ms, p99 about 310 ms on this laptop, dominated by BM25 on SQLite FTS5. The trade-off is documented: 4x faster is available at a measured loss of recall.

## Limits
One machine, one index size. FTS5 ranks every matching chunk of an OR query; a dedicated search engine or a precomputed BM25 index would change this picture, which this project did not test. The 300 timings come from 150 distinct queries.
