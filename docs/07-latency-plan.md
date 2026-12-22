# Stage 6: latency and BM25 pruning (plan, written before measuring)

## Questions
1. Where does the retrieval time go per stage (query embedding, HNSW, BM25, fusion, fetching chunk texts), as p50, p95, p99 over at least 200 queries? Earlier dev runs showed BM25 at about 95% of the retrieval time (p50 about 160 ms).
2. Can BM25 be made faster by dropping very common query terms without losing retrieval quality?
3. Does the retrieval depth (list length before fusion) matter for the K chunks the generator sees? (A mistake in the first dev answer runs, see docs/06.)

## Measurement rules
- Hardware: one MacBook (Apple silicon, mps for the query embedding), index of window 100 (about 431k chunks), efSearch 512, OMP_NUM_THREADS=1, machine idle and awake. Numbers are for this laptop, not a server.
- Queries: the 150 dev questions, 2 rounds (300 timings): round 1 with cold caches, round 2 warm; both reported. Dev question text only, no labels.
- Generation latency is separate (API round trip; `gen_seconds` in the answer runs) and reported as its own stage in the end-to-end picture.

## Variants (BM25 term pruning and depth)
| variant | list depth | BM25 query |
|---|---|---|
| full_d200 | 200 | all content words (baseline, as evaluated in docs/02) |
| full_d10 | K | all content words (what the first answer runs did) |
| prune5_d200 | 200 | words occurring in more than 5% of chunks dropped (at least 3 words kept) |
| prune1_d200 | 200 | words occurring in more than 1% of chunks dropped |

Quality metric: share of gold documents present among the top K=10 fused chunks (the generator's context), dev questions with gold documents (141), paired bootstrap interval against `full_d200`.

## Decision rule (fixed now)
Pruning is adopted only if the lower end of the paired difference interval in that recall is above -0.03 (non-inferiority margin, 3 points) and the p95 BM25 time falls by at least a factor of 2. Between two acceptable pruning levels the milder one is chosen. If depth 10 is worse than depth 200 by more than the interval width, or its interval excludes 0, the dev answer run with K=10 is repeated with depth 200 before the test run.

## Limits
141 questions only resolve differences of a few points. A pruned query changes which chunks rank first, not just speed; the answer-level effect is not measured unless the retrieval check shows a visible change.

## Addendum, written after the first measurements and before the next one
BM25 pruning failed the rule above (see 08). One quality-neutral option is left: SQLite memory settings (`PRAGMA mmap_size`, `PRAGMA cache_size`), measured with `profile_latency.py --tune-sqlite`. It changes no result, only time; adopted if p50 BM25 drops by at least 20%.
