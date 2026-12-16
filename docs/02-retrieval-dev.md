# Retrieval on the dev split (141 questions with gold documents)

Setup: subset of 50,002 documents, bge-small-en-v1.5, top 200 chunks per method mapped to documents, metrics at document level (docs/01-plan.md). All numbers are dev only; the test split has not been used. Intervals are 95% bootstrap intervals over questions (2,000 resamples). With 141 questions, one question changing is about 0.7 points of recall, and several question types have 6 to 12 questions: per-type numbers are only descriptive.

## Recall@20 by window size
| window (words) | chunks | BM25 | dense (HNSW, efSearch 64) | dense exact | hybrid (RRF) |
|---|---|---|---|---|---|
| 60 | 709,957 | 0.827 [0.762, 0.885] | 0.683 | 0.693 | 0.850 |
| 100 | 430,880 | 0.866 | 0.697 | 0.724 | 0.879 |
| 150 | 291,557 | 0.864 [0.807, 0.916] | 0.657 | 0.704 | 0.881 |

Hybrid Recall@5 / @10 / @50: 60 words 0.701 / 0.768 / 0.879; 100 words 0.778 / 0.816 / 0.916; 150 words 0.738 / 0.832 / 0.916. Full tables per run: `scripts/summarize_runs.py` on the files in `runs/`.
Caveat: documents are formed from the top 200 chunks, so small windows (many chunks of the same document) yield fewer distinct documents for large k; the comparison across window sizes is therefore slightly unfavourable to 60 words at @50.

## What the numbers say
1. **BM25 is much stronger than dense retrieval on this data.** Paired difference dense minus BM25 in Recall@20: -0.144 [-0.215, -0.072] at 60 words and -0.207 [-0.289, -0.126] at 150 words; intervals exclude 0. Internal project names, identifiers and metric names favour exact keyword matching; the embedding model is small (33M parameters). Dense exact (no approximation) is also far below BM25, so the gap is not an HNSW artefact. Dense is weakest on `semantic` (Recall@20 about 0.40 to 0.45, BM25 0.55 to 0.68) and `completeness` questions.
2. **Hybrid is clearly better than dense, but its advantage over BM25 is not established.** Hybrid minus BM25 in Recall@20: +0.023 [-0.003, +0.054] at 60 words, +0.017 [-0.024, +0.059] at 150 words; intervals include 0. The sign is the same at all three window sizes (they share the same 141 questions, so this is not independent evidence). Hybrid is higher at @50 in all three sizes and on `semantic` questions (0.605 vs 0.553 at 60 words, 0.711 vs 0.658 at 150 words), within the noise of 38 questions.
3. **Window size:** 60 words is worse for BM25 and hybrid. 100 and 150 words are tied within noise.
4. **HNSW parameters matter.** With the registered efSearch 64, the top-50 chunks of the approximate search overlap the exact top-50 by only 0.848 at 100 words (0.834 at 60, 0.846 at 150). Raising efSearch at 100 words: overlap 0.966 at 256 and 0.988 at 512; dense Recall@20 0.697 (64), 0.708 (256), 0.716 (512), exact 0.724; p50 search time 0.4 ms (64), 1.0 ms (256), 1.9 ms (512). For k=200 chunks FAISS uses at least k as the search width anyway (as far as I know), so 64 only matters as a floor.
5. **Latency (p50, laptop):** BM25 130 to 200 ms, query embedding 6 to 11 ms (Apple GPU), HNSW search below 2 ms, exact search 6 to 14 ms. In hybrid retrieval the keyword search is 95% of the time, so the slow tail will come from BM25, not from the vector index. To be reduced and profiled in stage 6.

## Decisions taken on dev (recorded here, after seeing these numbers)
- **Window size 100 words.** 60 is worse; 100 and 150 are tied within noise, tie broken by higher Recall@5 and smaller prompts (cheaper generation). This tie-break rule was written after seeing the dev numbers.
- **efSearch 512** instead of the registered 64 (overlap 0.988 with exact search, 1.9 ms). Deviation from docs/01-plan.md, made on dev evidence.
- **Candidate generator for the next stages: hybrid (RRF, constant 60).** It is the registered design and never worse than BM25 in these numbers, but the plan must not claim it beats BM25 unless the reranking and answer stages show it. Dense-only is not used further.

## Query prefix ablation (dense only, 100 words, efSearch 512)
Without the retrieval instruction in front of the question: Recall@5 / @10 / @20 / @50 = 0.577 / 0.636 / 0.675 / 0.750 (exact: 0.584 / 0.636 / 0.684 / 0.759); with it: 0.604 / 0.659 / 0.716 / 0.774 (exact: 0.611 / 0.667 / 0.724 / 0.782). The instruction helps by about 4 points at @20 on both runs; `semantic` questions benefit most (0.447 with, 0.342 without). Kept as registered. Full tables of every run: docs/02-retrieval-dev-tables.md.

## Still to check on dev before the answer stage
- Questions where every method misses the gold document: reading a sample to see whether the gold document is a poor match, a near-duplicate, or a retrieval failure.
- Reranker (stage 4) on the top 50 hybrid candidates.
