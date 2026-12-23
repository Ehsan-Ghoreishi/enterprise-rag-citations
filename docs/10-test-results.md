# Test results (one run, protocol in [09](09-test-protocol.md))

350 test questions, final configuration, no change to prompts, retrieval or judge after the first answer was generated. 350 answers, 0 errors. Cost: generation $5.84, judge $1.32.

## Answers

| | dev (150 questions, chosen configuration) | **test (350)** |
|---|---|---|
| overall = mean(correct x completeness) | 0.499 [0.419, 0.580] | **0.545 [0.494, 0.597]** |
| correct | 0.520 | 0.566 |
| completeness | 0.599 | 0.620 |
| share answered | 0.860 | 0.846 |
| citation validity | 0.996 | 0.996 |
| answers with a retry | 0.067 | 0.040 |

The test score is not lower than dev; the intervals overlap, so no difference is claimed. The judge is Claude, not the benchmark's judge, and the corpus is a 10% subset: **not comparable with the public leaderboard**.

| type | n | overall | correct | completeness | answered |
|---|---|---|---|---|---|
| basic | 123 | 0.749 | 0.764 | 0.760 | 0.911 |
| semantic | 87 | 0.211 | 0.230 | 0.260 | 0.678 |
| intra-document reasoning | 28 | 0.821 | 0.821 | 0.889 | 0.964 |
| project related | 28 | 0.066 | 0.107 | 0.381 | 1.000 |
| constrained | 21 | 0.545 | 0.571 | 0.865 | 1.000 |
| completeness | 14 | 0.179 | 0.214 | 0.356 | 1.000 |
| conflicting info | 14 | 0.865 | 0.929 | 0.906 | 1.000 |
| miscellaneous | 14 | 0.857 | 0.857 | 0.881 | 0.929 |
| info not found | 14 | 1.000 | 1.000 | 1.000 | 0.214 |
| high level | 7 | 0.464 | 0.571 | 0.464 | 0.714 |

Small groups move a lot between dev and test (conflicting info 0.397 to 0.865, completeness 0.653 to 0.179); treat any type with fewer than about 30 questions as descriptive only.

## Where the points go (from `error_analysis.py`, 329 questions with gold documents)

- A gold document was among the 10 passages for 274 questions (0.833). Mean score 0.633 with it, 0.000 without it.
- **semantic:** in 42 of 87 questions no gold document reached the context. This is a retrieval failure; dense retrieval does not rescue paraphrased questions here (below).
- **project related:** a gold document was in the context for all 28 questions, yet 25 were judged wrong. The failure is after retrieval. The likely cause, from reading four dev cases, is that the answer needs several documents and many facts and only part of them reaches the context; this was not verified on test.
- **completeness:** 9 of 14 wrong with a gold document in the context, same likely cause, not verified.
- Questions without any gold document: of the info-not-found type, 11 of 14 abstained; the other 3 answered with a caveat and were judged correct.

## Retrieval on test (`eval_retrieval.py`, document level, lists 200 deep)

| method | R@5 | R@10 | R@20 | R@50 | P@5 |
|---|---|---|---|---|---|
| BM25 | 0.765 | 0.836 | 0.896 | 0.932 | 0.220 |
| dense (HNSW) | 0.594 | 0.656 | 0.706 | 0.762 | 0.167 |
| dense exact | 0.600 | 0.662 | 0.712 | 0.769 | 0.168 |
| hybrid (RRF) | 0.737 | 0.816 | 0.867 | 0.932 | 0.208 |

Recall@20 minus BM25: hybrid **-0.029 [-0.058, -0.003]**, dense -0.190 [-0.238, -0.148]. HNSW (efSearch 512) matches 0.989 of the exact top-50.

### The dev choice of hybrid did not hold on test

On dev, hybrid and BM25 could not be separated (Recall@20 0.879 against 0.866, interval of the difference including 0, docs/02), and hybrid was kept because it was the registered design and did not look worse. On the 350 test questions hybrid is **worse** than BM25 at Recall@20, with an interval just below 0, and its point estimates are lower at Recall@5 and @10. Adding the small embedding model (bge-small) to BM25 does not help on this corpus. The test run is not repeated with BM25 only: that would be tuning on test. It is the first thing to try on new held-out questions or with a larger embedding model.

## What this does not show
- Whether BM25-only context would give better answers (not run).
- Behaviour on the full 500k-document corpus, or with another generator or judge.
- Reliability of the judge against human labels: it is repeatable (dev, identical verdicts), but it was not validated against people.
