# Stage 5: answer variants on dev and the final configuration

Same 150 dev questions, same judge and rubric for all runs (see [04](04-answers-plan.md) for the setup and [05](05-answers-dev-v1.md) for the error analysis that motivated the variants). Cost is generation plus judge.

| run | prompt | abstention shown as | K | overall [95% CI] | correct | completeness | answered | citation validity | cost |
|---|---|---|---|---|---|---|---|---|---|
| dev_v1 | v1 | empty | 5 | 0.373 [0.296, 0.450] | 0.387 | 0.463 | 0.640 | 0.996 | $2.00 |
| dev_v2 | v2 | fixed sentence | 5 | 0.407 [0.334, 0.488] | 0.427 | 0.502 | 0.873 | 0.996 | $2.56 |
| dev_v2k10 | v2 | fixed sentence | 10 | 0.499 [0.419, 0.580] | 0.520 | 0.599 | 0.860 | 0.996 | $3.24 |

Paired differences per question (`scripts/compare_answers.py`, 95% bootstrap interval):

| comparison | all 150 | without the 6 info-not-found | better / worse / equal |
|---|---|---|---|
| v2 minus v1 | +0.033 [+0.007, +0.065] | +0.014 [-0.002, +0.035] | 9 / 3 / 138 |
| v2 K=10 minus v2 K=5 | +0.092 [+0.043, +0.143] | +0.096 [+0.045, +0.149] | 21 / 4 / 125 |

Judge repeatability: judging the v1 answers a second time gave identical verdicts for all 150 questions (difference 0.000).

## Reading

- **Prompt v2 and the abstention sentence:** the +0.033 on all questions is mostly the abstention sentence. Without the info-not-found type the difference is +0.014 and the interval includes 0. The prompt change raised the share of answered questions (0.64 to 0.87) but not measurably the score. I do not claim the prompt helps.
- **K = 10 versus 5:** +0.09 with an interval clearly above 0, 21 questions better and 4 worse. This isolates the effect of context size, since prompt and abstention text are the same in both runs. Why it helps was only partly analysed: questions whose gold document is not in the context score 0 (29 of 141 in the first K=5 run), so more chunks can bring a missing document in; more fragments of an already retrieved document may matter as well. How much each contributes was not measured.
- **Citation validity** stays at 0.996 in every run. Longer context did not hurt the citation check.
- **Weak spots remain:** semantic (38 questions) 0.228, project related (12) 0.061. These multi-part and paraphrased questions still lose most points; per-type groups are small and only descriptive.
- Info-not-found shows 1.0 for 6 questions; that is 6 questions with a fixed abstention sentence, not a robust estimate.

## Decision

Final configuration for the one test run: hybrid candidates, window 100, efSearch 512, no reranker, **top 10 chunks**, prompt `answer_v2.txt`, fixed abstention sentence, `claude-sonnet-5-5` for generation and judge. The prompt choice is made on cost-neutral grounds (v2 is not measurably better than v1 but is not worse and matches the abstention behaviour); K=10 is chosen on the measured gain.

Not explored: K above 10, retrieving several chunks per document, a different generator model. Three answer configurations (and several retrieval choices before them) have now been compared on the same dev questions, so the dev numbers are slightly optimistic as an estimate of test performance. The test split has not been used.

## Correction found afterwards: retrieval depth in these three runs

`scripts/run_answers.py` called the hybrid retriever with the number of chunks given to the model (5 or 10) as the list depth, so BM25 and dense each contributed only their top 5 or 10 chunks to the fusion. The retrieval evaluation in docs/02 and 03 used lists 200 deep. The three runs above therefore used a shallower fusion than the one that was evaluated. The script now has `--depth` (default 200). How much this changes the context is measured in [07-latency-plan.md](07-latency-plan.md) (variant `full_d10` against `full_d200`); if the effect is not negligible, the dev run with K=10 is repeated with depth 200 and both are reported.
