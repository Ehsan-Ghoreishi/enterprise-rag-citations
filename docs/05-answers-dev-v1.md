# Stage 5: first answer run on dev (prompt v1, K=5), error analysis, and what is tried next

Run `dev_v1`: 150 dev questions (141 with gold documents, 9 without), prompt `answer_v1.txt`, top 5 hybrid chunks, `claude-sonnet-5-5` for generation and judge. Cost: generation $1.48, judge $0.52. No API errors.

## Result (as registered in 04-answers-plan.md)

| metric | value |
|---|---|
| overall = mean(correct x completeness) | 0.373 [0.296, 0.450] |
| correct | 0.387 |
| completeness | 0.463 |
| share answered | 0.640 |
| citation validity | 0.996 |
| answers that needed a retry | 0.027 |

By type (n in brackets, descriptive only): basic (52) 0.599, miscellaneous (6) 0.833, constrained (9) 0.485, intra-document reasoning (12) 0.417, info not found (6) 0.500, completeness (6) 0.278, conflicting info (6) 0.139, semantic (38) 0.132, project related (12) 0.000, high level (3) 0.000.

The citation mechanism works: 99.6% of claims quoted their passage verbatim without correction. Quality is limited by something else.

## Where the points go (141 questions with gold documents)

| category | n |
|---|---|
| correct and complete | 46 |
| correct, incomplete | 9 |
| abstained, gold document among the 5 passages | 29 |
| abstained, gold document not among them | 18 |
| wrong, gold document among the 5 passages | 28 |
| wrong, gold document not among them | 11 |

(plus 9 questions without gold documents: 7 abstained, 2 answered.)

- A gold document was among the 5 passages for 112 of 141 questions. When it was not, the mean score was exactly 0.000 (29 questions). When it was, 0.473.
- 57 of the 141 answers are abstentions, 29 of them although a gold document was in the context.
- I read four project-related cases. Pattern: these are multi-part questions; the model answers part of it, says the rest is not in the passages, and the judge marks it wrong. In one case all 5 passages came from a single document, so the second gold document was never shown.
- For conflicting-information questions the model said it could not name an authoritative policy; the reference gives a concrete answer (follow the standard, allow the ADR exception).

## Two things in the measurement

1. **The judge treats an empty answer inconsistently.** The six info-not-found questions were all abstained with an empty answer. The judge gave 3 of them 1.0 and 3 of them 0.0, with opposite reasoning. The reference for this question type asks the answer to say that it cannot be fully answered; an empty string does not say it, and the judge decides case by case. Judging the same answers a second time gave the same 0.500 for this type and the same overall 0.373, so this is a systematic property of the rubric applied to empty answers, not random noise; the abstention text below removes the ambiguity.
2. **Judge and generator are the same model family** (already listed as a limitation).

## Hypotheses and the changes registered for the next runs

Registered before running them. Each is a separate run on the same 150 dev questions, judged with the same rubric; all results are reported, including negative ones.

- **v2 prompt** (`answer_v2.txt`): answer the supported parts of multi-part questions and state explicitly which parts are missing; abstain only if nothing relevant is in the passages; for contradictions, say which source looks current when the passages indicate it. Hypothesis: fewer abstentions, higher completeness. Risk: more confident wrong answers.
- **Explicit abstention text**: when the system abstains, the shown answer is a fixed sentence ("The retrieved documents do not contain enough information to answer this question."). This is a product decision and removes the empty-string ambiguity in judging. v1 numbers stay as they are.
- **K = 10 chunks** instead of 5 (separate run). Hypothesis: the gold document is more often in the context. Risk: more noise, higher cost.
- **Judge repeatability**: judge the v1 answers a second time and compare with the first pass, to measure judge noise.

The test split is not touched. If several variants are close, the simpler and cheaper one is kept, and the choice is written down.
