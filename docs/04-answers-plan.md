# Stage 5: answers with enforced citations (plan, written before any API run)

## Setup (fixed before the first run)
- Retrieval: hybrid RRF candidates (decided in docs/02), window 100, efSearch 512, no reranker (docs/03). The model sees the top **5 chunks**, labelled S1..S5; the document id is shown as context.
- Generator: `claude-sonnet-5-5`, structured output (answered, answer, claims[text, source, quote]), effort medium. Prompt: `prompts/answer_v1.txt`.
- Citation check in code: a claim is valid only if its source label exists and its quote occurs verbatim (normalized: NFKC, case, whitespace; "..." fragments in order) in that passage. Invalid claims trigger one retry with the failure listed; claims still invalid after the retry are dropped; an answer left with no valid claim becomes an abstention.
- Judge: `claude-sonnet-5-5` with a fixed rubric (`prompts/judge_v1.txt`): `correct` binary against the gold answer, one boolean per entry of `answer_facts`; score = correct x (facts present / facts). Same definition as the benchmark, different judge model, so absolute numbers are not comparable with the leaderboard. The judge sees question, gold answer, facts and candidate answer, not the passages.
- Known bias: generator and judge are the same model family; a judge can favour its own style. I do not correct for it; it is a limitation.
- Questions: all 150 dev questions, including the 10 with no gold documents that are not in the retrieval metrics (info not found, high level). Test split: not touched.

## Metrics
overall (mean score), correct rate, completeness, share answered, **citation validity** (1 - dropped claims / claims in the final attempt), share of answers that needed a retry, abstention behaviour on `info_not_found`, tokens and cost per question.

## Rules
- Prompts and rubric stay as above for the dev run. If an error analysis shows a prompt problem, a changed version gets a new file name (`answer_v2.txt`) and both results are reported.
- Failures (API errors, invalid JSON) are counted, not hidden.
- Per-type groups have 6 to 52 questions: descriptive only.
- Before generating more than a smoke test, check the first 5 answers by hand against their passages.

## Cost expectation
About 2.5k to 4k input tokens and a few hundred output tokens per answer, plus a small judge call: roughly 1 to 2 cents per question, a few dollars for dev.
