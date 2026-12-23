# Test run protocol (written before any test-split result exists)

## What is run
- Split: the 350 test questions of `data/split.json`. None of them has been used for any choice so far (their text was not used for latency either).
- Primary result (one run): hybrid retrieval, window 100, efSearch 512, list depth 10, top 10 chunks, no reranker, no BM25 pruning, prompt `answer_v2.txt`, fixed abstention sentence, `claude-sonnet-5-5` as generator and judge, judge prompt `judge_v1.txt`.
- Secondary (free, local): document retrieval metrics on test for BM25, dense (HNSW), dense exact and hybrid with 200-deep lists, to see whether the dev retrieval conclusions hold.

## What is reported
overall = mean(correct x completeness) with a 95% bootstrap interval, correct, completeness, share answered, citation validity, share retried, by question type; context recall (gold document among the 10 chunks); cost. Dev next to test, whatever the outcome.

## Rules
- No change to prompts, retrieval or judge after the first test answer is generated.
- Rows that end in an API error are generated again by rerunning the same command; a finished answer is never regenerated.
- Any exception is written here with its reason.

## Deviation from the plan
01-plan.md foresaw generation for a baseline configuration as well. No answer-level baseline is run on test (cost); the comparisons between configurations rest on dev. The test number therefore describes the final system and is not a comparison.
