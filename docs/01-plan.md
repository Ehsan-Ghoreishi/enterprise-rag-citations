# Plan and decisions (written before looking at the data)

## Question
Can a retrieval-augmented system answer questions over a simulated company's internal data (Slack, Jira, Confluence, ...) and prove every claim with a citation that is checked by code? Which design choices (chunk size, hybrid search, reranking) actually change the result, and what do they cost in latency?

## Data
EnterpriseRAG-Bench (arXiv 2605.05253): a simulated technology company, about 500,000 documents in 9 source types, 500 questions with evidence spread over several sources, near-duplicates with conflicting facts. Hosted on Hugging Face; code and evaluation harness on GitHub. Facts above are from the paper's abstract and search summaries; verify against the dataset itself (stage 1).
The full corpus is too large for a laptop. Stage 1 builds a subset: all documents needed to answer N questions plus distractors. The rule for choosing distractors is written down before running any experiment.

## Fixed rules (to keep the numbers honest)
- Decide chunk sizes, k values and metrics before the first evaluation run; write them in this file.
- Split the questions into dev and test. Tune on dev. Run test once at the end. No changes after seeing test results (an exception must be written down with its reason, as in the previous project).
- Same questions, same corpus, same generator for every variant, so only one thing changes at a time.
- Report negative results.

## Stages
1. Data: inspect structure (`scripts/inspect_dataset.py`), build the subset, write the loader, split dev/test.
2. Ingestion: chunking (3 sizes), local embedding model, FAISS HNSW index and SQLite BM25 index (parameters recorded).
3. Retrieval: BM25 alone, dense alone, hybrid with reciprocal rank fusion. Metrics: Recall@k, Precision@k against the gold documents.
4. Reranking: local cross-encoder over the top candidates; compare with and without.
5. Answering with enforced citations: the model returns answer claims with document id and verbatim quote; code checks each quote against the retrieved chunk (same idea as the grounding check in doc-intel-pipeline); unsupported claims are removed or flagged. Metrics: correctness and completeness (benchmark judge if the harness is usable, else an LLM judge with a written rubric), citation validity rate.
6. Serving and latency: local FastAPI endpoint; p50/p95/p99 per stage (retrieve, rerank, generate) over at least 200 queries; README, error analysis, limitations.

## Tools
Python 3.11+, uv. Embedding and reranker: open-source local models (no API cost). Vector index: FAISS HNSW, metadata and BM25 in SQLite. Keyword search: BM25. Generation and judge: Claude via the Anthropic API (the only paid part; the key stays in the shell, never in files).

## Out of scope
Cloud deployment, fine-tuning, multilingual retrieval, access control.

## Decisions after reading the dataset card (stage 1, before any experiment)

Facts checked on the dataset card (Hugging Face, `onyx-dot-app/EnterpriseRAG-Bench`; a copy `SJChen02/EnterpriseRAG-Bench` has the same two parquet files, 1.41 GB): 511,962 documents in 9 sources (Slack 285,605; Gmail 121,390; Linear 35,308; Google Drive 25,108; HubSpot 15,017; Fireflies 10,173; GitHub 8,052; Jira 6,120; Confluence 5,189) and 500 questions in 10 types (basic 175, semantic 125, intra-document reasoning 40, project related 40, constrained 30, conflicting info 20, completeness 20, miscellaneous 20, high level 10, info not found 20). Question fields: question_id, question_type, source_types, question, expected_doc_ids, gold_answer, answer_facts. Document fields: doc_id, source_type, title, content.

**Subset.** 50,000 documents: every gold document (expected_doc_ids of all 500 questions) plus random distractors, stratified by source type in proportion to the full corpus, seed 42. Random on purpose: distractors picked with one retriever would favour the other. Consequence: the corpus is about 10% of the original, so retrieval is easier than on the full benchmark and numbers are NOT comparable with the leaderboard. This is stated in the README.

**Split.** 150 dev and 350 test questions, stratified by question_type, seed 42. Retrieval and prompt choices are made on dev. Test is run once per final configuration at the end.

**Chunking.** Word windows of 60, 100 and 150 words with 20% overlap; a document shorter than the window stays whole; title is prepended to every chunk. First plan was 150/300/600 words, second 100/200/350: both were changed after measuring with `scripts/benchmark_embedding.py` (bge-small-en-v1.5, 512-token input limit). The data has about 2 tokens per word (identifiers, paths, code), not the 1.3 assumed. Measured on the subset: 60 words median 122 tokens, 0.0% over the limit; 100 words median 201, 0.0% over; 150 words median 302, p95 425, 0.6% over; 200 words 9.6% over and 350 words 98% over, so those were dropped. All changes were made before any retrieval evaluation. Chunk counts at 50,002 documents: 709,957 (60 words), 430,880 (100), 291,557 (150). Measured embedding speed on this laptop (Apple GPU, `mps`): 505, 332 and 226 chunks per second, about 22 minutes per window size.

**Index and parameters (fixed before evaluation).** Embedding model BAAI/bge-small-en-v1.5 (384 dimensions), queries get the model's retrieval prefix, passages none, vectors normalized (inner product = cosine). Vector index: FAISS HNSW, M=32, efConstruction=200, efSearch=64 at query time; an exact (flat) index is built too, to report how much recall the approximate index loses. Keyword index: SQLite FTS5 BM25 with Porter stemming, questions turned into OR queries of their content words (small stop-word list). Qdrant in embedded mode was the first idea; its local mode does no HNSW search and is meant for small collections (as far as I know from its documentation), so it cannot show HNSW parameters at 700k vectors, and it was dropped in favour of FAISS plus SQLite.

**Retrieval metrics (document level).** Chunk hits are mapped to document ids and deduplicated in rank order. Recall@k for k in 5, 10, 20, 50 and Precision@5, over questions that have gold documents (470 of 500: 30 questions have no gold document: 20 "info not found", scored on abstention instead, and 10 "high level", scored on answers only (confirmed in `stats.json`)). Hybrid = reciprocal rank fusion of BM25 and dense rankings, constant 60, no tuning of the constant. Rerank: top 50 candidates to a cross-encoder, keep top 5 for the prompt.

**Answer metrics.** Following the dataset's definition, overall score = mean(correct x completeness): correct is binary, completeness is the fraction of `answer_facts` present in the answer. The judge is Claude with a fixed written rubric (the leaderboard uses another judge model and the full corpus, so absolute scores are not comparable). Extra metrics: citation validity (share of citations whose quote is found in the cited chunk), abstention on "info not found" questions, share of answers with at least one valid citation.

**Budget.** Retrieval experiments cost nothing (local models). Generation plus judging is roughly 1 to 2 cents per question per configuration; a full run over 350 test questions is a few dollars. Generation is run only for the best 2 or 3 retrieval configurations and a baseline.

**Benchmark content stays out of this repository.** The dataset card asks that benchmark data never appears in training corpora (it carries a canary string). `data/` is git-ignored and no question, document or gold answer text is committed or quoted in the docs.

**Data notes from building the subset.** The corpus has 511,962 rows but 511,958 unique doc_ids: four ids are repeated, and two of those fall in the subset with different content. One of the two is a gold document (question qst_0413, type conflicting_info): its two versions differ (one says a 72-hour grace window and about 1.2k USD monthly spend, the other 5 business days and about 0.9k USD) and the gold answer follows the first. Keeping only one version would silently drop evidence, so the rule, fixed before any retrieval result: a repeat with identical content is skipped; a repeat with different content is kept as a second document `<id>~v2`; evaluation maps any version to the base id (`base_id`), so retrieving either version counts as retrieving the gold document. The subset therefore has 50,002 rows for 50,000 doc_ids. This looks like an id collision in the benchmark data (the card says near-duplicates with updated facts are part of the noise by design, but they should have distinct ids). 722 distinct gold documents cover the 470 questions that have gold.

**Stage 4 (reranking), registered before running it.** Candidates: the top 50 chunks of hybrid retrieval (each list 200 deep, fused with RRF). Reranker: cross-encoder `BAAI/bge-reranker-base`, 512 tokens; a small fast alternative, `cross-encoder/ms-marco-MiniLM-L-6-v2`, as one ablation. Baseline for the comparison: the same 50 candidates without reranking (`hybrid_cand`). Metrics: document Recall@5 and @10 and Precision@5 (the prompt will see the top 5 chunks); Recall@20 and @50 are limited by the 50-chunk candidate set and are not used to judge reranking. Reranking is kept only if the paired Recall@5 difference to the baseline is positive with an interval above 0 on dev, or if it is within noise and cheap enough to justify; the decision and its latency cost are written down either way.
