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
2. Ingestion: chunking (3 sizes), local embedding model, vector store (Qdrant embedded, HNSW parameters recorded).
3. Retrieval: BM25 alone, dense alone, hybrid with reciprocal rank fusion. Metrics: Recall@k, Precision@k against the gold documents.
4. Reranking: local cross-encoder over the top candidates; compare with and without.
5. Answering with enforced citations: the model returns answer claims with document id and verbatim quote; code checks each quote against the retrieved chunk (same idea as the grounding check in doc-intel-pipeline); unsupported claims are removed or flagged. Metrics: correctness and completeness (benchmark judge if the harness is usable, else an LLM judge with a written rubric), citation validity rate.
6. Serving and latency: local FastAPI endpoint; p50/p95/p99 per stage (retrieve, rerank, generate) over at least 200 queries; README, error analysis, limitations.

## Tools
Python 3.11+, uv. Embedding and reranker: open-source local models (no API cost). Vector store: Qdrant in embedded mode. Keyword search: BM25. Generation and judge: Claude via the Anthropic API (the only paid part; the key stays in the shell, never in files).

## Out of scope
Cloud deployment, fine-tuning, multilingual retrieval, access control.

## Decisions after reading the dataset card (stage 1, before any experiment)

Facts checked on the dataset card (Hugging Face, `onyx-dot-app/EnterpriseRAG-Bench`; a copy `SJChen02/EnterpriseRAG-Bench` has the same two parquet files, 1.41 GB): 511,962 documents in 9 sources (Slack 285,605; Gmail 121,390; Linear 35,308; Google Drive 25,108; HubSpot 15,017; Fireflies 10,173; GitHub 8,052; Jira 6,120; Confluence 5,189) and 500 questions in 10 types (basic 175, semantic 125, intra-document reasoning 40, project related 40, constrained 30, conflicting info 20, completeness 20, miscellaneous 20, high level 10, info not found 20). Question fields: question_id, question_type, source_types, question, expected_doc_ids, gold_answer, answer_facts. Document fields: doc_id, source_type, title, content.

**Subset.** 50,000 documents: every gold document (expected_doc_ids of all 500 questions) plus random distractors, stratified by source type in proportion to the full corpus, seed 42. Random on purpose: distractors picked with one retriever would favour the other. Consequence: the corpus is about 10% of the original, so retrieval is easier than on the full benchmark and numbers are NOT comparable with the leaderboard. This is stated in the README.

**Split.** 150 dev and 350 test questions, stratified by question_type, seed 42. Retrieval and prompt choices are made on dev. Test is run once per final configuration at the end.

**Chunking.** Word windows of 100, 200 and 350 words with 20% overlap; a document shorter than the window stays whole; title is prepended to every chunk. First plan was 150/300/600 words; changed after the length statistics of the subset (median 3,000 to 11,000 characters, about 500 to 1,800 words per document) because 600 words is about 800 tokens, above the 512-token input limit typical for small embedding models (to be confirmed for the chosen model): the tail of each chunk would be cut silently. The change was made before any evaluation. Expected chunk counts at 50,000 documents: about 560k, 280k and 160k; embedding speed on this laptop is measured first (stage 2) and the sizes tested on the full subset are reduced if it is too slow.

**Retrieval metrics (document level).** Chunk hits are mapped to document ids and deduplicated in rank order. Recall@k for k in 5, 10, 20, 50 and Precision@5, over questions that have gold documents (470 of 500: 30 questions have no gold document: 20 "info not found", scored on abstention instead, and 10 "high level", scored on answers only (confirmed in `stats.json`)). Hybrid = reciprocal rank fusion of BM25 and dense rankings, constant 60, no tuning of the constant. Rerank: top 50 candidates to a cross-encoder, keep top 5 for the prompt.

**Answer metrics.** Following the dataset's definition, overall score = mean(correct x completeness): correct is binary, completeness is the fraction of `answer_facts` present in the answer. The judge is Claude with a fixed written rubric (the leaderboard uses another judge model and the full corpus, so absolute scores are not comparable). Extra metrics: citation validity (share of citations whose quote is found in the cited chunk), abstention on "info not found" questions, share of answers with at least one valid citation.

**Budget.** Retrieval experiments cost nothing (local models). Generation plus judging is roughly 1 to 2 cents per question per configuration; a full run over 350 test questions is a few dollars. Generation is run only for the best 2 or 3 retrieval configurations and a baseline.

**Benchmark content stays out of this repository.** The dataset card asks that benchmark data never appears in training corpora (it carries a canary string). `data/` is git-ignored and no question, document or gold answer text is committed or quoted in the docs.

**Data notes from building the subset.** The corpus has 511,962 rows but 511,958 unique doc_ids: four ids are repeated, and two of those fall in the subset with different content. One of the two is a gold document (question qst_0413, type conflicting_info): its two versions differ (one says a 72-hour grace window and about 1.2k USD monthly spend, the other 5 business days and about 0.9k USD) and the gold answer follows the first. Keeping only one version would silently drop evidence, so the rule, fixed before any retrieval result: a repeat with identical content is skipped; a repeat with different content is kept as a second document `<id>~v2`; evaluation maps any version to the base id (`base_id`), so retrieving either version counts as retrieving the gold document. The subset therefore has 50,002 rows for 50,000 doc_ids. This looks like an id collision in the benchmark data (the card says near-duplicates with updated facts are part of the noise by design, but they should have distinct ids). 722 distinct gold documents cover the 470 questions that have gold.
