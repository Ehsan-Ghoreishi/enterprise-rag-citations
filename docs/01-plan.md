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
