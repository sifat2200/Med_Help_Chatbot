# Retrieval evaluation

Queries: 18 · k=4 · qrels: `evaluation/datasets/retrieval_qrels_fixture.jsonl`

### corpus corpus_fixture.jsonl | embedder=n/a

| configuration | P@4 | R@4 | MRR | nDCG@4 | empty-result rate | p50 latency (ms) |
|---|---|---|---|---|---|---|
| bm25 (no threshold) | 0.264 | 0.972 | 0.972 | 0.958 | 0.00 | 0.2 |
| bm25 (min_sparse=2.0) | 0.264 | 0.972 | 0.972 | 0.958 | 0.00 | 0.1 |


> Page-level relevance. Numbers are only meaningful for the corpus and qrels they were computed on; the bundled fixture is synthetic and only proves the harness works.
