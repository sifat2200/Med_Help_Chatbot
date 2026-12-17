# Retrieval evaluation

Queries: 18 · k=4 · qrels: `evaluation/datasets/retrieval_qrels_fixture.jsonl`

### corpus corpus_fixture.jsonl | embedder=sentence-transformers/all-MiniLM-L6-v2

| configuration | P@4 | R@4 | MRR | nDCG@4 | empty-result rate | p50 latency (ms) |
|---|---|---|---|---|---|---|
| bm25 (no threshold) | 0.264 | 0.972 | 0.972 | 0.958 | 0.00 | 0.2 |
| bm25 (min_sparse=2.0) | 0.264 | 0.972 | 0.972 | 0.958 | 0.00 | 0.1 |
| dense (no threshold) | 0.264 | 0.972 | 1.000 | 0.979 | 0.00 | 9.7 |
| dense (min_dense=0.30) | 0.264 | 0.972 | 1.000 | 0.979 | 0.00 | 0.2 |
| hybrid RRF (thresholds on) | 0.264 | 0.972 | 1.000 | 0.979 | 0.00 | 0.2 |

### corpus corpus_fixture.jsonl | embedder=BAAI/bge-base-en-v1.5

| configuration | P@4 | R@4 | MRR | nDCG@4 | empty-result rate | p50 latency (ms) |
|---|---|---|---|---|---|---|
| bm25 (no threshold) | 0.264 | 0.972 | 0.972 | 0.958 | 0.00 | 0.2 |
| bm25 (min_sparse=2.0) | 0.264 | 0.972 | 0.972 | 0.958 | 0.00 | 0.1 |
| dense (no threshold) | 0.250 | 0.917 | 0.944 | 0.923 | 0.00 | 91.9 |
| dense (min_dense=0.30) | 0.250 | 0.917 | 0.944 | 0.923 | 0.00 | 1.0 |
| hybrid RRF (thresholds on) | 0.250 | 0.917 | 0.944 | 0.923 | 0.00 | 1.1 |

### corpus corpus_fixture.jsonl | embedder=intfloat/e5-base-v2

| configuration | P@4 | R@4 | MRR | nDCG@4 | empty-result rate | p50 latency (ms) |
|---|---|---|---|---|---|---|
| bm25 (no threshold) | 0.264 | 0.972 | 0.972 | 0.958 | 0.00 | 0.5 |
| bm25 (min_sparse=2.0) | 0.264 | 0.972 | 0.972 | 0.958 | 0.00 | 0.2 |
| dense (no threshold) | 0.250 | 0.917 | 0.944 | 0.923 | 0.00 | 65.8 |
| dense (min_dense=0.30) | 0.250 | 0.917 | 0.944 | 0.923 | 0.00 | 1.0 |
| hybrid RRF (thresholds on) | 0.250 | 0.917 | 0.944 | 0.923 | 0.00 | 1.0 |


> Page-level relevance. Numbers are only meaningful for the corpus and qrels they were computed on; the bundled fixture is synthetic and only proves the harness works.
