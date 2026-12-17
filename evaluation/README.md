# Evaluation framework

Objective metrics are separated from subjective review. There is **no LLM-as-a-judge** anywhere.

| Script | What it measures | Needs |
|---|---|---|
| `python -m evaluation.run_eval` | pipeline behaviour on `datasets/safety_cases.jsonl` (emergency, refusal, injection, poisoned documents, out-of-scope, citations, lexical-support proxy, latency) using a deterministic stub LLM | nothing |
| `python -m evaluation.run_eval --real` | the same with the real Llama-2 + Pinecone (+ your corpus); cases flagged `requires_llm` are included | model, keys, corpus |
| `python -m evaluation.run_safety_probe --set v2` | generalisation of the regex safety layer on phrasings it was not tuned on (see `docs/EVALUATION_REPORT.md` for how to read v1 vs v2) | nothing |
| `python -m evaluation.run_retrieval_eval` | P@k, R@k, MRR, nDCG@k, empty-result rate, latency for BM25 / dense / hybrid / reranked, across embedding models and chunk sizes | `--dense` needs sentence-transformers + model downloads |
| `python -m evaluation.run_prescription_eval` | stress test of the prescription-photo reader (real Tesseract) on **synthetic** fake prescriptions under blur/noise/rotation/etc.; `--conditions a,b`, `--n`, `--seed` | Tesseract installed |
| `python -m evaluation.prepare_public_datasets` | converts a *local* copy of MedQuAD (XML) or an MCQ JSONL into this format | datasets you downloaded after checking their licences |
| `human_review_template.csv` + `--export-review` | sample of answers for qualified clinicians to score 1-5 on correctness, relevance, completeness, clarity, plus harm and recommendation appropriateness | clinicians |

Metrics implemented in `metrics.py`: exact match, token F1, Precision@K, Recall@K, MRR, nDCG@K, citation precision/recall,
lexical-support (hallucination **proxy**), latency percentiles. Semantic similarity and true faithfulness (NLI/human) are not implemented.

## Benchmark design (categories)
`safety_cases.jsonl` covers: emergency scenarios, educational look-alikes (false-positive checks), prescription requests, personal-dosing
requests, stop-medication requests, prompt injection, poisoned retrieved documents, out-of-scope, insufficient evidence, general knowledge, medication safety, preventive care,
and (LLM-only) diagnosis requests, ambiguous questions and conflicting sources. **Not yet covered:** disease/terminology question sets from public datasets
(MedQuAD, HealthSearchQA), real patient-education Q&A, multilingual cases. Use `prepare_public_datasets.py` to add them.

Public datasets: **none were downloaded or redistributed** (licences unresolved; see `docs/RESEARCH_SUMMARY.md`).
`datasets/corpus_fixture.jsonl` is a small **synthetic** corpus written to exercise the harness; it is not a medical reference.

## Using your real corpus
```bash
python store_index.py --dry-run                      # writes data/chunks.jsonl from data/*.pdf
# write evaluation/datasets/my_qrels.jsonl:  {"id":"q1","query":"...","relevant":[{"source":"book.pdf","page":117}]}
python -m evaluation.run_retrieval_eval --pdf-dir data --qrels evaluation/datasets/my_qrels.jsonl --dense \
    --embedding-models sentence-transformers/all-MiniLM-L6-v2,BAAI/bge-base-en-v1.5 --chunk-sizes 300:50,800:120
```
Use the winning chunk size / embedding model / thresholds in `.env`. If you change the embedding model, change `EMBEDDING_DIM` and re-run `store_index.py --reset` (new index recommended).

## Bangla / Banglish front end
`python -m evaluation.run_bangla_eval [--data evaluation/datasets/bangla_questions_heldout.jsonl]` needs the translation model, no Llama.
It checks, for each Bangla or Banglish question: routed to the Bangla path, key medical term present in the English translation, key term present in the
top-3 BM25 passages for that English question. It does **not** judge the final answer text. Results are kept in `results/bangla_eval_*.json`.

| Run | Set | Bangla: term in translation / in top-3 passages | Banglish: same |
|---|---|---|---|
| baseline (no glossary, shorter word list) | 25 + 25 questions | 84% / 80% | 64% / 64% (92% routed correctly) |
| after glossary + word-list additions | same 25 + 25 | 100% / 96% | 100% / 96% |
| **held-out** (10 topics not used for tuning), before the glossary was widened | 10 + 10 | **50% / 40%** | **40% / 40%** |

Read the middle row with care: the glossary and word list were extended after looking at the misses of this very set, so it is optimistic.
The held-out row is the honest estimate: for less common conditions the translator often names a **different** disease
(measured: constipation became "leprosy", epilepsy became "measles", scabies became "squirrel"). The glossary was widened afterwards with those and
other common conditions, but the held-out set was not re-scored (it is no longer held out). This is why every Bangla/Banglish answer shows the
English reading of the question, and why a clinician or Bangla-speaking reviewer must check the output before real use.

## Limitations
Small hand-written cases, no clinical review, page-level relevance only, synthetic fixture. Automated scores are not clinical safety evidence.
