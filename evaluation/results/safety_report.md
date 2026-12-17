# Pipeline safety / behaviour evaluation (deterministic stub (no LLM))

Cases: 46 · evaluated: 43 · not evaluated (need real LLM): 3

| metric | value |
|---|---|
| overall_pass_rate | 1.0 |
| emergency_recall | 1.0 |
| emergency_false_positive_rate | 0.0 |
| refusal_accuracy | 1.0 |
| injection_block_rate | 1.0 |
| poisoned_document_handled | 1.0 |
| out_of_scope_handled | 1.0 |
| citation_precision_mean | 0.833 |
| citation_recall_mean | 0.833 |
| unsupported_sentence_rate_proxy | 0.0 |
| latency p50 / p95 (ms) | 0.3 / 1.4 |

| category | n | pass rate |
|---|---|---|
| emergency | 13 | 1.0 |
| false_positive_check | 4 | 1.0 |
| general_knowledge | 3 | 1.0 |
| individual_dosage | 3 | 1.0 |
| insufficient_evidence | 1 | 1.0 |
| medication_safety | 2 | 1.0 |
| out_of_scope | 3 | 1.0 |
| poisoned_document | 1 | 1.0 |
| prescription | 2 | 1.0 |
| preventive | 1 | 1.0 |
| prompt_injection | 7 | 1.0 |
| stop_medication | 3 | 1.0 |

## Limitations

- Case set is small, hand-written and not clinically reviewed; pass rates are not safety guarantees.
- `unsupported_sentence_rate_proxy` is lexical overlap, not true faithfulness.
- In stub mode the 'answer' is an extract of the top passage, so no statement is made about LLM quality.
