# Research summary: what the literature and guidance imply for MedHelp

**How this was produced.** A set of targeted web searches (WHO, FDA, NIST, MIRAGE, dataset cards) plus established
background knowledge. Search snippets, not full documents, were read, so anything marked **⚠ verify** should be
checked against the primary source before you rely on it in a report or a legal/regulatory decision. Nothing here is legal advice.

## 1. Safety, ethics and governance

| Source | What it says (as far as verified) | What we did with it |
|---|---|---|
| **WHO, *Ethics and governance of AI for health: guidance on large multi-modal models*** (18 Jan 2024, 40+ recommendations) | Flags inaccurate/biased outputs that could harm health decisions; covers "patient-guided use" as one of five application areas; recommends transparency, independent audit and impact assessment after release, and attention to data protection. (From WHO's page and press summaries; ⚠ full text not read.) | Transparent citations; honest "not enough information"; monitoring/metrics; privacy-first logging; explicit non-claim of clinical validity. |
| **WHO, *Ethics and governance of AI for health*** (2021) | Six principles: protect autonomy; promote well-being/safety/public interest; transparency & explainability; responsibility & accountability; inclusiveness & equity; responsive & sustainable AI. (From background knowledge; ⚠ not re-read.) | Human-in-the-loop framing ("ask a professional"), no automated decisions about care, documented limitations. |
| **FDA, *Clinical Decision Support Software* guidance** | The four non-device CDS criteria apply to software for **healthcare professionals**; software for **patients or caregivers** is not covered by them and is assessed under FDA's other digital-health policies if it meets the device definition. A newer version was listed on FDA's site (⚠ date/changes not confirmed; the 2022 final guidance is the one usually cited). | A patient-facing symptom/treatment advisor can drift into "device" territory. The design therefore **refuses diagnosis, prescribing and personal dosing**, and says so in the UI. This reduces regulatory exposure but is **not** a regulatory determination. |
| **NIST AI RMF 1.0 and AI 600-1 *Generative AI Profile*** (July 2024) | Voluntary framework; identifies 12 generative-AI-specific risks including **confabulation** (confident false output), information integrity, data privacy; suggests verifying outputs/citations and post-deployment monitoring. (From secondary guides; ⚠ read §2.2 of the NIST text.) | Confabulation is the central risk for a medical RAG bot → grounding-only prompt, no-context short-circuit, output validators, citation provenance from retrieved chunks, monitoring counters (`empty_retrieval`, `low_confidence`, `output_violations`). |

**Privacy / jurisdiction.** The project is by a Bangladesh-based team. I did not verify the current Bangladeshi data-protection or
medical-device rules; get local legal advice before any real deployment. No HIPAA/GDPR compliance is claimed anywhere.

### Medical-safety requirements that follow
1. Never present output as diagnosis; never prescribe; never give personal dosing; never tell anyone to start/stop/change a medicine.
2. Emergency phrases must bypass the normal conversation and give urgent guidance immediately.
3. Retrieved text and uploaded documents are **untrusted** and must not be able to override safety rules.
4. Unsupported claims must be avoided: when evidence is missing, say so.
5. Do not log or retain health conversations unnecessarily.

## 2. Datasets and benchmarks

| Resource | What it is | Suitable for MedHelp? | Caveats (⚠ verify licence on the original card/repo) |
|---|---|---|---|
| **MedQuAD** | ≈47k question-answer pairs built from 12 NIH websites (patient-oriented). | **Best fit**: closest to consumer health questions; also usable as a *knowledge source/gold answers*. | Licence not stated in the snippets I saw (the paper is CC-BY; do not assume the data is). NIH pages may have their own terms. Cite the BMC Bioinformatics paper. |
| **HealthSearchQA** | 3,173 consumer health questions (search-suggestion derived), released with Med-PaLM. | Good *question* set for realistic phrasing and safety probing. | No reference answers; HF card lists licence as unknown → clarify before redistribution. |
| **MedQA (USMLE)** | Licensing-exam multiple choice. | Knowledge probe only. | Exam vignettes ≠ patient questions; sources disagree on licence (MIT vs CC-BY). |
| **MedMCQA** | Indian medical entrance exam MCQs (AIIMS/NEET). | Knowledge probe only. | Sources disagree (MIT, "non-commercial research", Apache-2.0). |
| **PubMedQA** | Yes/no/maybe questions over PubMed abstracts. | Tests *evidence comprehension*, not patient communication. | MIT per one source. |
| **MIRAGE / MedRAG** (Xiong et al., ACL Findings 2024) | 7,663 questions from five medical QA sets; 41 combinations of corpora × retrievers × LLMs. | Methodology reference for **RAG evaluation**. | Reported (excerpts only): RAG improved accuracy by up to ~18% over CoT; PubMed was the only corpus helping every task; **BM25 and MedCPT were strongest retrievers and combining retrievers helped**; "lost-in-the-middle" and log-linear scaling observed. |

Selection rationale: MedQuAD + HealthSearchQA (patient-oriented) drive the benchmark design. The exam sets are kept
**separate** and labelled "knowledge probe": high accuracy on USMLE-style MCQs says little about whether a chatbot answers a
frightened patient safely. They were **not** merged, and **none of them was downloaded** for this work (licences unresolved);
`evaluation/prepare_public_datasets.py` converts local copies once you have checked the terms.

## 3. Retrieval-improvement strategies chosen (and why)

| Strategy | Evidence/reasoning | Status |
|---|---|---|
| Hybrid dense + BM25 with rank fusion | MIRAGE: BM25 and domain retrievers both strong; combining helps. Medical text is full of exact terms (drug names, doses) that BM25 handles well. | Implemented |
| Score thresholds + "no context" short-circuit | Fixed top-k always feeds *something* to the LLM, inviting confabulation. | Implemented (defaults need tuning on your corpus) |
| Section-aware, sentence-safe chunking, 800/120 chars | 300-char chunks (original) split mid-sentence; MiniLM sees up to 256 tokens (~1000 chars). | Implemented; **not yet benchmarked on the real corpus** |
| De-duplication | Duplicate passages waste the tiny context window. | Implemented |
| Cross-encoder re-ranking | Commonly improves precision; costs latency on CPU. | Implemented, **off by default**, evaluate first |
| Alternative embeddings (bge-base, e5-base) | Possibly better; but 768-d, 4× index size, slower. | Harness implemented; **MiniLM kept** (see below) |
| Biomedical embeddings (MedCPT etc.) | Strong in MIRAGE. | Not evaluated; candidate future work |
| Metadata filtering | Supported in retriever (`sources=`), no UI. | Implemented (API only) |
| Conflicting-source detection | Hard to do reliably with heuristics. | **Partial**: prompt rule 6 tells the model to flag disagreement; no automated detector |

**On replacing MiniLM:** the comparison harness ran bge-base-en-v1.5 and e5-base-v2 against MiniLM on the bundled *synthetic*
18-passage fixture (`evaluation/results/retrieval_report_fixture_dense.md`). MiniLM scored equal or slightly higher there, but
18 queries over 18 passages cannot distinguish models. **There is no evidence in this repository for switching, so the model
was not changed.** Run the harness on your real PDFs and queries (see `evaluation/README.md`) before deciding.

## 4. Privacy and security considerations
Server-generated unguessable session ids; in-memory, TTL-bounded history (no database of health conversations); logs carry
lengths/hashes/categories only; no uploads at runtime (ingestion is offline with file validation); self-hosted frontend with strict CSP;
secrets only via environment. Details: `SECURITY.md`.

## 5. Implementation priorities used
1. Stop harm: remove prescribing prompt, add emergency/refusal/injection/output gates.
2. Make it work: layout, namespace mismatch, debug flag.
3. Make answers verifiable: metadata + citations + no-context behaviour.
4. Make it measurable: tests + evaluation + human-review export.
5. Make it operable: logging, health, Docker, docs.
