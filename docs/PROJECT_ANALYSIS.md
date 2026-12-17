# Project analysis

Analysis of the repository **as received** (before any change), the problems found, and the architecture that replaced it.
Note: the task text referred to a folder called `End-to-end-Medical-Chatbot-using-Llama2-main`; the repository actually
inspected was `Med_Help_Chatbot-main` (the NSU CSE299 "MedHelp" project). The technologies in the brief were verified against the code and match.

## 1. Existing architecture (as received)

```
Browser (chat.html, jQuery/Bootstrap from CDNs)
   │  POST /get  (form field msg)
   ▼
Flask app.py ── RetrievalQA(stuff, k=2) ──► Pinecone (langchain_community wrapper, index "medhelp")
                         │                          ▲ embeddings: all-MiniLM-L6-v2 (384-d)
                         ▼
          CTransformers → llama-2-7b-chat.ggmlv3.q4_0.bin (temperature 0.7, 512 new tokens)
```

Verified stack: Python 3.11 (README), Flask, LangChain 0.2.3, CTransformers 0.2.27, sentence-transformers 2.6.1, Pinecone client 3.1.0, pypdf.

Workflow: `store_index.py` loads `data/*.pdf` → 300-char chunks (50 overlap) → embeds → `from_texts` to Pinecone (text only, **no metadata**).
`app.py` retrieves 2 chunks, stuffs them into a prompt, Llama 2 answers, the plain text is returned to the browser.

## 2. Problems identified

| # | Area | Finding | Severity |
|---|---|---|---|
| 1 | Secrets | A live Pinecone API key was hard-coded in `trials.ipynb` | High (must be revoked) |
| 2 | Security | `app.run(host="0.0.0.0", debug=True)`: the Werkzeug debugger allows remote code execution | High |
| 3 | Safety | The prompt told the model to *"suggest the most appropriate medicine(s) and dosage/duration"*, i.e. prescribing | High |
| 4 | Safety | No emergency handling, no refusal logic, no output checks, no injection defence | High |
| 5 | Security | Frontend inserted user text and bot output with string concatenation into HTML (XSS) | High |
| 6 | Correctness | `store_index.py` wrote to namespace `medhelp-namespace`; `app.py` queried the default namespace, so retrieval could return nothing | High |
| 7 | Correctness | Code imported `src.helper` / `src.prompt` and Flask expected `templates/` + `static/`, but files were flat in the root; `data` and `model` were *files*, not folders; the app could not start | High |
| 8 | RAG quality | No metadata stored, so no citations were possible; 300-char chunks cut mid-sentence; k=2; no score threshold, so irrelevant text was always fed to the model; no fallback when nothing relevant exists | Medium |
| 9 | Correctness | Route function `index()` shadowed the Pinecone `index` variable | Low |
| 10 | Privacy | Full user questions, retrieved chunks and bot answers were printed to stdout | Medium |
| 11 | Docs | README port (5000) ≠ actual port (8080); README referenced SECURITY.md / CONTRIBUTING.md that did not exist; empty LICENSE | Low |
| 12 | Frontend | CDN scripts before `<!DOCTYPE>`, jQuery loaded 3×, third-party avatar images, no loading/error state, no disclaimer, no mobile layout | Medium |
| 13 | Reproducibility | No tests, no Docker, no evaluation, generated egg-info files lying in the root | Medium |

## 3. Technical limitations that remain (inherent to the chosen stack)

* **Llama-2-7B-chat (GGML q4_0) is a weak medical model.** It can still misread context; the safety layer reduces, but cannot remove, that risk.
* **CPU inference is slow** (seconds to tens of seconds per answer) and the model needs ~4-5 GB RAM per process.
* **2048-token context window**: this caps how much evidence and history can be supplied (see `Settings.context_length`, `_fit_context`).
* **GGML v3 format** is legacy; `ctransformers==0.2.27` is unmaintained. Migrating to GGUF + `llama-cpp-python` is a sensible future step (not done: it changes the model-loading dependency).
* **`pinecone-client` is the deprecated package name** of the `pinecone` SDK; the pinned 3.1.0 still works.
* Knowledge is only as good as the PDFs supplied (the original used a Gale Encyclopedia of Medicine PDF, which is not included in this repository and may be copyrighted).

## 4. Proposed / implemented architecture

```
Browser (templates/chat.html + static/app.js, self-hosted, textContent-only rendering)
   │ POST /api/chat {message}      (session cookie: random 128-bit id, HttpOnly)
   ▼
Flask app.py ─ rate limit ─ security headers ─ JSON logging/metrics ─ /health /metrics
   ▼
src/rag.py  RAGPipeline
   1 validate input ─► 2 EMERGENCY detector (stop: static urgent guidance, no LLM)
   ─► 3 prompt-injection screen ─► 4 prescribe / personal-dose / stop-medication refusal
   ─► 5 retrieval (src/retrieval.py): dense (Pinecone) + BM25 → RRF fusion → thresholds → dedupe → [cross-encoder]
        retrieved text screened for injected instructions (treated as untrusted)
   ─► 6 nothing usable? honest "not enough information" (no LLM call)
   ─► 7 prompt (src/prompt.py): fixed rules + delimited <documents>/<conversation> + Llama-2 [INST] format
   ─► 8 CTransformers Llama 2 (src/llm.py, lazy, locked)
   ─► 9 output validation (dosage/diagnosis/stop-medication/prompt-leak/URL) + citation-marker sanitising
   ─► citations attached from the retrieved chunks (source, page, section, excerpt)
src/memory.py: per-session history (turns/TTL/session caps), `none` backend available.
```

Design decisions worth knowing:

* **RetrievalQA was replaced** by an explicit pipeline. Safety gating, citation attachment, memory and per-stage timing cannot be expressed cleanly in `RetrievalQA`. LangChain is still used for the CTransformers LLM wrapper; the embedding model is unchanged (MiniLM) but is called through `sentence-transformers` directly so query-embedding caching and model-specific prefixes are possible.
* **Pinecone is used through its client** so that metadata (source/page/section) is stored and read back. `store_index.py` and the app now share one namespace setting.
* **Everything external is injectable**, so the full pipeline is tested with fakes (no paid API, no 4 GB model).

## 5. Implementation roadmap (as executed)

1. Restore a runnable layout (src/, templates/, static/, data/, model/), redact the leaked key.
2. Safety, privacy, prompt: `src/safety.py`, `src/prompt.py`, `src/memory.py`, `src/logging_setup.py`.
3. Retrieval & citations: `src/helper.py`, `src/retrieval.py`, `src/citations.py`, `store_index.py`.
4. Evaluation & benchmark: `evaluation/`.
5. Frontend: `templates/chat.html`, `static/`.
6. Tests (`tests/`), Docker, documentation.

Open items are tracked in the README's *Status* section and in the final report.
