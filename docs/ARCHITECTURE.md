# MedHelp Architecture

See also `docs/PROJECT_ANALYSIS.md` (before/after) and the diagram in the README.

## Request flow (`POST /api/chat`)
1. **Flask** (`app.py`): rate limit → JSON body check → session cookie (random id) → `RAGPipeline.answer`.
2. **Gates** (`src/safety.py`, no LLM): input validation → emergency detection (static urgent guidance) → prompt-injection screen → refusal of prescribing / personal dosing / stop-medication requests.
3. **Retrieval** (`src/retrieval.py`): query = question (+ previous user question for short follow-ups) → dense search (Pinecone if its key works, otherwise the local `data/embeddings.npy` via `LocalDenseRetriever`; query vectors come from the ONNX MiniLM in `src/onnx_embed.py`) and BM25 over `data/chunks.jsonl` → reciprocal-rank fusion → score thresholds → near-duplicate removal → optional cross-encoder → top-k. Dense failures degrade to BM25. Retrieved passages containing instruction-like text are dropped.
4. **No usable context** → fixed honest fallback; the LLM is not called.
5. **Generation** (`src/prompt.py`, `src/llm.py`): `.gguf` models run in llama.cpp, `.bin` in ctransformers; the system rules are evaluated once at start-up and reused; fixed system rules; passages numbered `[1]..[n]` inside `<documents>`, history inside `<conversation>`, both declared untrusted; Llama-2 `[INST]` format; prompt fitted to the 2048-token window.
6. **Post-processing** (`src/safety.py`, `src/citations.py`): output validation (individual dosing, prescribing, diagnosis claims, stop-medication, prompt leakage, unsupported URLs) → invalid `[n]` markers removed → citations built from retrieved chunks → standing emergency footer for personal symptom messages.
7. **Memory** (`src/memory.py`): turns stored per session (answers stored *without* the footer), bounded by turns/TTL/sessions.

## Streaming (`POST /api/chat/stream`)
NDJSON lines: `{"type":"status","stage":"searching|writing"}`, `{"type":"token","text":...}`, then one `{"type":"result", ...}` with the validated answer and citations. Tokens are a draft: they are checked while they grow (generation is cut short on a safety violation) and the `result` replaces them; the browser never keeps an unfinished draft. `/api/chat` is unchanged.

## Knowledge base (`store_index.py`)
PDFs → text (pypdf) → scanned pages OCR'd with Tesseract (cached in `data/ocr_cache/`) → cleaned, section-aware chunks → `data/chunks.jsonl` → MiniLM vectors → `data/embeddings.npy` (+ `.meta.json` with a digest of the chunk ids, so a stale file is ignored) → Pinecone only if a working key is configured. `data/source_titles.json` maps file names to readable titles shown in citations.

## Components
| File | Responsibility |
|---|---|
| `app.py` | app factory, routes, security headers, rate limiting, error handlers, health/metrics, real-service wiring (`build_pipeline`) |
| `store_index.py` | offline ingestion: validate PDFs, clean, section-aware chunk, dedupe, write JSONL, embed, upsert with metadata |
| `src/config.py` | every setting from environment variables |
| `src/helper.py` | PDF loading/validation, cleaning, chunking, dedupe, `Embedder` (cache + prefixes) |
| `src/retrieval.py` | `BM25Retriever`, `PineconeRetriever`, `HybridRetriever`, fusion, thresholds, reranker |
| `src/rag.py` | orchestration, timing, metrics, memory writes |
| `src/safety.py`, `src/prompt.py`, `src/citations.py`, `src/memory.py`, `src/logging_setup.py`, `src/llm.py` | as named |
| `src/prescription.py` | photo intake (validate, strip metadata), OpenCV clean-up + de-skew, Tesseract OCR, medicine-name matching, extractive source lookup |
| `templates/chat.html`, `static/app.js`, `static/style.css` | UI (self-hosted, textContent-only) |
| `evaluation/` | metrics, benchmark cases, probes, retrieval/pipeline harnesses |

## Prescription photo flow (separate from the chat pipeline; no LLM involved)
```text
photo ─► POST /api/prescription/scan ─► size/type/pixel checks ─► decode into a clean RGB buffer (metadata dropped)
      ─► OpenCV: grayscale, scale, de-skew, CLAHE + adaptive threshold ─► Tesseract (local) ─► words + confidence
      ─► match against the lexicon (exact = pre-selected; misspelt = "uncertain"; near-ties never guessed)
      ─► browser shows NAMES only ─► user ticks / corrects / adds names
      ─► POST /api/prescription/explain ─► for each name: retrieve, keep only passages that mention it, drop injected
         passages, drop sentences with doses/schedules ─► quoted text + citations (nothing generated)
```
The image and OCR text live only in the request. Logs carry sizes, counts and timings. The reader never judges a prescription.

## Design constraints worth remembering
* One gunicorn worker: the model and the in-memory sessions live in the process.
* Everything external is injected so tests run offline.
* Changing the embedding model requires changing `EMBEDDING_DIM` and re-indexing.
