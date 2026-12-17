# Deployment guide

Commands below match the files in this repository. Items I could **not** run in the authoring environment (no GPU,
no model file, no Pinecone key, Docker daemon not running) are marked ⚠ *unverified*.

## 1. Requirements

| Resource | Minimum | Recommended |
|---|---|---|
| CPU | 4 cores, AVX2 | 8 physical cores (`LLM_THREADS=<cores>`) |
| RAM | 8 GB free | 12-16 GB (Llama-2-7B q4_0 ≈ 4-5 GB + embedding model ≈ 0.5-1 GB + OS) |
| Disk | 10 GB | 15 GB (model 3.8 GB, torch + deps, HF cache) |
| GPU | not used | `ctransformers==0.2.27` here runs CPU-only; GPU would need a different build/runtime |
| Python | 3.10 / 3.11 (the original project used 3.11) | 3.11 |

Expect **several seconds to well over a minute per answer on CPU** depending on hardware. Not every Docker host can run the model: Docker Desktop's default
2 GB VM memory is far too small, and ARM hosts need an ARM-compatible `ctransformers` wheel (⚠ unverified).

## 2. Local installation

```bash
git clone <your repo url> && cd Med_Help_Chatbot
conda create -n medhelp python=3.11 -y && conda activate medhelp      # or: python -m venv .venv
pip install -r requirements-dev.txt                                    # ⚠ unverified resolve on Python 3.11 (old pins)
cp .env.example .env                                                   # then edit it (see §4)
```

Use 3.10-3.11 for the full stack. On the authoring machine (Windows 11, Python 3.11.9 in a venv) `pip install -r requirements-dev.txt` resolved and the whole test suite passed; the old pinned `ctransformers`/`langchain` were not tried on 3.12+ and are unlikely to work on 3.14. The unit tests alone need only Flask, pytest, pypdf, python-dotenv, Pillow and OpenCV.

## 3. Model and knowledge base

1. Download `llama-2-7b-chat.ggmlv3.q4_0.bin` from <https://huggingface.co/TheBloke/Llama-2-7B-Chat-GGML/tree/main> into `model/` (see `model/README.md`; it is git-ignored, and Llama 2 has its own licence terms).
2. Put your medical PDFs in `data/` (check you may use/redistribute them).
3. Create a Pinecone account/API key and put it in `.env` as `PINECONE_API_KEY`.
4. Build the index (also writes `data/chunks.jsonl`, the local BM25 index):
   ```bash
   python store_index.py --dry-run     # chunk + write data/chunks.jsonl only, no network
   python store_index.py               # embed + upload to Pinecone (creates index "medhelp", cosine, 384-d)
   python store_index.py --reset       # wipe the namespace first (needed after changing embedding model/dimension)
   ```

### 3b. Prescription photo reader (optional; needs the Tesseract program)

The Python packages (`pytesseract`, `opencv-python-headless`, `Pillow`) come with `requirements.txt`, but OCR itself needs the **Tesseract** program:

| OS | Install |
|---|---|
| Windows | `winget install UB-Mannheim.TesseractOCR` (installs to `C:\Program Files\Tesseract-OCR`; auto-detected, or set `TESSERACT_CMD`) |
| Ubuntu/Debian | `sudo apt-get install tesseract-ocr tesseract-ocr-eng` |
| macOS | `brew install tesseract` |
| Docker | already added to the `Dockerfile` (⚠ image build not verified) |

Without Tesseract the app still runs: `/health` shows `prescription_reader: unavailable` and the photo button reports that reading photos isn't set up (users can still type medicine names).

* **Languages:** only English (`eng`) is installed by default, which suits printed English medicine names. For Bangla text download `ben.traineddata` from <https://github.com/tesseract-ocr/tessdata_fast> into Tesseract's `tessdata` folder and set `OCR_LANGS=eng+ben`. Bangla accuracy has **not** been measured here.

* **Extra medicine names / brand names:** create `data/medicine_lexicon.txt` (not secret, so it is *not* git-ignored; commit it only if you have verified it), one entry per line: `Name` or `Brand|generic` (for example `Napa|paracetamol`); `#` starts a comment. Brand-to-generic mappings are deliberately **not** built in, because a wrong mapping would be worse than none: only add ones you have verified.
* **Printed text only.** Handwritten prescriptions generally cannot be read reliably; the UI says so and asks users to type the names.
* **Evaluate on your own images** (the bundled evaluation uses synthetic images only): `python -m evaluation.run_prescription_eval`.

### Bengali OCR for the knowledge base (PDFs)
Some Bengali PDFs use legacy fonts, so their text layer is garbled (broken letters, `\ufffd`). `store_index.py` detects such pages
and re-reads **only those pages** as images with Tesseract `ben+eng`. It needs the Bengali language file, which can live inside
the project (no admin rights needed):
```bash
mkdir data/tessdata
curl -L -o data/tessdata/ben.traineddata https://github.com/tesseract-ocr/tessdata_best/raw/main/ben.traineddata   # ~11 MB
cp "C:/Program Files/Tesseract-OCR/tessdata/eng.traineddata" data/tessdata/                                         # the English file
python store_index.py --reset        # OCR results are cached in data/ocr_cache/, so reruns are fast
```
`data/tessdata/` is git-ignored. Without the Bengali file the garbled pages are kept as they are and a hint is printed.
Note: the default embedding model (`all-MiniLM-L6-v2`) and Llama 2 are English-oriented; clean Bengali text makes the
pages readable, but Bengali *questions* would need a multilingual embedding model and a Bengali-capable LLM.

## 4. Environment variables
All are documented in `.env.example`. The important ones:

| Variable | Meaning |
|---|---|
| `PINECONE_API_KEY` | required for dense retrieval. Without it the app runs sparse-only (BM25 over `data/chunks.jsonl`) |
| `PINECONE_INDEX`, `PINECONE_NAMESPACE` | used by **both** `store_index.py` and the app (the original mismatched) |
| `EMBEDDING_MODEL`, `EMBEDDING_DIM`, `EMBEDDING_*_PREFIX` | change together; re-index with `--reset` |
| `RETRIEVAL_MODE` | `dense`, `sparse` or `hybrid` (default) |
| `MIN_DENSE_SCORE`, `MIN_SPARSE_SCORE`, `TOP_K` | relevance gates; tune with the evaluation harness |
| `MODEL_PATH`, `TEMPERATURE`, `MAX_NEW_TOKENS`, `CONTEXT_LENGTH`, `LLM_THREADS` | model behaviour/performance |
| `MEMORY_BACKEND`, `MEMORY_MAX_TURNS`, `MEMORY_TTL_SECONDS` | conversation memory (`none` disables) |
| `PRESCRIPTION_ENABLED`, `TESSERACT_CMD`, `OCR_LANGS`, `MAX_IMAGE_BYTES`, `SCAN_RATE_LIMIT_PER_MINUTE`, `LEXICON_PATH` | prescription photo reader (§3b); set `PRESCRIPTION_ENABLED=false` to remove the endpoints |
| `TRANSLATE_ENABLED`, `TRANSLATE_MODEL_DIR`, `TRANSLATE_THREADS`, `TRANSLATE_IDLE_SECONDS` | Bangla / Banglish questions (§4b); the translator is unloaded after the idle time to free about 0.7 GB RAM |
| `HOST`, `PORT`, `FLASK_DEBUG`, `SECURE_COOKIES`, `TRUST_PROXY`, `METRICS_TOKEN`, `RATE_LIMIT_PER_MINUTE` | server/security |

## 4b. Bangla and Banglish questions (optional)
The chatbot understands questions written in Bangla script (`জ্বর হলে কী করব?`) and in Banglish (`jor hole ki korbo`) and answers in Bangla.
Llama 2 is weak in Bengali, so the app translates instead of asking the model to read Bangla:

1. Fixed Bangla/Banglish emergency patterns run on the original text first (no translation, no model: instant answer with 999).
2. Banglish is converted to Bangla script with a word list (`src/banglish.py`), then the question is translated to English (NLLB-200, `src/translate.py`).
3. The normal English pipeline runs unchanged: all safety gates, retrieval, citations, validation.
4. The answer is translated back sentence by sentence (`src/language.py`). Numbers must survive unchanged (otherwise the English sentence is kept),
   key medical terms are checked, citation markers `[1]` are kept, and the fixed safety messages are replaced by hand-written Bangla texts.

Setup: download the translation model into `model/translate-nllb/` (see `model/README.md`; **CC-BY-NC-4.0, non-commercial, not in the repo**),
`pip install ctranslate2`. `/health` reports `bangla_translation: ready|unavailable`.

Limits (be honest with users): translation can be wrong (one real example: "clear broths" came back as "clean stove"); Banglish only works for the words in the
list (about 600) and unknown words stay unconverted; for Banglish the English reading of the question is shown above the answer so mistakes are visible;
answers take 10-50 s longer and about 0.7 GB more RAM while the translator is loaded; the Bangla safety texts are hand-written and **have not been reviewed by a clinician or a native-speaker editor**.

## 5. Run locally

```bash
python app.py                      # http://127.0.0.1:8080  (port unchanged from the original project; the old README's 5000 was wrong)
curl http://127.0.0.1:8080/health  # 200 + ready:true once the model has loaded; 503 otherwise
pytest                             # unit + integration tests (no model/Pinecone needed)
python -m evaluation.run_eval      # deterministic pipeline safety evaluation
```

The server starts even when the model, Pinecone key or chunks file is missing; it logs the failure and `/health` returns 503 with details.
Emergency and refusal responses still work in that state because they do not need the model.

## 6. Docker ⚠ unverified in the authoring environment (Docker daemon was not running)

```bash
mkdir -p model data && cp /path/to/llama-2-7b-chat.ggmlv3.q4_0.bin model/
cp .env.example .env && edit .env
docker compose build                              # large: CPU torch + deps
docker compose run --rm medhelp python store_index.py      # one-off indexing (needs PDFs in ./data)
docker compose up -d                              # http://127.0.0.1:8080
docker compose ps                                 # health: starting -> healthy (allow ~2-4 min for model load)
```

The image contains no secrets and no model; `./model` is mounted read-only, `./data` and the Hugging Face cache are volumes, the
container runs as non-root with a read-only filesystem. One gunicorn worker + 4 threads is intentional (one copy of the model).
If the container is OOM-killed (`docker compose ps` shows restarts), raise Docker's memory allocation.

## 7. Production deployment (HTTPS)

1. Point a DNS name at the server; set `DOMAIN=your.example.org`, `SECURE_COOKIES=true`, `TRUST_PROXY=true` in `.env`.
2. `docker compose --profile https up -d` (Caddy obtains certificates automatically). Keep port 8080 bound to localhost.
3. Work through the checklist in `SECURITY.md`. Add proxy-level rate limiting and monitoring of `/health`.
4. Do **not** run `python app.py` (Flask's development server) on a public interface.

## 8. Monitoring
JSON logs on stdout (ship to your log stack). Events: `application_startup/shutdown`, `model_initialized`, `pinecone_connected`,
`request`, `chat_completed` (status + timings: retrieval, LLM, total), `empty_retrieval`, `retrieval_degraded`,
`emergency_detected`, `prompt_injection_blocked`, `output_validation`, `model_failed`. `/metrics` (bearer token) returns
counters (`status.*`, `empty_retrieval`, `low_confidence`, `answers_with_citations`, `emergency_detected`, …) and latency p50/p95.

## 9. Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| `/health` 503, `model_file_present:false` | model not at `MODEL_PATH` (default `model/llama-2-7b-chat.ggmlv3.q4_0.bin`) |
| Every answer is "couldn't find reliable information" | empty index/namespace, thresholds too high, or embedding model/dimension mismatch. Check `empty_retrieval` count, run `store_index.py`, lower `MIN_DENSE_SCORE` after evaluating |
| `Index dimension X != EMBEDDING_DIM Y` | changed embedding model: use a new `PINECONE_INDEX` or fix `EMBEDDING_DIM`; then `--reset` |
| `pinecone_connect_failed` | wrong/revoked key, or `pinecone-client` not installed |
| `ModuleNotFoundError: ctransformers` / build errors | use Python 3.10-3.11; on Windows install the wheel or build tools |
| Very slow answers | set `LLM_THREADS` to physical cores, lower `MAX_NEW_TOKENS`/`TOP_K`, avoid reranker, use a smaller context |
| `429 Too many requests` | `RATE_LIMIT_PER_MINUTE`; behind a proxy ensure `TRUST_PROXY=true` so clients are not all seen as one IP |
| History disappears | restart/TTL/`MEMORY_BACKEND=none`; by design |

## 10. Performance notes and limitations
* Model load happens once at startup (tens of seconds). Embedding model load measured at ~19 s on the authoring machine; query embedding ≈ 10 ms cold and effectively 0 ms on a cache hit (`EMBEDDING_CACHE_SIZE`).
* LLM latency was **not measured** (no model file available) - measure it on your hardware with the real evaluation run.
* Generation is serialised by a lock: concurrent users queue. This is a demo-scale design.
* No response streaming (ctransformers via LangChain invoke is used for simplicity; streaming is future work).
