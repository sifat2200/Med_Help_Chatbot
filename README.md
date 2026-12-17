# 🩺 MedHelp — AI-Powered Medical Chatbot

<p align="center">
  <img src="medhelp_logo.png" alt="MedHelp logo" width="170">
</p>

<p align="center">
  <strong>An AI-powered medical question-answering chatbot built with Llama 2, llama.cpp, Pinecone, and Flask.</strong><br>
  Developed by <strong>Md. Shefatullah Bin Sadik</strong> · North South University
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Flask-Web%20App-000000?logo=flask&logoColor=white" alt="Flask">
  <img src="https://img.shields.io/badge/LangChain-LLM%20Framework-1C3C3C" alt="LangChain">
  <img src="https://img.shields.io/badge/Llama%202-LLM-6C63FF" alt="Llama 2">
  <img src="https://img.shields.io/badge/Pinecone-Vector%20Database-111111" alt="Pinecone">
</p>

---

## 📌 Overview

**MedHelp** is a research/educational medical *information* chatbot. It answers general health questions **only from a
knowledge base of documents you supply**, shows the sources it used (document, page, excerpt), and is built to refuse or redirect
when a request is unsafe (emergencies, prescribing, personal dosing, prompt injection).

> ⚠️ **Medical disclaimer:** MedHelp is an educational/research project. It is not a medical device and must not be used for
> diagnosis, treatment decisions, or emergencies. In an emergency call your local emergency number (999 in Bangladesh).
> It has **not** been clinically validated or reviewed by clinicians, and no regulatory or privacy-law compliance is claimed.

> 🔑 **Security notice:** an earlier version of the notebook contained a live Pinecone API key. It is redacted now, but **revoke it in Pinecone** if you have not already. See [SECURITY.md](SECURITY.md).

---

## 🎬 Demo

<p align="center">
  <video src="https://github.com/sifat2200/Med_Help_Chatbot/raw/main/docs/media/medhelp-demo.mp4" poster="https://github.com/sifat2200/Med_Help_Chatbot/raw/main/docs/media/04-answer-with-sources.png" controls muted playsinline width="100%">
    <img src="docs/media/medhelp-demo.gif" alt="MedHelp demo: asking a question, streaming answer with sources, reading a prescription through the live camera" width="85%">
  </video>
</p>

Full 1080p video (about 1.5 minutes): theme switch, emergency answer, a sourced answer, and a prescription read through the live camera. The waiting time of the real local model is sped up and labelled in the video. If your browser does not show the player, the file is [docs/media/medhelp-demo.mp4](docs/media/medhelp-demo.mp4) (download) and the fallback animation above is [docs/media/medhelp-demo.gif](docs/media/medhelp-demo.gif).

<p align="center">
  <img src="docs/media/01-home-dark.png" alt="MedHelp home screen, dark theme" width="48%">
  <img src="docs/media/02-home-light.png" alt="MedHelp home screen, light theme" width="48%">
</p>
<p align="center">
  <img src="docs/media/04-answer-with-sources.png" alt="An answer with numbered sources" width="48%">
  <img src="docs/media/03-emergency.png" alt="Emergency guidance shown without calling the model" width="48%">
</p>
<p align="center">
  <img src="docs/media/06-camera-live.png" alt="Live camera sheet for photographing a prescription" width="48%">
  <img src="docs/media/07-prescription-read.png" alt="Medicine names read from a sample prescription photo" width="48%">
</p>
<p align="center">
  <img src="docs/media/08-mobile.png" alt="Mobile layout" width="26%">
</p>

> The prescription shown is a **synthetic sample image**, not a real patient's document.

---

## ✨ What it does

- 🔎 **Hybrid retrieval**: dense search (MiniLM) + BM25 keyword search, rank fusion, relevance thresholds, de-duplication, optional cross-encoder reranking. Dense search runs on a **local embeddings file** (`data/embeddings.npy`, built from your PDFs, scanned pages included via OCR, and pages with a garbled Bengali text layer re-read with Bengali OCR); Pinecone is optional
- 📎 **Source citations**: every answer lists document, page, section and excerpt of the passages actually retrieved; citation markers the model invents are stripped
- 🛡️ **Safety layer** (`src/safety.py`): emergency detection with urgent guidance, refusal of prescribing / personal-dose / stop-medication requests, prompt-injection screening (user text *and* retrieved text), output validation
- 🇧🇩 **Bangla and Banglish questions**: ask in বাংলা or in Banglish (`jor hole ki korbo`) and get the answer in Bangla. Llama 2 is weak in Bengali, so the app translates (NLLB-200 on CPU): fixed Bangla/Banglish emergency patterns first, then Bangla/Banglish → English → the normal English pipeline (all safety gates, retrieval, citations) → English answer → Bangla. The English reading of your question is shown above the answer so mistakes are visible. **Optional and honest about its limits**: translation errors happen (a held-out check named the wrong disease for about half of the less common conditions), Banglish works only for words in a ~600-word list, answers take longer, the Bangla safety texts are not clinician-reviewed, and the translation model is non-commercial (CC-BY-NC-4.0) and not in this repo. Details: [DEPLOYMENT.md](DEPLOYMENT.md) §4b, [evaluation/README.md](evaluation/README.md)
- 🧠 **Conversation memory**: per-browser-session, isolated, time- and size-limited, clearable, can be disabled
- 📷 **Prescription photo reader** (printed text only): local OCR (Tesseract + OpenCV) proposes medicine *names*; you confirm or correct them; the app then quotes what *your sources* say about each, with citations. It never checks a prescription, reports doses, or gives interactions. Photos are processed in memory and not stored. See [SECURITY.md](SECURITY.md) and the measured limits in [docs/EVALUATION_REPORT.md](docs/EVALUATION_REPORT.md)
- 🖥️ **Modern UI**: animated aurora background, light/dark theme, new logo, live **token-by-token streaming** with a thinking indicator and a Stop button, copy button, citation chips, readable source titles, emergency panel, server-status pill; responsive; no third-party requests, no `innerHTML`
- 📸 **Camera for prescriptions**: take the photo directly in the browser (live preview, frame guide, front/back camera switch, retake) or pick one from the gallery; on a phone over plain HTTP it falls back to the phone's own camera app
- 📊 **Logging & monitoring**: JSON logs without message content, latency breakdown, counters, `/health`, optional `/metrics`
- 🧪 **280+ automated tests** (no model, API key or network needed) and an **evaluation framework** (`evaluation/`)
- 🐳 **Docker / Compose** files (⚠ build not verified, see status table)

### What it deliberately does *not* do
Diagnose, prescribe, give personal doses, or tell anyone to start/stop/change a medicine. The original prompt asked the model to
"suggest the most appropriate medicine(s) and dosage"; that was removed.

---

## 🏗️ Architecture

```text
Browser ──POST /api/chat──► Flask (rate limit, headers, JSON logs)
                                 │
                     RAGPipeline (src/rag.py)
   validate ► EMERGENCY? ► injection? ► prescribe/dose/stop-med? ─(any: answer without calling the LLM)
                                 ▼
   retrieve: Pinecone dense + BM25 ► fuse ► thresholds ► dedupe ► [rerank]; screen passages for injected text
                                 ▼ nothing relevant? → "not enough reliable information" (no LLM call)
   prompt: fixed rules + <documents> + <conversation> (untrusted) ► Llama-2-7B-chat (llama.cpp, streamed)
                                 ▼
   validate output ► sanitise citation markers ► attach citations ► (standing emergency footer for personal symptom messages)
```
Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/PROJECT_ANALYSIS.md](docs/PROJECT_ANALYSIS.md).

---

## 🛠️ Technology stack

Python 3.10-3.11 · Flask · Llama-2-7B-chat (GGUF via llama.cpp, or legacy GGML via CTransformers) ·
MiniLM `all-MiniLM-L6-v2` embeddings (ONNX Runtime at query time, sentence-transformers for ingestion) · local vector file or Pinecone ·
Tesseract + OpenCV + pypdfium2 (OCR) · pypdf · pytest · Docker.

---

## 📂 Repository structure

```text
app.py                 Flask app factory + routes (/, /api/chat, /api/history, /api/clear, /get, /health, /metrics)
store_index.py         PDFs -> chunks (+ metadata) -> Pinecone and data/chunks.jsonl
src/
  config.py            all settings from environment variables
  safety.py            emergency / refusal / injection / output validation
  rag.py               the pipeline          retrieval.py  dense+BM25+fusion+rerank
  prompt.py            system rules & prompt construction     citations.py  citation building/sanitising
  memory.py            conversation memory   llm.py  Llama-2 loader   helper.py  PDF cleaning, chunking, embeddings
  logging_setup.py     JSON logs, redaction, metrics
  language.py          Bangla/Banglish wrapper: emergency patterns, question glossary, answer translation   translate.py  NLLB translator   banglish.py  Banglish word list
  prescription.py      photo intake, OpenCV clean-up, Tesseract OCR, medicine-name matching, source lookup
templates/chat.html, static/{app.js,style.css,medhelp_logo.png}
tests/                 pytest suite          evaluation/  benchmark, metrics, harness, results
docs/                  PROJECT_ANALYSIS, RESEARCH_SUMMARY, ARCHITECTURE, EVALUATION_REPORT, PROJECT_OVERVIEW
data/                  put your PDFs here    model/        put the GGML model here (git-ignored)
research/trials.ipynb  original experiments  deploy/       Caddyfile for HTTPS
Dockerfile, docker-compose.yml, .env.example, requirements*.txt, pytest.ini
SECURITY.md, DEPLOYMENT.md
```

---

## ⚙️ Quick start (Windows, what is set up on this PC)

```bat
start_medhelp.bat              REM starts the chatbot and opens http://127.0.0.1:5055
rebuild_knowledge_base.bat     REM only after adding/removing PDFs in data\ (OCR + embeddings, 10-20 min)
```
From scratch / other machines:
```bash
python -m venv .venv311 && .venv311/Scripts/activate        # Python 3.11
pip install -r requirements-dev.txt
pip install --only-binary=:all: llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu   # Windows wheel
cp .env.example .env                         # Pinecone key is optional
# model/llama-2-7b-chat.Q3_K_S.gguf  (see model/README.md)     PDFs in data/
python store_index.py --no-pinecone          # PDFs -> OCR -> chunks -> data/chunks.jsonl + data/embeddings.npy
python -m src.onnx_embed                     # optional: PyTorch-free query embeddings (saves ~0.9 GB RAM)
python app.py                                # http://127.0.0.1:5055   (8080 is often taken on Windows)
pytest                                       # 254 tests, no model/keys/network needed
```
Docker, production/HTTPS, env-var reference and troubleshooting: **[DEPLOYMENT.md](DEPLOYMENT.md)**.
Hardware: CPU-only. See *Running on an 8 GB PC* below.

---

## 🧪 Evaluation and honest limitations

See **[docs/EVALUATION_REPORT.md](docs/EVALUATION_REPORT.md)** and [evaluation/README.md](evaluation/README.md). Headline findings:

- The regex safety rules catch **only about half of unseen emergency phrasings (55% on a holdout)**, ~25% of prescribing/dosing requests and few injection attempts; mitigations (UI emergency panel, standing emergency footer, output validator) exist but are not a substitute for a clinician-reviewed, learned classifier.
- Retrieval/embedding comparisons were run only on a tiny **synthetic** fixture; MiniLM was kept because there is no evidence to change it. Run the harness on your real corpus.
- **Llama-2 answers were spot-checked, not evaluated**: two real questions (typhoid antibiotics, malaria prevention) were run end to end; answers were on topic, cited three sources, and in one case mixed in general knowledge that is not in the sources. No clinician review; no claim of medical accuracy is made.

## 🖥️ Running on an 8 GB PC

Measured on this machine (Intel i5-1155G7, 4 cores, 7.7 GB RAM, Windows 11, VS Code and other apps open):

| Setup | Result |
|---|---|
| Original: `llama-2-7b-chat.ggmlv3.q4_0.bin` (3.8 GB) + ctransformers, context 2048, PyTorch embeddings | **~5.5 minutes per answer**, and 10+ minutes when memory was tight: the model did not fit in RAM and Windows kept re-reading it from disk (100-180 000 page-ins/s) |
| Now: `Q3_K_S.gguf` (2.95 GB) + llama.cpp, context 1536, 8-bit attention cache, ONNX embeddings, system prompt pre-computed, `TOP_K=2`, `MAX_CONTEXT_CHARS=900`, `MAX_NEW_TOKENS=150` | **first words after ~50 s, whole answer in ~110 s** (one measured question; 2.3-4.9 tokens/s depending on free RAM), no paging |

What made the difference, in order: fitting in RAM (smaller quantisation + 8-bit KV cache + no PyTorch in the server), llama.cpp's faster prompt processing, pre-computing the constant system prompt, and streaming so text appears while it is written. More free RAM = faster (close browsers/IDEs). With 16 GB use `Q4_K_M` and `CONTEXT_LENGTH=2048`.

## 📋 Status

| Improvement | Status | Verification |
|---|---|---|
| Source citations | Implemented but not fully verified | Unit + integration tests with fake services and a real generated PDF; not run against real Pinecone/Llama |
| RAG optimization | Partially implemented | Hybrid/dedupe/thresholds/section chunking implemented and tested; before/after on the real corpus **not measured**; embedding model unchanged; conflict detection is prompt-only |
| Automated evaluation | Implemented but not fully verified | Harness runs (deterministic stub + synthetic fixture); real-model run and human review **not done** |
| Conversation memory | Completed and verified | Tests: isolation, TTL, caps, clear, disabled mode, follow-ups, no footer leakage |
| Medical safety | Partially implemented | Gates implemented and tested; **holdout recall is low** (see above); not clinically reviewed |
| Privacy and security | Implemented but not fully verified | Tests for headers, XSS-safe client, redaction, no-content logs, cookie/session handling; no external security review |
| Frontend UX | Verified in a real browser | Driven with Playwright + Edge: hero, emergency answer, streaming answer with sources, light/dark, 500 px mobile width, camera sheet with a fake camera device, zero console errors. **Not tried on a real phone** (camera needs HTTPS there, or falls back to the phone's camera app) |
| Logging and monitoring | Completed and verified | Smoke-tested live server; tests for redaction and no-content logging; `/health` 503/200 behaviour tested |
| Prescription photo reader | Implemented but not fully verified | 54 tests + live-server smoke test with real Tesseract; **synthetic images only** (clean text ~100%, breaks under heavy blur/noise); handwriting, Bangla, brand names and real photos **not measured**; Docker image with Tesseract not built |
| Unit tests | Completed and verified | 289 passed |
| Integration tests | Completed and verified | With fakes (no real Pinecone/Llama) |
| Medical QA benchmark | Partially implemented | 46-case behaviour set + probes + converters; public datasets **not** downloaded; no clinician review |
| Bangla / Banglish questions | Implemented, partly verified | 35 tests with a fake translator; real model: emergencies answered instantly in Bangla and Banglish, one full Bangla question answered end to end (~300 s on this PC, one mistranslation seen); 50 + 20 question translation/retrieval check (see evaluation/README.md: weak on less common conditions); answers not reviewed by a clinician or native-speaker editor |
| Docker | Implemented but not fully verified | Files written; **docker build not run** (Docker daemon was not running) |
| Deployment documentation | Implemented but not fully verified | Commands match the files; Docker/real-model steps untested |

---

## 🎯 Learning & project focus
NLP · LLMs · retrieval-augmented QA · vector databases · prompt engineering · safety/evaluation of health-information systems · Python web apps.

---

## 👨‍💻 Developer

**Md. Shefatullah Bin Sadik**: developer of this version (llama.cpp runtime, streaming, OCR knowledge base, new UI, live camera)

Computer Science & Engineering Undergraduate  
North South University, Bangladesh

- GitHub: https://github.com/sifat2200
- LinkedIn: https://www.linkedin.com/in/md-shefatullah-bin-sadik-6711ba274

---

## 🤝 Contributors

Group details:
Group: 08
Member 01: Shoumik Sarkar ID: 2211320042 Email: shoumik.sarkar@northsouth.edu

Member 02: Anik Barua ID: 2211155642 Email: anik.barua01@northsouth.edu

Member 03: Md. Shefatullah Bin Sadik ID: 2222538642 Email: shefatullah.sadik@northsouth.edu

---

## 📄 License

Released under the **MIT License**; see [LICENSE](LICENSE). The medical source PDFs are **not** included in this repository (add your own to `data/`, and check their licences) and the model files are not included either (see [model/README.md](model/README.md)).
