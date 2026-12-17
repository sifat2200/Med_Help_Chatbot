# Model directory

Place the Llama-2 chat model here (git-ignored, not distributed with this repository; Llama 2 has its own licence terms).

| File | Size | Engine | Use |
|---|---|---|---|
| `llama-2-7b-chat.Q3_K_S.gguf` | 2.95 GB | llama.cpp (`llama-cpp-python`) | **default**: fits an 8 GB PC (`CONTEXT_LENGTH=1536`) |
| `llama-2-7b-chat.Q3_K_M.gguf` | 3.3 GB | llama.cpp (`llama-cpp-python`) | slightly better quality, but pages to disk on an 8 GB PC at context 2048 |
| `llama-2-7b-chat.ggmlv3.q4_0.bin` | 3.8 GB | ctransformers | original file; too big for 8 GB RAM with a 2048 context |
| `llama-2-7b-chat.ggmlv3.q3_K_S.bin` | 2.9 GB | ctransformers | smaller legacy alternative |

Download (public, TheBloke): https://huggingface.co/TheBloke/Llama-2-7B-Chat-GGUF/tree/main

`MODEL_PATH` in `.env` decides which one is used: a `.gguf` file selects llama.cpp, a `.bin` file selects ctransformers.
With 16 GB RAM you can use `llama-2-7b-chat.Q4_K_M.gguf` and `CONTEXT_LENGTH=2048` for slightly better answers.

## Translation model for Bangla / Banglish questions (optional)

`model/translate-nllb/` holds **NLLB-200 distilled 600M**, converted for CTranslate2 (int8, about 620 MB on disk, about 0.7 GB RAM while loaded).
It is used only to translate a Bangla or Banglish question into English and the English answer back into Bangla. Llama 2 itself never reads Bangla.

| Item | Value |
|---|---|
| Model | `JustFrederik/nllb-200-distilled-600M-ct2-int8` (Hugging Face), a CTranslate2 conversion of Meta's `facebook/nllb-200-distilled-600M` |
| Licence | **CC-BY-NC-4.0 (non-commercial)**. It is therefore **not** included in this repository (git-ignored). Check the licence before any commercial use, or replace it with another translation model |
| Download | `huggingface-cli download JustFrederik/nllb-200-distilled-600M-ct2-int8 --local-dir model/translate-nllb` |
| Needed files | `model.bin`, `config.json`, `shared_vocabulary.txt`, `tokenizer.json` |

Without this folder the app still starts and answers English questions; Bangla/Banglish emergencies are still caught by fixed patterns,
and other Bangla questions get a short message saying the translator is not installed. Set `TRANSLATE_ENABLED=false` to turn the feature off.

