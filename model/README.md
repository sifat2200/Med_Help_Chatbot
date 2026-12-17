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
