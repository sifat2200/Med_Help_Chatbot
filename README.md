<div align="center">

<img src="medhelp_logo.png" alt="MedHelp logo" width="150">

# MedHelp: Educational Medical Q&A Chatbot (RAG + Llama 2)

**A retrieval-augmented generation (RAG) chatbot that answers general medical-information questions from a set of reference PDFs, using Llama 2, LangChain, Pinecone and Flask.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?style=flat-square&logo=flask&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=flat-square&logo=langchain&logoColor=white)
![Llama 2](https://img.shields.io/badge/Llama_2-7B_GGML-0467DF?style=flat-square&logo=meta&logoColor=white)
![Pinecone](https://img.shields.io/badge/Pinecone-Vector_DB-000000?style=flat-square)
![Hugging Face](https://img.shields.io/badge/Hugging_Face-Embeddings-FFD21E?style=flat-square&logo=huggingface&logoColor=black)

</div>

> [!IMPORTANT]
> MedHelp is an **educational course project**. It is not a medical device, has not been clinically validated, and must not be used for diagnosis, treatment decisions or emergencies. Always consult a qualified healthcare professional.

## Overview

General-purpose language models can produce fluent but unsupported answers. MedHelp explores a common mitigation: **retrieve relevant passages from trusted documents first, then ask the model to answer only from those passages.**

The app was built for **CSE299 (Junior Design Project) at North South University** to learn how the pieces of a RAG system fit together: document loading, chunking, embeddings, a vector database, prompt design and a local LLM served behind a web UI.

## How it works

```mermaid
flowchart LR
    A[Reference PDFs in data/] --> B[Split into 300-char chunks]
    B --> C[all-MiniLM-L6-v2 embeddings]
    C --> D[(Pinecone index)]
    U[User question] --> E[Flask /get]
    E --> F[Embed question]
    F --> D
    D -->|top-2 chunks| G[Prompt template]
    G --> H[Llama 2 7B Chat, quantized, local CPU]
    H --> I[Answer in chat UI]
```

1. `store_index.py` loads PDFs, splits them into overlapping chunks, embeds them with `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions) and uploads them to Pinecone.
2. `app.py` embeds each question, retrieves the two most similar chunks, and passes them to a quantized **Llama 2 7B Chat** model through LangChain's `RetrievalQA` chain.
3. The prompt instructs the model to answer only from the retrieved context, to say when it does not know, and not to diagnose or prescribe.

## Features

- Retrieval-augmented answers grounded in your own PDF collection
- Runs the LLM **locally on CPU** (quantized GGML model via `ctransformers`), so no paid LLM API is needed
- Pinecone serverless vector index, created automatically on first run
- Browser chat interface (Flask + Bootstrap + jQuery) with HTML-escaped messages
- All configuration through environment variables (`.env`)

## Tech stack

| Area | Technology |
|---|---|
| Language model | Llama 2 7B Chat (GGML q4_0) via `ctransformers` |
| Orchestration | LangChain (`RetrievalQA`, `PromptTemplate`) |
| Embeddings | Hugging Face `sentence-transformers/all-MiniLM-L6-v2` |
| Vector database | Pinecone (serverless) |
| Web app | Flask, HTML, CSS, Bootstrap, jQuery |
| Experiments | Jupyter Notebook |

## Project structure

```text
Med_Help_Chatbot/
├── app.py               # Flask app and RAG chain
├── store_index.py       # Builds the Pinecone index from data/*.pdf
├── src/
│   ├── helper.py        # PDF loading, chunking, embeddings
│   └── prompt.py        # Prompt template
├── templates/chat.html  # Chat interface
├── static/              # CSS and logo
├── notebooks/trials.ipynb  # Early experiments
├── data/                # Your PDFs go here (not committed)
├── model/               # Llama 2 model file goes here (not committed)
├── docs/                # Architecture and project overview
├── .env.example
├── requirements.txt
└── setup.py
```

## Getting started

**Requirements:** Python 3.11, about 8 GB RAM, a free [Pinecone](https://www.pinecone.io/) account.

```bash
git clone https://github.com/sifat2200/Med_Help_Chatbot.git
cd Med_Help_Chatbot

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env             # then add your PINECONE_API_KEY
```

1. Download `llama-2-7b-chat.ggmlv3.q4_0.bin` from [TheBloke/Llama-2-7B-Chat-GGML](https://huggingface.co/TheBloke/Llama-2-7B-Chat-GGML) into `model/`.
2. Copy the reference PDFs you want to use into `data/`.
3. Build the index (one time, or whenever the PDFs change):

   ```bash
   python store_index.py
   ```

4. Start the app:

   ```bash
   python app.py
   ```

5. Open <http://127.0.0.1:8080>.

## Example questions

- "What is an allergy?"
- "What are common symptoms of anemia?"
- "How is hypertension usually described?"

## What I worked on

This was a three-person group project. I published the code to GitHub and maintain it: I moved the code into a runnable package layout, removed hard-coded credentials, rewrote the prompt so the bot explains rather than prescribes, and documented the setup.

<!-- Add the parts of the original build you implemented yourself (for example indexing, the QA chain or the Flask UI). -->

## Limitations

- Answers can still be wrong, incomplete or out of date; retrieval only reduces unsupported answers.
- Quality depends entirely on the PDFs placed in `data/`.
- Only the top two chunks are retrieved, so multi-part questions may lack context.
- No conversation memory, user accounts, logging or evaluation set yet.
- The Llama 2 GGML format is no longer maintained upstream; newer GGUF models need a different loader.

## Roadmap

- [ ] Show the source passage for each answer
- [ ] Migrate to a GGUF model (llama.cpp) or a hosted model
- [ ] Add an evaluation set and measure retrieval and answer quality
- [ ] Add unit tests and a Dockerfile

## Team

CSE299, Group 08, North South University: Shoumik Sarkar, Anik Barua, Md. Shefatullah Bin Sadik.

## License

Released under the [MIT License](LICENSE). Llama 2 is licensed separately by Meta under the Llama 2 Community License.
