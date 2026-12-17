"""Central, environment-driven configuration.

Every tunable lives here so that nothing is hard-coded in the pipeline and no
secret ever has to be committed. Values are read once by ``Settings.from_env``.
"""
from __future__ import annotations

import os
from dataclasses import dataclass


def _bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class Settings:
    # --- server -----------------------------------------------------------
    host: str = "127.0.0.1"          # 0.0.0.0 only inside Docker
    port: int = 8080                 # unchanged from the original project
    debug: bool = False              # the original shipped debug=True on 0.0.0.0
    secure_cookies: bool = False     # set True behind HTTPS
    max_message_chars: int = 1000
    rate_limit_per_minute: int = 30
    metrics_token: str = ""          # /metrics is disabled unless this is set
    trust_proxy: bool = False        # honour X-Forwarded-For (one proxy hop) behind nginx/Caddy

    # --- Pinecone ---------------------------------------------------------
    pinecone_api_key: str = ""
    pinecone_index: str = "medhelp"
    pinecone_namespace: str = "medhelp-namespace"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-west-2"

    # --- embeddings -------------------------------------------------------
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = 384
    embedding_query_prefix: str = ""     # e5: "query: "   bge: "Represent this sentence for searching relevant passages: "
    embedding_doc_prefix: str = ""       # e5: "passage: "
    embedding_cache_size: int = 512
    translate_enabled: bool = True                    # answer Bangla / Banglish questions (needs model/translate-nllb)
    translate_model_dir: str = "model/translate-nllb"  # NLLB-200 600M, CTranslate2 int8 (CC-BY-NC-4.0)
    translate_threads: int = 4
    translate_idle_seconds: int = 300                  # unload the translator after this many idle seconds (frees ~0.7 GB)
    embedding_onnx_dir: str = "model/embedder-onnx"   # PyTorch-free query embeddings when exported; empty = always use torch

    # --- chunking ---------------------------------------------------------
    chunk_size: int = 800
    chunk_overlap: int = 120
    local_chunks_path: str = "data/chunks.jsonl"   # written by store_index.py, used for BM25

    # --- retrieval --------------------------------------------------------
    retrieval_mode: str = "hybrid"       # dense | sparse | hybrid
    top_k: int = 4
    candidate_k: int = 12                # fetched per retriever before fusion / rerank
    min_dense_score: float = 0.30        # cosine; tune with evaluation/run_retrieval_eval.py
    min_sparse_score: float = 2.0        # BM25; tune likewise
    low_confidence_score: float = 0.45
    max_context_chars: int = 2400
    reranker_model: str = ""             # e.g. "cross-encoder/ms-marco-MiniLM-L-6-v2"; empty = off

    # --- LLM --------------------------------------------------------------
    model_path: str = "model/llama-2-7b-chat.ggmlv3.q4_0.bin"
    model_type: str = "llama"
    max_new_tokens: int = 400
    temperature: float = 0.2             # lower than the original 0.7: medical answers should be conservative
    context_length: int = 2048
    llm_threads: int = 0                 # 0 = ctransformers default
    llm_kv_q8: bool = False              # store the attention cache in 8 bit (llama.cpp): halves its RAM, no visible quality loss
    llm_mlock: bool = False              # pin the weights in RAM (llama.cpp): stops the OS from evicting them on small-RAM PCs
    llm_batch_size: int = 256            # prompt tokens evaluated per step; the ctransformers default (8) makes long prompts crawl

    # --- conversation memory ---------------------------------------------
    memory_backend: str = "memory"       # memory | none
    memory_max_turns: int = 6
    memory_ttl_seconds: int = 1800
    memory_max_sessions: int = 1000
    memory_history_chars: int = 600

    # --- prescription photo reader (local OCR; images are never stored) ------
    prescription_enabled: bool = True
    max_image_bytes: int = 5 * 1024 * 1024
    max_image_pixels: int = 25_000_000   # reject decompression bombs before decoding
    tesseract_cmd: str = ""              # empty = look on PATH, then the usual Windows install folder
    ocr_langs: str = "eng"               # add "+ben" only after installing ben.traineddata
    ocr_timeout_s: int = 30
    lexicon_path: str = "data/medicine_lexicon.txt"   # optional extra names, see docs
    scan_rate_limit_per_minute: int = 6
    max_medicines: int = 10
    fuzzy_cutoff: float = 0.84           # similarity needed to propose a misspelt name (always flagged "uncertain")

    # --- logging ----------------------------------------------------------
    log_level: str = "INFO"
    log_json: bool = True

    @classmethod
    def from_env(cls) -> "Settings":
        d = cls()
        g = os.environ.get
        return cls(
            host=g("HOST", d.host),
            port=_int("PORT", d.port),
            debug=_bool("FLASK_DEBUG", d.debug),
            secure_cookies=_bool("SECURE_COOKIES", d.secure_cookies),
            max_message_chars=_int("MAX_MESSAGE_CHARS", d.max_message_chars),
            rate_limit_per_minute=_int("RATE_LIMIT_PER_MINUTE", d.rate_limit_per_minute),
            metrics_token=g("METRICS_TOKEN", d.metrics_token),
            trust_proxy=_bool("TRUST_PROXY", d.trust_proxy),
            pinecone_api_key=g("PINECONE_API_KEY", d.pinecone_api_key),
            pinecone_index=g("PINECONE_INDEX", d.pinecone_index),
            pinecone_namespace=g("PINECONE_NAMESPACE", d.pinecone_namespace),
            pinecone_cloud=g("PINECONE_CLOUD", d.pinecone_cloud),
            pinecone_region=g("PINECONE_REGION", d.pinecone_region),
            embedding_model=g("EMBEDDING_MODEL", d.embedding_model),
            embedding_dim=_int("EMBEDDING_DIM", d.embedding_dim),
            embedding_query_prefix=g("EMBEDDING_QUERY_PREFIX", d.embedding_query_prefix),
            embedding_doc_prefix=g("EMBEDDING_DOC_PREFIX", d.embedding_doc_prefix),
            embedding_cache_size=_int("EMBEDDING_CACHE_SIZE", d.embedding_cache_size),
            embedding_onnx_dir=g("EMBEDDING_ONNX_DIR", d.embedding_onnx_dir),
            translate_enabled=_bool("TRANSLATE_ENABLED", d.translate_enabled),
            translate_model_dir=g("TRANSLATE_MODEL_DIR", d.translate_model_dir),
            translate_threads=_int("TRANSLATE_THREADS", d.translate_threads),
            translate_idle_seconds=_int("TRANSLATE_IDLE_SECONDS", d.translate_idle_seconds),
            chunk_size=_int("CHUNK_SIZE", d.chunk_size),
            chunk_overlap=_int("CHUNK_OVERLAP", d.chunk_overlap),
            local_chunks_path=g("LOCAL_CHUNKS_PATH", d.local_chunks_path),
            retrieval_mode=g("RETRIEVAL_MODE", d.retrieval_mode).lower(),
            top_k=_int("TOP_K", d.top_k),
            candidate_k=_int("CANDIDATE_K", d.candidate_k),
            min_dense_score=_float("MIN_DENSE_SCORE", d.min_dense_score),
            min_sparse_score=_float("MIN_SPARSE_SCORE", d.min_sparse_score),
            low_confidence_score=_float("LOW_CONFIDENCE_SCORE", d.low_confidence_score),
            max_context_chars=_int("MAX_CONTEXT_CHARS", d.max_context_chars),
            reranker_model=g("RERANKER_MODEL", d.reranker_model),
            model_path=g("MODEL_PATH", d.model_path),
            model_type=g("MODEL_TYPE", d.model_type),
            max_new_tokens=_int("MAX_NEW_TOKENS", d.max_new_tokens),
            temperature=_float("TEMPERATURE", d.temperature),
            context_length=_int("CONTEXT_LENGTH", d.context_length),
            llm_threads=_int("LLM_THREADS", d.llm_threads),
            llm_batch_size=_int("LLM_BATCH_SIZE", d.llm_batch_size),
            llm_mlock=_bool("LLM_MLOCK", d.llm_mlock),
            llm_kv_q8=_bool("LLM_KV_Q8", d.llm_kv_q8),
            memory_backend=g("MEMORY_BACKEND", d.memory_backend).lower(),
            memory_max_turns=_int("MEMORY_MAX_TURNS", d.memory_max_turns),
            memory_ttl_seconds=_int("MEMORY_TTL_SECONDS", d.memory_ttl_seconds),
            memory_max_sessions=_int("MEMORY_MAX_SESSIONS", d.memory_max_sessions),
            memory_history_chars=_int("MEMORY_HISTORY_CHARS", d.memory_history_chars),
            prescription_enabled=_bool("PRESCRIPTION_ENABLED", d.prescription_enabled),
            max_image_bytes=_int("MAX_IMAGE_BYTES", d.max_image_bytes),
            max_image_pixels=_int("MAX_IMAGE_PIXELS", d.max_image_pixels),
            tesseract_cmd=g("TESSERACT_CMD", d.tesseract_cmd),
            ocr_langs=g("OCR_LANGS", d.ocr_langs),
            ocr_timeout_s=_int("OCR_TIMEOUT_S", d.ocr_timeout_s),
            lexicon_path=g("LEXICON_PATH", d.lexicon_path),
            scan_rate_limit_per_minute=_int("SCAN_RATE_LIMIT_PER_MINUTE", d.scan_rate_limit_per_minute),
            max_medicines=_int("MAX_MEDICINES", d.max_medicines),
            fuzzy_cutoff=_float("FUZZY_CUTOFF", d.fuzzy_cutoff),
            log_level=g("LOG_LEVEL", d.log_level).upper(),
            log_json=_bool("LOG_JSON", d.log_json),
        )
