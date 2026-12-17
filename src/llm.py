"""Local Llama 2 behind a tiny interface.

Two back-ends, chosen by the model file extension:
  * ``.gguf``  -> llama.cpp through ``llama-cpp-python`` (recommended: much faster prompt processing, same Llama-2 weights)
  * ``.bin``   -> legacy GGML through ``ctransformers`` (the original project's setup)

The model is loaded lazily, exactly once, warmed up with a tiny generation (so the weights are paged into RAM
before the first real question), and calls are serialised with a lock because neither library is thread-safe.
"""
from __future__ import annotations

import os
import threading
from typing import Iterator, Protocol

STOP = ["[INST]", "[/INST]", "</s>"]


class Generator(Protocol):
    def generate(self, prompt: str) -> str: ...


class ModelUnavailable(RuntimeError):
    pass


class LlamaGenerator:
    def __init__(self, settings):
        self.settings = settings
        self._llm = None       # ctransformers LangChain wrapper (legacy .bin)
        self._cpp = None       # llama_cpp.Llama (.gguf)
        self._lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self._llm is not None or self._cpp is not None

    @property
    def backend(self) -> str:
        return "llama.cpp" if self._cpp is not None else ("ctransformers" if self._llm is not None else "none")

    def model_file_present(self) -> bool:
        return os.path.isfile(self.settings.model_path)

    def _threads(self) -> int:
        if self.settings.llm_threads > 0:
            return self.settings.llm_threads
        return max(2, (os.cpu_count() or 4) // 2)  # logical cores are twice the physical ones on most laptops

    def load(self) -> None:
        with self._lock:
            if self.loaded:
                return
            if not self.model_file_present():
                raise ModelUnavailable(f"model file not found at {self.settings.model_path}")
            if self.settings.model_path.lower().endswith(".gguf"):
                self._load_llama_cpp()
            else:
                self._load_ctransformers()
            self._warm_up()

    def _load_llama_cpp(self) -> None:
        from llama_cpp import Llama  # lazy

        import llama_cpp

        s = self.settings
        extra = {}
        if s.llm_kv_q8:  # 8-bit attention cache (needs flash attention): about half the RAM of the default 16-bit cache
            extra = {"type_k": llama_cpp.GGML_TYPE_Q8_0, "type_v": llama_cpp.GGML_TYPE_Q8_0, "flash_attn": True}
        self._cpp = Llama(model_path=s.model_path, n_ctx=s.context_length, n_threads=self._threads(),
                          n_batch=max(32, s.llm_batch_size), use_mmap=True, use_mlock=s.llm_mlock, verbose=False, **extra)

    def _load_ctransformers(self) -> None:
        from langchain_community.llms import CTransformers  # lazy

        s = self.settings
        config = {
            "max_new_tokens": s.max_new_tokens,
            "temperature": s.temperature,
            "context_length": s.context_length,
            "repetition_penalty": 1.1,
            "stop": STOP,
        }
        if s.llm_threads > 0:
            config["threads"] = s.llm_threads
        if s.llm_batch_size > 0:
            config["batch_size"] = s.llm_batch_size
        self._llm = CTransformers(model=s.model_path, model_type=s.model_type, config=config)

    def _warm_up(self) -> None:
        """One-token generation: touches every layer so the weights are resident before the first question."""
        try:
            if self._cpp is not None:
                self._cpp("[INST] hi [/INST]", max_tokens=1, temperature=0.0)
            elif self._llm is not None:
                self._llm.client("[INST] hi [/INST]", max_new_tokens=1)
        except Exception:  # warm-up is an optimisation only
            pass

    def prime(self, prefix: str) -> None:
        """Evaluate the constant start of every prompt (the system rules) once; llama.cpp then reuses it for each question."""
        if self._cpp is None:
            return
        with self._lock:
            try:
                self._cpp(prefix, max_tokens=1, temperature=0.0)
            except Exception:  # an optimisation only
                pass

    def count_tokens(self, prompt: str) -> int:
        """Exact prompt length in tokens (the pipeline uses it to fit the context window). Needs a loaded model."""
        if self._cpp is not None:
            return len(self._cpp.tokenize(prompt.encode("utf-8"), add_bos=True, special=True))
        if self._llm is not None:
            return len(self._llm.client.tokenize(prompt))
        raise ModelUnavailable("model not loaded")

    # ------------------------------------------------------------------ #
    def generate(self, prompt: str) -> str:
        if not self.loaded:
            self.load()
        with self._lock:
            if self._cpp is not None:
                s = self.settings
                out = self._cpp(prompt, max_tokens=s.max_new_tokens, temperature=s.temperature, repeat_penalty=1.1, stop=STOP)
                return str(out["choices"][0]["text"]).strip()
            return str(self._llm.invoke(prompt)).strip()

    def stream(self, prompt: str) -> Iterator[str]:
        """Yield the answer piece by piece (the model lock is held until the generator is closed)."""
        if not self.loaded:
            self.load()
        with self._lock:
            if self._cpp is not None:
                s = self.settings
                for chunk in self._cpp(prompt, max_tokens=s.max_new_tokens, temperature=s.temperature, repeat_penalty=1.1,
                                       stop=STOP, stream=True):
                    piece = chunk["choices"][0]["text"]
                    if piece:
                        yield piece
                return
            # ``client`` is the underlying ctransformers model; it keeps the config given at load time
            for piece in self._llm.client(prompt, stream=True, stop=STOP):
                yield piece
