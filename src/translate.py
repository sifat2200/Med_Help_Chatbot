"""Offline machine translation (English <-> Bangla) with NLLB-200 on CTranslate2.

The chatbot answers in English from English sources. For Bangla users the question is translated to English, the normal
pipeline (safety gates, retrieval, citations) runs, and the answer is translated back. The model is large (about 0.7 GB
in RAM), so it is loaded on first use and unloaded again after ``idle_seconds`` without requests.

Model: ``JustFrederik/nllb-200-distilled-600M-ct2-int8`` (CC-BY-NC-4.0, non-commercial). See model/README.md.
Heavy imports (ctranslate2) are lazy so the rest of the code base and the unit tests run without them.
"""
from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from pathlib import Path

log = logging.getLogger("medhelp")

EN = "eng_Latn"
BN = "ben_Beng"


class Translator:
    def __init__(self, model_dir: str | Path, threads: int = 4, idle_seconds: int = 300, compute_type: str = "int8",
                 cache_size: int = 512):
        self.model_dir = Path(model_dir)
        self.threads = max(1, int(threads))
        self.idle_seconds = idle_seconds
        self.compute_type = compute_type
        self._lock = threading.RLock()
        self._model = None
        self._tok = None
        self._timer: threading.Timer | None = None
        self._cache: "OrderedDict[tuple, str]" = OrderedDict()
        self._cache_size = cache_size
        self._importable: bool | None = None

    # ------------------------------------------------------------------ #
    def available(self) -> bool:
        """True when the model files exist and ctranslate2 + tokenizers can be imported."""
        if not (self.model_dir / "model.bin").is_file() or not (self.model_dir / "tokenizer.json").is_file():
            return False
        if self._importable is None:
            try:
                import ctranslate2  # noqa: F401
                import tokenizers  # noqa: F401
                self._importable = True
            except ImportError:
                self._importable = False
        return self._importable

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def _load(self) -> None:
        import ctranslate2
        from tokenizers import Tokenizer

        self._tok = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))
        self._model = ctranslate2.Translator(str(self.model_dir), device="cpu", compute_type=self.compute_type,
                                             inter_threads=1, intra_threads=self.threads)
        log.info("translation model loaded")

    def unload(self) -> None:
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
            self._model = None
            self._tok = None
        log.info("translation model unloaded")

    def _touch(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
        if self.idle_seconds and self.idle_seconds > 0:
            self._timer = threading.Timer(self.idle_seconds, self.unload)
            self._timer.daemon = True
            self._timer.start()

    # ------------------------------------------------------------------ #
    def translate_many(self, texts: list[str], src: str, tgt: str, beam_size: int = 3) -> list[str]:
        """Translate a batch of short texts (one sentence each works best). Empty strings stay empty."""
        out = [""] * len(texts)
        todo = [(i, t.strip()) for i, t in enumerate(texts) if t and t.strip()]
        if not todo:
            return out
        with self._lock:
            pending: list[tuple[int, str]] = []
            for i, t in todo:
                hit = self._cache.get((src, tgt, t))
                if hit is not None:
                    self._cache.move_to_end((src, tgt, t))
                    out[i] = hit
                else:
                    pending.append((i, t))
            if pending:
                if not self.available():
                    raise RuntimeError("translation model is not available")
                if self._model is None:
                    self._load()
                sources, prefixes = [], []
                for _, t in pending:
                    pieces = self._tok.encode(t, add_special_tokens=False).tokens[:400]
                    sources.append([src] + pieces + ["</s>"])
                    prefixes.append([tgt])
                results = self._model.translate_batch(sources, target_prefix=prefixes, beam_size=beam_size,
                                                      max_decoding_length=300, repetition_penalty=1.1,
                                                      no_repeat_ngram_size=4)
                for (i, t), res in zip(pending, results):
                    toks = [x for x in res.hypotheses[0] if x != tgt]
                    ids = [self._tok.token_to_id(x) for x in toks]
                    text = self._tok.decode([x for x in ids if x is not None], skip_special_tokens=True).strip()
                    out[i] = text
                    self._cache[(src, tgt, t)] = text
                    if len(self._cache) > self._cache_size:
                        self._cache.popitem(last=False)
            self._touch()
        return out

    def translate(self, text: str, src: str, tgt: str) -> str:
        return self.translate_many([text], src, tgt)[0]

    def translate_nbest(self, text: str, src: str, tgt: str, n: int = 4) -> list[str]:
        """Up to ``n`` alternative translations of one sentence, best first (used to pick one that keeps key terms)."""
        text = (text or "").strip()
        if not text:
            return []
        with self._lock:
            if not self.available():
                raise RuntimeError("translation model is not available")
            if self._model is None:
                self._load()
            pieces = self._tok.encode(text, add_special_tokens=False).tokens[:400]
            res = self._model.translate_batch([[src] + pieces + ["</s>"]], target_prefix=[[tgt]],
                                              beam_size=max(n, 3), num_hypotheses=n, max_decoding_length=300,
                                              repetition_penalty=1.1, no_repeat_ngram_size=4)[0]
            outs: list[str] = []
            for hyp in res.hypotheses:
                ids = [self._tok.token_to_id(x) for x in hyp if x != tgt]
                s = self._tok.decode([i for i in ids if i is not None], skip_special_tokens=True).strip()
                if s and s not in outs:
                    outs.append(s)
            self._touch()
        return outs
