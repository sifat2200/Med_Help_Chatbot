"""Retrieval: dense (Pinecone), sparse (BM25) and hybrid with fusion, thresholds,
de-duplication and optional cross-encoder re-ranking.

Everything that touches an external service is injected, so the logic can be
unit-tested with fakes and evaluated offline (evaluation/run_retrieval_eval.py).
"""
from __future__ import annotations

import json
import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Optional, Protocol

from .helper import dedupe_chunks


@dataclass
class Chunk:
    id: str
    text: str
    source: str = "unknown"
    page: Optional[int] = None
    section: str = ""
    dense_score: Optional[float] = None
    sparse_score: Optional[float] = None
    rerank_score: Optional[float] = None
    fused_score: float = 0.0

    def to_dict(self) -> dict:
        return {"id": self.id, "text": self.text, "source": self.source, "page": self.page, "section": self.section}

    @classmethod
    def from_record(cls, rec: dict) -> "Chunk":
        meta = rec.get("metadata", rec)
        return cls(
            id=str(rec.get("id", "")),
            text=rec.get("text") or meta.get("text", ""),
            source=meta.get("source", "unknown"),
            page=meta.get("page"),
            section=meta.get("section", ""),
        )


class Searcher(Protocol):
    def search(self, query: str, k: int, sources: Optional[list[str]] = None) -> list[Chunk]: ...


# --------------------------------------------------------------------------- #
# Sparse retriever (BM25, no external dependency)
# --------------------------------------------------------------------------- #
_STOP = frozenset(
    "a an and are as at be but by for from has have he her his how i if in into is it its me my of on or our she that the their them "
    "there they this to was we were what when where which who why will with you your can do does should would could about".split()
)
_TOKEN = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


class BM25Retriever:
    def __init__(self, chunks: Iterable[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = list(chunks)
        self.k1, self.b = k1, b
        self._tf: list[Counter] = []
        self._len: list[int] = []
        df: Counter = Counter()
        for c in self.chunks:
            toks = tokenize(f"{c.section} {c.text}")
            tf = Counter(toks)
            self._tf.append(tf)
            self._len.append(len(toks))
            df.update(tf.keys())
        n = len(self.chunks)
        self._avg = (sum(self._len) / n) if n else 0.0
        self._idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    @classmethod
    def from_jsonl(cls, path: str | Path) -> "BM25Retriever":
        p = Path(path)
        if not p.is_file():
            return cls([])
        recs = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        return cls(Chunk.from_record(r) for r in recs)

    def __len__(self) -> int:
        return len(self.chunks)

    def search(self, query: str, k: int, sources: Optional[list[str]] = None) -> list[Chunk]:
        q = tokenize(query)
        if not q or not self.chunks:
            return []
        scored: list[tuple[float, int]] = []
        for i, tf in enumerate(self._tf):
            if sources and self.chunks[i].source not in sources:
                continue
            score = 0.0
            norm = self.k1 * (1 - self.b + self.b * self._len[i] / (self._avg or 1.0))
            for t in q:
                f = tf.get(t)
                if f:
                    score += self._idf.get(t, 0.0) * f * (self.k1 + 1) / (f + norm)
            if score > 0:
                scored.append((score, i))
        scored.sort(reverse=True)
        out = []
        for score, i in scored[:k]:
            c = self.chunks[i]
            out.append(Chunk(c.id, c.text, c.source, c.page, c.section, sparse_score=score))
        return out


# --------------------------------------------------------------------------- #
# Dense retriever (Pinecone)
# --------------------------------------------------------------------------- #
class PineconeRetriever:
    def __init__(self, index, embedder, namespace: str = ""):
        self.index = index
        self.embedder = embedder
        self.namespace = namespace

    def search(self, query: str, k: int, sources: Optional[list[str]] = None) -> list[Chunk]:
        vec = self.embedder.embed_query(query)
        kwargs = {"vector": vec, "top_k": k, "include_metadata": True, "namespace": self.namespace}
        if sources:
            kwargs["filter"] = {"source": {"$in": sources}}
        res = self.index.query(**kwargs)
        matches = res["matches"] if isinstance(res, dict) else res.matches
        out: list[Chunk] = []
        for m in matches:
            get = (lambda key, d=None: m.get(key, d)) if isinstance(m, dict) else (lambda key, d=None: getattr(m, key, d))
            meta = get("metadata") or {}
            out.append(Chunk(
                id=str(get("id", "")), text=meta.get("text", ""), source=meta.get("source", "unknown"),
                page=meta.get("page"), section=meta.get("section", ""), dense_score=float(get("score", 0.0)),
            ))
        return out


# --------------------------------------------------------------------------- #
# Local dense retriever (embeddings stored on disk; needs no Pinecone account)
# --------------------------------------------------------------------------- #
def embeddings_paths(chunks_path: str | Path) -> tuple[Path, Path]:
    base = Path(chunks_path).with_suffix("")
    return base.with_name(base.name.replace("chunks", "embeddings")).with_suffix(".npy"), \
        base.with_name(base.name.replace("chunks", "embeddings")).with_suffix(".meta.json")


def _ids_digest(ids: list[str]) -> str:
    import hashlib

    return hashlib.sha1("\n".join(ids).encode()).hexdigest()


def save_local_embeddings(chunks_path: str | Path, ids: list[str], vectors, model: str) -> Path:
    """Write ``embeddings.npy`` (+ meta with the chunk-id digest so a stale file is never used)."""
    import numpy as np

    npy, meta = embeddings_paths(chunks_path)
    arr = np.asarray(vectors, dtype="float32")
    np.save(npy, arr)
    meta.write_text(json.dumps({"model": model, "dim": int(arr.shape[1]), "count": int(arr.shape[0]),
                                "ids_sha1": _ids_digest(ids)}), encoding="utf-8")
    return npy


class LocalDenseRetriever:
    """Cosine search over a float32 matrix aligned with ``chunks.jsonl``. Vectors are L2-normalised."""

    def __init__(self, chunks: list[Chunk], matrix, embedder):
        self.chunks = chunks
        self.matrix = matrix
        self.embedder = embedder

    def __len__(self) -> int:
        return len(self.chunks)

    @classmethod
    def load(cls, chunks_path: str | Path, embedder, model: str = "") -> Optional["LocalDenseRetriever"]:
        """Return a retriever, or ``None`` when files are missing or do not match the current chunks/model."""
        try:
            import numpy as np

            npy, meta_path = embeddings_paths(chunks_path)
            if not (npy.is_file() and meta_path.is_file() and Path(chunks_path).is_file()):
                return None
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            recs = [json.loads(line) for line in Path(chunks_path).read_text(encoding="utf-8").splitlines() if line.strip()]
            chunks = [Chunk.from_record(r) for r in recs]
            if meta.get("ids_sha1") != _ids_digest([c.id for c in chunks]):
                return None  # chunks were rebuilt after the embeddings: ignore the stale file
            if model and meta.get("model") and meta["model"] != model:
                return None
            matrix = np.load(npy)
            if matrix.shape[0] != len(chunks):
                return None
            return cls(chunks, matrix, embedder)
        except Exception:
            return None

    def search(self, query: str, k: int, sources: Optional[list[str]] = None) -> list[Chunk]:
        import numpy as np

        if not len(self.chunks):
            return []
        q = np.asarray(self.embedder.embed_query(query), dtype="float32")
        scores = self.matrix @ q
        if sources:
            allowed = np.array([c.source in sources for c in self.chunks])
            scores = np.where(allowed, scores, -1.0)
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        out = []
        for i in sorted(top, key=lambda j: -scores[j]):
            if scores[i] < 0:
                continue
            c = self.chunks[int(i)]
            out.append(Chunk(c.id, c.text, c.source, c.page, c.section, dense_score=float(scores[i])))
        return out


# --------------------------------------------------------------------------- #
# Pure helpers
# --------------------------------------------------------------------------- #
def reciprocal_rank_fusion(rankings: list[list[Chunk]], k: int = 60) -> list[Chunk]:
    """Merge ranked lists by RRF; carries over both dense and sparse scores of a chunk."""
    merged: dict[str, Chunk] = {}
    for ranking in rankings:
        for rank, c in enumerate(ranking, start=1):
            m = merged.get(c.id)
            if m is None:
                m = Chunk(c.id, c.text, c.source, c.page, c.section)
                merged[c.id] = m
            m.fused_score += 1.0 / (k + rank)
            if c.dense_score is not None:
                m.dense_score = c.dense_score
            if c.sparse_score is not None:
                m.sparse_score = c.sparse_score
    return sorted(merged.values(), key=lambda c: c.fused_score, reverse=True)


def passes_threshold(c: Chunk, min_dense: float, min_sparse: float) -> bool:
    return (c.dense_score is not None and c.dense_score >= min_dense) or (
        c.sparse_score is not None and c.sparse_score >= min_sparse
    )


def dedupe_ranked(chunks: list[Chunk], near_threshold: float = 0.85) -> list[Chunk]:
    """Keep the highest-ranked copy of duplicate / near-duplicate passages."""
    kept_dicts = dedupe_chunks([{"text": c.text, "_i": i} for i, c in enumerate(chunks)], near_threshold)
    keep = {d["_i"] for d in kept_dicts}
    return [c for i, c in enumerate(chunks) if i in keep]


class CrossEncoderReranker:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None

    def rerank(self, query: str, chunks: list[Chunk]) -> list[Chunk]:
        if not chunks:
            return chunks
        if self._model is None:
            from sentence_transformers import CrossEncoder  # lazy

            self._model = CrossEncoder(self.model_name)
        scores = self._model.predict([(query, c.text) for c in chunks])
        for c, s in zip(chunks, scores):
            c.rerank_score = float(s)
        return sorted(chunks, key=lambda c: c.rerank_score or 0.0, reverse=True)


@dataclass
class RetrievalResult:
    chunks: list[Chunk]
    duration_ms: float = 0.0
    candidates: int = 0
    top_dense_score: Optional[float] = None
    mode: str = ""
    errors: list[str] = field(default_factory=list)


class HybridRetriever:
    def __init__(self, dense: Optional[Searcher] = None, sparse: Optional[Searcher] = None, mode: str = "hybrid",
                 top_k: int = 4, candidate_k: int = 12, min_dense: float = 0.30, min_sparse: float = 2.0,
                 reranker: Optional[CrossEncoderReranker] = None, clock: Callable[[], float] = time.perf_counter):
        self.dense, self.sparse = dense, sparse
        self.mode = mode
        self.top_k, self.candidate_k = top_k, candidate_k
        self.min_dense, self.min_sparse = min_dense, min_sparse
        self.reranker = reranker
        self._clock = clock

    def retrieve(self, query: str, sources: Optional[list[str]] = None, top_k: Optional[int] = None) -> RetrievalResult:
        t0 = self._clock()
        limit = top_k or self.top_k
        errors: list[str] = []
        dense_hits: list[Chunk] = []
        sparse_hits: list[Chunk] = []
        want_dense = self.mode in {"dense", "hybrid"} and self.dense is not None
        want_sparse = self.mode in {"sparse", "hybrid"} and self.sparse is not None
        if want_dense:
            try:
                dense_hits = self.dense.search(query, self.candidate_k, sources)
            except Exception as exc:  # network / index failure: degrade to sparse instead of failing the request
                errors.append(f"dense:{type(exc).__name__}")
        if want_sparse:
            try:
                sparse_hits = self.sparse.search(query, self.candidate_k, sources)
            except Exception as exc:
                errors.append(f"sparse:{type(exc).__name__}")

        ranked = reciprocal_rank_fusion([r for r in (dense_hits, sparse_hits) if r])
        candidates = len(ranked)
        ranked = [c for c in ranked if passes_threshold(c, self.min_dense, self.min_sparse)]
        ranked = dedupe_ranked(ranked)
        if self.reranker is not None and ranked:
            try:
                ranked = self.reranker.rerank(query, ranked)
            except Exception as exc:
                errors.append(f"rerank:{type(exc).__name__}")
        ranked = ranked[:limit]
        dense_scores = [c.dense_score for c in ranked if c.dense_score is not None]
        return RetrievalResult(
            chunks=ranked,
            duration_ms=(self._clock() - t0) * 1000,
            candidates=candidates,
            top_dense_score=max(dense_scores) if dense_scores else None,
            mode=self.mode,
            errors=errors,
        )
