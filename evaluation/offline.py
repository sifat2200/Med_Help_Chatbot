"""Helpers that let the evaluation run without Pinecone or the Llama model."""
from __future__ import annotations

import json
import re
from pathlib import Path

from src.retrieval import Chunk


def load_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def chunks_from_jsonl(path: str | Path) -> list[Chunk]:
    return [Chunk.from_record(r) for r in load_jsonl(path)]


class InMemoryDense:
    """Cosine search over locally embedded chunks (numpy). Lets you compare embedding models and
    chunk sizes offline, with exactly the same scoring Pinecone's cosine metric would give."""

    def __init__(self, chunks: list[Chunk], embedder):
        import numpy as np  # lazy

        self._np = np
        self.chunks = chunks
        texts = [f"{c.section}. {c.text}" if c.section else c.text for c in chunks]
        self.matrix = np.asarray(embedder.embed_documents(texts), dtype="float32")
        self.embedder = embedder

    def search(self, query: str, k: int, sources=None) -> list[Chunk]:
        np = self._np
        q = np.asarray(self.embedder.embed_query(query), dtype="float32")
        scores = self.matrix @ q  # vectors are L2-normalised -> cosine
        out = []
        for i in np.argsort(-scores)[: k * 3]:
            c = self.chunks[int(i)]
            if sources and c.source not in sources:
                continue
            out.append(Chunk(c.id, c.text, c.source, c.page, c.section, dense_score=float(scores[i])))
            if len(out) == k:
                break
        return out


class ExtractiveStubGenerator:
    """Deterministic stand-in for the LLM: quotes the first sentence of passage [1] and cites it.

    It exercises the *pipeline* (safety gates, retrieval, citation, validation) in CI. It says
    nothing about how well Llama 2 behaves - run ``--real`` for that.
    """

    _FIRST = re.compile(r"\[1\] \(source:[^)]*\)\n(.+?)(?:\n\n|\n</documents>)", re.S)

    def generate(self, prompt: str) -> str:
        m = self._FIRST.search(prompt)
        if not m:
            return "I do not have enough reliable information to answer."
        first = re.split(r"(?<=[.!?])\s+", " ".join(m.group(1).split()))[0]
        return f"According to the source: {first} [1]"
