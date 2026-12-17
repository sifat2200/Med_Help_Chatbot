import logging
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.offline import ExtractiveStubGenerator, chunks_from_jsonl  # noqa: E402
from src.config import Settings  # noqa: E402
from src.logging_setup import Metrics  # noqa: E402
from src.memory import ConversationStore  # noqa: E402
from src.rag import RAGPipeline  # noqa: E402
from src.retrieval import BM25Retriever, HybridRetriever  # noqa: E402

CORPUS = ROOT / "evaluation" / "datasets" / "corpus_fixture.jsonl"


class RecordingGenerator:
    """Fake LLM: returns a canned reply and records the prompts it was given."""

    def __init__(self, reply="According to the source, allergens trigger reactions. [1]"):
        self.reply = reply
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.reply


class ExplodingGenerator:
    def generate(self, prompt):
        raise RuntimeError("model crashed: secret patient text")


@pytest.fixture
def settings():
    return Settings(rate_limit_per_minute=1000, log_level="CRITICAL")


@pytest.fixture
def quiet_logger():
    lg = logging.getLogger("medhelp.test")
    lg.setLevel(logging.CRITICAL)
    return lg


@pytest.fixture
def make_pipeline(settings, quiet_logger):
    def _make(generator=None, retriever=None, memory=None, **overrides):
        s = Settings(**{**settings.__dict__, **overrides}) if overrides else settings
        retr = retriever or HybridRetriever(None, BM25Retriever(chunks_from_jsonl(CORPUS)), "sparse", s.top_k,
                                            s.candidate_k, 0.0, s.min_sparse_score)
        return RAGPipeline(retr, generator or ExtractiveStubGenerator(), memory or ConversationStore(), s, quiet_logger, Metrics())

    return _make
