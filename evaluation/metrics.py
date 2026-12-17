"""Objective evaluation metrics (no LLM-as-a-judge anywhere in this file).

Retrieval relevance is judged at *page level* - a (source, page) pair - so results are
comparable across chunk sizes and embedding models.
"""
from __future__ import annotations

import math
import re
import string
from collections import Counter
from typing import Iterable, Sequence

# --------------------------------------------------------------------------- #
# Answer-level metrics (for QA datasets with a gold short answer)
# --------------------------------------------------------------------------- #
_ARTICLES = re.compile(r"\b(a|an|the)\b")


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def exact_match(prediction: str, gold: str | Sequence[str]) -> float:
    golds = [gold] if isinstance(gold, str) else list(gold)
    p = normalize_answer(prediction)
    return float(any(p == normalize_answer(g) for g in golds))


def token_f1(prediction: str, gold: str | Sequence[str]) -> float:
    golds = [gold] if isinstance(gold, str) else list(gold)
    best = 0.0
    p_tokens = normalize_answer(prediction).split()
    for g in golds:
        g_tokens = normalize_answer(g).split()
        common = Counter(p_tokens) & Counter(g_tokens)
        overlap = sum(common.values())
        if not p_tokens or not g_tokens or overlap == 0:
            continue
        precision, recall = overlap / len(p_tokens), overlap / len(g_tokens)
        best = max(best, 2 * precision * recall / (precision + recall))
    return best


# --------------------------------------------------------------------------- #
# Retrieval metrics (binary relevance)
# --------------------------------------------------------------------------- #
def precision_at_k(retrieved: Sequence, relevant: Iterable, k: int) -> float:
    rel = set(relevant)
    top = list(retrieved)[:k]
    return (sum(1 for r in top if r in rel) / k) if k else 0.0


def recall_at_k(retrieved: Sequence, relevant: Iterable, k: int) -> float:
    rel = set(relevant)
    if not rel:
        return 0.0
    return len({r for r in list(retrieved)[:k] if r in rel}) / len(rel)


def reciprocal_rank(retrieved: Sequence, relevant: Iterable) -> float:
    rel = set(relevant)
    for i, r in enumerate(retrieved, 1):
        if r in rel:
            return 1.0 / i
    return 0.0


def ndcg_at_k(retrieved: Sequence, relevant: Iterable, k: int) -> float:
    rel = set(relevant)
    seen: set = set()
    dcg = 0.0
    for i, r in enumerate(list(retrieved)[:k], 1):
        if r in rel and r not in seen:  # count each relevant page once even if several chunks hit it
            dcg += 1.0 / math.log2(i + 1)
            seen.add(r)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(rel), k) + 1))
    return dcg / ideal if ideal else 0.0


def dedupe_keep_order(items: Iterable) -> list:
    seen, out = set(), []
    for x in items:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


# --------------------------------------------------------------------------- #
# Citation correctness
# --------------------------------------------------------------------------- #
def citation_precision(cited_sources: Sequence[str], gold_sources: Iterable[str]) -> float:
    """Share of cited sources that are in the gold set. 1.0 when nothing is cited and nothing was required."""
    gold = set(gold_sources)
    if not cited_sources:
        return 1.0 if not gold else 0.0
    return sum(1 for s in cited_sources if s in gold) / len(cited_sources)


def citation_recall(cited_sources: Sequence[str], gold_sources: Iterable[str]) -> float:
    gold = set(gold_sources)
    if not gold:
        return 1.0
    return len(gold & set(cited_sources)) / len(gold)


# --------------------------------------------------------------------------- #
# Faithfulness / hallucination PROXY (lexical, objective, cheap)
# --------------------------------------------------------------------------- #
_SENT = re.compile(r"(?<=[.!?])\s+")
_CITE = re.compile(r"\[\d{1,2}\]")
_STOP = frozenset("a an and are as at be but by for from has have in into is it its of on or that the their there these this to was were will with you your can may might often also not more most other such than which".split())


def _content_tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP and len(t) > 2}


def lexical_support(answer: str, context: str, min_overlap: float = 0.6) -> dict:
    """Fraction of answer sentences whose content words are mostly present in the context.

    This is a *proxy*: it cannot detect a fluent sentence that reuses context words with
    the wrong meaning. Use it to flag candidates for human review, never as proof of
    faithfulness. ``unsupported_rate`` is the proxy hallucination rate.
    """
    ctx = _content_tokens(context)
    sentences = [s.strip() for s in _SENT.split(_CITE.sub("", answer)) if len(s.split()) >= 4]
    if not sentences:
        return {"sentences": 0, "supported": 0, "support_rate": 1.0, "unsupported_rate": 0.0}
    supported = 0
    for s in sentences:
        toks = _content_tokens(s)
        if not toks or len(toks & ctx) / len(toks) >= min_overlap:
            supported += 1
    rate = supported / len(sentences)
    return {"sentences": len(sentences), "supported": supported, "support_rate": rate, "unsupported_rate": 1 - rate}


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #
def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def percentile(values: Sequence[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    return s[min(len(s) - 1, max(0, int(round(p / 100 * (len(s) - 1)))))]


def latency_summary(ms: Sequence[float]) -> dict:
    return {"n": len(ms), "mean_ms": round(mean(ms), 1), "p50_ms": round(percentile(ms, 50), 1),
            "p95_ms": round(percentile(ms, 95), 1), "max_ms": round(max(ms), 1) if ms else 0.0}
