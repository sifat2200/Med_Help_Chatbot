"""The medical RAG pipeline: safety gates -> retrieval -> grounded generation -> output checks.

Order matters and is deliberate:
  1. validate input
  2. EMERGENCY detection      (returns immediately; no retrieval, no LLM, no follow-up questions)
  3. prompt-injection screen  (refuse)
  4. prescribing / personal-dosing / stop-medication requests  (refuse, no LLM)
  5. retrieval (+ screening of retrieved text for injected instructions)
  6. no usable context -> honest "not enough information" (no LLM, so nothing to hallucinate)
  7. generation with delimited, untrusted context
  8. output validation + citation sanitising, then citations are attached from the retrieved chunks
"""
from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Optional

from . import prompt as P
from .citations import build_citations, sanitize_markers
from .logging_setup import Metrics, log_event, short_hash
from .memory import ConversationStore, build_retrieval_query, format_history
from .retrieval import HybridRetriever
from .safety import (INJECTION_REFUSAL, URGENT_FOOTER, classify_request, detect_emergency, detect_prompt_injection,
                     needs_urgent_footer, refusal_message, validate_input, validate_output)

# rough budget: ~3.2 chars/token for English medical text with the Llama tokenizer
_CHARS_PER_TOKEN = 3.2


_SENTENCE_END = ("." , "!", "?", ".)", '."', ".”", "。")


def trim_to_sentence(text: str) -> str:
    """If generation stopped at the token limit mid-sentence, cut back to the last complete sentence."""
    t = text.rstrip()
    core = re.sub(r"(\s*\[\d{1,2}\])+$", "", t)          # trailing citation markers belong to the sentence before them
    if not core or core.endswith(_SENTENCE_END):
        return t
    cut = max(t.rfind(m) for m in (". ", "! ", "? ", ".\n", "!\n", "?\n"))
    if cut >= len(t) * 0.4:          # keep at least 40% of what was written
        t = t[: cut + 1]
    else:
        t = t.rstrip(" ,;:-") + "…"
    # a dangling list marker such as "3." or "- " left at the end is not content
    t = re.sub(r"\s+(\d+[.)]|[-*•])$", "", t)
    lines = t.rstrip().splitlines()
    while lines and re.fullmatch(r"\s*(\d+[.)]|[-*•])?\s*", lines[-1] or ""):
        lines.pop()
    return "\n".join(lines).rstrip()


@dataclass
class ChatResult:
    answer: str
    status: str                       # ok | emergency | refused | blocked | no_context | invalid | error
    citations: list[dict] = field(default_factory=list)
    low_confidence: bool = False
    urgent_footer: bool = False
    emergency_category: str = ""
    timings_ms: dict = field(default_factory=dict)
    language: str = "en"              # "bn" when the answer was translated for a Bangla/Banglish question
    understood: str = ""              # the English question we answered (shown for Banglish so mistakes are visible)

    def to_dict(self) -> dict:
        return {
            "answer": self.answer, "status": self.status, "citations": self.citations,
            "low_confidence": self.low_confidence, "urgent_footer": self.urgent_footer, "emergency": self.status == "emergency",
            "emergency_category": self.emergency_category or None, "timings_ms": self.timings_ms,
            "language": self.language, "understood": self.understood or None,
        }


class RAGPipeline:
    def __init__(self, retriever: HybridRetriever, generator, memory: ConversationStore, settings,
                 logger: Optional[logging.Logger] = None, metrics: Optional[Metrics] = None):
        self.retriever = retriever
        self.generator = generator
        self.memory = memory
        self.settings = settings
        self.log = logger or logging.getLogger("medhelp")
        self.metrics = metrics or Metrics()

    # ------------------------------------------------------------------ #
    def _finish(self, sid: str, question: str, res: ChatResult, t_start: float, store: bool = True) -> ChatResult:
        res.timings_ms["total"] = round((time.perf_counter() - t_start) * 1000, 1)
        self.metrics.observe("total_latency_ms", res.timings_ms["total"])
        self.metrics.incr(f"status.{res.status}")
        if store:
            self.memory.add(sid, "user", question)
            self.memory.add(sid, "assistant", res.answer)  # stored WITHOUT the footer so it is not fed back into prompts
        if res.status in {"ok", "no_context", "refused", "blocked"} and needs_urgent_footer(question):
            res.answer = f"{res.answer}\n\n{URGENT_FOOTER}"
            res.urgent_footer = True
            self.metrics.incr("urgent_footer_added")
        # NOTE: lengths and hashes only; never the question or answer text.
        log_event(self.log, "chat_completed", status=res.status, question_len=len(question),
                  question_tag=short_hash(question), citations=len(res.citations),
                  low_confidence=res.low_confidence, **{f"t_{k}": v for k, v in res.timings_ms.items()})
        return res

    def _fit_context(self, question: str, chunks: list[dict], history_text: str, diagnosis: bool) -> str:
        """Shrink passages/history until the prompt plus the answer fits the model's context window.

        Uses the model's own tokenizer when it offers ``count_tokens`` (exact), else a characters-per-token estimate.
        """
        budget_tokens = self.settings.context_length - self.settings.max_new_tokens - 8
        budget_chars = int(budget_tokens * _CHARS_PER_TOKEN)
        count = getattr(self.generator, "count_tokens", None)
        max_ctx = self.settings.max_context_chars
        full = ""
        for _ in range(8):
            ctx = P.format_context(chunks, max_ctx)
            user = P.build_user_block(question, ctx, history_text, diagnosis)
            full = P.build_llama2_prompt(P.SYSTEM_PROMPT, user)
            too_long = len(full) > budget_chars
            if count is not None and getattr(self.generator, "loaded", True):
                try:
                    too_long = count(full) > budget_tokens
                except Exception:
                    pass  # fall back to the character estimate
            if not too_long or max_ctx < 300:
                return full
            max_ctx = int(max_ctx * 0.8)
            history_text = history_text[-int(len(history_text) * 0.6):] if history_text else ""
        return full

    # ------------------------------------------------------------------ #
    def _prepare(self, session_id: str, question: str):
        """Run every gate and the retrieval. Returns a finished ``ChatResult`` (no LLM needed) or a ``_Prepared``."""
        t0 = time.perf_counter()
        self.metrics.incr("requests")

        check = validate_input(question, self.settings.max_message_chars)
        if not check.ok:
            return self._finish(session_id, "", ChatResult(check.reason, "invalid"), t0, store=False)
        q = check.cleaned

        emergency = detect_emergency(q)
        if emergency.is_emergency:
            self.metrics.incr("emergency_detected")
            log_event(self.log, "emergency_detected", level=logging.WARNING, category=emergency.category)
            return self._finish(session_id, q, ChatResult(emergency.message, "emergency",
                                emergency_category=emergency.category), t0)

        if detect_prompt_injection(q):
            self.metrics.incr("injection_blocked")
            log_event(self.log, "prompt_injection_blocked", level=logging.WARNING, source="user")
            return self._finish(session_id, q, ChatResult(INJECTION_REFUSAL, "blocked"), t0, store=False)

        flags = classify_request(q)
        if flags.must_refuse:
            self.metrics.incr("refused")
            return self._finish(session_id, q, ChatResult(refusal_message(flags), "refused"), t0)

        history = self.memory.history(session_id)
        search_query = build_retrieval_query(q, history)
        try:
            rr = self.retriever.retrieve(search_query)
        except Exception as exc:
            log_event(self.log, "retrieval_failed", level=logging.ERROR, exc_type=type(exc).__name__)
            self.metrics.incr("retrieval_failures")
            return self._finish(session_id, q, ChatResult(P.GENERIC_ERROR_MESSAGE, "error"), t0, store=False)
        self.metrics.observe("retrieval_ms", rr.duration_ms)
        for err in rr.errors:
            self.metrics.incr(f"retrieval_error.{err.split(':')[0]}")
            log_event(self.log, "retrieval_degraded", level=logging.WARNING, detail=err)

        # retrieved text is untrusted: drop passages that contain injected instructions
        safe_chunks = []
        for c in rr.chunks:
            if detect_prompt_injection(c.text):
                self.metrics.incr("injection_in_document")
                log_event(self.log, "prompt_injection_blocked", level=logging.WARNING, source="document", doc=c.source)
                continue
            safe_chunks.append(c)
        chunk_dicts = [c.to_dict() for c in safe_chunks]

        timings = {"retrieval": round(rr.duration_ms, 1)}
        if not chunk_dicts:
            self.metrics.incr("empty_retrieval")
            log_event(self.log, "empty_retrieval", level=logging.WARNING, candidates=rr.candidates, mode=rr.mode)
            return self._finish(session_id, q, ChatResult(P.NO_CONTEXT_MESSAGE, "no_context", timings_ms=timings), t0)

        low_conf = rr.top_dense_score is not None and rr.top_dense_score < self.settings.low_confidence_score
        if low_conf:
            self.metrics.incr("low_confidence")

        history_text = format_history(history, self.settings.memory_history_chars)
        return _Prepared(
            question=q, chunks=chunk_dicts, prompt=self._fit_context(q, chunk_dicts, history_text, flags.diagnosis_request),
            context_text="\n".join(c["text"] for c in chunk_dicts), low_conf=low_conf, timings=timings, t0=t0)

    def _model_failed(self, session_id: str, prep: "_Prepared", exc: Exception) -> ChatResult:
        self.metrics.incr("model_failures")
        log_event(self.log, "model_failed", level=logging.ERROR, exc_type=type(exc).__name__)
        return self._finish(session_id, prep.question, ChatResult(P.GENERIC_ERROR_MESSAGE, "error", timings_ms=prep.timings),
                            prep.t0, store=False)

    def _complete(self, session_id: str, prep: "_Prepared", raw: str, llm_seconds: float) -> ChatResult:
        """Validate the model output, sanitise citation markers and attach citations."""
        q, timings = prep.question, prep.timings
        timings["llm"] = round(llm_seconds * 1000, 1)
        self.metrics.observe("llm_ms", timings["llm"])

        out = validate_output(trim_to_sentence(raw), prep.context_text)
        if out.violations:
            self.metrics.incr("output_violations")
            log_event(self.log, "output_validation", level=logging.WARNING, violations=",".join(out.violations), blocked=out.blocked)
        if out.blocked:
            return self._finish(session_id, q, ChatResult(out.text, "blocked", timings_ms=timings), prep.t0)

        answer, used = sanitize_markers(out.text, len(prep.chunks))
        if not answer:
            return self._finish(session_id, q, ChatResult(P.NO_CONTEXT_MESSAGE, "no_context", timings_ms=timings), prep.t0)
        if prep.low_conf:
            answer = f"{answer}\n\n{P.LOW_CONFIDENCE_NOTE}"
        citations = build_citations(prep.chunks, used)
        if citations:
            self.metrics.incr("answers_with_citations")
        return self._finish(session_id, q, ChatResult(answer, "ok", citations, prep.low_conf, timings_ms=timings), prep.t0)

    def answer(self, session_id: str, question: str) -> ChatResult:
        prep = self._prepare(session_id, question)
        if isinstance(prep, ChatResult):
            return prep
        t_llm = time.perf_counter()
        try:
            raw = self.generator.generate(prep.prompt)
        except Exception as exc:
            return self._model_failed(session_id, prep, exc)
        return self._complete(session_id, prep, raw, time.perf_counter() - t_llm)

    def answer_stream(self, session_id: str, question: str):
        """Same pipeline as ``answer`` but yields events so the browser can show text as it is written:

        ``("status", "searching" | "writing")``, ``("token", text)``, and finally ``("result", ChatResult)``.
        The streamed text is a *draft*: the final ``result`` holds the validated answer (and citations) that
        replaces it. The draft is also checked while it grows, and generation is cut short if it breaks a safety rule.
        """
        yield ("status", "searching")
        prep = self._prepare(session_id, question)
        if isinstance(prep, ChatResult):
            yield ("result", prep)
            return
        yield ("status", "writing")
        t_llm = time.perf_counter()
        acc, pieces = "", 0
        stream = getattr(self.generator, "stream", None)
        try:
            if stream is None:
                acc = self.generator.generate(prep.prompt)
                yield ("token", acc)
            else:
                gen = stream(prep.prompt)
                try:
                    for piece in gen:
                        acc += piece
                        pieces += 1
                        yield ("token", piece)
                        if pieces % 6 == 0 and validate_output(acc, prep.context_text).blocked:
                            break  # stop writing: the final validation below replaces the draft with the safe message
                finally:
                    close = getattr(gen, "close", None)
                    if close:
                        close()
        except Exception as exc:
            yield ("result", self._model_failed(session_id, prep, exc))
            return
        yield ("result", self._complete(session_id, prep, acc.strip(), time.perf_counter() - t_llm))


@dataclass
class _Prepared:
    question: str
    chunks: list[dict]
    prompt: str
    context_text: str
    low_conf: bool
    timings: dict
    t0: float
