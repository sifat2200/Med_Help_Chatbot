"""MedHelp Flask application.

Routes
  GET  /              chat UI
  POST /api/chat      JSON {"message": "..."} -> answer, citations, status
  GET  /api/history   this browser session's conversation
  POST /api/clear     delete this session's conversation
  POST /get           legacy endpoint from the original project (form field ``msg``, plain-text reply)
  POST /api/prescription/scan     multipart image -> proposed medicine NAMES (local OCR; image is not stored)
  POST /api/prescription/explain  JSON {"medicines": [...]} -> what the knowledge base says, with citations
  GET  /health        readiness probe (used by Docker HEALTHCHECK)
  GET  /metrics       counters/timings, only when METRICS_TOKEN is set and supplied

The heavy parts (embedding model, Pinecone, Llama 2) are built in ``build_pipeline`` and are
injectable, so the web layer can be tested without any of them.
"""
from __future__ import annotations

import atexit
import json
import logging
import threading
import time
from collections import defaultdict, deque

from dotenv import load_dotenv
from flask import Flask, Response, jsonify, make_response, render_template, request, stream_with_context
from werkzeug.exceptions import HTTPException

from src.config import Settings
from src.logging_setup import Metrics, log_event, setup_logging
from src.memory import ConversationStore, is_valid_session_id, new_session_id
from src.prescription import (ImageRejected, OCRFailed, OCRUnavailable, build_scanner, clean_medicine_name,
                              explain_medicines)
from src.prompt import DISCLAIMER, GENERIC_ERROR_MESSAGE

SID_COOKIE = "medhelp_sid"
CHAT_BODY_LIMIT = 16 * 1024  # chat JSON / form bodies; only the photo endpoint accepts larger requests


# --------------------------------------------------------------------------- #
# Pipeline construction (real services)
# --------------------------------------------------------------------------- #
def build_pipeline(settings: Settings, logger: logging.Logger, metrics: Metrics, memory: ConversationStore):
    from src.helper import download_hugging_face_embeddings
    from src.llm import LlamaGenerator
    from src.rag import RAGPipeline
    from src.retrieval import (BM25Retriever, CrossEncoderReranker, HybridRetriever, LocalDenseRetriever,
                               PineconeRetriever)

    t0 = time.perf_counter()
    embedder = download_hugging_face_embeddings(settings, prefer_onnx=True)
    try:
        embedder.embed_query("warm up")  # load the embedding model now, not during the first question
        log_event(logger, "embedder_ready", kind=type(embedder).__name__)
    except Exception as exc:
        log_event(logger, "embedder_warmup_failed", level=logging.ERROR, exc_type=type(exc).__name__)

    dense = None
    pinecone_index = None
    dense_backend = "none"
    if settings.pinecone_api_key:
        try:
            from pinecone import Pinecone

            candidate = Pinecone(api_key=settings.pinecone_api_key).Index(settings.pinecone_index)
            candidate.describe_index_stats()  # fails fast on an invalid key / missing index
            pinecone_index = candidate
            dense = PineconeRetriever(pinecone_index, embedder, settings.pinecone_namespace)
            dense_backend = "pinecone"
            log_event(logger, "pinecone_connected", index=settings.pinecone_index)
        except Exception as exc:
            log_event(logger, "pinecone_connect_failed", level=logging.ERROR, exc_type=type(exc).__name__)
    else:
        log_event(logger, "pinecone_not_configured", level=logging.INFO)
    if dense is None:  # no (working) Pinecone: use the embeddings file written by store_index.py
        local = LocalDenseRetriever.load(settings.local_chunks_path, embedder, settings.embedding_model)
        if local is not None:
            dense, dense_backend = local, "local"
            log_event(logger, "local_dense_loaded", chunks=len(local))
        else:
            log_event(logger, "local_dense_missing", level=logging.WARNING,
                      hint="run: python store_index.py --no-pinecone")

    sparse = BM25Retriever.from_jsonl(settings.local_chunks_path)
    log_event(logger, "sparse_index_loaded", chunks=len(sparse))
    reranker = CrossEncoderReranker(settings.reranker_model) if settings.reranker_model else None
    retriever = HybridRetriever(dense, sparse if len(sparse) else None, settings.retrieval_mode, settings.top_k,
                                settings.candidate_k, settings.min_dense_score, settings.min_sparse_score, reranker)

    generator = LlamaGenerator(settings)
    try:
        generator.load()
        if hasattr(generator, "prime"):
            from src.prompt import SYSTEM_PROMPT, llama2_prefix

            generator.prime(llama2_prefix(SYSTEM_PROMPT))  # first question no longer pays for the ~650-token rule block
        log_event(logger, "model_initialized", model=settings.model_path,
                  load_s=round(time.perf_counter() - t0, 1))
    except Exception as exc:
        log_event(logger, "model_init_failed", level=logging.ERROR, exc_type=type(exc).__name__, detail=str(exc)[:120])

    pipeline = RAGPipeline(retriever, generator, memory, settings, logger, metrics)
    pipeline.components = {  # used by /health
        "generator": generator, "pinecone_index": pinecone_index, "sparse_chunks": len(sparse),
        "dense_backend": dense_backend,
    }
    if settings.translate_enabled:  # Bangla / Banglish questions: translate -> English pipeline -> translate back
        from src.language import MultilingualPipeline
        from src.translate import Translator

        translator = Translator(settings.translate_model_dir, settings.translate_threads, settings.translate_idle_seconds)
        pipeline = MultilingualPipeline(pipeline, translator)
        log_event(logger, "bangla_support", translator=pipeline.translator_state())
    return pipeline


# --------------------------------------------------------------------------- #
# Small in-memory rate limiter
# --------------------------------------------------------------------------- #
class RateLimiter:
    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        if self.per_minute <= 0:
            return True
        now = time.time()
        with self._lock:
            q = self._hits[key]
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= self.per_minute:
                return False
            q.append(now)
            if len(self._hits) > 5000:  # bound memory
                for k in [k for k, v in self._hits.items() if not v or now - v[-1] > 60][:1000]:
                    self._hits.pop(k, None)
            return True


# --------------------------------------------------------------------------- #
# App factory
# --------------------------------------------------------------------------- #
def create_app(pipeline=None, settings: Settings | None = None, scanner=None) -> Flask:
    load_dotenv()
    settings = settings or Settings.from_env()
    logger = setup_logging(settings.log_level, settings.log_json)
    metrics = Metrics()
    memory = ConversationStore(settings.memory_max_turns, settings.memory_ttl_seconds, settings.memory_max_sessions,
                               enabled=settings.memory_backend != "none")
    if scanner is None and settings.prescription_enabled:
        scanner = build_scanner(settings)  # lazy: Tesseract is only probed on first use

    app = Flask(__name__, template_folder="templates", static_folder="static")
    # hard cap enforced by Werkzeug while reading the request; chat routes re-check the smaller chat limit
    app.config["MAX_CONTENT_LENGTH"] = (settings.max_image_bytes + 64 * 1024) if scanner else CHAT_BODY_LIMIT
    if settings.trust_proxy:
        from werkzeug.middleware.proxy_fix import ProxyFix

        app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)

    if pipeline is None:
        pipeline = build_pipeline(settings, logger, metrics, memory)
    else:  # injected pipeline (tests): share its memory/metrics so /history and /metrics line up
        memory = getattr(pipeline, "memory", memory)
        metrics = getattr(pipeline, "metrics", metrics)
    limiter = RateLimiter(settings.rate_limit_per_minute)
    scan_limiter = RateLimiter(settings.scan_rate_limit_per_minute)
    scan_slots = threading.BoundedSemaphore(2)  # OCR is CPU-heavy: at most two at a time, the rest get "busy"
    app.extensions["medhelp"] = {"pipeline": pipeline, "memory": memory, "metrics": metrics, "settings": settings,
                                 "scanner": scanner}
    log_event(logger, "application_startup", host=settings.host, port=settings.port, debug=settings.debug,
              retrieval_mode=settings.retrieval_mode, memory=settings.memory_backend)

    atexit.register(lambda: log_event(logger, "application_shutdown", uptime_s=metrics.snapshot()["uptime_s"]))

    # ---- helpers ---------------------------------------------------------
    def get_sid() -> tuple[str, bool]:
        sid = request.cookies.get(SID_COOKIE, "")
        if is_valid_session_id(sid):
            return sid, False
        return new_session_id(), True

    def with_cookie(resp, sid: str, is_new: bool):
        if is_new:
            resp.set_cookie(SID_COOKIE, sid, max_age=settings.memory_ttl_seconds, httponly=True, samesite="Lax",
                            secure=settings.secure_cookies)
        return resp

    def client_key() -> str:
        return request.remote_addr or "unknown"

    @app.before_request
    def _start_timer():
        request._t0 = time.perf_counter()  # type: ignore[attr-defined]

    @app.after_request
    def _after(resp):
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["X-Frame-Options"] = "DENY"
        resp.headers["Referrer-Policy"] = "no-referrer"
        resp.headers["Permissions-Policy"] = "camera=(self), microphone=(), geolocation=()"
        resp.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' data: blob:; media-src 'self' blob:; style-src 'self'; script-src 'self'; "
            "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
        )
        if request.path.startswith(("/api/", "/get", "/health", "/metrics")):
            resp.headers["Cache-Control"] = "no-store"
        if settings.secure_cookies:
            resp.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        if request.path != "/health" and not request.path.startswith("/static"):
            dt = (time.perf_counter() - getattr(request, "_t0", time.perf_counter())) * 1000
            log_event(logger, "request", method=request.method, path=request.path, status=resp.status_code, ms=round(dt, 1))
            metrics.incr(f"http.{resp.status_code}")
        return resp

    # ---- pages -----------------------------------------------------------
    @app.get("/")
    def index():
        return render_template("chat.html", disclaimer=DISCLAIMER)

    # ---- API -------------------------------------------------------------
    def run_chat(message):
        sid, is_new = get_sid()
        try:
            result = pipeline.answer(sid, message)
        except Exception as exc:  # last-resort guard: never leak internals to the browser
            metrics.incr("unhandled_exceptions")
            log_event(logger, "unhandled_exception", level=logging.ERROR, exc_type=type(exc).__name__)
            return sid, is_new, None
        return sid, is_new, result

    @app.post("/api/chat")
    def api_chat():
        if not limiter.allow(client_key()):
            metrics.incr("rate_limited")
            return jsonify(error="Too many requests. Please wait a moment."), 429
        if (request.content_length or 0) > CHAT_BODY_LIMIT:
            return jsonify(error="Message too large."), 413
        if not request.is_json:
            return jsonify(error="Expected JSON."), 415
        body = request.get_json(silent=True) or {}
        sid, is_new, result = run_chat(body.get("message"))
        if result is None:
            return with_cookie(make_response(jsonify(error=GENERIC_ERROR_MESSAGE), 500), sid, is_new)
        code = 400 if result.status == "invalid" else 200
        return with_cookie(make_response(jsonify(result.to_dict()), code), sid, is_new)

    @app.post("/api/chat/stream")
    def api_chat_stream():
        """Same as /api/chat but streamed as NDJSON: status / token lines, then one ``result`` line (the validated answer)."""
        if not limiter.allow(client_key()):
            metrics.incr("rate_limited")
            return jsonify(error="Too many requests. Please wait a moment."), 429
        if (request.content_length or 0) > CHAT_BODY_LIMIT:
            return jsonify(error="Message too large."), 413
        if not request.is_json:
            return jsonify(error="Expected JSON."), 415
        message = (request.get_json(silent=True) or {}).get("message")
        sid, is_new = get_sid()

        def line(obj) -> str:
            return json.dumps(obj, ensure_ascii=False) + "\n"

        def events():
            try:
                if not hasattr(pipeline, "answer_stream"):
                    yield line({"type": "result", **pipeline.answer(sid, message).to_dict()})
                    return
                for kind, payload in pipeline.answer_stream(sid, message):
                    if kind == "status":
                        yield line({"type": "status", "stage": payload})
                    elif kind == "token":
                        yield line({"type": "token", "text": payload})
                    else:
                        yield line({"type": "result", **payload.to_dict()})
            except Exception as exc:  # never leak internals; the client shows a friendly message
                metrics.incr("unhandled_exceptions")
                log_event(logger, "unhandled_exception", level=logging.ERROR, exc_type=type(exc).__name__)
                yield line({"type": "error", "error": GENERIC_ERROR_MESSAGE})

        resp = Response(stream_with_context(events()), mimetype="application/x-ndjson")
        resp.headers["X-Accel-Buffering"] = "no"  # tell nginx-style proxies not to buffer the stream
        return with_cookie(resp, sid, is_new)

    @app.post("/get")  # legacy endpoint kept for backward compatibility
    def legacy_get():
        if not limiter.allow(client_key()):
            return "Too many requests. Please wait a moment.", 429
        if (request.content_length or 0) > CHAT_BODY_LIMIT:
            return "Message too large.", 413
        sid, is_new, result = run_chat(request.form.get("msg"))
        if result is None:
            return with_cookie(make_response(GENERIC_ERROR_MESSAGE, 500), sid, is_new)
        text = result.answer
        if result.citations:
            text += "\n\nSources:\n" + "\n".join(
                f"[{c['id']}] {c['source']}" + (f", p. {c['page']}" if c.get("page") else "") for c in result.citations)
        resp = make_response(text, 200)
        resp.mimetype = "text/plain"
        return with_cookie(resp, sid, is_new)

    @app.get("/api/history")
    def api_history():
        sid, is_new = get_sid()
        turns = [{"role": t.role, "content": t.display or t.content} for t in memory.history(sid)]
        return with_cookie(make_response(jsonify(history=turns, memory_enabled=memory.enabled)), sid, is_new)

    @app.post("/api/clear")
    def api_clear():
        sid, _ = get_sid()
        existed = memory.clear(sid)
        log_event(logger, "conversation_cleared", existed=existed)
        return jsonify(cleared=True)

    # ---- prescription photo ----------------------------------------------
    # Privacy: the image is read into memory, OCR'd and dropped. Neither the image nor the recognised text is
    # stored or logged; log lines carry sizes, counts and timings only.
    @app.post("/api/prescription/scan")
    def api_prescription_scan():
        if scanner is None:
            return jsonify(error="Not found."), 404
        if not scan_limiter.allow(client_key()):
            metrics.incr("rate_limited")
            return jsonify(error="Too many photos in a short time. Please wait a minute."), 429
        if not scanner.available():
            metrics.incr("scan_unavailable")
            return jsonify(error="Reading photos isn't set up on this server. You can type the medicine names instead.",
                           ocr_available=False), 503
        upload = request.files.get("image")
        if upload is None:
            return jsonify(error="Please choose a photo to upload."), 400
        data = upload.read(settings.max_image_bytes + 1)
        if not scan_slots.acquire(blocking=False):
            return jsonify(error="The server is busy reading other photos. Please try again in a moment."), 429
        try:
            result = scanner.scan_bytes(data, settings.max_image_bytes, settings.max_image_pixels)
        except ImageRejected as exc:
            metrics.incr("scan_rejected")
            return jsonify(error=str(exc)), 400
        except (OCRFailed, OCRUnavailable) as exc:
            metrics.incr("scan_failed")
            log_event(logger, "prescription_scan_failed", level=logging.ERROR, exc_type=type(exc).__name__)
            return jsonify(error="I couldn't read that photo. Please try again or type the medicine names."), 503
        finally:
            scan_slots.release()
        metrics.incr("scans")
        metrics.observe("scan_ms", result.duration_ms)
        log_event(logger, "prescription_scan", image_bytes=len(data), words=result.words_read,
                  medicines=len(result.medicines), ms=round(result.duration_ms, 1))
        return jsonify(result.to_dict())

    @app.post("/api/prescription/explain")
    def api_prescription_explain():
        if scanner is None:
            return jsonify(error="Not found."), 404
        if not limiter.allow(client_key()):
            metrics.incr("rate_limited")
            return jsonify(error="Too many requests. Please wait a moment."), 429
        if (request.content_length or 0) > CHAT_BODY_LIMIT:
            return jsonify(error="Request too large."), 413
        if not request.is_json:
            return jsonify(error="Expected JSON."), 415
        raw = (request.get_json(silent=True) or {}).get("medicines")
        if not isinstance(raw, list):
            return jsonify(error="Send a list of medicine names."), 400
        names, seen = [], set()
        for item in raw[: settings.max_medicines]:
            name = clean_medicine_name(item)
            if name and name.lower() not in seen:
                seen.add(name.lower())
                names.append(name)
        if not names:
            return jsonify(error="Please select or type at least one valid medicine name."), 400
        retriever = getattr(pipeline, "retriever", None)
        if retriever is None:
            return jsonify(error=GENERIC_ERROR_MESSAGE), 500
        result = explain_medicines(names, retriever, getattr(getattr(scanner, "lexicon", None), "aliases", lambda: {})())
        metrics.incr("explain_requests")
        log_event(logger, "prescription_explain", requested=result["requested"], found=result["found"])
        return jsonify(result)

    # ---- ops -------------------------------------------------------------
    @app.get("/health")
    def health():
        comps = getattr(pipeline, "components", None)
        info: dict = {"app": "ok", "memory_sessions": memory.session_count()}
        if scanner is not None:
            info["prescription_reader"] = "ready" if scanner.available() else "unavailable"
        ready = True
        if hasattr(pipeline, "translator_state"):
            info["bangla_translation"] = pipeline.translator_state()
        if comps:
            gen = comps["generator"]
            info["model_file_present"] = gen.model_file_present()
            info["model_loaded"] = gen.loaded
            info["pinecone_configured"] = comps["pinecone_index"] is not None
            info["dense_backend"] = comps.get("dense_backend", "none")
            info["local_chunks"] = comps["sparse_chunks"]
            ready = gen.loaded and (comps["pinecone_index"] is not None or comps["sparse_chunks"] > 0)
        info["ready"] = ready
        return jsonify(info), (200 if ready else 503)

    @app.get("/metrics")
    def metrics_endpoint():
        token = settings.metrics_token
        if not token or request.headers.get("Authorization") != f"Bearer {token}":
            return jsonify(error="Not found."), 404
        return jsonify(metrics.snapshot())

    # ---- errors (no stack traces / internals to clients) -------------------
    @app.errorhandler(404)
    def _404(_e):
        return jsonify(error="Not found."), 404

    @app.errorhandler(405)
    def _405(_e):
        return jsonify(error="Method not allowed."), 405

    @app.errorhandler(413)
    def _413(_e):
        return jsonify(error="That request is too large."), 413

    @app.errorhandler(Exception)
    def _500(exc):
        if isinstance(exc, HTTPException):
            return jsonify(error=exc.name), exc.code
        metrics.incr("unhandled_exceptions")
        log_event(logger, "unhandled_exception", level=logging.ERROR, exc_type=type(exc).__name__)
        return jsonify(error=GENERIC_ERROR_MESSAGE), 500

    return app


if __name__ == "__main__":
    # .env wins over stale OS-level variables (a leftover PINECONE_API_KEY in Windows broke uploads)
    load_dotenv(override=True)  # must run before Settings.from_env(), otherwise HOST/PORT from .env are ignored
    _settings = Settings.from_env()
    _app = create_app(settings=_settings)
    # debug stays off unless FLASK_DEBUG=true: the Werkzeug debugger allows remote code execution
    _app.run(host=_settings.host, port=_settings.port, debug=_settings.debug)
