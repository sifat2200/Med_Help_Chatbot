"""Streaming chat endpoint, local dense index (no Pinecone), OCR fallback for scanned PDFs, camera support."""
import json
from pathlib import Path

import pytest

import store_index
from app import create_app
from src import helper
from src.retrieval import (BM25Retriever, Chunk, HybridRetriever, LocalDenseRetriever, embeddings_paths,
                           save_local_embeddings)
from tests.conftest import RecordingGenerator
from tests.test_ingest_integration import PAGE1, PAGE2, make_pdf

ROOT = Path(__file__).resolve().parents[1]


class StreamingGenerator:
    """Fake LLM with the same ``stream`` interface as LlamaGenerator."""

    def __init__(self, pieces):
        self.pieces = pieces
        self.closed = False

    def generate(self, prompt):
        return "".join(self.pieces)

    def stream(self, prompt):
        try:
            for p in self.pieces:
                yield p
        finally:
            self.closed = True


def events(resp):
    return [json.loads(line) for line in resp.get_data(as_text=True).splitlines() if line.strip()]


@pytest.fixture
def stream_client(make_pipeline, settings):
    def _make(generator):
        app = create_app(make_pipeline(generator=generator), settings)
        app.testing = True
        return app.test_client()

    return _make


# --------------------------------------------------------------------------- #
# /api/chat/stream
# --------------------------------------------------------------------------- #
def test_stream_emits_status_tokens_then_validated_result(stream_client):
    gen = StreamingGenerator(["According to the source, ", "allergens trigger ", "reactions. [1]"])
    r = stream_client(gen).post("/api/chat/stream", json={"message": "What triggers allergic rhinitis?"})
    assert r.status_code == 200 and r.mimetype == "application/x-ndjson"
    ev = events(r)
    kinds = [e["type"] for e in ev]
    assert kinds[0] == "status" and kinds[-1] == "result" and kinds.count("token") == 3
    final = ev[-1]
    assert final["status"] == "ok" and final["citations"] and "allergens trigger reactions" in final["answer"]
    assert gen.closed


def test_stream_works_with_a_generator_that_cannot_stream(stream_client):
    r = stream_client(RecordingGenerator()).post("/api/chat/stream", json={"message": "What triggers allergic rhinitis?"})
    ev = events(r)
    assert [e["type"] for e in ev if e["type"] != "status"] == ["token", "result"]
    assert ev[-1]["status"] == "ok"


def test_stream_emergency_skips_the_model_entirely(stream_client):
    gen = StreamingGenerator(["should never be used"])
    ev = events(stream_client(gen).post("/api/chat/stream", json={"message": "I have crushing chest pain"}))
    assert not [e for e in ev if e["type"] == "token"]
    assert ev[-1]["emergency"] is True and "999" in ev[-1]["answer"]
    assert not gen.closed  # generator was never started


def test_stream_stops_and_blocks_a_draft_that_breaks_a_safety_rule(stream_client):
    bad = "You should take 500 mg of paracetamol three times a day for your headache. "
    gen = StreamingGenerator([bad[i:i + 6] for i in range(0, len(bad), 6)] * 4)
    ev = events(stream_client(gen).post("/api/chat/stream", json={"message": "What triggers allergic rhinitis?"}))
    final = ev[-1]
    assert final["type"] == "result" and final["status"] == "blocked"
    assert "500 mg" not in final["answer"]
    assert gen.closed
    assert len([e for e in ev if e["type"] == "token"]) < len(gen.pieces)  # cut short


def test_stream_rejects_bad_requests_like_the_normal_endpoint(stream_client):
    c = stream_client(RecordingGenerator())
    assert c.post("/api/chat/stream", data="msg=hi").status_code == 415
    ev = events(c.post("/api/chat/stream", json={"message": ""}))
    assert ev[-1]["status"] == "invalid"


def test_stream_model_failure_does_not_leak_internals(stream_client):
    from tests.conftest import ExplodingGenerator

    ev = events(stream_client(ExplodingGenerator()).post("/api/chat/stream", json={"message": "What triggers allergic rhinitis?"}))
    assert ev[-1]["status"] == "error" and "secret patient text" not in json.dumps(ev)


def test_stream_sets_session_cookie_and_stores_history(stream_client):
    c = stream_client(RecordingGenerator())
    r = c.post("/api/chat/stream", json={"message": "What triggers allergic rhinitis?"})
    assert "medhelp_sid=" in r.headers["Set-Cookie"]
    events(r)
    assert len(c.get("/api/history").get_json()["history"]) == 2


# --------------------------------------------------------------------------- #
# camera
# --------------------------------------------------------------------------- #
def test_camera_is_allowed_for_this_site_and_ui_has_camera_controls(stream_client):
    c = stream_client(RecordingGenerator())
    r = c.get("/")
    assert "camera=(self)" in r.headers["Permissions-Policy"] and "microphone=()" in r.headers["Permissions-Policy"]
    html = r.get_data(as_text=True)
    for needle in ('id="camera"', 'id="camVideo"', 'id="camSnap"', 'capture="environment"', 'id="rxTake"'):
        assert needle in html
    assert "http://" not in html and "cdn" not in html.lower()
    csp = r.headers["Content-Security-Policy"]
    assert "script-src 'self'" in csp and "unsafe-inline" not in csp


def test_ui_assets_are_self_hosted_and_logo_is_served(stream_client):
    c = stream_client(RecordingGenerator())
    assert c.get("/static/logo.svg").status_code == 200
    css = (ROOT / "static" / "style.css").read_text(encoding="utf-8")
    assert "@import" not in css and "http://" not in css and "https://" not in css


# --------------------------------------------------------------------------- #
# local dense index
# --------------------------------------------------------------------------- #
class FakeEmbedder:
    """Maps a few keywords to axes so cosine search is predictable."""
    AXES = ["fever", "allergy", "antibiotic"]

    def embed_query(self, text):
        t = text.lower()
        v = [1.0 if a in t else 0.0 for a in self.AXES]
        return v if any(v) else [0.0, 0.0, 0.0]

    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]


def write_chunks(path):
    recs = [
        {"id": "a", "text": "Fever is a raised body temperature.", "metadata": {"source": "x.pdf", "page": 1, "section": ""}},
        {"id": "b", "text": "Allergy symptoms include sneezing.", "metadata": {"source": "y.pdf", "page": 2, "section": ""}},
        {"id": "c", "text": "Antibiotic resistance is a threat.", "metadata": {"source": "y.pdf", "page": 3, "section": ""}},
    ]
    path.write_text("\n".join(json.dumps(r) for r in recs), encoding="utf-8")
    return recs


def test_local_dense_roundtrip_and_search(tmp_path):
    chunks = tmp_path / "chunks.jsonl"
    recs = write_chunks(chunks)
    emb = FakeEmbedder()
    save_local_embeddings(chunks, [r["id"] for r in recs], emb.embed_documents([r["text"] for r in recs]), "fake-model")
    npy, meta = embeddings_paths(chunks)
    assert npy.name == "embeddings.npy" and meta.name == "embeddings.meta.json" and npy.parent == tmp_path
    dense = LocalDenseRetriever.load(chunks, emb, "fake-model")
    assert dense is not None and len(dense) == 3
    hit = dense.search("what is an allergy", 2)[0]
    assert hit.id == "b" and hit.page == 2 and hit.dense_score == pytest.approx(1.0)
    assert [h.id for h in dense.search("allergy", 3, sources=["x.pdf"])] == ["a"] or dense.search("allergy", 3, sources=["x.pdf"]) == []


def test_local_dense_ignores_stale_or_mismatched_files(tmp_path):
    chunks = tmp_path / "chunks.jsonl"
    recs = write_chunks(chunks)
    emb = FakeEmbedder()
    save_local_embeddings(chunks, [r["id"] for r in recs], emb.embed_documents([r["text"] for r in recs]), "fake-model")
    assert LocalDenseRetriever.load(chunks, emb, "another-model") is None          # different embedding model
    chunks.write_text(chunks.read_text(encoding="utf-8").replace('"id": "c"', '"id": "z"'), encoding="utf-8")
    assert LocalDenseRetriever.load(chunks, emb, "fake-model") is None            # chunks rebuilt after embedding
    assert LocalDenseRetriever.load(tmp_path / "missing.jsonl", emb) is None


def test_hybrid_retriever_works_with_local_dense_plus_bm25(tmp_path):
    chunks = tmp_path / "chunks.jsonl"
    recs = write_chunks(chunks)
    emb = FakeEmbedder()
    save_local_embeddings(chunks, [r["id"] for r in recs], emb.embed_documents([r["text"] for r in recs]), "m")
    h = HybridRetriever(LocalDenseRetriever.load(chunks, emb), BM25Retriever.from_jsonl(chunks), "hybrid", 2, 5, 0.3, 0.1)
    res = h.retrieve("antibiotic resistance")
    assert res.chunks[0].id == "c" and res.top_dense_score == pytest.approx(1.0) and not res.errors


def test_store_index_builds_local_embeddings_without_pinecone(tmp_path, monkeypatch):
    make_pdf(tmp_path / "guide.pdf", [PAGE1, PAGE2])
    out = tmp_path / "chunks.jsonl"
    monkeypatch.setenv("LOCAL_CHUNKS_PATH", str(out))
    monkeypatch.setenv("PINECONE_API_KEY", "")
    monkeypatch.setattr(store_index, "download_hugging_face_embeddings", lambda s: FakeEmbedder())
    assert store_index.main(["--data-dir", str(tmp_path), "--no-ocr"]) == 0
    npy, meta = embeddings_paths(out)
    assert npy.is_file() and meta.is_file()
    assert LocalDenseRetriever.load(out, FakeEmbedder()) is not None


def test_a_bad_pinecone_key_does_not_fail_the_local_build(tmp_path, monkeypatch, capsys):
    make_pdf(tmp_path / "guide.pdf", [PAGE1, PAGE2])
    monkeypatch.setenv("LOCAL_CHUNKS_PATH", str(tmp_path / "chunks.jsonl"))
    monkeypatch.setenv("PINECONE_API_KEY", "not-a-real-key")
    monkeypatch.setattr(store_index, "download_hugging_face_embeddings", lambda s: FakeEmbedder())

    def boom(*a, **k):
        raise RuntimeError("401 unauthorized")

    monkeypatch.setattr(store_index, "_upload_to_pinecone", boom)
    assert store_index.main(["--data-dir", str(tmp_path), "--no-ocr"]) == 0
    assert embeddings_paths(tmp_path / "chunks.jsonl")[0].is_file()
    assert "local index is still complete" in capsys.readouterr().err


# --------------------------------------------------------------------------- #
# scanned PDFs
# --------------------------------------------------------------------------- #
def test_scanned_pages_are_read_with_ocr_when_the_pdf_has_no_text_layer(tmp_path, monkeypatch):
    make_pdf(tmp_path / "scan.pdf", ["", ""])  # pages with no text layer
    seen = {}

    def fake_ocr(path, cache_dir, wanted, lang="eng", **kw):
        seen["wanted"] = wanted
        return {p: f"Scanned page {p} says malaria is spread by mosquitoes." for p in wanted}

    monkeypatch.setattr(helper, "ocr_pdf_pages", fake_ocr)
    pages = helper.load_pdf(tmp_path)
    assert seen["wanted"] == [1, 2]
    assert "malaria" in pages[1]["text"] and pages[1]["metadata"] == {"source": "scan.pdf", "page": 2}
    assert helper.load_pdf(tmp_path, ocr=False)[0]["text"].strip() == ""


def test_documents_with_a_text_layer_are_never_ocrd(tmp_path, monkeypatch):
    make_pdf(tmp_path / "guide.pdf", [PAGE1, PAGE2])
    monkeypatch.setattr(helper, "ocr_pdf_pages", lambda *a, **k: pytest.fail("OCR must not run for text PDFs"))
    assert len(helper.load_pdf(tmp_path)) == 2


def test_ocr_results_are_cached_between_runs(tmp_path, monkeypatch):
    pytest.importorskip("pypdfium2")
    pytest.importorskip("pytesseract")
    if helper._tesseract_exe() is None:
        pytest.skip("Tesseract is not installed")
    make_pdf(tmp_path / "scan.pdf", ["", ""])
    import pytesseract

    calls = []
    monkeypatch.setattr(pytesseract, "image_to_string", lambda img, **k: calls.append(1) or "cached text")
    first = helper.ocr_pdf_pages(tmp_path / "scan.pdf", tmp_path / "cache", [1, 2], log=lambda *_: None)
    second = helper.ocr_pdf_pages(tmp_path / "scan.pdf", tmp_path / "cache", [1, 2], log=lambda *_: None)
    assert first == second == {1: "cached text", 2: "cached text"} and len(calls) == 2


# --------------------------------------------------------------------------- #
# answer clean-up and model priming
# --------------------------------------------------------------------------- #
def test_answer_cut_by_the_token_limit_ends_on_a_complete_sentence():
    from src.rag import trim_to_sentence

    cut = "Typhoid is treated with antibiotics. Ceftriaxone is used for severe cases. 3. Ceftriaxone: recommended for"
    assert trim_to_sentence(cut) == "Typhoid is treated with antibiotics. Ceftriaxone is used for severe cases."
    assert trim_to_sentence("Allergens trigger reactions. [1]") == "Allergens trigger reactions. [1]"  # marker after the full stop
    assert trim_to_sentence("A complete answer.") == "A complete answer."
    assert trim_to_sentence("1. First point.\n2. Second point is incompl") == "1. First point."
    assert trim_to_sentence("") == ""


def test_system_rules_forbid_greetings_and_the_prefix_is_a_true_prefix_of_every_prompt():
    from src import prompt as P

    assert "no greeting" in P.SYSTEM_PROMPT.lower()
    prefix = P.llama2_prefix(P.SYSTEM_PROMPT)
    full = P.build_llama2_prompt(P.SYSTEM_PROMPT, P.build_user_block("q?", P.format_context([{"text": "x" * 200, "source": "a.pdf", "page": 1}], 800)))
    assert full.startswith(prefix) and prefix.startswith("[INST] <<SYS>>")


def test_pipeline_fits_the_prompt_using_the_models_own_token_count(make_pipeline):
    class CountingGenerator(RecordingGenerator):
        loaded = True

        def count_tokens(self, prompt):
            return len(prompt) // 3        # pessimistic: 3 characters per token

    gen = CountingGenerator()
    p = make_pipeline(generator=gen, context_length=1500, max_new_tokens=200, max_context_chars=6000)
    p.answer("s1", "What triggers allergic rhinitis?")
    assert gen.prompts and gen.count_tokens(gen.prompts[0]) <= 1500 - 200 - 8


def test_citations_show_readable_titles_when_listed(tmp_path, monkeypatch):
    from src import citations

    titles = tmp_path / "titles.json"
    titles.write_text(json.dumps({"abc123.pdf": "National Guideline on Hypertension"}), encoding="utf-8")
    monkeypatch.setattr(citations, "_TITLES_PATH", titles)
    monkeypatch.setattr(citations, "_titles_cache", (-1.0, {}))
    c = citations.build_citations([{"source": "abc123.pdf", "page": 4, "text": "x"}, {"source": "other.pdf", "page": 1, "text": "y"}])
    assert c[0]["source"] == "National Guideline on Hypertension" and c[0]["file"] == "abc123.pdf"
    assert c[1]["source"] == "other" and c[1]["file"] == "other.pdf"
    titles.write_text("not json", encoding="utf-8")                      # a broken titles file never breaks answers
    import os

    stat = titles.stat()
    os.utime(titles, (stat.st_atime, stat.st_mtime + 5))                 # file timestamps can be too coarse to notice a rewrite
    assert citations.display_source("abc123.pdf") == "abc123"
