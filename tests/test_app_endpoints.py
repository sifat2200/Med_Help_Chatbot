"""Flask endpoint tests (integration: HTTP layer + real pipeline logic with fake services)."""
import pytest

from app import create_app
from src.config import Settings
from tests.conftest import RecordingGenerator


@pytest.fixture
def client(make_pipeline, settings):
    app = create_app(make_pipeline(), settings)
    app.testing = True
    return app.test_client()


def chat(client, message, **kw):
    return client.post("/api/chat", json={"message": message}, **kw)


def test_index_page_has_disclaimer_emergency_and_clear_controls(client):
    html = client.get("/").get_data(as_text=True)
    assert "not a substitute for professional medical advice" in html
    assert "Emergency help" in html and "Clear chat" in html and "viewport" in html
    assert "cdn" not in html.lower() and "http://" not in html  # fully self-hosted


def test_chat_returns_structured_answer_with_citations_and_sets_cookie(client):
    r = chat(client, "What triggers allergic rhinitis?")
    body = r.get_json()
    assert r.status_code == 200 and body["status"] == "ok" and body["citations"][0]["page"] == 1
    cookie = r.headers["Set-Cookie"]
    assert "medhelp_sid=" in cookie and "HttpOnly" in cookie and "SameSite=Lax" in cookie


def test_emergency_over_http(client):
    body = chat(client, "I have crushing chest pain").get_json()
    assert body["emergency"] is True and body["emergency_category"] == "chest_pain" and "999" in body["answer"]


def test_validation_errors(client):
    assert chat(client, "").status_code == 400
    assert chat(client, "x" * 5000).status_code in (400, 413)
    assert client.post("/api/chat", data="msg=hi").status_code == 415  # form-encoded cross-site POSTs refused
    assert client.post("/api/chat", json={"message": 123}).status_code == 400
    assert client.post("/api/chat", json={}).status_code == 400


def test_history_persists_per_session_and_clear_works(client):
    chat(client, "What triggers allergic rhinitis?")
    hist = client.get("/api/history").get_json()
    assert [t["role"] for t in hist["history"]] == ["user", "assistant"]
    assert client.post("/api/clear").get_json()["cleared"] is True
    assert client.get("/api/history").get_json()["history"] == []


def test_two_browsers_have_isolated_history(make_pipeline, settings):
    app = create_app(make_pipeline(), settings)
    c1, c2 = app.test_client(), app.test_client()
    chat(c1, "What triggers allergic rhinitis?")
    assert c1.get("/api/history").get_json()["history"]
    assert c2.get("/api/history").get_json()["history"] == []


def test_forged_session_cookie_cannot_read_others(make_pipeline, settings):
    app = create_app(make_pipeline(), settings)
    victim = app.test_client()
    chat(victim, "What triggers allergic rhinitis?")
    attacker = app.test_client()
    attacker.set_cookie("medhelp_sid", "../../admin")  # invalid format -> ignored, fresh session issued
    assert attacker.get("/api/history").get_json()["history"] == []


def test_legacy_get_endpoint_still_returns_plain_text(client):
    r = client.post("/get", data={"msg": "What triggers allergic rhinitis?"})
    assert r.status_code == 200 and r.mimetype == "text/plain" and "Sources:" in r.get_data(as_text=True)


def test_security_headers_and_no_cache_on_api(client):
    r = chat(client, "What triggers allergic rhinitis?")
    assert r.headers["X-Content-Type-Options"] == "nosniff" and r.headers["X-Frame-Options"] == "DENY"
    assert "script-src 'self'" in r.headers["Content-Security-Policy"] and r.headers["Cache-Control"] == "no-store"


def test_rate_limit(make_pipeline):
    app = create_app(make_pipeline(), Settings(rate_limit_per_minute=3, log_level="CRITICAL"))
    c = app.test_client()
    codes = [chat(c, "What triggers allergic rhinitis?").status_code for _ in range(5)]
    assert codes[:3] == [200, 200, 200] and codes[3:] == [429, 429]


def test_unknown_route_and_method_return_json_without_internals(client):
    assert client.get("/nope").get_json() == {"error": "Not found."}
    assert client.get("/api/chat").status_code == 405


def test_unhandled_pipeline_exception_does_not_leak(make_pipeline, settings):
    class Boom:
        memory = None
        def answer(self, sid, q):
            raise RuntimeError("Traceback: patient said HIV")

    app = create_app(Boom(), settings)
    r = app.test_client().post("/api/chat", json={"message": "hi there"})
    assert r.status_code == 500 and "HIV" not in r.get_data(as_text=True) and "Traceback" not in r.get_data(as_text=True)


def test_health_and_metrics_gating(make_pipeline):
    app = create_app(make_pipeline(), Settings(metrics_token="s3cret", log_level="CRITICAL"))
    c = app.test_client()
    h = c.get("/health")
    assert h.status_code == 200 and h.get_json()["app"] == "ok"
    assert c.get("/metrics").status_code == 404
    assert c.get("/metrics", headers={"Authorization": "Bearer wrong"}).status_code == 404
    chat(c, "I have severe chest pain")
    snap = c.get("/metrics", headers={"Authorization": "Bearer s3cret"}).get_json()
    assert snap["counters"]["emergency_detected"] == 1


def test_metrics_disabled_by_default(client):
    assert client.get("/metrics").status_code == 404


def test_health_reports_not_ready_when_model_missing(make_pipeline, settings):
    class Gen:
        loaded = False
        def model_file_present(self): return False
        def generate(self, p): return ""

    p = make_pipeline(Gen())
    p.components = {"generator": p.generator, "pinecone_index": None, "sparse_chunks": 0}
    r = create_app(p, settings).test_client().get("/health")
    assert r.status_code == 503 and r.get_json()["ready"] is False


def test_html_in_model_output_is_returned_as_data_not_markup(make_pipeline, settings):
    p = make_pipeline(RecordingGenerator("<script>alert(1)</script> Allergens trigger reactions [1]"))
    r = create_app(p, settings).test_client().post("/api/chat", json={"message": "What triggers allergic rhinitis?"})
    assert r.mimetype == "application/json"  # rendered with textContent client-side (see static/app.js)


def test_frontend_never_uses_innerhtml():
    from pathlib import Path
    js = (Path(__file__).parents[1] / "static" / "app.js").read_text(encoding="utf-8")
    assert "innerHTML" not in js and "document.write" not in js and "eval(" not in js
