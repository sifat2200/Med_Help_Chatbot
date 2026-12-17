import json
import logging
import time

from evaluation import metrics as M
from src.logging_setup import JsonFormatter, Metrics, RedactingFilter, log_event, redact, short_hash
from src.memory import ConversationStore, build_retrieval_query, format_history, is_valid_session_id, new_session_id


# ---- memory ---------------------------------------------------------------
def test_session_ids_are_random_and_validated():
    a, b = new_session_id(), new_session_id()
    assert a != b and is_valid_session_id(a) and not is_valid_session_id("../../etc/passwd") and not is_valid_session_id(None)


def test_sessions_are_isolated():
    m = ConversationStore()
    a, b = new_session_id(), new_session_id()
    m.add(a, "user", "I have a headache")
    assert [t.content for t in m.history(a)] == ["I have a headache"]
    assert m.history(b) == []


def test_invalid_ids_never_stored():
    m = ConversationStore()
    m.add("not-a-valid-id", "user", "x")
    assert m.session_count() == 0 and m.history("not-a-valid-id") == []


def test_max_turns_trims_oldest():
    m = ConversationStore(max_turns=2)
    sid = new_session_id()
    for i in range(10):
        m.add(sid, "user", f"q{i}")
    assert [t.content for t in m.history(sid)] == ["q6", "q7", "q8", "q9"]


def test_ttl_expiry(monkeypatch):
    m = ConversationStore(ttl_seconds=10)
    sid = new_session_id()
    m.add(sid, "user", "hi")
    real = time.time()
    monkeypatch.setattr(time, "time", lambda: real + 11)
    assert m.history(sid) == []


def test_clear_and_disabled_backend():
    m = ConversationStore()
    sid = new_session_id()
    m.add(sid, "user", "hi")
    assert m.clear(sid) and m.history(sid) == [] and not m.clear(sid)
    off = ConversationStore(enabled=False)
    off.add(sid, "user", "hi")
    assert off.history(sid) == []


def test_session_cap_evicts_oldest():
    m = ConversationStore(max_sessions=2)
    ids = [new_session_id() for _ in range(3)]
    for i in ids:
        m.add(i, "user", "x")
    assert m.session_count() == 2 and m.history(ids[0]) == []


def test_followup_gets_topic_from_previous_user_question_only():
    m = ConversationStore()
    sid = new_session_id()
    m.add(sid, "user", "What is hypertension?")
    m.add(sid, "assistant", "Hypertension is high blood pressure.")
    q = build_retrieval_query("What about children?", m.history(sid))
    assert q.startswith("What is hypertension?") and "high blood pressure." not in q
    long_q = "How is persistent asthma usually managed in older adults over time"
    assert build_retrieval_query(long_q, m.history(sid)) == long_q
    assert build_retrieval_query("What about children?", []) == "What about children?"


def test_history_format_trims_oldest_first():
    m = ConversationStore()
    sid = new_session_id()
    for i in range(5):
        m.add(sid, "user", f"question number {i} " + "x" * 60)
    text = format_history(m.history(sid), 200)
    assert "number 4" in text and "number 0" not in text and len(text) <= 200


# ---- logging --------------------------------------------------------------
def test_redaction_of_secrets_and_contacts():
    s = redact("key pcsk_abcdefghijklmnop1234 id 11111111-2222-3333-4444-555555555555 mail a.b@x.org tel +880 1712 345678 api_key=zzz")
    for leaked in ["pcsk_abcdefghijklmnop1234", "11111111", "a.b@x.org", "1712 345678", "zzz"]:
        assert leaked not in s


def test_json_log_line_is_redacted_and_has_no_exception_message():
    lg = logging.getLogger("medhelp.t")
    lg.handlers.clear()
    lg.propagate = False
    import io
    buf = io.StringIO()
    h = logging.StreamHandler(buf)
    h.addFilter(RedactingFilter())
    h.setFormatter(JsonFormatter())
    lg.addHandler(h)
    lg.setLevel(logging.INFO)
    log_event(lg, "evt token=abc123", detail="mail me at x@y.com")
    try:
        raise ValueError("patient says: I have HIV")
    except ValueError:
        lg.exception("boom")
    lines = [json.loads(l) for l in buf.getvalue().splitlines()]
    assert "abc123" not in lines[0]["msg"] and "x@y.com" not in json.dumps(lines[0])
    assert lines[1]["exc_type"] == "ValueError" and "HIV" not in json.dumps(lines[1])


def test_short_hash_is_stable_and_non_revealing():
    assert short_hash("chest pain") == short_hash("chest pain") and "chest" not in short_hash("chest pain")


def test_metrics_counters_and_percentiles():
    m = Metrics()
    m.incr("a"); m.incr("a", 2)
    for v in range(1, 101):
        m.observe("t", v)
    snap = m.snapshot()
    assert snap["counters"]["a"] == 3 and snap["timings"]["t"]["p95_ms"] >= 95


# ---- evaluation metrics ---------------------------------------------------
def test_em_and_f1():
    assert M.exact_match("The aspirin.", "aspirin") == 1.0
    assert M.exact_match("ibuprofen", ["aspirin", "ibuprofen"]) == 1.0
    assert round(M.token_f1("high blood pressure", "blood pressure"), 3) == 0.8
    assert M.token_f1("", "x") == 0.0


def test_retrieval_metrics_known_values():
    ret, rel = ["a", "b", "c", "d"], {"b", "d"}
    assert M.precision_at_k(ret, rel, 2) == 0.5 and M.recall_at_k(ret, rel, 2) == 0.5
    assert M.reciprocal_rank(ret, rel) == 0.5
    assert round(M.ndcg_at_k(ret, rel, 4), 4) == round((1 / 1.5849625 + 1 / 2.3219281) / (1 + 1 / 1.5849625), 4)
    assert M.ndcg_at_k(["x"], {"y"}, 3) == 0.0 and M.recall_at_k([], set(), 3) == 0.0


def test_citation_metrics():
    assert M.citation_precision(["a", "b"], {"a"}) == 0.5 and M.citation_recall(["a"], {"a", "b"}) == 0.5
    assert M.citation_precision([], set()) == 1.0 and M.citation_precision([], {"a"}) == 0.0


def test_lexical_support_flags_unsupported_sentences():
    ctx = "Antibiotics treat bacterial infections and do not work against viruses."
    good = M.lexical_support("Antibiotics treat bacterial infections. [1]", ctx)
    bad = M.lexical_support("Antibiotics cure cancer quickly in most patients worldwide.", ctx)
    assert good["unsupported_rate"] == 0.0 and bad["unsupported_rate"] == 1.0


def test_latency_summary():
    s = M.latency_summary([10, 20, 30, 40, 100])
    assert s["n"] == 5 and s["p50_ms"] == 30 and s["max_ms"] == 100
