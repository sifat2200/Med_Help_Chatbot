import pytest

from src.helper import (Embedder, chunk_documents, clean_text, dedupe_chunks, embedding_text, is_valid_pdf,
                        split_sentences, split_text, strip_repeated_lines)


def test_clean_text_dehyphenates_and_drops_page_numbers():
    raw = "Allergic rhi-\nnitis is common.\n42\nPage 3 of 10\nIt is treatable.\n\n\n\nNew para"
    out = clean_text(raw)
    assert "rhinitis" in out and "\n42\n" not in out and "Page 3" not in out
    assert "\n\n\n" not in out


def test_sentence_split_protects_abbreviations_and_decimals():
    s = split_sentences("Take e.g. 0.5 mg daily. Dr. Smith agrees. Another sentence here.")
    assert s[0].startswith("Take e.g. 0.5 mg daily.")
    assert any(x.startswith("Dr. Smith") for x in s)


def test_split_respects_size_and_overlap():
    text = " ".join(f"Sentence number {i} talks about health topic {i}." for i in range(60))
    pieces = [c for _, c in split_text(text, 300, 80)]
    assert len(pieces) > 3 and all(len(p) <= 300 + 80 for p in pieces)
    # overlap: consecutive chunks share some text
    assert any(pieces[i].split(". ")[-1][:20] in pieces[i + 1] for i in range(len(pieces) - 1))


def test_headings_become_section_metadata():
    text = "ASTHMA\n\nAsthma causes wheezing and cough. It is a long-term lung condition that needs a plan.\n\nTREATMENT\n\nInhalers are commonly used to relieve symptoms quickly."
    parts = split_text(text, 800, 100)
    assert parts[0][0] == "ASTHMA" and parts[1][0] == "TREATMENT"


def test_chunks_preserve_source_and_page_and_have_stable_ids():
    pages = [{"text": "Hypertension is high blood pressure. It often has no symptoms and is found by measurement.",
              "metadata": {"source": "book.pdf", "page": 12}}]
    a = chunk_documents(pages)
    b = chunk_documents(pages)
    assert a[0]["metadata"]["source"] == "book.pdf" and a[0]["metadata"]["page"] == 12
    assert a[0]["id"] == b[0]["id"]


def test_short_pages_skipped():
    assert chunk_documents([{"text": "tiny", "metadata": {"source": "x.pdf", "page": 1}}]) == []


def test_dedupe_exact_and_near():
    base = "Allergic rhinitis is commonly triggered by household dust animal fur or pollen and causes sneezing and itchy eyes in many people"
    chunks = [{"text": base}, {"text": base.upper()}, {"text": base + " today"}, {"text": "Completely different passage about asthma inhalers and wheezing episodes in children"}]
    kept = dedupe_chunks(chunks)
    assert len(kept) == 2


def test_strip_repeated_headers():
    pages = [{"text": f"GALE ENCYCLOPEDIA OF MEDICINE\nunique body text number {i} about conditions", "metadata": {"source": "g.pdf", "page": i}} for i in range(6)]
    out = strip_repeated_lines(pages)
    assert all("GALE ENCYCLOPEDIA" not in p["text"] and "unique body" in p["text"] for p in out)


def test_embedding_text_prefixes_section():
    assert embedding_text({"text": "body", "metadata": {"section": "Asthma"}}).startswith("Asthma.")
    assert embedding_text({"text": "body", "metadata": {}}) == "body"


def test_is_valid_pdf(tmp_path):
    good = tmp_path / "a.pdf"
    good.write_bytes(b"%PDF-1.4 fake")
    fake = tmp_path / "b.pdf"
    fake.write_bytes(b"MZ\x90 not a pdf")
    exe = tmp_path / "c.exe"
    exe.write_bytes(b"%PDF-1.4")
    empty = tmp_path / "d.pdf"
    empty.write_bytes(b"")
    assert is_valid_pdf(good)[0]
    assert not is_valid_pdf(fake)[0] and not is_valid_pdf(exe)[0] and not is_valid_pdf(empty)[0]
    assert not is_valid_pdf(tmp_path / "missing.pdf")[0]


class _FakeModel:
    calls = 0

    def encode(self, x, **kw):
        import types
        _FakeModel.calls += 1
        vec = types.SimpleNamespace(tolist=lambda: [[0.1, 0.2]] * len(x) if isinstance(x, list) else [0.1, 0.2])
        return vec


def test_embedder_caches_queries_and_applies_prefix():
    e = Embedder(query_prefix="query: ", cache_size=2)
    e._model = _FakeModel()
    _FakeModel.calls = 0
    assert e.embed_query("what is asthma") == [0.1, 0.2]
    e.embed_query("what is asthma")
    assert _FakeModel.calls == 1 and e.cache_hits == 1
    e.embed_query("b"); e.embed_query("c")  # evicts oldest (cache_size=2)
    e.embed_query("what is asthma")
    assert _FakeModel.calls == 4
