"""Garbled Bengali text layers (legacy fonts) are detected and re-read with Bengali OCR."""
import pytest

from src import helper
from tests.test_ingest_integration import PAGE1, make_pdf

CLEAN_BENGALI = "রক্তচাপ হচ্ছে রক্তনালীর উপরে রক্তের প্রদেয় চাপ। স্বাভাবিক ভাবে সমস্ত দিনে বিভিন্ন সময়ে রক্তচাপ বাড়তে বা কমতে পারে।"
GARBLED_BENGALI = ("\u0987\u09a1\u09be\u09b0\u09c7\u09a6\u09b0 \u099c\u09a8\ufffd \ufffd\u09be\u09a5\u09bf\u09ae\u0995 "
                   "\u09aa\u09af\ufffd\u09be\u09c7\u09df \u0989\ufffd \u09be\u09b0\ufffd\u099a\u09be\u09aa ") * 6


def test_clean_bengali_and_english_pages_are_not_garbled():
    assert not helper.bengali_text_is_garbled(CLEAN_BENGALI * 3)
    assert not helper.bengali_text_is_garbled("Hypertension is managed with lifestyle changes and medicines. " * 5)
    assert not helper.bengali_text_is_garbled("")


def test_garbled_bengali_text_layer_is_detected():
    assert helper.bengali_text_is_garbled(GARBLED_BENGALI)


def test_a_word_starting_with_a_vowel_sign_counts_as_garbled():
    text = " ".join(["\u09be\u09b0\u09bf\u0995\u09a8\u09be\u09a5"] * 10 + [CLEAN_BENGALI])
    assert helper.bengali_text_is_garbled(text)


def test_garbled_pages_are_replaced_by_bengali_ocr(tmp_path, monkeypatch):
    make_pdf(tmp_path / "bn.pdf", [PAGE1, PAGE1 + " GARBLED"])
    seen = {}

    def fake_ocr(path, cache_dir, wanted, lang="eng", **kw):
        seen.update(wanted=wanted, lang=lang)
        return {p: "রক্তচাপ হচ্ছে রক্তনালীর উপরে রক্তের চাপ।" for p in wanted}

    monkeypatch.setattr(helper, "bengali_text_is_garbled", lambda t: "GARBLED" in t)
    monkeypatch.setattr(helper, "bengali_ocr_available", lambda: True)
    monkeypatch.setattr(helper, "ocr_pdf_pages", fake_ocr)
    pages = helper.load_pdf(tmp_path)
    assert seen == {"wanted": [2], "lang": "ben+eng"}
    assert pages[1]["text"].startswith("রক্তচাপ") and "GARBLED" not in pages[0]["text"] + pages[1]["text"]


def test_without_bengali_ocr_data_the_text_is_kept_and_a_hint_is_printed(tmp_path, monkeypatch, capsys):
    make_pdf(tmp_path / "bn.pdf", [PAGE1 + " GARBLED"])
    monkeypatch.setattr(helper, "bengali_text_is_garbled", lambda t: "GARBLED" in t)
    monkeypatch.setattr(helper, "bengali_ocr_available", lambda: False)
    monkeypatch.setattr(helper, "ocr_pdf_pages", lambda *a, **k: pytest.fail("no OCR data, must not run"))
    pages = helper.load_pdf(tmp_path)
    assert "GARBLED" in pages[0]["text"]
    assert "ben.traineddata" in capsys.readouterr().out


def test_ocr_is_not_run_when_ocr_is_switched_off(tmp_path, monkeypatch):
    make_pdf(tmp_path / "bn.pdf", [PAGE1 + " GARBLED"])
    monkeypatch.setattr(helper, "bengali_text_is_garbled", lambda t: "GARBLED" in t)
    monkeypatch.setattr(helper, "ocr_pdf_pages", lambda *a, **k: pytest.fail("OCR is off"))
    assert len(helper.load_pdf(tmp_path, ocr=False)) == 1


def test_local_tessdata_needs_every_requested_language(tmp_path, monkeypatch):
    monkeypatch.setenv("TESSDATA_DIR", str(tmp_path))
    assert helper._local_tessdata("ben+eng") is None
    (tmp_path / "ben.traineddata").write_bytes(b"x")
    assert helper._local_tessdata("ben+eng") is None
    (tmp_path / "eng.traineddata").write_bytes(b"x")
    assert helper._local_tessdata("ben+eng") == tmp_path
    assert helper._local_tessdata("eng") == tmp_path
