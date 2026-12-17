"""Bangla and Banglish support: language detection, word-list conversion, answer translation, the wrapper pipeline.

A fake translator stands in for the NLLB model, so these tests are fast and need no model files.
"""
import pytest

from src.banglish import banglish_to_bangla, looks_like_banglish
from src.language import (MultilingualPipeline, protect_question_terms, bn_emergency_message, detect_language, detect_native_emergency,
                          translate_answer)
from src.translate import BN, EN
from tests.conftest import RecordingGenerator

BN_FEVER = "আমার তিন দিন ধরে জ্বর, আমি কী করব?"


class FakeTranslator:
    """bn->en: returns a fixed English question; en->bn: wraps each sentence so tests can see it was translated."""

    def __init__(self, english="What are common causes of allergies?", is_available=True):
        self.english, self._available = english, is_available
        self.to_en_calls, self.to_bn_calls = [], []

    def available(self):
        return self._available

    def translate(self, text, src, tgt, **kw):
        if tgt == EN:
            self.to_en_calls.append(text)
            return self.english
        self.to_bn_calls.append(text)
        return "বাংলা:" + text

    def translate_nbest(self, text, src, tgt, n=4):
        self.to_bn_calls.append(text)
        return ["বাংলা:" + text]


# ----------------------------------------------------------------------------- language detection
@pytest.mark.parametrize("text,lang", [
    (BN_FEVER, "bn"),
    ("জ্বর হলে কী করা উচিত?", "bn"),
    ("amar matha betha korche ki korbo", "banglish"),
    ("amar jor ase, ki korbo?", "banglish"),
    ("What are common causes of allergies?", "en"),
    ("How is malaria prevented?", "en"),
    ("", "en"),
])
def test_detect_language(text, lang):
    assert detect_language(text) == lang


def test_plain_english_is_not_banglish():
    assert not looks_like_banglish("What is the dose of paracetamol for a child with fever?")


def test_banglish_conversion_to_bangla_script():
    out, share = banglish_to_bangla("amar matha betha korche ki korbo")
    assert out == "আমার মাথা ব্যথা করছে কি করব"
    assert share > 0.8


def test_banglish_keeps_unknown_english_terms():
    out, _ = banglish_to_bangla("amar diabetes ase ki korbo")
    assert "diabetes" in out


# ----------------------------------------------------------------------------- native emergency patterns
@pytest.mark.parametrize("text,category", [
    ("বুকে ব্যথা হচ্ছে", "chest_pain"),
    ("buke betha korche", "chest_pain"),
    ("shash nite kosto hocche", "breathing"),
    ("শ্বাস নিতে পারছি না", "breathing"),
    ("amar baba ogyan hoye gese", "unconscious"),
    ("onek rokto porche", "bleeding"),
    ("ami atmohotya korte chai", "suicide_crisis"),
])
def test_native_emergency_detected(text, category):
    r = detect_native_emergency(text)
    assert r.is_emergency and r.category == category


def test_non_emergency_not_flagged():
    assert not detect_native_emergency(BN_FEVER).is_emergency
    assert not detect_native_emergency("amar matha betha korche").is_emergency


def test_every_bangla_emergency_message_has_bangla_and_a_number():
    for cat in ("chest_pain", "breathing", "stroke", "unconscious", "bleeding", "overdose", "suicide_crisis", "anaphylaxis"):
        msg = bn_emergency_message(cat)
        assert any("\u0980" <= ch <= "\u09ff" for ch in msg)
        assert "৯৯৯" in msg


# ----------------------------------------------------------------------------- translate_answer
def test_translate_answer_keeps_citation_markers_and_bullets():
    t = FakeTranslator()
    out = translate_answer("Rest and drink fluids. [1] Seek care if the fever lasts. [2]\n- Take paracetamol [1]", t)
    assert out.count("[1]") == 2 and out.count("[2]") == 1
    assert "বাংলা:" in out
    assert any(line.startswith("- ") for line in out.split("\n"))
    assert "[" not in " ".join(t.to_bn_calls)          # markers never go to the translator


def test_translate_answer_strips_bold_markers():
    assert "**" not in translate_answer("**Important:** drink water.", FakeTranslator())


def test_changed_number_falls_back_to_english_sentence():
    class Bad(FakeTranslator):
        def translate_nbest(self, text, src, tgt, n=4):
            return ["ডোজ ৫০০ মিগ্রা"]                 # dose changed from 250 to 500

    out = translate_answer("The usual dose is 250 mg.", Bad())
    assert "250" in out and "500" not in out


def test_missing_key_term_is_repaired_or_annotated():
    class Fly(FakeTranslator):
        def translate_nbest(self, text, src, tgt, n=4):
            return ["মাছির কামড় থেকে বাঁচুন"]

    out = translate_answer("Avoid mosquito bites.", Fly())
    assert "মাছি" not in out and "মশ" in out


# ----------------------------------------------------------------------------- the wrapper pipeline
def make_ml(make_pipeline, translator=None, generator=None):
    inner = make_pipeline(generator=generator or RecordingGenerator())
    return MultilingualPipeline(inner, translator or FakeTranslator()), inner


def test_english_passes_straight_through(make_pipeline):
    ml, _ = make_ml(make_pipeline)
    res = ml.answer("s1", "What are common causes of allergies?")
    assert res.language == "en" and res.status == "ok"
    assert ml.translator.to_en_calls == []


def test_bangla_question_reaches_the_model_in_english_and_returns_bangla(make_pipeline):
    gen = RecordingGenerator()
    ml, _ = make_ml(make_pipeline, generator=gen)
    res = ml.answer("s1", BN_FEVER)
    assert res.status == "ok" and res.language == "bn"
    assert gen.prompts and "allergies" in gen.prompts[0] and "জ্বর" not in gen.prompts[0]
    assert res.answer.startswith("বাংলা:") or "বাংলা:" in res.answer
    assert res.understood == "What are common causes of allergies?"   # the English reading is shown so mistakes are visible
    assert res.citations


def test_banglish_question_returns_understood_english(make_pipeline):
    ml, _ = make_ml(make_pipeline)
    res = ml.answer("s1", "amar matha betha korche ki korbo")
    assert res.language == "bn" and res.understood == "What are common causes of allergies?"
    assert ml.translator.to_en_calls == ["আমার headache করছে কি করব"]   # Banglish -> Bangla script -> known names in English


def test_bangla_emergency_never_calls_model_or_translator(make_pipeline):
    gen = RecordingGenerator()
    ml, _ = make_ml(make_pipeline, generator=gen)
    for q in ("বুকে ব্যথা হচ্ছে", "buke betha korche"):
        res = ml.answer("s2", q)
        assert res.status == "emergency" and "৯৯৯" in res.answer
    assert gen.prompts == [] and ml.translator.to_en_calls == []


def test_translator_unavailable_gives_clear_bangla_message(make_pipeline):
    ml, _ = make_ml(make_pipeline, translator=FakeTranslator(is_available=False))
    res = ml.answer("s3", BN_FEVER)
    assert res.status == "error" and res.language == "bn"
    assert any("\u0980" <= ch <= "\u09ff" for ch in res.answer)


def test_unavailable_translator_still_answers_english_and_emergencies(make_pipeline):
    ml, _ = make_ml(make_pipeline, translator=FakeTranslator(is_available=False))
    assert ml.answer("s3", "What are common causes of allergies?").status == "ok"
    assert ml.answer("s3", "buke betha korche").status == "emergency"


def test_history_shows_the_original_bangla_not_the_english(make_pipeline):
    ml, inner = make_ml(make_pipeline)
    sid = "a" * 32
    ml.answer(sid, BN_FEVER)
    turns = inner.memory.history(sid)
    assert [t.display or t.content for t in turns][0] == BN_FEVER
    assert "বাংলা:" in (turns[-1].display or "")
    assert "allergies" in turns[0].content             # the model still sees the English question


def test_streaming_emits_translating_status_and_no_english_tokens(make_pipeline):
    ml, _ = make_ml(make_pipeline)
    events = list(ml.answer_stream("s5", BN_FEVER))
    kinds = [k for k, _ in events]
    assert ("status", "translating") in events and kinds[-1] == "result"
    assert "token" not in kinds                         # the English draft is never shown for a Bangla question


def test_pipeline_attributes_are_delegated(make_pipeline):
    ml, inner = make_ml(make_pipeline)
    assert ml.retriever is inner.retriever and ml.memory is inner.memory


# ----------------------------------------------------------------------------- question glossary
def test_glossary_replaces_disease_names_with_english():
    assert "asthma" in protect_question_terms("হাঁপানি রোগীর কী সতর্কতা নেওয়া উচিত?")
    assert "measles" in protect_question_terms("হাম হলে কী করব?")
    assert "constipation" in protect_question_terms("কোষ্ঠকাঠিন্য হলে কী খাব?")


def test_glossary_does_not_touch_longer_words_that_start_with_a_name():
    assert protect_question_terms("হামলা হয়েছে") == "হামলা হয়েছে"       # "attack", not measles


def test_glossary_handles_case_endings():
    assert "dengue" in protect_question_terms("ডেঙ্গুর লক্ষণ কী?")
