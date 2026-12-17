"""Ligature handling: real ligature characters, and U+FFFD left behind by fonts without a unicode map."""
from src.helper import chunk_documents, clean_text, repair_broken_ligatures


def page(text, source="a.pdf", n=1):
    return {"text": text, "metadata": {"source": source, "page": n}}


def test_real_ligature_characters_are_expanded():
    assert clean_text("The e\ufb00ect of \ufb01rst-line \ufb02uids and o\ufb03ce care.") == \
        "The effect of first-line fluids and office care."


def test_private_use_bullets_become_bullets():
    assert clean_text("\uf0b7 Fever\n\uf067 Cough") == "\u2022 Fever\n\u2022 Cough"


def test_broken_ti_is_repaired_from_the_corpus_vocabulary():
    pages = [page("National guideline for the patient. The national plan covers every patient.", n=1),
             page("Na\ufffdonal Guideline for pa\ufffdent care", n=2)]
    fixed = repair_broken_ligatures(pages)
    assert fixed[1]["text"] == "National Guideline for patient care"
    assert "\ufffd" not in fixed[1]["text"]


def test_other_ligatures_are_chosen_when_they_make_a_known_word():
    pages = [page("The effect was clear and the first dose was given. Fluids helped.", n=1),
             page("e\ufffdect of the \ufffdrst dose and \ufffduids", n=2)]
    assert repair_broken_ligatures(pages)[1]["text"] == "effect of the first dose and fluids"


def test_unknown_word_falls_back_to_ti_and_input_is_not_modified():
    pages = [page("Zzzzmacy te\ufffdng plan")]
    original = pages[0]["text"]
    fixed = repair_broken_ligatures(pages)
    assert fixed[0]["text"] == "Zzzzmacy teting plan"
    assert pages[0]["text"] == original


def test_lone_replacement_char_on_english_page_becomes_a_bullet():
    fixed = repair_broken_ligatures([page("EMERGENCY DRUGS Adrenaline: \ufffd Anaphylaxis 0.15 ml")])
    assert fixed[0]["text"] == "EMERGENCY DRUGS Adrenaline: \u2022 Anaphylaxis 0.15 ml"


def test_bengali_page_lone_marks_are_left_alone():
    text = "\u0987\u09a1\u09be\u09b0 \ufffd\u09be\u09a5\u09bf\u09ae\u0995 " * 5
    assert repair_broken_ligatures([page(text)])[0]["text"] == text


def test_repaired_pages_chunk_without_replacement_characters():
    pages = [page("Hypertension management in the pa\ufffdent. " * 12 + "Another patient was treated.", n=1)]
    chunks = chunk_documents(repair_broken_ligatures(pages))
    assert chunks and all("\ufffd" not in c["text"] for c in chunks)
