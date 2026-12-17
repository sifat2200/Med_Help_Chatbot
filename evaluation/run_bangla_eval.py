"""Bangla / Banglish front-end evaluation (no language model needed).

For each Bangla or Banglish question it measures, step by step:
  1. language detection (is it routed to the Bangla path?)
  2. translation to English: does the English text contain the expected medical key term?
  3. retrieval: does a BM25 search on the English question return a passage that contains the key term?
The second number is the weakest link of this design (a wrong translation retrieves wrong sources); the answer quality
itself still comes from the English pipeline and is not measured here.

Usage:  python -m evaluation.run_bangla_eval [--chunks data/chunks.jsonl] [--out evaluation/results/bangla_eval.json]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from src.language import detect_language, question_to_english
from src.retrieval import BM25Retriever
from src.translate import Translator

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "evaluation/datasets/bangla_questions.jsonl"))
    ap.add_argument("--chunks", default=str(ROOT / "data/chunks.jsonl"))
    ap.add_argument("--model-dir", default=str(ROOT / "model/translate-nllb"))
    ap.add_argument("--out", default=str(ROOT / "evaluation/results/bangla_eval.json"))
    a = ap.parse_args()

    cases = [json.loads(l) for l in Path(a.data).read_text(encoding="utf-8").splitlines() if l.strip()]
    tr = Translator(a.model_dir)
    if not tr.available():
        raise SystemExit("translation model not found in " + a.model_dir)
    bm25 = BM25Retriever.from_jsonl(a.chunks)
    rows, t0 = [], time.time()
    for c in cases:
        q = c["question"]
        lang = detect_language(q)
        en = question_to_english(q, lang, tr)
        kws = [k.lower() for k in c["keywords"]]
        term_ok = any(k in en.lower() for k in kws)
        hits = bm25.search(en, 3) if hasattr(bm25, "search") else []
        texts = " ".join(getattr(h, "text", getattr(getattr(h, "chunk", None), "text", "")) for h in hits).lower()
        retr_ok = any(k in texts for k in kws)
        rows.append({"id": c["id"], "lang": c["lang"], "detected": lang, "english": en, "term_in_translation": term_ok,
                     "term_in_top3_passages": retr_ok})
    secs = time.time() - t0
    summary = {}
    for lang in ("bn", "banglish"):
        r = [x for x in rows if x["lang"] == lang]
        n = len(r) or 1
        summary[lang] = {
            "n": len(r),
            "routed_correctly": round(sum(x["detected"] == lang for x in r) / n, 3),
            "key_term_in_translation": round(sum(x["term_in_translation"] for x in r) / n, 3),
            "key_term_in_top3_passages": round(sum(x["term_in_top3_passages"] for x in r) / n, 3),
        }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"summary": summary, "seconds": round(secs, 1), "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    for x in rows:
        if not (x["term_in_translation"] and x["term_in_top3_passages"]):
            print("MISS", x["id"], "->", x["english"])


if __name__ == "__main__":
    main()
