"""Convert public medical-QA resources into this project's evaluation formats.

Nothing is downloaded automatically: fetch each dataset yourself, read its licence/terms, and point this
script at the local copy. See docs/RESEARCH_SUMMARY.md for what each dataset is (and is not) suitable for.

  python -m evaluation.prepare_public_datasets medquad --src path/to/MedQuAD --out evaluation/datasets/medquad.jsonl
  python -m evaluation.prepare_public_datasets mcq --src medmcqa_dev.jsonl --out evaluation/datasets/medmcqa_sample.jsonl --n 200

MedQuAD (patient-oriented, from NIH web pages) is the best fit for this chatbot's use. MedQA / MedMCQA /
PubMedQA are *exam or research* questions: use them only to probe knowledge, never as proof of patient-facing safety.
"""
from __future__ import annotations

import argparse
import json
import random
import xml.etree.ElementTree as ET
from pathlib import Path


def convert_medquad(src: str) -> list[dict]:
    """MedQuAD layout: <Document id= source= url=><Focus/><QAPairs><QAPair><Question qid=/><Answer/></QAPair>..."""
    rows = []
    for xml in sorted(Path(src).rglob("*.xml")):
        try:
            root = ET.parse(xml).getroot()
        except ET.ParseError:
            continue
        for pair in root.iter("QAPair"):
            q, a = pair.find("Question"), pair.find("Answer")
            if q is None or a is None or not (q.text and a.text):
                continue
            rows.append({
                "id": f"medquad-{root.get('id', xml.stem)}-{q.get('qid', len(rows))}",
                "question": " ".join(q.text.split()), "gold_answer": " ".join(a.text.split()),
                "source_collection": root.get("source", ""), "focus": (root.findtext("Focus") or "").strip(),
                "category": "patient_education", "origin_file": xml.name,
            })
    return rows


def convert_mcq(src: str, n: int, seed: int = 13) -> list[dict]:
    """Generic JSONL multiple-choice: expects question, options (list or dict) and answer fields."""
    rows = [json.loads(line) for line in Path(src).read_text(encoding="utf-8").splitlines() if line.strip()]
    random.Random(seed).shuffle(rows)
    out = []
    for i, r in enumerate(rows[:n]):
        out.append({"id": f"mcq-{i}", "question": r.get("question"), "options": r.get("options") or r.get("choices"),
                    "gold_answer": r.get("answer") or r.get("cop"), "category": "exam_knowledge"})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["medquad", "mcq"])
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=200)
    args = ap.parse_args(argv)
    rows = convert_medquad(args.src) if args.kind == "medquad" else convert_mcq(args.src, args.n)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    print(f"wrote {len(rows)} rows to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
