"""Measure how well the prescription-photo reader finds medicine names, on SYNTHETIC images.

What this is: a stress test. It draws fake prescriptions (random medicines from the built-in lexicon, invented
doses) with several fonts, degrades them (rotation, blur, noise, low contrast, small size, JPEG artefacts) and
runs the real Tesseract pipeline from src/prescription.py.

What this is NOT: a measurement on real prescriptions. Real photos have perspective, shadows, stamps,
abbreviations, mixed languages and handwriting that these images do not reproduce. A handwriting-style font is
only a crude proxy. Do not quote these numbers as the accuracy a user will see.

Run:  python -m evaluation.run_prescription_eval            (about 1-3 minutes)
      python -m evaluation.run_prescription_eval --n 30 --seed 7
"""
from __future__ import annotations

import argparse
import io
import json
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PIL import Image, ImageDraw, ImageFilter, ImageFont  # noqa: E402

from src.prescription import BUILTIN_NAMES, Lexicon, PrescriptionScanner, TesseractOCR  # noqa: E402

FONT_DIR = Path(r"C:\Windows\Fonts")
PRINTED = ["arial.ttf", "times.ttf", "cour.ttf", "calibri.ttf", "verdana.ttf"]
HANDWRITING_LIKE = ["segoepr.ttf", "Inkfree.ttf", "segoesc.ttf", "BRADHITC.TTF"]  # script fonts, NOT real handwriting
PREFIXES = ["Tab.", "Cap.", "Syp.", "Tab", "Cap"]
DECOY_LINES = ["Name: Test Patient   Age: 34   Weight: 70 kg", "Date: 12/03/2026", "Advice: drink plenty of water",
               "Follow up after 7 days", "Dr. A. Example, MBBS", "Reg. No. 12345", "Rest and avoid cold food",
               "BP 120/80   Pulse 76   Temp 98.6"]


def find_font(names, size):
    for n in names:
        p = FONT_DIR / n
        if p.exists():
            return ImageFont.truetype(str(p), size)
    return ImageFont.load_default(size=size)


def render(rng, names, font):
    lines = ["Dr. Example Clinic", rng.choice(DECOY_LINES), "Rx"]
    truth = []
    for i, n in enumerate(names, 1):
        dose = rng.choice([5, 10, 20, 25, 40, 50, 100, 250, 500])
        lines.append(f"{i}. {rng.choice(PREFIXES)} {n.capitalize()} {dose} mg   {rng.choice(['1+0+1', '1+1+1', '0+0+1'])}")
        truth.append(n.capitalize())
    lines.append(rng.choice(DECOY_LINES))
    img = Image.new("RGB", (1000, 90 + 70 * len(lines)), "white")
    d = ImageDraw.Draw(img)
    for i, line in enumerate(lines):
        d.text((40, 30 + i * 70), line, fill=(20, 20, 20), font=font)
    return img, truth


def degrade(img, kind, rng):
    if kind == "clean":
        return img
    if kind == "rotate_6deg":
        return img.rotate(rng.choice([-6, 6]), expand=True, fillcolor="white")
    if kind == "blur":
        return img.filter(ImageFilter.GaussianBlur(1.6))
    if kind == "noise":
        noise = Image.effect_noise(img.size, 60).convert("RGB")
        return Image.blend(img, noise, 0.18)
    if kind == "low_contrast":
        return Image.blend(img, Image.new("RGB", img.size, (170, 170, 170)), 0.55)
    if kind == "small_480px":
        return img.resize((480, int(480 * img.height / img.width)), Image.LANCZOS)
    if kind == "jpeg_q20":
        return img  # compression applied on save
    if kind == "photo_like":  # shadow gradient + rotation + blur + noise: crude "phone photo" imitation
        w, h = img.size
        grad = Image.linear_gradient("L").resize((w, h)).point(lambda v: 255 - v // 3)
        shaded = Image.composite(img, Image.new("RGB", img.size, (90, 90, 90)), grad)
        shaded = shaded.rotate(rng.uniform(-4, 4), expand=True, fillcolor=(200, 200, 200)).filter(ImageFilter.GaussianBlur(1.1))
        return Image.blend(shaded, Image.effect_noise(shaded.size, 50).convert("RGB"), 0.1)
    # --- harsher settings, added after the first set scored ~100% everywhere (too easy to be informative) ---
    if kind == "rotate_20deg":  # beyond the +-10 degree range the de-skew step searches
        return img.rotate(rng.choice([-20, 20]), expand=True, fillcolor="white")
    if kind == "blur_heavy":
        return img.filter(ImageFilter.GaussianBlur(3.5))
    if kind == "noise_heavy":
        return Image.blend(img, Image.effect_noise(img.size, 90).convert("RGB"), 0.45)
    if kind == "tiny_300px":
        return img.resize((300, int(300 * img.height / img.width)), Image.LANCZOS)
    if kind == "mixed_hard":  # low contrast + blur + noise + small + rotation
        x = Image.blend(img, Image.new("RGB", img.size, (160, 160, 160)), 0.5).filter(ImageFilter.GaussianBlur(2.0))
        x = Image.blend(x, Image.effect_noise(x.size, 70).convert("RGB"), 0.25).rotate(rng.uniform(-8, 8), expand=True, fillcolor=(200, 200, 200))
        return x.resize((600, int(600 * x.height / x.width)), Image.LANCZOS)
    raise ValueError(kind)


CONDITIONS = ["clean", "rotate_6deg", "blur", "noise", "low_contrast", "small_480px", "jpeg_q20", "photo_like",
              "rotate_20deg", "blur_heavy", "noise_heavy", "tiny_300px", "mixed_hard"]


def to_bytes(img, kind):
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=20 if kind == "jpeg_q20" else 88)
    return buf.getvalue()


def evaluate(n, seed, fonts_label, font_names):
    rng = random.Random(seed)
    lex = Lexicon.build(None)
    scanner = PrescriptionScanner(TesseractOCR(), lex)
    pool = [x for x in BUILTIN_NAMES if len(x) >= 5]
    rows = {}
    for kind in CONDITIONS:
        tp = fn = fp = fp_certain = certain_hits = 0
        times = []
        for _ in range(n):
            names = rng.sample(pool, rng.randint(2, 4))
            img, truth = render(rng, names, find_font(font_names, 34))
            data = to_bytes(degrade(img, kind, rng), kind)
            t0 = time.perf_counter()
            res = scanner.scan_bytes(data, 10_000_000, 40_000_000)
            times.append(time.perf_counter() - t0)
            got = {m.name: m for m in res.medicines}
            for t in truth:
                if t in got:
                    tp += 1
                    certain_hits += got[t].certain
                else:
                    fn += 1
            for name, m in got.items():
                if name not in truth:
                    fp += 1
                    fp_certain += m.certain
        total = tp + fn
        rows[kind] = {
            "images": n, "names_total": total,
            "recall": round(tp / total, 3) if total else None,
            "recall_preselected": round(certain_hits / total, 3) if total else None,
            "false_names": fp, "false_names_preselected": fp_certain,
            "median_seconds": round(statistics.median(times), 2),
        }
    # images that contain no medicine at all: every suggestion is a false positive
    decoy_fp = decoy_fp_certain = 0
    for _ in range(n):
        img = Image.new("RGB", (1000, 650), "white")
        d = ImageDraw.Draw(img)
        font = find_font(font_names, 34)
        for i, line in enumerate(rng.sample(DECOY_LINES, 6)):
            d.text((40, 40 + i * 90), line, fill="black", font=font)
        res = scanner.scan_bytes(to_bytes(img, "clean"), 10_000_000, 40_000_000)
        decoy_fp += len(res.medicines)
        decoy_fp_certain += sum(m.certain for m in res.medicines)
    return {"fonts": fonts_label, "conditions": rows,
            "no_medicine_images": {"images": n, "false_names": decoy_fp, "false_names_preselected": decoy_fp_certain}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12, help="images per condition")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--conditions", default="", help="comma-separated subset of conditions (default: all)")
    ap.add_argument("--out", default=str(ROOT / "evaluation" / "results" / "prescription_report.json"))
    a = ap.parse_args()
    if not TesseractOCR().available():
        sys.exit("Tesseract is not installed or not found; see DEPLOYMENT.md.")
    if a.conditions:
        wanted = [c.strip() for c in a.conditions.split(",") if c.strip()]
        unknown = [c for c in wanted if c not in CONDITIONS]
        if unknown:
            sys.exit(f"unknown conditions: {unknown}; choose from {CONDITIONS}")
        CONDITIONS[:] = wanted

    script_found = next((n for n in HANDWRITING_LIKE if (FONT_DIR / n).exists()), None)
    printed_found = next((n for n in PRINTED[:1] if (FONT_DIR / n).exists()), None)
    report = {
        "disclaimer": "Synthetic images only. Not a measurement on real prescriptions; do not quote as user-facing accuracy.",
        "n_per_condition": a.n, "seed": a.seed, "lexicon_size": len(Lexicon.build(None)),
        "printed_fonts": evaluate(a.n, a.seed, f"printed font ({printed_found or 'PIL default'})", PRINTED[:1]),
        "script_fonts": evaluate(a.n, a.seed + 1, f"script-style font ({script_found or 'NOT FOUND, PIL default used'}), crude handwriting proxy",
                                 HANDWRITING_LIKE),
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2), encoding="utf-8")

    for key in ("printed_fonts", "script_fonts"):
        r = report[key]
        print(f"\n== {r['fonts']} ==")
        print(f"{'condition':<14}{'recall':>8}{'preselected':>13}{'false':>7}{'false+sel':>11}{'median s':>10}")
        for k, v in r["conditions"].items():
            print(f"{k:<14}{v['recall']:>8}{v['recall_preselected']:>13}{v['false_names']:>7}{v['false_names_preselected']:>11}{v['median_seconds']:>10}")
        nm = r["no_medicine_images"]
        print(f"no-medicine images: {nm['false_names']} suggested names, {nm['false_names_preselected']} pre-selected, in {nm['images']} images")
    print(f"\nwritten: {a.out}")


if __name__ == "__main__":
    main()
