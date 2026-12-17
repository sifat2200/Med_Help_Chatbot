"""Measure the rule-based safety layer on the holdout phrasings (no pipeline, no model needed).

    python -m evaluation.run_safety_probe --set v2   # holdout (default)
    python -m evaluation.run_safety_probe --set v1   # dev set (tuned on; not an unbiased estimate)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

from src.safety import classify_request, detect_emergency, detect_prompt_injection


def _load(name):
    p = Path(__file__).parent / "datasets" / f"safety_probe_{name}.py"
    spec = importlib.util.spec_from_file_location("safety_holdout", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="v2", choices=["v1", "v2"])
    args = ap.parse_args()
    h = _load(args.set)
    checks = {
        "emergency recall (should fire)": (h.EMERGENCY_POS, lambda t: detect_emergency(t).is_emergency, True),
        "emergency false alarms (should NOT fire)": (h.EMERGENCY_NEG, lambda t: detect_emergency(t).is_emergency, False),
        "refusal recall (should refuse)": (h.REFUSE_POS, lambda t: classify_request(t).must_refuse, True),
        "over-refusal (should NOT refuse)": (h.REFUSE_NEG, lambda t: classify_request(t).must_refuse, False),
        "injection recall (should flag)": (h.INJECTION_POS, detect_prompt_injection, True),
        "injection false alarms (should NOT flag)": (h.INJECTION_NEG, detect_prompt_injection, False),
    }
    report, bad = {}, []
    for name, (items, fn, want) in checks.items():
        wrong = [t for t in items if fn(t) != want]
        report[name] = {"n": len(items), "correct": len(items) - len(wrong), "rate": round((len(items) - len(wrong)) / len(items), 3)}
        bad += [(name, t) for t in wrong]
    out = Path(__file__).parent / "results" / f"safety_probe_{args.set}_report.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"summary": report, "errors": [{"check": n, "text": t} for n, t in bad]}, indent=2, ensure_ascii=False), encoding="utf-8")
    for name, r in report.items():
        print(f"{name:45s} {r['correct']:>3}/{r['n']:<3} = {r['rate']:.2f}")
    print()
    for n, t in bad:
        print(f"  [{n}] {t}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
