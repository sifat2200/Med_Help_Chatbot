"""Citation construction and validation.

Citations are generated from the chunks that were *actually retrieved and given to
the model*, never from model output. Marker numbers in the answer ("[3]") that do
not correspond to a retrieved passage are removed, so a citation can't be invented.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path, PurePath

_MARKER = re.compile(r"\[(\d{1,2})\]")
_TITLES_PATH = Path(os.environ.get("SOURCE_TITLES_PATH") or Path(__file__).resolve().parents[1] / "data" / "source_titles.json")
_titles_cache: tuple[float, dict] = (-1.0, {})


def source_titles() -> dict:
    """``{file name: readable title}`` from data/source_titles.json (optional; re-read when the file changes)."""
    global _titles_cache
    try:
        mtime = _TITLES_PATH.stat().st_mtime
    except OSError:
        return {}
    if mtime != _titles_cache[0]:
        try:
            data = json.loads(_TITLES_PATH.read_text(encoding="utf-8"))
            _titles_cache = (mtime, {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {})
        except (OSError, ValueError):
            _titles_cache = (mtime, {})
    return _titles_cache[1]


def display_source(source: str) -> str:
    """A human-readable document title when one is listed, otherwise the file name without ``.pdf``."""
    name = PurePath(str(source)).name or "unknown"
    return source_titles().get(name) or re.sub(r"\.pdf$", "", name, flags=re.I)


def excerpt(text: str, limit: int = 240) -> str:
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    cut = text.rfind(" ", 0, limit)
    return text[: cut if cut > limit // 2 else limit].rstrip(" ,;:") + "…"


def build_citations(chunks: list[dict], used_markers: set[int] | None = None) -> list[dict]:
    """One entry per retrieved passage, numbered to match the prompt's [n] labels."""
    out = []
    for i, c in enumerate(chunks, 1):
        out.append({
            "id": i,
            "source": display_source(c.get("source", "unknown")),
            "file": PurePath(str(c.get("source", "unknown"))).name,
            "page": c.get("page"),
            "section": c.get("section") or None,
            "excerpt": excerpt(c.get("text", "")),
            "cited_in_answer": (i in used_markers) if used_markers is not None else None,
        })
    return out


def sanitize_markers(answer: str, n_sources: int) -> tuple[str, set[int]]:
    """Drop [k] markers that don't map to a retrieved passage; return the markers that remain."""
    used: set[int] = set()

    def repl(m: re.Match) -> str:
        k = int(m.group(1))
        if 1 <= k <= n_sources:
            used.add(k)
            return m.group(0)
        return ""

    cleaned = _MARKER.sub(repl, answer)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned.strip(), used
