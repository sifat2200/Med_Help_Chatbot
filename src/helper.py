"""Document processing and embeddings.

Changes versus the original helper:
  * PDF pages keep their metadata (source file name + page number) so answers can cite them.
  * Text is cleaned (hyphenation, repeated headers/footers, page numbers) before chunking.
  * Chunking is section-aware and sentence-safe (it will not split "0.5 mg", "e.g." or "Dr.").
  * Exact and near-duplicate chunks are removed.
  * Uploaded/ingested files are validated (extension, size, %PDF magic bytes).
  * Heavy libraries (pypdf, sentence-transformers) are imported lazily, so the rest of the
    code base and the unit tests run without them.
"""
from __future__ import annotations

import hashlib
import itertools
import os
import re
from collections import Counter, OrderedDict
from pathlib import Path

MAX_PDF_MB = 200

# --------------------------------------------------------------------------- #
# Loading & validation
# --------------------------------------------------------------------------- #
def is_valid_pdf(path: str | Path, max_mb: int = MAX_PDF_MB) -> tuple[bool, str]:
    p = Path(path)
    if p.suffix.lower() != ".pdf":
        return False, "not a .pdf file"
    if not p.is_file() or p.is_symlink():
        return False, "not a regular file"
    size = p.stat().st_size
    if size == 0 or size > max_mb * 1024 * 1024:
        return False, f"size out of range (max {max_mb} MB)"
    with open(p, "rb") as fh:
        if fh.read(5) != b"%PDF-":
            return False, "missing PDF header"
    return True, ""


def _tesseract_exe() -> str | None:
    import shutil

    found = shutil.which("tesseract")
    if found:
        return found
    win = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
    return str(win) if win.is_file() else None


def _local_tessdata(lang: str) -> Path | None:
    """Folder with the requested ``*.traineddata`` files: ``TESSDATA_DIR`` or ``data/tessdata`` of this project.

    Lets Bengali (or any language) work without admin rights to ``C:\\Program Files``.
    """
    d = Path(os.environ.get("TESSDATA_DIR") or Path(__file__).resolve().parent.parent / "data" / "tessdata")
    need = [x for x in lang.split("+") if x]
    return d if d.is_dir() and all((d / f"{x}.traineddata").is_file() for x in need) else None


def bengali_ocr_available() -> bool:
    exe = _tesseract_exe()
    if exe is None:
        return False
    system_ok = all((Path(exe).parent / "tessdata" / f"{x}.traineddata").is_file() for x in ("ben", "eng"))
    return system_ok or _local_tessdata("ben+eng") is not None


def ocr_pdf_pages(path: Path, cache_dir: Path, wanted: list[int], lang: str = "eng", scale: float = 2.2,
                  log=print) -> dict[int, str]:
    """OCR the given 1-based page numbers of a scanned PDF (local Tesseract + pypdfium2).

    Results are cached on disk (``cache_dir/<file>.<size>.json``) after every few pages, so an interrupted run
    resumes where it stopped and later runs cost nothing. Returns ``{page: text}`` (empty string = nothing read).
    """
    import json
    import time

    exe = _tesseract_exe()
    if exe is None:
        log(f"[ocr]  {path.name}: Tesseract not found, scanned pages skipped")
        return {}
    try:
        import pypdfium2 as pdfium
        import pytesseract
    except ImportError as exc:
        log(f"[ocr]  {path.name}: missing package ({exc.name}); run: pip install pypdfium2 pytesseract")
        return {}
    pytesseract.pytesseract.tesseract_cmd = exe
    cache_dir.mkdir(parents=True, exist_ok=True)
    lang_tag = "" if lang == "eng" else "." + lang.replace("+", "-")  # keeps the old English cache valid
    cache_file = cache_dir / f"{path.name}.{path.stat().st_size}{lang_tag}.json"
    cache: dict[str, str] = {}
    if cache_file.is_file():
        try:
            cache = json.loads(cache_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cache = {}
    todo = [p for p in wanted if str(p) not in cache]
    if todo:
        log(f"[ocr]  {path.name}: reading {len(todo)} scanned pages with Tesseract (cached for next time)")
        pdf = pdfium.PdfDocument(str(path))
        t0 = time.time()
        local = _local_tessdata(lang)
        previous_prefix = os.environ.get("TESSDATA_PREFIX")
        if local is not None:
            os.environ["TESSDATA_PREFIX"] = str(local)
        try:
            for n, pno in enumerate(todo, start=1):
                try:
                    img = pdf[pno - 1].render(scale=scale).to_pil().convert("L")
                    cache[str(pno)] = pytesseract.image_to_string(img, lang=lang, config="--psm 3").strip()
                except Exception as exc:  # one bad page must not stop the run
                    cache[str(pno)] = ""
                    log(f"[ocr]  page {pno}: {type(exc).__name__}")
                if n % 10 == 0 or n == len(todo):
                    cache_file.write_text(json.dumps(cache), encoding="utf-8")
                    rate = (time.time() - t0) / n
                    log(f"[ocr]  {path.name}: {n}/{len(todo)} pages, ~{rate * (len(todo) - n) / 60:.0f} min left")
        finally:
            pdf.close()
            if local is not None:
                if previous_prefix is None:
                    os.environ.pop("TESSDATA_PREFIX", None)
                else:
                    os.environ["TESSDATA_PREFIX"] = previous_prefix
            cache_file.write_text(json.dumps(cache), encoding="utf-8")
    return {p: cache.get(str(p), "") for p in wanted}


_BENGALI_DEPENDENT_FIRST = re.compile(r"^[\u09BE-\u09CC\u09CD\u09D7]")


def bengali_text_is_garbled(text: str) -> bool:
    """True for a Bengali page whose text layer is broken (legacy font: U+FFFD and vowel signs starting words)."""
    letters = len(re.findall(r"[\u0980-\u09FF]", text))
    if letters < 40 or letters < 0.1 * len(text):
        return False
    words = [w for w in text.split() if re.search(r"[\u0980-\u09FF]", w)]
    vowel_first = sum(1 for w in words if _BENGALI_DEPENDENT_FIRST.match(w))
    return text.count("\ufffd") >= 0.03 * letters or vowel_first >= 0.03 * max(len(words), 1)


def load_pdf(data_dir: str | Path, ocr: bool = True, ocr_lang: str = "eng") -> list[dict]:
    """Return one dict per page: ``{"text": str, "metadata": {"source": str, "page": int}}``.

    Pages without a text layer (scanned books) are read with OCR when ``ocr`` is true and Tesseract is installed.
    """
    from pypdf import PdfReader  # lazy

    pages: list[dict] = []
    for path in sorted(Path(data_dir).glob("*.pdf")):
        ok, why = is_valid_pdf(path)
        if not ok:
            print(f"[skip] {path.name}: {why}")
            continue
        try:
            reader = PdfReader(str(path))
            n_pages = len(reader.pages)
        except Exception as exc:  # corrupt / password-protected / missing crypto library: skip this file, keep going
            print(f"[skip] {path.name}: cannot open ({type(exc).__name__}: {str(exc)[:90]})")
            continue
        doc_pages, with_text = [], 0
        for i, page in enumerate(reader.pages, start=1):
            try:
                text = page.extract_text() or ""
            except Exception:  # a single bad page must not abort ingestion
                text = ""
            with_text += bool(text.strip())
            doc_pages.append({"text": text, "metadata": {"source": path.name, "page": i}})
        # mostly-scanned document: OCR the empty pages
        if ocr and with_text < 0.2 * n_pages:
            empty = [i for i, p in enumerate(doc_pages, start=1) if not p["text"].strip()]
            read = ocr_pdf_pages(path, Path(data_dir) / "ocr_cache", empty, ocr_lang)
            for i, text in read.items():
                doc_pages[i - 1]["text"] = text
            with_text = sum(bool(p["text"].strip()) for p in doc_pages)
        # Bengali pages whose text layer is garbled (legacy fonts) are read again as images with Bengali OCR
        garbled = [i for i, p in enumerate(doc_pages, start=1) if bengali_text_is_garbled(p["text"])] if ocr else []
        if garbled:
            if bengali_ocr_available():
                print(f"[ocr]  {path.name}: re-reading {len(garbled)} Bengali page(s) with a garbled text layer (ben+eng)")
                fixed = 0
                for i, text in ocr_pdf_pages(path, Path(data_dir) / "ocr_cache", garbled, "ben+eng").items():
                    if len(text.strip()) >= 20:
                        doc_pages[i - 1]["text"] = text
                        fixed += 1
                print(f"[ocr]  {path.name}: {fixed}/{len(garbled)} Bengali page(s) replaced by OCR text")
            else:
                print(f"[ocr]  {path.name}: {len(garbled)} Bengali page(s) have a garbled text layer; install "
                      "ben.traineddata into data/tessdata/ (see DEPLOYMENT.md) to read them with OCR")
        note = "" if with_text else "  <- no extractable text (scanned images?); it will add nothing to the knowledge base"
        print(f"[ok]   {path.name}: {n_pages} pages, {with_text} with text{note}")
        pages.extend(doc_pages)
    return pages


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #
_PAGE_NUM = re.compile(r"^\s*(page\s+)?\d{1,4}(\s*(of|/)\s*\d{1,4})?\s*$", re.I)


# Typographic ligatures that PDFs store as single characters (U+FB00..FB06) and private-use bullets
# (Wingdings and similar, U+F000..F0FF). Without this "effect" would not match "e\ufb00ect".
_LIGATURES = {"\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi", "\ufb04": "ffl",
              "\ufb05": "st", "\ufb06": "st"}
_LIGATURE_TABLE = {**{ord(k): v for k, v in _LIGATURES.items()}, **{c: "\u2022" for c in range(0xF000, 0xF100)}}

# Some PDF fonts have no unicode mapping for ligature glyphs and pypdf returns U+FFFD instead
# ("Na\ufffdonal", "e\ufffdect"). These are the ligatures such fonts contain; "ti" is by far the most common.
_BROKEN_LIGATURE_CANDIDATES = ("ti", "fi", "fl", "ff", "ffi", "ffl", "tt", "ft")
_BROKEN_WORD = re.compile(r"[A-Za-z]*\ufffd[A-Za-z\ufffd]*")
_BENGALI = re.compile(r"[\u0980-\u09FF]")


def repair_broken_ligatures(pages: list[dict]) -> list[dict]:
    """Replace U+FFFD inside English words by the ligature that makes a word seen elsewhere in the corpus.

    ``Na\ufffdonal`` -> ``National`` because "national" occurs intact in other pages; ``e\ufffdect`` -> ``effect``.
    A word no candidate can complete falls back to "ti". A lone U+FFFD on an English page was a bullet
    and becomes "\u2022"; on a Bengali page (a different, garbled-font problem that needs OCR) it is left alone.
    Returns new page dicts; the input is not modified.
    """
    vocab: Counter = Counter()
    for page in pages:
        vocab.update(w.lower() for w in re.findall(r"[A-Za-z]{3,}", _expand_ligatures(page["text"])))
    cache: dict[str, str] = {}

    def fix_word(match: re.Match) -> str:
        word = match.group(0)
        if word not in cache:
            holes = word.count("\ufffd")
            best, best_score = None, 0
            if holes <= 3:
                for combo in itertools.product(_BROKEN_LIGATURE_CANDIDATES, repeat=holes):
                    cand = word
                    for lig in combo:
                        cand = cand.replace("\ufffd", lig, 1)
                    score = vocab.get(cand.lower(), 0)
                    if score > best_score:
                        best, best_score = cand, score
            cache[word] = best if best is not None else word.replace("\ufffd", "ti")
        return cache[word]

    out = []
    for page in pages:
        text = page["text"]
        if "\ufffd" in text:
            bengali = len(_BENGALI.findall(text)) > 0.1 * max(len(text), 1)
            text = _BROKEN_WORD.sub(lambda m: fix_word(m) if re.search(r"[A-Za-z]", m.group(0)) else m.group(0), text)
            if not bengali:
                text = text.replace("\ufffd", "\u2022")
        out.append({**page, "text": text})
    return out


def _expand_ligatures(text: str) -> str:
    return text.translate(_LIGATURE_TABLE)


def clean_text(text: str) -> str:
    text = text.translate(_LIGATURE_TABLE).replace("\x00", " ").replace("­", "")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)               # de-hyphenate line breaks
    lines = [ln.rstrip() for ln in text.splitlines()]
    lines = [ln for ln in lines if not _PAGE_NUM.match(ln)]
    text = "\n".join(lines)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def strip_repeated_lines(pages: list[dict], min_pages: int = 4, ratio: float = 0.4) -> list[dict]:
    """Remove running headers/footers: short lines that repeat on many pages of one document."""
    by_doc: dict[str, list[dict]] = {}
    for p in pages:
        by_doc.setdefault(p["metadata"]["source"], []).append(p)
    out: list[dict] = []
    for doc_pages in by_doc.values():
        if len(doc_pages) >= min_pages:
            counts: Counter = Counter()
            for p in doc_pages:
                counts.update({ln.strip() for ln in p["text"].splitlines() if 3 < len(ln.strip()) < 80})
            repeated = {ln for ln, c in counts.items() if c / len(doc_pages) >= ratio}
        else:
            repeated = set()
        for p in doc_pages:
            kept = "\n".join(ln for ln in p["text"].splitlines() if ln.strip() not in repeated)
            out.append({"text": kept, "metadata": dict(p["metadata"])})
    return out


# --------------------------------------------------------------------------- #
# Section-aware chunking
# --------------------------------------------------------------------------- #
_ABBREV = ["e.g.", "i.e.", "dr.", "mr.", "mrs.", "vs.", "fig.", "no.", "approx.", "etc.", "st.", "inc.", "ca."]
_HEADING = re.compile(r"^(?:[A-Z][A-Z0-9 ,&/()\-]{3,70}|(?:[A-Z][\w'’\-]*\s?){1,8})$")


def _is_heading(line: str) -> bool:
    s = line.strip()
    if not s or len(s) > 80 or s.endswith((".", ",", ";", ":")) and not s.isupper():
        return False
    if len(s.split()) > 9:
        return False
    return bool(_HEADING.match(s))


def split_sentences(text: str) -> list[str]:
    protected = text
    for ab in _ABBREV:
        protected = re.sub(re.escape(ab), lambda m: m.group(0).replace(".", "․"), protected, flags=re.I)
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])", protected)
    return [p.replace("․", ".").strip() for p in parts if p.strip()]


def _pack(sentences: list[str], size: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for s in sentences:
        # hard-split an over-long "sentence" (tables, lists)
        while len(s) > size:
            if cur:
                chunks.append(" ".join(cur))
                cur, cur_len = [], 0
            cut = s.rfind(" ", 0, size)
            cut = cut if cut > size // 2 else size
            chunks.append(s[:cut].strip())
            s = s[cut:].strip()
        if cur_len + len(s) + 1 > size and cur:
            chunks.append(" ".join(cur))
            # carry trailing sentences as overlap
            carry: list[str] = []
            carried = 0
            for prev in reversed(cur):
                if carried + len(prev) > overlap:
                    break
                carry.insert(0, prev)
                carried += len(prev) + 1
            cur, cur_len = carry, carried
        cur.append(s)
        cur_len += len(s) + 1
    if cur:
        chunks.append(" ".join(cur))
    return [c for c in chunks if c.strip()]


def split_text(text: str, chunk_size: int = 800, chunk_overlap: int = 120) -> list[tuple[str, str]]:
    """Return ``[(section_heading, chunk_text), ...]`` for one cleaned page/document."""
    out: list[tuple[str, str]] = []
    heading = ""
    buf: list[str] = []

    def flush() -> None:
        if not buf:
            return
        body = " ".join(" ".join(buf).split())
        for piece in _pack(split_sentences(body), chunk_size, chunk_overlap):
            out.append((heading, piece))
        buf.clear()

    for para in re.split(r"\n\s*\n", text):
        lines = [ln for ln in para.splitlines() if ln.strip()]
        if not lines:
            continue
        if len(lines) == 1 and _is_heading(lines[0]):
            flush()
            heading = lines[0].strip()
            continue
        buf.append(" ".join(lines))
    flush()
    return out


def chunk_documents(pages: list[dict], chunk_size: int = 800, chunk_overlap: int = 120) -> list[dict]:
    """Pages -> chunks ``{"id", "text", "metadata": {source, page, section}}`` with stable ids."""
    chunks: list[dict] = []
    for page in pages:
        text = clean_text(page["text"])
        if len(text) < 40:
            continue
        for idx, (section, piece) in enumerate(split_text(text, chunk_size, chunk_overlap)):
            meta = dict(page["metadata"])
            meta["section"] = section
            cid = hashlib.sha1(f"{meta.get('source')}|{meta.get('page')}|{idx}|{piece}".encode()).hexdigest()[:20]
            chunks.append({"id": cid, "text": piece, "metadata": meta})
    return chunks


def text_split(documents: list[dict], chunk_size: int = 800, chunk_overlap: int = 120) -> list[dict]:
    """Backward-compatible name for the original helper."""
    return chunk_documents(documents, chunk_size, chunk_overlap)


# --------------------------------------------------------------------------- #
# De-duplication
# --------------------------------------------------------------------------- #
def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", "", text.lower()).strip()


def _shingles(text: str, n: int = 5) -> set[str]:
    w = _norm(text).split()
    return {" ".join(w[i : i + n]) for i in range(max(1, len(w) - n + 1))}


def dedupe_chunks(chunks: list[dict], near_threshold: float = 0.85) -> list[dict]:
    """Drop exact and near-duplicate chunks (Jaccard on word 5-shingles), keeping the first seen."""
    seen_exact: set[str] = set()
    buckets: dict[str, list[set[str]]] = {}
    kept: list[dict] = []
    for c in chunks:
        norm = _norm(c["text"])
        h = hashlib.md5(norm.encode()).hexdigest()
        if h in seen_exact:
            continue
        sh = _shingles(c["text"])
        keys = sorted(hashlib.md5(s.encode()).hexdigest()[:8] for s in sh)[:3]
        duplicate = False
        for k in keys:
            for other in buckets.get(k, ()):
                inter = len(sh & other)
                if inter and inter / len(sh | other) >= near_threshold:
                    duplicate = True
                    break
            if duplicate:
                break
        if duplicate:
            continue
        seen_exact.add(h)
        for k in keys:
            buckets.setdefault(k, []).append(sh)
        kept.append(c)
    return kept


def embedding_text(chunk: dict) -> str:
    """Text actually embedded: section heading gives the passage topical context."""
    section = (chunk.get("metadata") or {}).get("section") or ""
    return f"{section}. {chunk['text']}" if section else chunk["text"]


# --------------------------------------------------------------------------- #
# Embeddings
# --------------------------------------------------------------------------- #
class Embedder:
    """sentence-transformers wrapper with query-embedding cache and model-specific prefixes.

    Exposes the LangChain-style ``embed_query`` / ``embed_documents`` methods the
    original code relied on, so existing callers keep working.
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                 query_prefix: str = "", doc_prefix: str = "", cache_size: int = 512):
        self.model_name = model_name
        self.query_prefix = query_prefix
        self.doc_prefix = doc_prefix
        self._model = None
        self._cache: "OrderedDict[str, list[float]]" = OrderedDict()
        self._cache_size = cache_size
        self.cache_hits = 0

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer  # lazy: slow import + download

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_query(self, text: str) -> list[float]:
        key = text.strip()
        if key in self._cache:
            self._cache.move_to_end(key)
            self.cache_hits += 1
            return self._cache[key]
        vec = self.model.encode(self.query_prefix + key, normalize_embeddings=True).tolist()
        self._cache[key] = vec
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return vec

    def embed_documents(self, texts: list[str], batch_size: int = 64) -> list[list[float]]:
        return self.model.encode([self.doc_prefix + t for t in texts], batch_size=batch_size,
                                 normalize_embeddings=True, show_progress_bar=len(texts) > 200).tolist()


def download_hugging_face_embeddings(settings=None, prefer_onnx: bool = False):
    """Same name as the original helper; now settings-aware and cached.

    ``prefer_onnx=True`` (used by the web app) returns the PyTorch-free ONNX version of the same model when it has
    been exported (``python -m src.onnx_embed``): ~0.9 GB less RAM, identical vectors.
    """
    if settings is None:
        return Embedder()
    if prefer_onnx and getattr(settings, "embedding_onnx_dir", ""):
        from .onnx_embed import OnnxEmbedder

        if OnnxEmbedder.available(settings.embedding_onnx_dir, settings.embedding_model):
            return OnnxEmbedder(settings.embedding_onnx_dir, settings.embedding_model, settings.embedding_query_prefix,
                                settings.embedding_doc_prefix, settings.embedding_cache_size)
    return Embedder(settings.embedding_model, settings.embedding_query_prefix,
                    settings.embedding_doc_prefix, settings.embedding_cache_size)
