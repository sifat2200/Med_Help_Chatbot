"""Prescription-photo helper: read medicine *names* from a photo, then show what the knowledge base says.

Deliberately narrow scope
  * It reads text (OCR) and proposes medicine names. The user must confirm them.
  * It never checks whether a prescription is correct, never reports doses or timings, never
    suggests changes, never diagnoses and never reports interactions.
  * Everything runs in memory on this server. Images and recognised text are not saved, not logged
    and not sent to any third party. Logs carry counts and timings only.

Every external piece (OCR engine, retriever) is injectable, so the logic is testable without
Tesseract, Pinecone or a model.
"""
from __future__ import annotations

import difflib
import io
import os
import re
import shutil
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Optional, Protocol

from src.citations import build_citations
from src.safety import detect_prompt_injection

ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
MIN_SIDE_PX = 60


class ImageRejected(ValueError):
    """The message is safe to show to the user."""


class OCRUnavailable(RuntimeError):
    pass


class OCRFailed(RuntimeError):
    pass


# --------------------------------------------------------------------------- #
# Image intake
# --------------------------------------------------------------------------- #
def _sniff(data: bytes) -> bool:
    return (
        data[:3] == b"\xff\xd8\xff"
        or data[:8] == b"\x89PNG\r\n\x1a\n"
        or (data[:4] == b"RIFF" and data[8:12] == b"WEBP")
    )


def load_image(data: bytes, max_bytes: int, max_pixels: int):
    """Validate and decode an upload into a clean RGB image (no EXIF / GPS / other metadata)."""
    from PIL import Image, ImageOps

    if not data:
        raise ImageRejected("No image was received.")
    if len(data) > max_bytes:
        raise ImageRejected(f"That image is too large (limit {max_bytes // (1024 * 1024)} MB).")
    if not _sniff(data):
        raise ImageRejected("Please upload a JPEG, PNG or WebP photo.")
    try:
        img = Image.open(io.BytesIO(data))
        if img.format not in ALLOWED_FORMATS:
            raise ImageRejected("Please upload a JPEG, PNG or WebP photo.")
        w, h = img.size
        if min(w, h) < MIN_SIDE_PX:
            raise ImageRejected("That image is too small to read. Please take a closer, larger photo.")
        if w * h > max_pixels:  # checked from the header, before the pixels are decoded
            raise ImageRejected("That image has too many pixels. Please use a smaller photo.")
        if getattr(img, "n_frames", 1) > 1:
            raise ImageRejected("Animated images are not supported.")
        img.load()
    except ImageRejected:
        raise
    except Exception as exc:  # corrupt file, decompression bomb, truncated data...
        raise ImageRejected("I couldn't open that image. Please try another photo.") from exc
    img = ImageOps.exif_transpose(img)
    clean = Image.new("RGB", img.size, (255, 255, 255))  # fresh object: nothing from the original's metadata survives
    clean.paste(img.convert("RGB"))
    return clean


# --------------------------------------------------------------------------- #
# Computer-vision preprocessing
# --------------------------------------------------------------------------- #
def _estimate_skew(gray, np, cv2) -> float:
    """Projection-profile search for the rotation that makes text rows sharpest (degrees, about -30..30)."""
    h, w = gray.shape
    scale = 600.0 / max(h, w)
    small = cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    _, binary = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    if int((binary > 0).sum()) < 200:
        return 0.0
    sh, sw = binary.shape
    centre = (sw / 2, sh / 2)

    def score(angle: float) -> float:
        m = cv2.getRotationMatrix2D(centre, float(angle), 1.0)
        rotated = cv2.warpAffine(binary, m, (sw, sh), flags=cv2.INTER_NEAREST)
        return float(np.var(rotated.sum(axis=1, dtype=np.float64)))

    coarse = max(np.arange(-30.0, 30.01, 2.0), key=score)                      # wide, cheap search
    return float(max(np.arange(coarse - 2.0, coarse + 2.01, 0.5), key=score))   # then refine


def prepare_variants(img) -> list:
    """Return a few cleaned-up grayscale versions of the photo for OCR (contrast-enhanced and binarised)."""
    from PIL import Image, ImageOps

    try:
        import cv2
        import numpy as np
    except ImportError:  # OpenCV is optional: fall back to Pillow-only cleanup
        gray = ImageOps.autocontrast(img.convert("L"))
        w, h = gray.size
        if max(w, h) < 1600:
            f = min(3.0, 1600 / max(w, h))
            gray = gray.resize((int(w * f), int(h * f)), Image.LANCZOS)
        return [gray]

    gray = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    longest = max(h, w)
    if longest < 1600:
        f = min(3.0, 1600 / longest)
        gray = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    elif longest > 3000:
        f = 3000 / longest
        gray = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)

    angle = _estimate_skew(gray, np, cv2)
    if abs(angle) >= 0.5:
        gh, gw = gray.shape
        m = cv2.getRotationMatrix2D((gw / 2, gh / 2), angle, 1.0)
        gray = cv2.warpAffine(gray, m, (gw, gh), flags=cv2.INTER_CUBIC, borderValue=255)

    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    binary = cv2.adaptiveThreshold(cv2.GaussianBlur(gray, (3, 3), 0), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 31, 15)
    return [Image.fromarray(enhanced), Image.fromarray(binary)]


# --------------------------------------------------------------------------- #
# OCR
# --------------------------------------------------------------------------- #
@dataclass
class Word:
    text: str
    conf: float  # 0..1


class OCREngine(Protocol):
    def available(self) -> bool: ...
    def read(self, image) -> list[Word]: ...


class TesseractOCR:
    """Thin wrapper over pytesseract. Local only: nothing leaves this machine."""

    _WIN_DEFAULT = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

    def __init__(self, cmd: str = "", langs: str = "eng", timeout: int = 30, config: str = "--oem 3 --psm 6"):
        self.cmd = cmd
        self.langs = langs
        self.timeout = timeout
        self.config = config
        self._ok: Optional[bool] = None

    def _resolve(self) -> str:
        if self.cmd:
            return self.cmd
        found = shutil.which("tesseract")
        if found:
            return found
        if os.name == "nt" and Path(self._WIN_DEFAULT).exists():
            return self._WIN_DEFAULT
        return ""

    def available(self) -> bool:
        if self._ok is None:
            try:
                import pytesseract

                cmd = self._resolve()
                if not cmd:
                    raise OCRUnavailable("tesseract not found")
                pytesseract.pytesseract.tesseract_cmd = cmd
                pytesseract.get_tesseract_version()
                self._ok = True
            except Exception:
                self._ok = False
        return self._ok

    def read(self, image) -> list[Word]:
        if not self.available():
            raise OCRUnavailable("OCR engine is not available")
        import pytesseract

        try:
            data = pytesseract.image_to_data(image, lang=self.langs, config=self.config,
                                             output_type=pytesseract.Output.DICT, timeout=self.timeout)
        except Exception as exc:  # timeout, bad language pack, engine crash
            raise OCRFailed(type(exc).__name__) from exc
        words: list[Word] = []
        for text, conf in zip(data.get("text", []), data.get("conf", [])):
            text = (text or "").strip()
            try:
                c = float(conf)
            except (TypeError, ValueError):
                continue
            if text and c >= 0:
                words.append(Word(text, min(1.0, c / 100.0)))
        return words


# --------------------------------------------------------------------------- #
# Medicine-name lexicon
# --------------------------------------------------------------------------- #
# International non-proprietary (generic) names of commonly prescribed medicines. Brand names are NOT
# built in (a wrong brand->generic mapping would be worse than none): add your own in the lexicon file,
# one per line, as ``Brand|generic`` or just ``name``. This list is for *recognising words*; it says
# nothing about whether a medicine is appropriate for anyone.
BUILTIN_NAMES = """
paracetamol acetaminophen ibuprofen diclofenac naproxen aspirin mefenamic ketorolac etoricoxib celecoxib
tramadol codeine morphine colchicine allopurinol
amoxicillin ampicillin azithromycin clarithromycin erythromycin ciprofloxacin levofloxacin ofloxacin
cefixime cefuroxime cefpodoxime ceftriaxone cefotaxime cephalexin cefadroxil doxycycline tetracycline
metronidazole tinidazole nitrofurantoin cotrimoxazole flucloxacillin clindamycin gentamicin
omeprazole esomeprazole pantoprazole rabeprazole lansoprazole ranitidine famotidine domperidone
ondansetron metoclopramide loperamide hyoscine antacid sucralfate lactulose bisacodyl
cetirizine levocetirizine loratadine fexofenadine chlorphenamine promethazine montelukast salbutamol
budesonide formoterol ipratropium theophylline prednisolone prednisone dexamethasone hydrocortisone
bromhexine ambroxol dextromethorphan guaifenesin pseudoephedrine
metformin glimepiride gliclazide glibenclamide glipizide pioglitazone sitagliptin vildagliptin linagliptin
empagliflozin dapagliflozin insulin
atorvastatin rosuvastatin simvastatin fenofibrate
amlodipine nifedipine losartan telmisartan valsartan olmesartan irbesartan enalapril lisinopril ramipril
atenolol bisoprolol metoprolol propranolol carvedilol nebivolol furosemide spironolactone
hydrochlorothiazide indapamide clopidogrel warfarin rivaroxaban apixaban digoxin isosorbide nitroglycerin
levothyroxine carbimazole
sertraline fluoxetine escitalopram citalopram paroxetine amitriptyline nortriptyline mirtazapine
diazepam alprazolam clonazepam lorazepam zolpidem gabapentin pregabalin carbamazepine valproate
phenytoin levetiracetam lamotrigine risperidone olanzapine quetiapine haloperidol
albendazole mebendazole ivermectin praziquantel fluconazole clotrimazole terbinafine ketoconazole
acyclovir valacyclovir oseltamivir hydroxychloroquine chloroquine artemether lumefantrine
tamsulosin finasteride
folic cyanocobalamin cholecalciferol calcium ferrous zinc multivitamin
methotrexate azathioprine tacrolimus
""".split()

_TOKEN_EDGES = re.compile(r"^[^a-z]+|[^a-z]+$")


def normalize_token(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    return _TOKEN_EDGES.sub("", text)


@dataclass(frozen=True)
class Entry:
    name: str                      # what is shown to the user
    generic: Optional[str] = None  # set for "Brand|generic" lines


class Lexicon:
    def __init__(self, entries: Iterable[Entry]):
        self.by_key: dict[str, Entry] = {}
        for e in entries:
            k = normalize_token(e.name)
            if len(k) >= 3:
                self.by_key.setdefault(k, e)

    def __len__(self) -> int:
        return len(self.by_key)

    def aliases(self) -> dict[str, str]:
        """brand (lower-case) -> generic, for entries defined as ``Brand|generic``."""
        return {e.name.lower(): e.generic for e in self.by_key.values() if e.generic}

    @classmethod
    def build(cls, extra_path: str | Path | None = None, builtin: bool = True) -> "Lexicon":
        entries: list[Entry] = [Entry(n.capitalize()) for n in BUILTIN_NAMES] if builtin else []
        if extra_path:
            p = Path(extra_path)
            if p.is_file():
                for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                    line = line.split("#", 1)[0].strip()
                    if not line:
                        continue
                    if "|" in line:
                        brand, generic = (s.strip() for s in line.split("|", 1))
                        if brand:
                            entries.append(Entry(brand, generic or None))
                    else:
                        entries.append(Entry(line))
        return cls(entries)


# --------------------------------------------------------------------------- #
# Detection
# --------------------------------------------------------------------------- #
@dataclass
class Detected:
    name: str
    read_as: str
    confidence: float
    exact: bool
    generic: Optional[str] = None
    ambiguous: bool = False

    @property
    def certain(self) -> bool:
        """Only exact, reasonably clear matches are pre-selected in the UI."""
        return self.exact and self.confidence >= 0.5 and not self.ambiguous

    def to_dict(self) -> dict:
        return {"name": self.name, "read_as": self.read_as, "confidence": round(self.confidence, 2),
                "certain": self.certain, "generic": self.generic}


def find_medicines(words: Iterable[Word], lex: Lexicon, cutoff: float = 0.84) -> list[Detected]:
    keys = list(lex.by_key)
    found: dict[str, Detected] = {}
    for w in words:
        tok = normalize_token(w.text)
        if len(tok) < 4:
            continue
        entry = lex.by_key.get(tok)
        det: Optional[Detected] = None
        if entry is not None:
            det = Detected(entry.name, w.text, w.conf, True, entry.generic)
        elif len(tok) >= 6 and tok.isalpha():
            scored = []
            for k in keys:
                if abs(len(k) - len(tok)) > 3:
                    continue
                sm = difflib.SequenceMatcher(None, tok, k)
                if sm.real_quick_ratio() < cutoff or sm.quick_ratio() < cutoff:
                    continue
                r = sm.ratio()
                if r >= cutoff:
                    scored.append((r, k))
            if scored:
                scored.sort(reverse=True)
                best_r, best_k = scored[0]
                e = lex.by_key[best_k]
                ambiguous = len(scored) > 1 and (best_r - scored[1][0]) < 0.04  # look-alike names: never guess
                det = Detected(e.name, w.text, best_r * w.conf, False, e.generic, ambiguous)
        if det is None:
            continue
        old = found.get(det.name.lower())
        if old is None or (det.exact, det.confidence) > (old.exact, old.confidence):
            found[det.name.lower()] = det
    return sorted(found.values(), key=lambda d: (not d.certain, -d.confidence, d.name))


@dataclass
class ScanResult:
    medicines: list[Detected]
    words_read: int
    mean_conf: float
    duration_ms: float

    def to_dict(self) -> dict:
        legible = self.words_read >= 3 and self.mean_conf >= 0.45
        if self.medicines:
            note = ("Please check every name against your prescription. Handwriting and blurry photos are often "
                    "misread, so untick anything that is wrong and add anything I missed.")
        elif legible:
            note = ("I read some text but found no medicine names I recognise. You can type a medicine name "
                    "below, or ask your question in the chat.")
        else:
            note = ("I couldn't read this photo reliably. Try a sharp, well-lit, straight-on photo of printed "
                    "text. Handwritten prescriptions usually can't be read, so type the medicine names instead.")
        return {"status": "ok", "medicines": [d.to_dict() for d in self.medicines], "words_read": self.words_read,
                "legible": legible, "note": note}


class PrescriptionScanner:
    def __init__(self, ocr: OCREngine, lexicon: Lexicon, cutoff: float = 0.84, max_medicines: int = 10,
                 preprocess: Callable = prepare_variants, clock: Callable[[], float] = time.perf_counter):
        self.ocr, self.lexicon = ocr, lexicon
        self.cutoff, self.max_medicines = cutoff, max_medicines
        self._prep, self._clock = preprocess, clock

    def available(self) -> bool:
        return self.ocr.available()

    def scan(self, img) -> ScanResult:
        t0 = self._clock()
        all_words: list[Word] = []
        best_count, best_conf = 0, 0.0
        for variant in self._prep(img):
            words = self.ocr.read(variant)
            all_words.extend(words)
            if len(words) > best_count:
                best_count = len(words)
                best_conf = sum(w.conf for w in words) / len(words)
        meds = find_medicines(all_words, self.lexicon, self.cutoff)[: self.max_medicines]
        return ScanResult(meds, best_count, best_conf, (self._clock() - t0) * 1000)

    def scan_bytes(self, data: bytes, max_bytes: int, max_pixels: int) -> ScanResult:
        return self.scan(load_image(data, max_bytes, max_pixels))


def build_scanner(settings) -> PrescriptionScanner:
    ocr = TesseractOCR(settings.tesseract_cmd, settings.ocr_langs, settings.ocr_timeout_s)
    return PrescriptionScanner(ocr, Lexicon.build(settings.lexicon_path), settings.fuzzy_cutoff, settings.max_medicines)


# --------------------------------------------------------------------------- #
# Confirmed names -> what the knowledge base says (extractive: no model, nothing generated)
# --------------------------------------------------------------------------- #
_NAME_OK = re.compile(r"^[A-Za-z][A-Za-z0-9 .'\-]{1,39}$")


def clean_medicine_name(raw) -> Optional[str]:
    if not isinstance(raw, str):
        return None
    s = " ".join(unicodedata.normalize("NFKC", raw).split())
    if not _NAME_OK.match(s) or detect_prompt_injection(s):
        return None
    return s


_UNITS = r"(?:mg|mcg|µg|g|ml|iu|units?|tablets?|pills?|capsules?|drops?|puffs?|teaspoons?|tsp)"
_DOSE = re.compile(
    rf"\b\d+(?:\.\d+)?\s?{_UNITS}\b|\b(?:once|twice|thrice)\s+(?:a\s+|per\s+)?(?:day|daily|week)\b"
    rf"|\bevery\s+\d+\s+hours?\b|\b(?:daily|per day|a day|bid|tid|qid)\b|\b\d+\s+times\s+(?:a|per)\s+day\b", re.I)
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\[(\"'])")


def strip_dose_sentences(text: str) -> str:
    """Drop sentences that state quantities or schedules, so book text is never read as personal dosing advice."""
    keep = [s for s in _SENTENCE.split(" ".join(text.split())) if s and not _DOSE.search(s)]
    return " ".join(keep).strip()


_DOTS = re.compile(r"\.{4,}|(?:\. ){4,}")
MAX_SENTENCE_CHARS = 300  # longer "sentences" in extracted PDF text are almost always flattened tables / flow-charts
# Words that signal a sentence *describes* a medicine (what it is for / cautions), as opposed to merely listing it.
_CUES = re.compile(
    r"\b(used|use|uses|indicated|indication|treat|treats|treated|treatment|treating|therapy|prevent|prevents|"
    r"prevention|effective|relieve|relieves|reliever|reduce|reduces|reducer|side[- ]effects?|adverse|contraindicated|caution|"
    r"avoid|allerg\w*|antibiotic|analgesic|antimalarial|antihypertensive|anticonvulsant|antidiabetic|"
    r"anti-?inflammatory|class|drug of choice|first[- ]line|safe|toxicity)\b", re.I)


def looks_like_noise(text: str) -> bool:
    """Index pages, tables of contents and number-heavy tables: they mention names without saying anything about them."""
    if _DOTS.search(text):
        return True
    return sum(ch.isdigit() for ch in text) / max(1, len(text)) > 0.2


def _relevant_passage(text: str, names: list[str], max_chars: int) -> tuple[str, int]:
    """Quote the sentences that name the medicine (plus the next one), dropping table fragments and dose/schedule
    sentences. Returns (text, cue_score); a score of 0 means nothing in it actually describes the medicine."""
    text = text.replace("�", " ")  # replacement characters left by PDF text extraction
    sentences = [s for s in _SENTENCE.split(" ".join(text.split())) if s and len(s) <= MAX_SENTENCE_CHARS]
    pats = [re.compile(rf"\b{re.escape(n)}\b", re.I) for n in names if n]
    picked: list[str] = []
    for i, s in enumerate(sentences):
        if any(p.search(s) for p in pats):
            picked.append(s)
            if i + 1 < len(sentences):
                picked.append(sentences[i + 1])
    seen, uniq = set(), []
    for s in picked:
        if s not in seen and not looks_like_noise(s) and not s.lower().startswith("note"):
            seen.add(s)
            uniq.append(s)
    out = strip_dose_sentences(" ".join(uniq))
    score = len(_CUES.findall(out))
    if len(out) > max_chars:
        cut = out.rfind(" ", 0, max_chars)
        out = out[: cut if cut > max_chars // 2 else max_chars].rstrip(" ,;:") + "…"
    return out, score


@dataclass
class MedicineInfo:
    name: str
    found: bool
    passages: list[tuple[str, int]] = field(default_factory=list)  # (text, citation id)


NOT_FOUND = ("I couldn't find a clear description of this medicine in my sources, so I have nothing reliable to say about it. "
             "Please ask your pharmacist.")
CLOSING = ("This is general information from my sources. It is not a check of your prescription: I can't tell you whether "
           "the medicines, doses or timings are right for you. Please follow your prescriber's and pharmacist's instructions.")


def explain_medicines(names: Iterable[str], retriever, aliases: Optional[dict[str, str]] = None,
                      max_passages: int = 2, max_chars: int = 420, pool: int = 15) -> dict:
    """Look each confirmed name up in the knowledge base and quote what it says, with citations."""
    aliases = aliases or {}
    chunk_dicts: list[dict] = []
    chunk_ids: dict[tuple, int] = {}
    excerpts: dict[int, str] = {}
    infos: list[MedicineInfo] = []

    for name in names:
        generic = aliases.get(name.lower())
        terms = [name] + ([generic] if generic else [])
        info = MedicineInfo(name, False)
        try:
            # search by the name alone (extra words like "uses" would pull in unrelated pages), over a wider pool
            rr = retriever.retrieve(" ".join(terms), top_k=pool)
            chunks = rr.chunks
        except TypeError:  # retriever without the top_k argument
            try:
                chunks = retriever.retrieve(" ".join(terms)).chunks
            except Exception:
                chunks = []
        except Exception:
            chunks = []
        scored: list[tuple[int, int, object, str]] = []
        for rank, c in enumerate(chunks):
            if detect_prompt_injection(c.text) or looks_like_noise(c.text):
                continue
            if not any(re.search(rf"\b{re.escape(t)}\b", c.text, re.I) for t in terms):
                continue  # close in meaning but never mentions the medicine: don't present it as information about it
            passage, cue = _relevant_passage(c.text, terms, max_chars)
            if passage and cue > 0:  # must actually describe the medicine, not just list its name
                scored.append((-cue, rank, c, passage))
        scored.sort(key=lambda t: (t[0], t[1]))  # most descriptive first, retrieval order breaks ties
        for _neg_cue, _rank, c, passage in scored[:max_passages]:
            key = (c.id, c.source, c.page)
            if key not in chunk_ids:
                chunk_dicts.append(c.to_dict())
                chunk_ids[key] = len(chunk_dicts)
                excerpts[chunk_ids[key]] = passage
            info.passages.append((passage, chunk_ids[key]))
            info.found = True
        infos.append(info)

    citations = build_citations(chunk_dicts)
    for cit in citations:
        cit["excerpt"] = excerpts.get(cit["id"], cit["excerpt"])
        cit["cited_in_answer"] = True

    blocks = []
    for info in infos:
        if info.found:
            body = " ".join(f"{t} [{cid}]" for t, cid in info.passages)
            blocks.append(f"**{info.name}**: {body}")
        else:
            blocks.append(f"**{info.name}**: {NOT_FOUND}")
    blocks.append(CLOSING)
    return {"status": "ok", "answer": "\n\n".join(blocks), "citations": citations, "low_confidence": False,
            "emergency": False, "found": sum(1 for i in infos if i.found), "requested": len(infos)}
