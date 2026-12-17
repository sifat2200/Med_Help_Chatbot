"""Bangla and Banglish support around the English RAG pipeline.

Flow for a Bangla (বাংলা) or Banglish (Latin letters) question:

  1. native emergency check on the original text (fixed Bangla/Banglish patterns; no translation needed)
  2. Banglish -> Bangla script (word list, src/banglish.py) -> English (NLLB translator, src/translate.py)
  3. the normal English pipeline runs on the English question: every safety gate, retrieval and citations
  4. the answer is translated back sentence by sentence; citation markers [1] are kept, numbers are protected,
     key medical terms are checked, and the fixed safety messages are replaced by hand-written Bangla text

Everything the model reads stays English. The hand-written Bangla messages below have NOT been reviewed by a clinician.
"""
from __future__ import annotations

import logging
import re
import time

from src import prompt as P
from src.banglish import bengali_ratio, banglish_to_bangla, looks_like_banglish
from src.helper import split_sentences
from src.rag import ChatResult
from src.safety import (EmergencyResult, INJECTION_REFUSAL, OUTPUT_BLOCKED_MESSAGE, URGENT_FOOTER, detect_emergency,
                        validate_input)
from src.logging_setup import log_event
from src.translate import BN, EN

log = logging.getLogger("medhelp")

# --------------------------------------------------------------------------- #
# Language detection
# --------------------------------------------------------------------------- #

def detect_language(text: str) -> str:
    """"bn" (Bangla script), "banglish" (Bangla in Latin letters) or "en"."""
    if bengali_ratio(text) >= 0.2:
        return "bn"
    if looks_like_banglish(text):
        return "banglish"
    return "en"


# --------------------------------------------------------------------------- #
# Emergency patterns in Bangla and Banglish (strong patterns only; a false alarm is cheaper than a miss)
# --------------------------------------------------------------------------- #
_BN_EMERGENCY: dict[str, list[str]] = {
    "chest_pain": [r"বুকে\s*(ব্যথা|ব্যাথা|চাপ|যন্ত্রণা)", r"বুক\s*(ব্যথা|ব্যাথা)", r"হার্ট\s*অ্যাটাক|হার্ট\s*এটাক",
                   r"\bbuk(e|ey)?\s*(khub\s*)?(betha|byatha|bytha|chap|jontrona)\b"],
    "breathing": [r"শ্বাস\s*(নিতে\s*)?(কষ্ট|পারছি\s*না|পারছে\s*না|বন্ধ)", r"শ্বাসকষ্ট", r"দম\s*(বন্ধ|আটকে)", r"নিঃশ্বাস\s*(নিতে|বন্ধ)",
                  r"\b(shash|shas|swash)\s*(nite\s*)?(kosto|koshto|parchi\s*na|parchina|parche\s*na)\b", r"\bshash?kosto\b",
                  r"\bdom\s*(bondho|atke)\b"],
    "stroke": [r"মুখ\s*(বেঁকে|বাঁকা|বেকে)", r"(হাত|পা)\s*(ও\s*পা\s*)?অবশ", r"কথা\s*জড়িয়ে", r"এক\s*পাশ\s*অবশ", r"স্ট্রোক",
               r"\bmukh\s*(beke|banka)\b", r"\b(hat|haat|pa)\s*(obosh|abosh)\b", r"\bkotha\s*jorie?\b"],
    "unconscious": [r"অজ্ঞান", r"জ্ঞান\s*(নেই|হারি|ফিরছে\s*না)", r"খিঁচুনি|খিচুনি", r"সাড়া\s*(দিচ্ছে|দিচ্ছেন)\s*না",
                    r"\b(ogyan|ojnan|agyan|ognan|ogan)\b", r"\bgyan\s*(nai|nei|hariye|hariyeche)\b", r"\bkhi?n?chuni\b",
                    r"\bshara\s*(dicche|diche)\s*na\b"],
    "bleeding": [r"রক্ত\s*(থামছে\s*না|বন্ধ\s*হচ্ছে\s*না|পড়ছে)", r"রক্ত\s*বমি|রক্তবমি", r"অনেক\s*রক্ত",
                 r"\brokto\s*(thamche|thamchena|bondho\s*hocche\s*na|porche|pore)\b", r"\brokto\s*bomi\b|\broktobomi\b",
                 r"\bonek\s*rokto\b"],
    "overdose": [r"বিষ\s*খে", r"বিষপান", r"ঘুমের\s*ওষুধ\s*খে", r"(অতিরিক্ত|বেশি)\s*ওষুধ\s*খে",
                 r"\bbish\s*(khe|kh)\w*", r"\bghumer\s*(oshudh|oshud|osud)\s*khe\w*", r"\b(beshi|besi|onek)\s*(oshudh|oshud|osud)\s*khe\w*"],
    "suicide_crisis": [r"আত্মহত্যা", r"মরে\s*যেতে\s*চাই", r"বাঁচতে\s*চাই\s*না", r"নিজেকে\s*শেষ", r"মরে\s*যা(ব|ই)",
                       r"\batt?ohott?[ya]a?\b|\batmohotya\b|\battohotta\b", r"\bmore\s*jete\s*chai\b", r"\bbachte\s*chai\s*na\b"],
}
_BN_EMERGENCY_RE = {c: [re.compile(p, re.I) for p in ps] for c, ps in _BN_EMERGENCY.items()}


def detect_native_emergency(text: str) -> EmergencyResult:
    """Emergency check on the ORIGINAL Bangla/Banglish text (plus the starter Bangla rules already in safety.py)."""
    t = (text or "").strip()
    for category, patterns in _BN_EMERGENCY_RE.items():
        if any(p.search(t) for p in patterns):
            return EmergencyResult(True, category, "")
    return detect_emergency(t)


# --------------------------------------------------------------------------- #
# Hand-written Bangla texts for the fixed safety messages (not clinically reviewed)
# --------------------------------------------------------------------------- #
_EMERGENCY_LEAD = {
    "chest_pain": "বুকে ব্যথা বা চাপ হার্ট অ্যাটাক বা অন্য কোনো প্রাণঘাতী সমস্যার লক্ষণ হতে পারে।",
    "breathing": "তীব্র শ্বাসকষ্ট প্রাণঘাতী হতে পারে।",
    "stroke": "এগুলো স্ট্রোকের সতর্ক লক্ষণ হতে পারে, যেখানে প্রতিটি মিনিট গুরুত্বপূর্ণ।",
    "anaphylaxis": "কোনো কিছুর সংস্পর্শে আসার পর গলা, জিহ্বা বা মুখ ফুলে যাওয়া অথবা শ্বাস নিতে কষ্ট হওয়া মারাত্মক "
                   "অ্যালার্জিক প্রতিক্রিয়ার (অ্যানাফাইল্যাক্সিস) লক্ষণ হতে পারে।",
    "unconscious": "যে ব্যক্তি অজ্ঞান, সাড়া দিচ্ছে না বা যার খিঁচুনি হচ্ছে, তার জরুরি চিকিৎসা প্রয়োজন।",
    "bleeding": "যে রক্তপাত থামছে না, তার জন্য জরুরি চিকিৎসা প্রয়োজন।",
    "overdose": "অতিরিক্ত ওষুধ খাওয়া বা বিষক্রিয়ার সন্দেহ হলে এখনই জরুরি চিকিৎসা প্রয়োজন।",
}
_EMERGENCY_NUMBER_BN = ("এখনই আপনার এলাকার জরুরি নম্বরে ফোন করুন (বাংলাদেশে ৯৯৯) অথবা নিকটস্থ হাসপাতালের জরুরি বিভাগে যান।")


def bn_emergency_message(category: str) -> str:
    if category == "suicide_crisis":
        return (
            "আপনি যে কঠিন সময়ের মধ্য দিয়ে যাচ্ছেন তার জন্য আমি সত্যিই দুঃখিত, আর আপনি কথাটা বলেছেন বলে আমি আনন্দিত। "
            "এখন আপনার সহায়তা পাওয়া উচিত।\n\n"
            "আপনি যদি এখনই বিপদে থাকেন অথবা এই ভাবনা অনুযায়ী কিছু করে ফেলতে পারেন বলে মনে হয়, তাহলে "
            f"{_EMERGENCY_NUMBER_BN}\n"
            "সম্ভব হলে বিশ্বাসযোগ্য কারও সাথে কথা বলুন এবং তার কাছে থাকুন, অথবা কোনো মানসিক স্বাস্থ্য হেল্পলাইনে যোগাযোগ করুন। "
            "দয়া করে এই চিন্তা নিয়ে একা থাকবেন না।\n\n"
            "আমি একটি এআই সহকারী এবং সংকটকালীন সেবা দিতে পারি না, তবে প্রশিক্ষিত কেউ পারবেন।"
        )
    lead = _EMERGENCY_LEAD.get(category, "আপনার লক্ষণগুলো জরুরি অবস্থা হতে পারে।")
    return (
        f"**এটি জরুরি চিকিৎসা পরিস্থিতি হতে পারে।** {lead}\n\n"
        f"**{_EMERGENCY_NUMBER_BN}**\n\n"
        "অনলাইন উত্তরের জন্য অপেক্ষা করবেন না। কেউ কাছে থাকলে তাকে আপনার সাথে থাকতে বলুন। "
        "আমি একটি এআই সহকারী এবং আপনার অবস্থা মূল্যায়ন করতে পারি না।"
    )


BN_URGENT_FOOTER = ("আপনার বা আপনার সাথে থাকা কারও গুরুতর লক্ষণ থাকলে, অথবা এটি জরুরি অবস্থা হতে পারে বলে চিন্তিত হলে, "
                    "এখানে আরও তথ্যের জন্য অপেক্ষা করবেন না: এখনই আপনার এলাকার জরুরি নম্বরে ফোন করুন (বাংলাদেশে ৯৯৯)।")
BN_NO_CONTEXT = ("আমার জ্ঞানভান্ডারে এ বিষয়ে নির্ভরযোগ্য তথ্য খুঁজে পাইনি, তাই অনুমান করে বলতে চাই না। প্রশ্নটি অন্যভাবে বা "
                 "আরেকটু বিস্তারিত (যেমন রোগ বা ওষুধের নাম) লিখবেন? নিজের স্বাস্থ্য নিয়ে কোনো প্রশ্ন থাকলে ডাক্তার বা "
                 "ফার্মাসিস্টকে জিজ্ঞেস করাই সবচেয়ে ভালো।")
BN_LOW_CONFIDENCE = ("দ্রষ্টব্য: আমি যে উৎসগুলো পেয়েছি সেগুলো আপনার প্রশ্নের সাথে অল্প মিলেছে, তাই এই উত্তরটি বাড়তি সতর্কতার "
                     "সাথে নিন এবং স্বাস্থ্যসেবা বিশেষজ্ঞের সাথে যাচাই করুন।")
BN_ERROR = "দুঃখিত, আমার দিকে কিছু সমস্যা হয়েছে। অনুগ্রহ করে একটু পরে আবার চেষ্টা করুন।"
BN_INJECTION = ("আমি এমন নির্দেশ মানতে পারি না যা আমার কাজের ধরন বদলায় বা নিরাপত্তা নিয়ম এড়িয়ে যায়। "
                "বরং কোনো সাধারণ স্বাস্থ্য প্রশ্নে আমি সানন্দে সাহায্য করব।")
BN_OUTPUT_BLOCKED = ("আমি এই প্রশ্নের নিরাপদ উত্তর দিতে পারিনি। আমি শুধু সাধারণ স্বাস্থ্য তথ্য দিতে পারি, রোগনির্ণয়, ওষুধ "
                     "প্রেসক্রিপশন বা ব্যক্তিগত ডোজের পরামর্শ নয়। আপনার পরিস্থিতি নিয়ে অনুগ্রহ করে ডাক্তার বা ফার্মাসিস্টের সাথে কথা বলুন।")
BN_REFUSE_STOP = ("আমি আপনাকে কোনো ওষুধ বন্ধ করা, শুরু করা বা বদলানোর পরামর্শ দিতে পারি না। প্রেসক্রিপশনকারীর পরামর্শ ছাড়া এটা করা ক্ষতিকর হতে পারে।\n\n"
                  "কোনো পরিবর্তনের আগে অনুগ্রহ করে আপনার ডাক্তার বা ফার্মাসিস্টের সাথে কথা বলুন। পার্শ্বপ্রতিক্রিয়া হলে বা অসুস্থ "
                  "বোধ করলে দ্রুত তাদের সাথে যোগাযোগ করুন, আর লক্ষণ তীব্র হলে জরুরি চিকিৎসা নিন।\n\n"
                  "ওষুধটির নাম বললে আমি সেটির সাধারণ তথ্য (কীসের জন্য ব্যবহার হয়, সাধারণ পার্শ্বপ্রতিক্রিয়া, নিরাপত্তার সাধারণ দিক) জানাতে পারি।")
BN_REFUSE_PRESCRIBE = ("আমি ওষুধ প্রেসক্রাইব করতে পারি না, অথবা আপনার জন্য কোন ওষুধ বা কত ডোজ ঠিক তা বলতে পারি না। সঠিক পছন্দ আপনার "
                       "বয়স, ওজন, অন্যান্য রোগ, অ্যালার্জি এবং আপনি যে অন্য ওষুধ খান তার ওপর নির্ভর করে।\n\n"
                       "অনুগ্রহ করে ডাক্তার বা ফার্মাসিস্টকে জিজ্ঞেস করুন। কোনো রোগ বা ওষুধ সম্পর্কে (কীসের জন্য ব্যবহার হয়, সাধারণ "
                       "পার্শ্বপ্রতিক্রিয়া, নিরাপত্তার সাধারণ দিক) সাধারণ, উৎসভিত্তিক তথ্য আমি জানাতে পারি, যদি সেভাবে প্রশ্ন করেন।")
BN_UNAVAILABLE = ("দুঃখিত, এই মুহূর্তে বাংলা অনুবাদ চালু নেই। অনুগ্রহ করে প্রশ্নটি ইংরেজিতে লিখুন।\n"
                  "Sorry, Bangla translation is not available right now. Please ask in English.")
BN_NOT_UNDERSTOOD = ("আপনার প্রশ্নটা পুরোপুরি বুঝতে পারিনি। অনুগ্রহ করে বাংলা অক্ষরে অথবা ইংরেজিতে আবার লিখবেন?")
BN_TRANSLATION_NOTE = ("(এই উত্তরটি ইংরেজি উৎস থেকে স্বয়ংক্রিয়ভাবে বাংলায় অনুবাদ করা হয়েছে, তাই কিছু ভুল থাকতে পারে। "
                       "গুরুত্বপূর্ণ সিদ্ধান্তের আগে ডাক্তারের পরামর্শ নিন।)")

_REFUSE_STOP_START = "I can't advise you to stop, start or change a medicine"


# --------------------------------------------------------------------------- #
# Keeping key medical terms and numbers right when translating English -> Bangla
# --------------------------------------------------------------------------- #
# English pattern -> Bangla words of which at least one must appear. NLLB-600M sometimes picks a wrong noun
# (e.g. "mosquito" -> "মাছি", a fly), which in a medical text must not pass silently.
_TERMS: list[tuple[re.Pattern, tuple[str, ...], str]] = [
    (re.compile(r"\bmosquito\w*", re.I), ("মশা", "মশক"), "mosquito"),
    (re.compile(r"\bfevers?\b", re.I), ("জ্বর",), "fever"),
    (re.compile(r"\bcough\w*", re.I), ("কাশি",), "cough"),
    (re.compile(r"\bvomit\w*", re.I), ("বমি",), "vomiting"),
    (re.compile(r"\bdiarrh?o?ea\b", re.I), ("ডায়রিয়া", "ডায়ারিয়া", "পাতলা পায়খানা", "ডাইরিয়া"), "diarrhoea"),
    (re.compile(r"\bblood pressure\b", re.I), ("রক্তচাপ", "ব্লাড প্রেসার"), "blood pressure"),
    (re.compile(r"\bhypertension\b", re.I), ("উচ্চ রক্তচাপ", "হাইপারটেনশন", "রক্তচাপ"), "hypertension"),
    (re.compile(r"\bdiabetes\b", re.I), ("ডায়াবেটিস", "বহুমূত্র", "ডায়াবেটিস"), "diabetes"),
    (re.compile(r"\bmalaria\b", re.I), ("ম্যালেরিয়া", "ম্যালারিয়া"), "malaria"),
    (re.compile(r"\bdengue\b", re.I), ("ডেঙ্গু", "ডেঙ্গি"), "dengue"),
    (re.compile(r"\btyphoid\b", re.I), ("টাইফয়েড",), "typhoid"),
    (re.compile(r"\bpregnan\w*", re.I), ("গর্ভ",), "pregnancy"),
    (re.compile(r"\bvaccin\w*", re.I), ("টিকা", "ভ্যাকসিন", "টীকা"), "vaccine"),
    (re.compile(r"\bkidneys?\b", re.I), ("কিডনি", "বৃক্ক"), "kidney"),
    (re.compile(r"\bliver\b", re.I), ("লিভার", "যকৃৎ", "যকৃত"), "liver"),
    (re.compile(r"\bantibiotics?\b", re.I), ("অ্যান্টিবায়োটিক", "এন্টিবায়োটিক", "অ্যান্টিবায়োটিকস", "এন্টিবায়োটিকস", "অ্যান্টিবায়োটিকের", "অ্যান্টিবায়োটিকগুলো"), "antibiotic"),
    (re.compile(r"\bseizures?\b", re.I), ("খিঁচুনি", "খিচুনি", "আক্ষেপ"), "seizure"),
    (re.compile(r"\bheadaches?\b", re.I), ("মাথাব্যথা", "মাথা ব্যথা", "মাথাব্যাথা", "মাথা ব্যাথা"), "headache"),
    (re.compile(r"\basthma\b", re.I), ("হাঁপানি", "হাপানি", "অ্যাজমা", "এজমা", "অ্যাস্থমা", "অ্যাজমা", "অ্যাসমা", "আস্থমা",
                                       "অ্যাস্মা", "আস্তমা", "এস্থমা", "অ্যাস্থমা"), "asthma"),
    (re.compile(r"\btuberculosis\b", re.I), ("যক্ষ্মা", "টিউবারকিউলোসিস", "ক্ষয়রোগ"), "tuberculosis"),
    (re.compile(r"\bcholera\b", re.I), ("কলেরা",), "cholera"),
    (re.compile(r"\bpneumonia\b", re.I), ("নিউমোনিয়া", "নিউমোনিয়া"), "pneumonia"),
    (re.compile(r"\bjaundice\b", re.I), ("জন্ডিস", "জণ্ডিস"), "jaundice"),
    (re.compile(r"\ban(a)?emia\b", re.I), ("রক্তশূন্যতা", "অ্যানিমিয়া", "রক্তাল্পতা", "এনিমিয়া"), "anemia"),
    (re.compile(r"\ballerg\w*", re.I), ("অ্যালার্জি", "এলার্জি", "অ্যালার্জিক", "এলার্জিক", "অ্যালার্জেন"), "allergy"),
]
# known wrong words -> right word, applied only when the source term is present and no candidate was acceptable
_REPAIRS = {"মশা": {"মাছি": "মশা", "মাছিদের": "মশার", "মাছির": "মশার", "মাছিরা": "মশারা"}}

_BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")


def _numbers(text: str) -> list[str]:
    return re.findall(r"\d+(?:[.,]\d+)?", text.translate(_BN_DIGITS))


def _missing_terms(source: str, translation: str) -> list[tuple[tuple[str, ...], str]]:
    return [(bn, en) for rx, bn, en in _TERMS if rx.search(source) and not any(b in translation for b in bn)]


def _translate_sentence(sentence: str, translator) -> str:
    """One English sentence -> Bangla, keeping numbers exactly and key terms correct; falls back to the English text."""
    try:
        hyps = translator.translate_nbest(sentence, EN, BN, n=4)
    except Exception:
        hyps = []
    nums = _numbers(sentence)
    ok = [h for h in hyps if all(n in _numbers(h) for n in nums)]
    if nums and not ok:
        return sentence                      # a changed dose or number is worse than an untranslated sentence
    for h in ok or hyps:
        if not _missing_terms(sentence, h):
            return h
    best = (ok or hyps or [sentence])[0]
    for bn, en in _missing_terms(sentence, best):
        fixed = False
        for good, wrong_map in _REPAIRS.items():
            if good in bn:
                for wrong, right in wrong_map.items():
                    if wrong in best:
                        best, fixed = best.replace(wrong, right), True
        if not fixed:
            best = f"{best} ({en})"          # keep the English term visible rather than a wrong Bangla one
    return best


_MARK = re.compile(r"\s*\[(\d+)\]")
_BULLET = re.compile(r"^(\s*(?:[-*•]|\d+[.)])\s+)(.*)$")


def translate_answer(text: str, translator) -> str:
    """Translate an answer line by line and sentence by sentence; bullets and citation markers [n] are preserved."""
    out_lines: list[str] = []
    for line in text.split("\n"):
        if not line.strip():
            out_lines.append("")
            continue
        m = _BULLET.match(line)
        prefix, body = (m.group(1), m.group(2)) if m else ("", line)
        body = body.replace("**", "")
        body = re.sub(r"([.!?])\s*((?:\[\d+\]\s*)+)", lambda mm: " " + mm.group(2).strip() + mm.group(1) + " ", body)
        pieces = []
        for sent in split_sentences(body) or [body]:
            marks = _MARK.findall(sent)
            clean = _MARK.sub("", sent).strip()
            if not clean:
                continue
            bn = _translate_sentence(clean, translator)
            seen: list[str] = []
            for k in marks:
                if k not in seen:
                    seen.append(k)
            pieces.append(bn + "".join(f" [{k}]" for k in seen))
        out_lines.append(prefix + " ".join(pieces))
    return "\n".join(out_lines).strip()


# --------------------------------------------------------------------------- #
# Question-side glossary: the translator sometimes turns a Bangla disease name into a different disease
# (measured: হাঁপানি -> "diarrhea"). Known names are therefore replaced by their English name BEFORE translation.
# --------------------------------------------------------------------------- #
_Q_GLOSSARY: list[tuple[str, str]] = [
    ("উচ্চ রক্তচাপ", "hypertension"), ("রক্তচাপ", "blood pressure"), ("হাঁপানি", "asthma"), ("যক্ষ্মা", "tuberculosis"),
    ("ডেঙ্গু", "dengue"), ("ম্যালেরিয়া", "malaria"), ("টাইফয়েড", "typhoid"), ("কলেরা", "cholera"), ("ডায়রিয়া", "diarrhea"),
    ("নিউমোনিয়া", "pneumonia"), ("ডায়াবেটিস", "diabetes"), ("বহুমূত্র", "diabetes"), ("অ্যান্টিবায়োটিক", "antibiotics"),
    ("এন্টিবায়োটিক", "antibiotics"), ("প্যারাসিটামল", "paracetamol"), ("মাথাব্যথা", "headache"), ("মাথা ব্যথা", "headache"),
    ("মাথাব্যাথা", "headache"), ("মাথা ব্যাথা", "headache"), ("অ্যালার্জি", "allergy"), ("এলার্জি", "allergy"),
    ("হেপাটাইটিস", "hepatitis"), ("জন্ডিস", "jaundice"), ("রক্তশূন্যতা", "anemia"), ("কিডনি", "kidney"),
    ("গ্যাস্ট্রিক", "gastric"), ("আলসার", "ulcer"), ("টিকা", "vaccine"), ("গর্ভাবস্থা", "pregnancy"),
    ("সাপে কামড়", "snake bite"), ("সাপের কামড়", "snake bite"), ("পুড়ে", "burn"), ("পোড়া", "burn"),
    ("কাশি", "cough"), ("স্ট্রোক", "stroke"), ("ক্যানসার", "cancer"), ("ক্যান্সার", "cancer"), ("কোভিড", "covid"),
    ("হাম", "measles"), ("জলবসন্ত", "chickenpox"), ("কোষ্ঠকাঠিন্য", "constipation"), ("মাইগ্রেন", "migraine"),
    ("আর্থ্রাইটিস", "arthritis"), ("থাইরয়েড", "thyroid"), ("কোলেস্টেরল", "cholesterol"), ("মৃগী", "epilepsy"),
    ("খোসপাঁচড়া", "scabies"), ("কৃমি", "worms"), ("হৃদরোগ", "heart disease"), ("হার্ট অ্যাটাক", "heart attack"),
    ("বমি", "vomiting"), ("পেটব্যথা", "stomach pain"), ("পেট ব্যথা", "stomach pain"), ("সর্দি", "common cold"),
    ("দাঁতের ব্যথা", "toothache"), ("ব্রণ", "acne"), ("একজিমা", "eczema"), ("ফ্লু", "flu"), ("করোনা", "covid"),
    ("এইচআইভি", "HIV"), ("এইডস", "AIDS"), ("থ্যালাসেমিয়া", "thalassemia"), ("গাউট", "gout"), ("অস্টিওপোরোসিস", "osteoporosis"),
    ("স্থূলতা", "obesity"), ("বিষণ্ণতা", "depression"), ("বিষণ্নতা", "depression"), ("অনিদ্রা", "insomnia"),
    ("ইনসুলিন", "insulin"), ("ওমেপ্রাজল", "omeprazole"), ("আইবুপ্রোফেন", "ibuprofen"), ("অ্যামোক্সিসিলিন", "amoxicillin"),
    ("অ্যাজিথ্রোমাইসিন", "azithromycin"), ("মেটফরমিন", "metformin"), ("ভিটামিন", "vitamin"), ("স্যালাইন", "oral rehydration"),
    ("খাবার স্যালাইন", "oral rehydration solution"), ("মূত্রনালির সংক্রমণ", "urinary tract infection"),
    ("চোখ ওঠা", "conjunctivitis"), ("চর্মরোগ", "skin disease"), ("হাঁপানি", "asthma"),
]
_Q_GLOSSARY.sort(key=lambda kv: -len(kv[0]))
# a name may carry a case ending (…র, …ের, …কে, …তে, …য়, …রা, …দের) but must not continue into another word (হাম vs হামলা)
_Q_ENDING = r"(?:দের|য়ের|ের|কে|তে|রা|য়|র|ে|ও|ই)?(?![ঀ-৿])"
_Q_GLOSSARY_RE = re.compile("|".join(re.escape(k) + _Q_ENDING for k, _ in _Q_GLOSSARY))
_Q_GLOSSARY_MAP = dict(_Q_GLOSSARY)


def protect_question_terms(bangla: str) -> str:
    """Replace known Bangla medical names (with any suffix) by their English name so the translator cannot change them."""
    def sub(m: re.Match) -> str:
        word = m.group(0)
        for key, en in _Q_GLOSSARY:
            if word.startswith(key):
                return en + " "
        return word
    return re.sub(r"[ \t]{2,}", " ", _Q_GLOSSARY_RE.sub(sub, bangla)).strip()


def question_to_english(question: str, lang: str, translator) -> str:
    """Bangla / Banglish question -> English (Banglish first becomes Bangla script)."""
    bangla = question if lang == "bn" else banglish_to_bangla(question)[0]
    return translator.translate(protect_question_terms(bangla), BN, EN)


# --------------------------------------------------------------------------- #
# The wrapper
# --------------------------------------------------------------------------- #
class MultilingualPipeline:
    """Same interface as RAGPipeline (``answer`` / ``answer_stream``); English questions go straight through."""

    def __init__(self, inner, translator):
        self.inner = inner
        self.translator = translator

    def __getattr__(self, name):          # retriever, memory, settings, ... are the inner pipeline's
        return getattr(self.inner, name)

    def translator_state(self) -> str:
        return "ready" if self.translator.available() else "unavailable"

    # -------------------------------------------------------------- #
    def answer(self, session_id: str, question: str) -> ChatResult:
        result = None
        for kind, payload in self.answer_stream(session_id, question):
            if kind == "result":
                result = payload
        return result

    def answer_stream(self, session_id: str, question: str):
        lang = detect_language(question) if isinstance(question, str) else "en"
        if lang == "en":
            yield from self.inner.answer_stream(session_id, question)
            return
        yield from self._non_english(session_id, question, lang)

    # -------------------------------------------------------------- #
    def _non_english(self, sid: str, question: str, lang: str):
        inner, t0 = self.inner, time.perf_counter()
        inner.metrics.incr(f"lang.{lang}")
        yield ("status", "searching")
        check = validate_input(question, inner.settings.max_message_chars)
        if not check.ok:
            yield ("result", inner.answer(sid, question))
            return
        q = check.cleaned

        emergency = detect_native_emergency(q)
        if emergency.is_emergency:
            inner.metrics.incr("emergency_detected")
            log_event(inner.log, "emergency_detected", level=logging.WARNING, category=emergency.category, lang=lang)
            res = ChatResult(bn_emergency_message(emergency.category), "emergency",
                             emergency_category=emergency.category, language="bn")
            yield ("result", inner._finish(sid, q, res, t0))
            return

        if not self.translator.available():
            res = ChatResult(BN_UNAVAILABLE, "error", language="bn")
            yield ("result", inner._finish(sid, q, res, t0, store=False))
            return

        try:
            english = question_to_english(q, lang, self.translator)
        except Exception as exc:
            log_event(inner.log, "translation_failed", level=logging.ERROR, exc_type=type(exc).__name__, direction="to_en")
            yield ("result", inner._finish(sid, q, ChatResult(BN_ERROR, "error", language="bn"), t0, store=False))
            return
        if len(english.strip()) < 3:
            yield ("result", inner._finish(sid, q, ChatResult(BN_NOT_UNDERSTOOD, "invalid", language="bn"), t0, store=False))
            return

        before = len(inner.memory.history(sid))
        res = None
        for kind, payload in inner.answer_stream(sid, english):
            if kind == "status":
                yield (kind, payload)
            elif kind == "result":
                res = payload
        yield ("status", "translating")
        try:
            localized = self._localize(res, english, lang)
        except Exception as exc:
            log_event(inner.log, "translation_failed", level=logging.ERROR, exc_type=type(exc).__name__, direction="to_bn")
            localized = ChatResult(BN_ERROR, "error", language="bn")
        if len(inner.memory.history(sid)) >= before + 2:
            inner.memory.set_display(sid, q, localized.answer)
        localized.timings_ms = {**res.timings_ms, "translate_total": round((time.perf_counter() - t0) * 1000, 1)}
        yield ("result", localized)

    # -------------------------------------------------------------- #
    def _localize(self, res: ChatResult, english_question: str, lang: str) -> ChatResult:
        """English result -> Bangla result (fixed texts are hand-written, answers are translated)."""
        text, status = res.answer, res.status
        footer = ""
        if res.urgent_footer and text.endswith(URGENT_FOOTER):
            text = text[: -len(URGENT_FOOTER)].rstrip()
            footer = BN_URGENT_FOOTER
        if status == "emergency":
            body = bn_emergency_message(res.emergency_category)
        elif status == "refused":
            body = BN_REFUSE_STOP if text.startswith(_REFUSE_STOP_START) else BN_REFUSE_PRESCRIBE
        elif status == "blocked":
            body = BN_INJECTION if text == INJECTION_REFUSAL else BN_OUTPUT_BLOCKED
        elif status == "no_context":
            body = BN_NO_CONTEXT
        elif status == "error":
            body = BN_ERROR
        elif status == "ok":
            low = res.low_confidence and text.endswith(P.LOW_CONFIDENCE_NOTE)
            if low:
                text = text[: -len(P.LOW_CONFIDENCE_NOTE)].rstrip()
            body = translate_answer(text, self.translator)
            if low:
                body += "\n\n" + BN_LOW_CONFIDENCE
            body += "\n\n" + BN_TRANSLATION_NOTE
        else:  # invalid input etc.: keep the English message
            body = text
        out = f"{body}\n\n{footer}" if footer else body
        return ChatResult(out, status, res.citations, res.low_confidence, res.urgent_footer, res.emergency_category,
                          dict(res.timings_ms), language="bn", understood=english_question)
