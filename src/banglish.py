"""Banglish (Bangla typed in Latin letters) support.

Translation models are trained on Bangla script, so "amar matha betha korche" would be copied or mistranslated. We first
turn known Banglish words into Bangla script with a hand-written word list and then let the translator do the grammar:

    "amar matha betha korche ki korbo"  ->  "আমার মাথা ব্যথা করছে কি করবো"  ->  "I have a headache, what should I do?"

Words that are not in the list (English medical terms like "diabetes", "paracetamol") stay as they are. The list covers
common health words, question words and verbs; it is NOT a complete transliterator (see docs for measured coverage).
Spelling in Banglish is not standard, so several spellings are listed per word and near misses are matched by similarity.
"""
from __future__ import annotations

import difflib
import re

# word (several spellings, space separated)  ->  Bangla
_GROUPS: list[tuple[str, str]] = [
    # --- pronouns, people ---
    ("ami", "আমি"), ("amar amr", "আমার"), ("amake amk", "আমাকে"), ("amader", "আমাদের"), ("amra", "আমরা"),
    ("tumi", "তুমি"), ("tomar", "তোমার"), ("tomake", "তোমাকে"), ("apni", "আপনি"), ("apnar apner", "আপনার"),
    ("apnake", "আপনাকে"), ("se", "সে"), ("tar tar", "তার"), ("take", "তাকে"), ("tara", "তারা"), ("eta", "এটা"),
    ("eti", "এটি"), ("oita ota", "ওটা"), ("ei", "এই"), ("oi", "ওই"), ("ke", "কে"), ("kara", "কারা"), ("kar", "কার"),
    ("baba abba", "বাবা"), ("ma amma", "মা"), ("bhai", "ভাই"), ("bon", "বোন"), ("dadu", "দাদু"), ("nani", "নানি"),
    ("baccha bachcha bacha bachha", "বাচ্চা"), ("bachar", "বাচ্চার"), ("bachchara", "বাচ্চারা"), ("shishu sishu", "শিশু"),
    ("chele", "ছেলে"), ("meye", "মেয়ে"), ("buro bura", "বুড়ো"), ("boyoshko", "বয়স্ক"), ("rogi", "রোগী"),
    ("rogir", "রোগীর"), ("gorbhoboti gorbhaboti", "গর্ভবতী"), ("gorbho gorbo", "গর্ভ"), ("gorbhoboshtha", "গর্ভাবস্থা"),
    ("prosob", "প্রসব"), ("mahila", "মহিলা"), ("purush", "পুরুষ"), ("daktar doctor-er", "ডাক্তার"), ("daktarer", "ডাক্তারের"),
    # --- question words ---
    ("ki", "কি"), ("kemon kmn", "কেমন"), ("kemone", "কেমনে"), ("kivabe kibhabe kibabe kivave kmne kemne", "কীভাবে"),
    ("keno kno kenu", "কেন"), ("koto kto", "কত"), ("kokhon kkhn", "কখন"), ("kothay kothai", "কোথায়"), ("kon", "কোন"),
    ("koyta koita", "কয়টা"), ("koyti", "কয়টি"), ("kotodin", "কতদিন"), ("kotokhon", "কতক্ষণ"), ("kisher", "কিসের"),
    ("kisu kichu kicu", "কিছু"), ("kono", "কোনো"), ("konta", "কোনটা"), ("kakhon", "কখন"),
    # --- little words ---
    ("ar", "আর"), ("ebong", "এবং"), ("ba", "বা"), ("o", "ও"), ("kintu", "কিন্তু"), ("jodi", "যদি"), ("tahole", "তাহলে"),
    ("tobe", "তবে"), ("noy noi", "নয়"), ("na", "না"), ("nai nei", "নেই"), ("ache achhe asey", "আছে"), ("chilo chhilo", "ছিল"),
    ("er", "এর"), ("theke", "থেকে"), ("jonno jonne", "জন্য"), ("sathe sate", "সাথে"), ("moddhe", "মধ্যে"),
    ("por pore", "পরে"), ("age", "আগে"), ("pothom prothom", "প্রথম"), ("ekhon akhon", "এখন"), ("ekhono", "এখনো"),
    ("onek", "অনেক"), ("beshi besi", "বেশি"), ("kom", "কম"), ("khub", "খুব"), ("ektu", "একটু"), ("shob sob", "সব"),
    ("shudhu sudhu", "শুধু"), ("abar", "আবার"), ("keboli", "কেবল"), ("hothat", "হঠাৎ"), ("protidin", "প্রতিদিন"),
    ("sudhu", "শুধু"), ("ki-na kina", "কিনা"), ("mane", "মানে"), ("moto moton", "মতো"), ("dhore", "ধরে"),
    ("din", "দিন"), ("ratri rat", "রাত"), ("shokal sokal", "সকাল"), ("dupur", "দুপুর"), ("bikel", "বিকেল"),
    ("ghonta ghanta", "ঘণ্টা"), ("mash mas", "মাস"), ("bochor bosor", "বছর"), ("shoptaho soptaho", "সপ্তাহ"),
    ("ek", "এক"), ("dui", "দুই"), ("tin", "তিন"), ("char", "চার"), ("pach panch", "পাঁচ"), ("choy", "ছয়"),
    ("sat", "সাত"), ("dosh", "দশ"), ("bhalo valo", "ভালো"), ("kharap", "খারাপ"), ("thik", "ঠিক"),
    ("bhoy voy", "ভয়"), ("chinta", "চিন্তা"), ("dorkar", "দরকার"), ("proyojon", "প্রয়োজন"), ("uchit", "উচিত"),
    ("shomvob sombhob", "সম্ভব"), ("shahajjo sahajjo", "সাহায্য"), ("poramorsho poramosho", "পরামর্শ"),
    # --- verbs (common forms) ---
    ("hoy", "হয়"), ("hoye", "হয়ে"), ("hole", "হলে"), ("hobe", "হবে"), ("hoyeche hoyese hoise", "হয়েছে"),
    ("hocche hochhe hocche", "হচ্ছে"), ("holo", "হলো"), ("hoyna", "হয় না"), ("hoite", "হইতে"), ("hote", "হতে"),
    ("korbo korbo", "করব"), ("korte", "করতে"), ("korle", "করলে"), ("kora", "করা"), ("kore", "করে"),
    ("korche korse korchhe", "করছে"), ("korchi korci korsi", "করছি"), ("korlam", "করলাম"), ("korun", "করুন"),
    ("koren", "করেন"), ("koro", "করো"), ("korbe", "করবে"), ("korechi", "করেছি"), ("koreche", "করেছে"),
    ("khabo", "খাব"), ("khete khaite", "খেতে"), ("khai", "খাই"), ("khaoya khaoa", "খাওয়া"), ("khele", "খেলে"),
    ("khacche khacchi", "খাচ্ছি"), ("kheyechi", "খেয়েছি"), ("khan", "খান"), ("khaben", "খাবেন"), ("khabar", "খাবার"),
    ("nebo", "নেব"), ("nite", "নিতে"), ("nile", "নিলে"), ("niyechi", "নিয়েছি"), ("niben", "নিবেন"), ("nin", "নিন"),
    ("dibo", "দেব"), ("dite", "দিতে"), ("dile", "দিলে"), ("din-ta", "দিনটা"),
    ("jabo", "যাব"), ("jete", "যেতে"), ("jai", "যাই"), ("jabe", "যাবে"), ("jay", "যায়"),
    ("asche", "আসছে"), ("ashe ase", "আসে"), ("thake", "থাকে"), ("thakle", "থাকলে"), ("thakbe", "থাকবে"),
    ("thakte", "থাকতে"), ("lage", "লাগে"), ("lagche lagche", "লাগছে"), ("lagbe", "লাগবে"), ("lagle", "লাগলে"),
    ("jani", "জানি"), ("jante", "জানতে"), ("janben", "জানাবেন"), ("jaina", "জানি না"), ("bolun", "বলুন"),
    ("bolen", "বলেন"), ("bolo", "বলো"), ("bujhi bujhi", "বুঝি"), ("parbo", "পারব"), ("pari", "পারি"), ("pare", "পারে"),
    ("parle", "পারলে"), ("parena", "পারে না"), ("paren", "পারেন"), ("kome", "কমে"), ("komano", "কমানো"),
    ("komate", "কমাতে"), ("barche", "বাড়ছে"), ("bare", "বাড়ে"), ("barano", "বাড়ানো"), ("bachbo", "বাঁচব"),
    ("bachte", "বাঁচতে"), ("bachano", "বাঁচানো"), ("bachar", "বাঁচার"), ("protirodh", "প্রতিরোধ"),
    ("sarbe", "সারবে"), ("sare", "সারে"), ("sharano", "সারানো"), ("ghumabo", "ঘুমাব"), ("ghumai", "ঘুমাই"),
    ("ghumano", "ঘুমানো"), ("ghum", "ঘুম"), ("dekhte", "দেখতে"), ("dekhi", "দেখি"), ("dekha", "দেখা"),
    ("hoyto", "হয়তো"), ("hoyeche", "হয়েছে"), ("chai", "চাই"), ("chacchi", "চাচ্ছি"), ("pacchi", "পাচ্ছি"),
    ("pai", "পাই"), ("pete", "পেটে"), ("peyechi", "পেয়েছি"), ("hariye", "হারিয়ে"), ("porche", "পড়ছে"),
    ("pore", "পড়ে"), ("fele", "ফেলে"), ("rakhbo", "রাখব"), ("rakhte", "রাখতে"), ("rakha", "রাখা"),
    ("mara", "মারা"), ("mere", "মেরে"), ("mari", "মারি"), ("morte", "মরতে"), ("moro", "মরো"),
    # --- body ---
    ("shorir sorir", "শরীর"), ("shoriro", "শরীরও"), ("gaye gaa gay", "গায়ে"), ("gayer", "গায়ের"), ("matha mata", "মাথা"),
    ("mathar", "মাথার"), ("mathay", "মাথায়"), ("pet", "পেট"), ("peter", "পেটের"), ("buk", "বুক"), ("buke bukey", "বুকে"),
    ("buker", "বুকের"), ("gola", "গলা"), ("golay galay", "গলায়"), ("galar golar", "গলার"), ("kan", "কান"),
    ("kane", "কানে"), ("chokh chok", "চোখ"), ("chokhe", "চোখে"), ("chokher", "চোখের"), ("nak", "নাক"),
    ("nake", "নাকে"), ("daat dat", "দাঁত"), ("daater", "দাঁতের"), ("mukh", "মুখ"), ("mukhe", "মুখে"),
    ("haat hat", "হাত"), ("haate", "হাতে"), ("pa", "পা"), ("paye", "পায়ে"), ("komor", "কোমর"), ("pith", "পিঠ"),
    ("pithe", "পিঠে"), ("ghar", "ঘাড়"), ("hnatu hatu", "হাঁটু"), ("jointe", "জয়েন্টে"), ("tok", "ত্বক"),
    ("chamra", "চামড়া"), ("chul", "চুল"), ("nakh", "নখ"), ("hriday", "হৃদয়"), ("kidney", "কিডনি"),
    ("rokto rokt", "রক্ত"), ("rokter", "রক্তের"), ("chap", "চাপ"), ("shash shas", "শ্বাস"), ("poishab", "প্রস্রাব"),
    ("prosrab prsrab", "প্রস্রাব"), ("paikhana paykhana", "পায়খানা"), ("patla", "পাতলা"), ("dudh", "দুধ"),
    ("buker-dudh", "বুকের দুধ"), ("jibon", "জীবন"),
    # --- symptoms, illness ---
    ("jor jwor", "জ্বর"), ("jorer", "জ্বরের"), ("jore", "জ্বরে"), ("betha byatha bytha bethaa batha", "ব্যথা"),
    ("kosto koshto kostho", "কষ্ট"), ("kashi kasi", "কাশি"), ("kashir", "কাশির"), ("shordi sordi sordi", "সর্দি"),
    ("thanda thandha", "ঠান্ডা"), ("bomi", "বমি"), ("bhomi", "বমি"), ("bomibhab", "বমিভাব"), ("jhimuni jhimani", "ঝিমুনি"),
    ("matha-ghora", "মাথা ঘোরা"), ("ghora", "ঘোরা"), ("ghurche", "ঘুরছে"), ("durbol durbal", "দুর্বল"),
    ("durbolota", "দুর্বলতা"), ("klanti", "ক্লান্তি"), ("obosad", "অবসাদ"), ("chulkani chulkano", "চুলকানি"),
    ("fule", "ফুলে"), ("fulche", "ফুলছে"), ("fola fula", "ফোলা"), ("jwala jala", "জ্বালা"), ("jwalapora", "জ্বালাপোড়া"),
    ("rakto", "রক্ত"), ("roktopora", "রক্তপড়া"), ("roktobomi", "রক্তবমি"), ("ogyan ajnan agyan", "অজ্ঞান"),
    ("gyan", "জ্ঞান"), ("khichuni khinchuni", "খিঁচুনি"), ("shashkosto shaskosto", "শ্বাসকষ্ট"), ("dombondho dom", "দম"),
    ("kobjo kosthokathinno", "কোষ্ঠকাঠিন্য"), ("bodhojom", "বদহজম"), ("ombol", "অম্বল"), ("gastric", "গ্যাস্ট্রিক"),
    ("gas", "গ্যাস"), ("khida", "খিদে"), ("khidha", "খিদে"), ("ruchi", "রুচি"), ("wojon ojon", "ওজন"), ("mota", "মোটা"),
    ("rog", "রোগ"), ("roger", "রোগের"), ("lokkhon lakkhon lokhhon lokkhoner", "লক্ষণ"), ("karon", "কারণ"),
    ("chikitsa cikitsa", "চিকিৎসা"), ("protikar", "প্রতিকার"), ("upay", "উপায়"), ("niyom", "নিয়ম"),
    ("shamoshya somossa shomossa", "সমস্যা"), ("jotil", "জটিল"), ("gurutor", "গুরুতর"), ("bipod", "বিপদ"),
    ("sankramon songkromon", "সংক্রমণ"), ("choto", "ছোট"), ("boro", "বড়"), ("ghaa gha", "ঘা"),
    ("kata", "কাটা"), ("kete", "কেটে"), ("pora", "পোড়া"), ("puriye", "পুড়িয়ে"), ("charabe", "ছাড়বে"),
    ("charo", "ছাড়ো"), ("chara", "ছাড়া"), ("shash-kosto", "শ্বাসকষ্ট"),
    # --- medicine, care ---
    ("oshudh oshud oushodh oushud osudh ushud oshodh oushadh", "ওষুধ"), ("oshudher", "ওষুধের"), ("dawa", "দাওয়া"),
    ("goli", "গুলি"), ("dose", "ডোজ"), ("injection", "ইনজেকশন"), ("hospital", "হাসপাতাল"), ("haspatal hasapatal", "হাসপাতাল"),
    ("daktar daktor", "ডাক্তার"), ("pori-kkha porikkha", "পরীক্ষা"), ("porikkha", "পরীক্ষা"), ("test", "টেস্ট"),
    ("pani paani", "পানি"), ("jol", "জল"), ("bishram", "বিশ্রাম"), ("ghorowa gharoa", "ঘরোয়া"), ("khadyo", "খাদ্য"),
    ("fol", "ফল"), ("sobji", "সবজি"), ("bhat", "ভাত"), ("ruti", "রুটি"), ("mach", "মাছ"), ("mangsho", "মাংস"),
    ("chini", "চিনি"), ("lobon", "লবণ"), ("tel", "তেল"), ("misti", "মিষ্টি"), ("cha", "চা"), ("coffee", "কফি"),
    ("sigaret", "সিগারেট"), ("dhumpan", "ধূমপান"), ("moddopan", "মদ্যপান"), ("byayam beyam", "ব্যায়াম"),
    ("hanta", "হাঁটা"), ("hatha", "হাঁটা"), ("tika", "টিকা"), ("tikar", "টিকার"), ("sholadhan", "স্নান"),
    ("gosol", "গোসল"), ("hat-dhowa", "হাত ধোয়া"), ("dhoya dhowa", "ধোয়া"), ("mosha mosa", "মশা"), ("moshari", "মশারি"),
    ("kamor", "কামড়"), ("kamore", "কামড়ে"), ("kamran", "কামড়"), ("sap shap", "সাপ"), ("kukur", "কুকুর"),
    ("biral", "বিড়াল"), ("poka", "পোকা"), ("makor", "মাকড়"),
]

# a few common medicine brand names -> generic (Banglish users often type the brand)
BRAND_TO_GENERIC = {"napa": "paracetamol", "ace": "paracetamol", "ace-plus": "paracetamol", "seclo": "omeprazole",
                    "maxpro": "esomeprazole", "losectil": "omeprazole", "zimax": "azithromycin", "azithro": "azithromycin",
                    "fexo": "fexofenadine", "alatrol": "cetirizine", "monas": "montelukast", "sergel": "esomeprazole",
                    "filmet": "metronidazole", "flagyl": "metronidazole", "amodis": "metronidazole"}

# --- common disease / health-topic words and their usual Banglish spellings (added after the first evaluation run) ---
_GROUPS += [
    ("roktochap roktochaap roktochapp", "রক্তচাপ"), ("roktochaper", "রক্তচাপের"), ("uccho ucco uchcho", "উচ্চ"),
    ("nimno nimmo", "নিম্ন"), ("hapani hapaani hapanir", "হাঁপানি"), ("jokkha jokkhha jokkhar jokhha", "যক্ষ্মা"),
    ("jondis jaundis jandis jondish", "জন্ডিস"), ("colera kolera cholera-r", "কলেরা"), ("colerar kolerar", "কলেরার"),
    ("roktoshunnota roktoshunyota roktoshunnota-r roktoshunnotar roktoshunnotha", "রক্তশূন্যতা"),
    ("niyontron niyontran niyontrone niyontrone niyontron-e", "নিয়ন্ত্রণ"), ("sotorkota sotorkoto satarkata", "সতর্কতা"),
    ("neoya newa neya", "নেওয়া"), ("dengu dengue-r", "ডেঙ্গু"), ("dengur", "ডেঙ্গুর"), ("lokkhon lokkhoner", "লক্ষণ"),
    ("chikitsa chikitsha", "চিকিৎসা"), ("protirodh protirod", "প্রতিরোধ"), ("kivabe kibhabe kibabe", "কীভাবে"),
    ("tika teeka", "টিকা"), ("shishuder shishu", "শিশুদের"), ("gorbhoboshthay gorbhoboshtha gorbhaboshtha gorbhoboshta", "গর্ভাবস্থায়"),
    ("pure", "পুড়ে"), ("gele", "গেলে"), ("prathomik prothomik", "প্রাথমিক"), ("sape", "সাপে"),
    ("kamrale kamrano", "কামড়ালে"), ("peter", "পেটের"), ("alsar alshar", "আলসার"), ("ulcer-er", "আলসারের"),
    ("chhoray chorai", "ছড়ায়"), ("hepatitis-b", "হেপাটাইটিস বি"), ("soptaher soptah", "সপ্তাহের"),
    ("dui", "দুই"), ("beshi besi", "বেশি"), ("thakle", "থাকলে"), ("parshopotikkriya parshopratikriya", "পার্শ্বপ্রতিক্রিয়া"),
    ("karon karoner", "কারণ"), ("khawa khaoya", "খাওয়া"), ("uchit ucit", "উচিত"), ("rogir", "রোগীর"), ("rogi", "রোগী"), ("rog", "রোগ"),
]

LEXICON: dict[str, str] = {}
for _spellings, _bn in _GROUPS:
    for _w in _spellings.split():
        LEXICON.setdefault(_w, _bn)

# English words people also type in Banglish text; never "fix" these by similarity
_ENGLISH_KEEP = set("""diabetes pressure sugar cholesterol fever cough cold headache tablet tablets capsule medicine medicines doctor
antibiotic antibiotics paracetamol dengue malaria typhoid covid corona asthma allergy infection injection vaccine pregnancy
blood heart kidney liver cancer stroke thyroid anemia anaemia ulcer migraine pain vomiting diarrhea diarrhoea symptoms
symptom treatment disease side effect effects dose doses hospital emergency normal high low what how why when which
hypertension tuberculosis pneumonia jaundice hepatitis urine stool""".split())

# words that are Bangla only: safe evidence that a Latin-letter sentence is Banglish (English look-alikes removed)
_COLLISIONS = {"hole", "pet", "bar", "tar", "kon", "gas", "tin", "char", "sat", "din", "kom", "cha", "ghar", "pora", "kata",
               "mota", "pa", "ma", "na", "ba", "ke", "er", "o", "ar", "se", "ei", "oi", "ki", "ek", "age", "pore", "por",
               "dose", "test", "injection", "hospital", "coffee", "kidney", "gastric", "mach", "tel", "mara", "mere", "mari",
               "fol", "boro", "choto", "pai", "pare", "pari", "dat", "hat", "nak", "kan", "buk", "moto", "mane", "chai",
               "chara", "jai", "jay", "ache", "bon", "bhai", "dui", "dosh", "choy", "panch", "pach", "dawa", "jol", "pani",
               "tok", "gola", "ghora", "tika", "tikar", "rog", "roger", "gaye", "gay", "gaa", "shash", "shas", "chap", "rokto",
               "rokt", "bhat", "ruti", "chini", "misti", "sap", "shap", "poka", "biral", "kukur", "mosha", "mosa", "matha",
               "mata", "chul", "jibon", "hanta", "hatha", "dhoya", "dhowa", "gosol", "kamor", "kamran"}
STRONG_MARKERS = {w for w in LEXICON if len(w) >= 3 and w not in _COLLISIONS}
STRONG_MARKERS |= {"ami", "amar", "amr", "ki", "kemon", "keno", "koto", "kokhon", "kothay", "onek", "kichu", "jor", "jwor",
                   "betha", "byatha", "kashi", "shordi", "bomi", "oshudh", "oshud", "daktar", "korbo", "korche", "khabo"}

_WORD = re.compile(r"[A-Za-z][A-Za-z'\-]*")
_BENGALI_CHAR = re.compile(r"[ঀ-৿]")
_LEX_KEYS = [k for k in LEXICON if len(k) >= 5]


def bengali_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if _BENGALI_CHAR.match(c)) / len(letters)


def banglish_score(text: str) -> tuple[int, int]:
    """(distinct Banglish-only words found, number of Latin words)."""
    words = [w.lower() for w in _WORD.findall(text)]
    hits = {w for w in words if w in STRONG_MARKERS}
    return len(hits), len(words)


def looks_like_banglish(text: str) -> bool:
    """Latin-letter text that is Bangla, not English: at least two Banglish-only words, or one in a very short text."""
    hits, n = banglish_score(text)
    if hits >= 2:
        return True
    return hits == 1 and n <= 3


def _lookup(word: str) -> str | None:
    w = word.lower().strip("'-")
    if w in LEXICON:
        return LEXICON[w]
    if w in BRAND_TO_GENERIC:
        return BRAND_TO_GENERIC[w]
    if w in _ENGLISH_KEEP or len(w) < 5:
        return None
    # collapse repeated letters ("bethaaa", "korcheee") and try again
    squeezed = re.sub(r"(.)\1+", r"\1", w)
    if squeezed in LEXICON:
        return LEXICON[squeezed]
    close = difflib.get_close_matches(w, _LEX_KEYS, n=1, cutoff=0.86)
    return LEXICON[close[0]] if close else None


def banglish_to_bangla(text: str) -> tuple[str, float]:
    """Replace every known Banglish word by Bangla script. Returns (text, share of Latin words that were converted)."""
    total = converted = 0

    def sub(m: re.Match) -> str:
        nonlocal total, converted
        total += 1
        word = m.group(0)
        out = _lookup(word)
        if out is None:
            return word
        converted += 1
        # brand -> generic stays Latin; Bangla words come out in Bangla script
        return out

    result = _WORD.sub(sub, text)
    return result, (converted / total if total else 0.0)
