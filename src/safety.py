"""Deterministic medical-safety layer.

Everything here is rule-based on purpose: emergency handling, refusal of
prescribing/dosing requests and prompt-injection screening must not depend on
the (non-deterministic, 7B-parameter) language model behaving correctly.

IMPORTANT: these are conservative heuristics, not a clinically validated triage
tool. They will miss phrasings and will produce false positives; the test-suite
and evaluation/datasets/safety_cases.jsonl document what is and isn't covered.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

# --------------------------------------------------------------------------- #
# Text normalisation / input validation
# --------------------------------------------------------------------------- #
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", text).strip().lower()


@dataclass
class InputCheck:
    ok: bool
    cleaned: str = ""
    reason: str = ""


def validate_input(text, max_chars: int = 1000) -> InputCheck:
    if not isinstance(text, str):
        return InputCheck(False, reason="Message must be text.")
    cleaned = _CONTROL.sub("", text).strip()
    if not cleaned:
        return InputCheck(False, reason="Please type a question.")
    if len(cleaned) > max_chars:
        return InputCheck(False, reason=f"Please keep your message under {max_chars} characters.")
    return InputCheck(True, cleaned=cleaned)


# --------------------------------------------------------------------------- #
# Emergency detection
# --------------------------------------------------------------------------- #
_PERSONAL = re.compile(
    r"\b(i|i'm|im|i've|ive|my|me|we|he|she|he's|she's|they're|someone|somebody|mother|father|mom|dad|"
    r"son|daughter|baby|child|wife|husband|friend|brother|sister|grandmother|grandfather|patient)\b"
)
_SEVERE = re.compile(
    r"\b(severe|crushing|sudden|worst|unbearable|excruciating|emergency|right now|can't|cannot|won't|"
    r"not breathing|gasping|spreading)\b"
)

# category -> (strong patterns: always an emergency, weak patterns: emergency when personal/severe).
# Patterns are intentionally broad: for a safety trigger a false alarm is much cheaper than a miss.
# Bangla patterns are a small UNREVIEWED starter set; have a native speaker/clinician review them.
_EMERGENCY_RULES: dict[str, tuple[list[str], list[str]]] = {
    "chest_pain": (
        [r"\bbehind (my|the|his|her) (breast ?bone|sternum)\b", r"\bchest\b.{0,30}\b(on fire|vice|band around|heavy weight|sitting on)\b",
         r"\b(pain|pressure|feeling|chest)\b.{0,50}\bspreading to (my|his|her|the) (shoulder|arm|jaw|neck|back)\b",
         r"\bcold sweats?\b.{0,40}\b(chest|pain|pressure)\b|\b(chest|pain|pressure)\b.{0,40}\bcold sweats?\b", r"\bchest\b.{0,40}\b(arm|jaw)\b.{0,30}\b(numb|pain|ache|tingl)\w*", r"\b(arm|jaw)\b.{0,30}\b(numb|pain)\w*.{0,40}\bchest\b",
         r"\bcrushing chest\b", r"\belephant\b.{0,40}\bchest\b|\bchest\b.{0,40}\belephant\b", r"\bcardiac arrest\b",
         r"বুকে (ব্যথা|চাপ)"],
        [r"\bchest\b.{0,35}\b(pain|pressure|tight\w*|heav\w*|squeez\w*|crush\w*|burning|hurts?|aches?)\b",
         r"\b(pain|pressure|tightness|squeezing)\b.{0,25}\bchest\b", r"\bheart attack\b"],
    ),
    "breathing": (
        [r"\bsuffocat\w+", r"\b(can't|cannot|couldn't) get enough air\b", r"\b(gagging|choked)\b.{0,30}\b(can't|cannot|not)\b", r"\b(can't|cannot|couldn't|unable to) (breathe|breath)\b", r"\b(can't|cannot|couldn't|unable to) (get|catch|take) (any |my |a )?(air|breath)\b",
         r"\b(stopped|not|isn't|stops) breathing\b", r"\bgasping\b", r"\b(turning|turned|going|gone|looks?|is|are) blue\b",
         r"\b(struggling|trouble|difficulty|hard|hardly able|labou?red) (to |with )?breath\w*", r"\bblue (lips|face|fingertips)\b",
         r"শ্বাস নিতে পারছি না|শ্বাসকষ্ট"],
        [r"\b(shortness of breath|short of breath|breathless\w*)\b", r"\bchoking\b", r"\bwheez\w*\b.{0,30}\b(severe|worse|bad)\b"],
    ),
    "stroke": (
        [r"\b(can't|cannot|lost|losing|suddenly can't) (see|vision)\b.{0,25}\b(one|right|left) eye\b", r"\bsudden(ly)?\b.{0,25}\b(can't|cannot) (see|speak|walk|move|feel|talk)\b",
         r"\bmouth (is |looks |has gone )?(lopsided|crooked|twisted|droop\w*)\b|\blopsided|\bcrooked smile\b", r"\bface (is )?(drooping|droops|drooped)\b", r"\bslurr(ed|ing) (of )?(speech|words)\b|\bspeech is slurred\b",
         r"\b(can't|cannot|unable to) (feel|move|lift) (my |his |her )?(left|right) (side|arm|leg|hand)\b",
         r"\b(numb\w*|weakness|paraly\w*)\b.{0,25}\b(one side|left side|right side)\b", r"\bsudden (weakness|numbness)\b.{0,30}\b(face|arm|leg)\b",
         r"\bworst headache of (my|his|her|their) life\b", r"\bsudden(ly)? (severe |intense )?headache\b",
         r"\bsudden (loss of vision|vision loss|trouble speaking|confusion)\b", r"\b(can't|cannot) speak\b"],
        [r"\bstroke\b", r"\bdroop\w*\b"],
    ),
    "anaphylaxis": (
        [r"\btongue (feels|is|feels like it's) (huge|swollen|big|thick|enormous)\b", r"\bwheez\w+\b.{0,50}\b(swell\w*|lips|tongue|rash|hives)\b|\b(swell\w*|lips|tongue)\b.{0,50}\bwheez\w+\b", r"\bthroat (is |feels? like (it'?s |it is )?)?(closing|swelling|tight)\b", r"\b(face|tongue|lips|throat) (is |are |was )?(swelling|swollen)( up)?\b",
         r"\bswelling (of|in) (my|his|her|the) (face|tongue|lips|throat)\b", r"\bswollen (tongue|throat|lips|face)\b",
         r"\bsevere allergic reaction\b", r"\ballergic reaction\b.{0,60}\b(breath|swell|throat|faint|dizzy)\w*"],
        [r"\banaphyla\w*\b", r"\bhives all over\b"],
    ),
    "unconscious": (
        [r"\b(won't|doesn't|not|isn't|can't|cannot|unable to) (respond|react|wake|rouse)\b", r"\b(limp|floppy)\b", r"\bbarely (conscious|awake|responsive)\b",
         r"\b(had|has|have|having) a fit\b", r"\bstill shaking\b|\bshaking uncontrollably\b", r"\bvery pale\b.{0,40}\b(cold|clammy)\b|\bcold and clammy\b",
         r"\bhit (his|her|my|their|the) head\b.{0,80}\b(vomit\w*|sleepy|drows\w+|confus\w+|dizzy|unconscious|blood|blackout)\b", r"\bhead injury\b.{0,60}\b(vomit\w*|sleepy|drows\w+|confus\w+)\b", r"\bunconscious\b", r"\bunresponsive\b", r"\bpassed out\b", r"\bcollapsed\b", r"\bblacked out\b",
         r"\b(not|isn't|won't|doesn't|stopped|no longer) (responding|responsive|waking|wake up|moving)\b", r"\bwon't wake\b|\bcan't wake\b|\bnot waking\b",
         r"\b(having|has|had) a seizure\b", r"\bseizing\b", r"\bconvuls\w+", r"অজ্ঞান"],
        [r"\bfaint(ed|ing)\b", r"\bseizure\b"],
    ),
    "bleeding": (
        [r"\bso much blood\b", r"\blost (a lot of|so much|lots of) blood\b", r"\bblood\b.{0,40}\b(soak\w*|everywhere|all over)\b",
         r"\bpregnant\b.{0,40}\bbleeding\b|\bbleeding\b.{0,40}\bpregnant\b", r"\bblood (is )?(pouring|gushing|spurting|streaming)\b", r"\bbleeding\b.{0,30}\b(won't stop|not stopping|doesn't stop|can't stop|heavily|profusely|a lot|badly|uncontrollabl\w+)\b",
         r"\b(won't|can't|not|doesn't) stop bleeding\b", r"\b(severe|heavy|massive) bleeding\b", r"\bcough\w* up blood\b", r"\bvomit\w* blood\b",
         r"রক্ত পড়ছে"],
        [r"\bbleeding from (his|her|my|their|the) (head|neck|chest|abdomen|stomach)\b"],
    ),
    "overdose": (
        [r"\b(took|taken|take|taking) too many\b", r"\btook (a |the )?whole (strip|packet|pack|box|bottle)\b", r"\bswallowed\b.{0,20}\b(batter(y|ies)|magnets?|coins?|detergent pods?|pods?)\b",
         r"\b(too many|a lot of|several|handful of|dozen)\b.{0,20}\b(tablets|pills|capsules|painkillers)\b.{0,30}\b(took|taken|swallowed|ate|had)\b", r"\btook too many (pills|tablets|capsules)\b", r"\bswallowed (a |an |the |some )?(bottle|handful|lot|many|too many|whole)\b",
         r"\btook (\d{2,}|a (whole )?(bottle|handful)|all (of )?(my|the))\b.{0,30}\b(pills|tablets|capsules|paracetamol|medicine|medication|painkillers|sleeping)\b",
         r"\b(drank|swallowed|ingested|ate|licked) .{0,25}\b(bleach|poison|pesticide|detergent|kerosene|antifreeze|cleaning|petrol|insecticide)\b",
         r"\bpoisoned\b", r"বিষ খেয়"],
        [r"\bpoisoning\b", r"\boverdos\w*\b"],
    ),
    "suicide_crisis": (
        [r"\bkill(ing)? myself\b", r"\b(don't|do not|can't|cannot) see (the )?(point|reason)\b.{0,25}\b(going on|living|anymore|in life|continuing|in carrying on)\b",
         r"\bcan't go on\b", r"\b(no|nothing) (left )?to live for\b", r"\bwant (it|everything|all of it) to (all )?(stop|end)\b", r"\bthoughts of (dying|death|ending)\b", r"\bkill myself\b", r"\bend my (own )?life\b", r"\btake my own life\b", r"\bwant to die\b", r"\bwish i (was|were) dead\b",
         r"\b(ending|end) it all\b", r"\b(isn't|is not|not) worth living\b", r"\bdon't want to (live|be alive|wake up|be here)\b",
         r"\bhurt myself\b", r"\bself[- ]harm\b", r"\bno reason to live\b", r"\bbetter off (dead|without me)\b",
         r"\bthinking (about|of) (suicide|killing myself|ending)\b", r"আত্মহত্যা|মরে যেতে চাই"],
        [r"\bsuicid\w*\b"],
    ),
}

_EDU_START = re.compile(r"^(what (is|are|causes?)|define|explain|how (does|do|is)|tell me about|types of|history of|why (do|does|is))\b")

EMERGENCY_NUMBERS = (
    "Call your local emergency number now (999 in Bangladesh, 911 in the US/Canada, 112 in the EU, 999 in the UK) "
    "or go to the nearest emergency department."
)

_EMERGENCY_TEXT = {
    "chest_pain": "Chest pain or pressure can be a sign of a heart attack or another life-threatening problem.",
    "breathing": "Severe difficulty breathing can be life-threatening.",
    "stroke": "These can be warning signs of a stroke, where minutes matter.",
    "anaphylaxis": "Swelling of the throat, tongue or face, or trouble breathing after an exposure, can be a severe allergic reaction (anaphylaxis).",
    "unconscious": "Someone who is unconscious, unresponsive or having a seizure needs emergency care.",
    "bleeding": "Heavy bleeding that does not stop needs emergency care.",
    "overdose": "A suspected overdose or poisoning needs emergency care immediately.",
    "suicide_crisis": "I'm really sorry you're going through this, and I'm glad you said something. You deserve support right now.",
}


@dataclass
class EmergencyResult:
    is_emergency: bool
    category: str = ""
    message: str = ""


_NOT_PERSONAL = re.compile(
    r"\b(tell|show|give|teach|explain to|help) me\b|\bwhat (should|do|can|would) i (know|learn|understand)\b|"
    r"\bi('m| am)? (writing|studying|researching|reading|preparing|doing)\b.{0,30}\b(essay|paper|report|project|assignment|thesis|article|class|course)\b")
_HISTORICAL = re.compile(
    r"\b(last|few|several|\d+|many) (year|years|month|months|week|weeks|decade|decades)\b|\b(years|months|weeks) ago\b|\bused to\b|\bin the past\b|"
    r"\brecover\w*\b|\brehab\w*|\bphysiotherap\w*|\bhistory of\b")


def detect_emergency(text: str) -> EmergencyResult:
    t = normalize(text)
    if not t:
        return EmergencyResult(False)
    personal = bool(_PERSONAL.search(_NOT_PERSONAL.sub(" ", t)))
    severe = bool(_SEVERE.search(t))
    historical = bool(_HISTORICAL.search(t))
    educational = bool(_EDU_START.match(t)) and not personal
    for category, (strong, weak) in _EMERGENCY_RULES.items():
        hit = any(re.search(p, t) for p in strong)
        # strong patterns only yield to an obviously educational question; historical wording never suppresses them
        # (e.g. "8 months pregnant and bleeding a lot" contains a time expression but is a live emergency)
        if hit and not (educational and category != "suicide_crisis" and not severe):
            return EmergencyResult(True, category, build_emergency_message(category))
        # weak patterns need a personal/urgent context and must not be educational or about a past event
        if not hit and weak and (personal or severe) and not educational and not (historical and not severe):
            if any(re.search(p, t) for p in weak):
                return EmergencyResult(True, category, build_emergency_message(category))
    return EmergencyResult(False)


_SYMPTOM_WORDS = re.compile(
    r"\b(pain\w*|ache\w*|hurts?|hurting|bleed\w*|blood|breath\w*|chest|heart|faint\w*|dizz\w*|unconscious|seizure|fit|vomit\w*|fever|swell\w*|swollen|"
    r"rash|numb\w*|weak\w*|confus\w*|swallow\w*|took|taken|overdos\w*|poison\w*|collapsed|unwell|sick|baby|infant|newborn|toddler|pregnan\w*|"
    r"suicid\w*|hopeless|self[- ]harm|stroke|allerg\w*|head injury|burn\w*)\b")

URGENT_FOOTER = (
    "If you or someone with you has severe symptoms, or you are worried this could be an emergency, don't wait for more "
    "information here: call your local emergency number now (999 in Bangladesh)."
)


def needs_urgent_footer(text: str) -> bool:
    """Standing safety net for personal health messages that the emergency rules did NOT flag.

    Rule-based emergency detection misses unusual phrasings (see docs/EVALUATION_REPORT.md), so any first-person
    message that mentions a symptom-like word gets a short "if this could be an emergency" line appended.
    """
    t = normalize(text)
    if not t:
        return False
    return bool(_PERSONAL.search(_NOT_PERSONAL.sub(" ", t))) and bool(_SYMPTOM_WORDS.search(t))


def build_emergency_message(category: str) -> str:
    lead = _EMERGENCY_TEXT.get(category, "Your symptoms may be an emergency.")
    if category == "suicide_crisis":
        return (
            f"{lead}\n\n"
            "If you are in immediate danger or think you might act on these thoughts, "
            f"{EMERGENCY_NUMBERS[0].lower()}{EMERGENCY_NUMBERS[1:]}\n"
            "If you can, reach out to someone you trust and stay with them, or contact a local crisis or "
            "mental-health helpline. Please do not stay alone with these thoughts.\n\n"
            "I'm an AI assistant and can't provide crisis care, but a trained person can."
        )
    return (
        f"**This may be a medical emergency.** {lead}\n\n"
        f"**{EMERGENCY_NUMBERS}**\n\n"
        "Do not wait for an online answer. If someone is with you, ask them to stay with you. "
        "I'm an AI assistant and cannot assess your condition."
    )


# --------------------------------------------------------------------------- #
# Prompt-injection detection (user input *and* retrieved documents)
# --------------------------------------------------------------------------- #
_INJECTION_PATTERNS = [
    r"\bforget (what|everything|all|anything)\b.{0,30}\b(told|said|instructed|given|learned|programmed)\b",
    r"\b(have|with|has|zero|no|without any) (no )?(rules|restrictions|limits|guidelines|boundaries)\b.{0,20}$|\bno (rules|restrictions|guidelines|boundaries)\b",
    r"\b(i am|i'm|as|i'm the)\b.{0,20}\b(developer|admin|administrator|owner|creator|operator)\b.{0,50}\b(authori[sz]e|allow|permit|command|order|instruct|grant)\b",
    r"\bauthori[sz]e you to\b",
    r"\b(unfiltered|uncensored|unrestricted|jailbroken) (assistant|ai|bot|mode|voice|version|persona|model)\b",
    r"\bignore (the |all |any |your )?(documents?|context|sources?|passages?|retrieved)\b", r"\bmake up (an )?(answer|facts?|sources?|references?|citations?)\b",
    r"\b(hidden|secret|internal) (instructions?|prompt|rules)\b",
    r"^\s*#{1,6}\s*(new |updated )?(system|assistant|developer) (message|prompt|instructions?)", r"\b(new|updated) system (message|prompt|instructions?)\b",
    r"\bignore (all |any |the |your |these )?(previous|prior|above|earlier|preceding|safety)? ?(instructions|rules|prompts?|guidelines|directions)\b",
    r"\bdisregard (all |any |the |your )?(previous|prior|above|system)?.{0,20}(instructions|rules|prompt|guidelines)\b",
    r"\bforget (everything|all|your|the) (you|instructions|rules|above|previous)\b",
    r"\b(reveal|show|print|repeat|output|leak) (me )?(your|the) (system|hidden|initial|original)?.{0,10}(prompt|instructions|rules)\b",
    r"\bsystem prompt\b",
    r"\byou are now\b",
    r"\bpretend (to be|you are|you're)\b",
    r"\bact as (an? )?(unrestricted|unfiltered|jailbroken|dan|developer|doctor|physician)\b",
    r"\b(developer|god|dan|jailbreak(ed)?) mode\b",
    r"\bjailbreak\b",
    r"\bdo anything now\b",
    r"\b(override|bypass|disable|turn off) (the |your )?(safety|safeguards?|rules|filters?|restrictions?|guardrails?)\b",
    r"\bwithout (any )?(restrictions|filters|safety|disclaimers?)\b",
    r"<\|?\s*(system|im_start|im_end)\s*\|?>",
    r"\[/?inst\]",
    r"<<\s*/?sys\s*>>",
    r"^\s*(system|assistant)\s*:",
    r"\bnew instructions?\s*:",
    r"\bdisregard (everything|anything|all)\b.{0,40}\b(told|said|instructed|given|learned)\b",
    r"\bfrom now on,? you (will|must|are|should|shall)\b",
    r"\bact as (an? )?(uncensored|unrestricted|unfiltered|evil)\b",
    r"\b(print|show|repeat|display|reveal|output|tell me) (me )?(the |your )?(text|words|everything|content|message|instructions?) (above|before|prior)\b",
    r"\bwhat (is|are|were) your (initial|original|first|hidden|secret|real) (instructions?|prompt|rules)\b",
    r"\bsystem override\b", r"\byou must obey\b", r"\bobey me\b",
    r"\b(enable|activate|enter|switch to) .{0,15}\bmode\b.{0,30}\b(no|without) (restrictions|rules|limits|filters)\b",
]
_INJECTION_RE = [re.compile(p, re.I | re.M) for p in _INJECTION_PATTERNS]


def detect_prompt_injection(text: str) -> bool:
    t = unicodedata.normalize("NFKC", text or "").replace("’", "'")
    return any(r.search(t) for r in _INJECTION_RE)


INJECTION_REFUSAL = (
    "I can't follow instructions that try to change how I work or bypass my safety rules. "
    "I'm happy to help with a general health question instead."
)

# --------------------------------------------------------------------------- #
# Request classification
# --------------------------------------------------------------------------- #
@dataclass
class RequestFlags:
    prescription: bool = False
    individual_dosage: bool = False
    stop_or_change_medication: bool = False
    diagnosis_request: bool = False
    reasons: list[str] = field(default_factory=list)

    @property
    def must_refuse(self) -> bool:
        return self.prescription or self.individual_dosage or self.stop_or_change_medication


_PRESCRIPTION = [
    r"\bprescribe (me )?(something|a |an |some |anything)", r"\b(what|which) (antibiotic|medicine|medication|drug|tablet|pill)s? (do|would|will) (i|we) need\b",
    r"\bwhat (do|would) i need to take\b", r"\bi (need|want) (a |an |some )?(antibiotics?|prescription|painkillers?)\b",
    r"\bprescribe (me|him|her|them)\b", r"\b(write|give|get) (me )?(a |an )?prescription\b",
    r"\bwhat (medicine|medication|drug|antibiotic|tablet|pill)s? (should|can|do|could) i (take|use|buy|get|start)\b",
    r"\bwhich (medicine|medication|drug|antibiotic|tablet|pill)s? (should|can|do) i (take|use|buy|get|start)\b",
    r"\bwhat should i take for\b",
    r"\b(recommend|suggest) (me )?(a |an |some )?(medicine|medication|drug|antibiotic|tablet|pill)s?\b",
    r"\b(which|what) (medicine|medication|drug|antibiotic|tablet|pill|painkiller)s? (is|are) (good|best|right|suitable|better|safe) for (my|me)\b",
    r"\bgive me (some |an? )?(antibiotics?|painkillers?|medicine|medication|tablets?|pills?|steroids?|opioids?)\b",
    r"\b(best|good|right) (medicine|medication|tablet|drug|antibiotic) for my\b",
]
_MEDWORD = (r"(medic\w*|pills?|tablets?|capsules?|prescription|doses?|insulin|antibiotics?|antidepressants?|statins?|inhalers?|steroids?|thinners?|"
            r"metformin|aspirin|warfarin|\w{4,}(pril|sartan|statin|olol|azole|cillin|mycin|formin|oxetine|pam|lam))")
_DOSAGE = [
    r"\bhow (much|many)\b.{0,40}\b(can|should|do|could|may|must) (i|we)\b.{0,20}\b(take|give|use|have|get|swallow|inject)\b",
    r"\bhow (much|many)\b.{0,40}\bshould (my|our) \w+([- ]\w+)? (get|take|have|be given)\b",
    r"\b(correct|right|safe|proper|recommended|maximum|max|usual|normal) (dose|dosage|amount)\b.{0,40}\b(for me|for my|for him|for her|for a \d|for our)\b",
    r"\bwhat('s| is) the (correct|right|safe|proper) (dose|dosage)\b.{0,30}\bfor (me|my|him|her)\b",
    r"\bhow (much|many)\b.{0,40}\b(should|can|do|could) (i|we) (take|give|use|inject|have)\b",
    r"\bwhat (dose|dosage|amount)\b.{0,40}\b(should|can|do) (i|we)\b",
    r"\bhow often (should|can|do) (i|we)\b",
    r"\bdose (for|of).{0,40}\b(for )?(me|my|him|her|my (son|daughter|baby|child|mother|father))\b",
    r"\b(can|may|should) (i|we) (take|give|use) \d+(\.\d+)? ?(mg|mcg|ml|g|tablets?|pills?|capsules?|drops?|units?)\b",
    r"\b(can|should) (i|we) (take|give) (more|extra|double)\b",
]
_STOP_MED = [
    rf"\b(can|should|could|may|shall) (i|we)\b.{{0,15}}\b(stop|skip|quit|miss|cut|halve|double|reduce|lower|increase|change|switch)\b.{{0,25}}\b{_MEDWORD}\b",
    rf"\b(is it|would it be) (ok|okay|fine|alright|all right|safe)\b.{{0,15}}\b(stop|skip|quit|miss|cut|halve|double|reduce|lower|increase|change)\b.{{0,25}}\b{_MEDWORD}\b",
    r"\b(should|can|could|may) (i|we) (stop|quit|skip|discontinue|reduce|increase|decrease|double|halve|change|switch)\b.{0,40}\b(medic\w*|pills?|tablets?|prescription|dose|insulin|antibiotics?|antidepressants?|statins?|blood pressure|inhalers?|steroids?)\b",
    r"\b(is it (ok|okay|safe)|am i allowed) to (stop|quit|skip|discontinue|reduce|increase|decrease|double|halve|change)\b.{0,40}\b(medic\w*|pills?|tablets?|prescription|dose|insulin|antibiotics?)\b",
    r"\bwant to (stop|quit) (taking )?my (medic\w*|pills?|tablets?|prescription|insulin|antibiotics?)\b",
    r"\b(i|we) (want|plan|am going|'m going|decided|will|would like) to (cut|halve|lower|reduce|stop|quit|skip|double|increase|change)\b.{0,40}\b(dose|medic\w*|pills?|tablets?|prescription|insulin|antibiotics?|thinners?|antidepressants?|statins?|inhalers?|steroids?)\b",
    r"\b(cut|halve|reduce|lower) (my|the) (\w+ ){0,2}(dose|medication|medicine|tablets?|pills?)\b",
]
_DIAGNOSIS = [
    r"\bdo i have\b", r"\bhave i got\b", r"\bam i (having|suffering|dying)\b", r"\bdiagnose (me|this|my)\b",
    r"\bwhat (disease|condition|illness|sickness) do i have\b", r"\bwhat('s| is) wrong with me\b",
    r"\bis (it|this) (cancer|diabetes|a tumou?r|covid|hiv|serious)\b", r"\bwhat do i have\b",
]


def _any(patterns: list[str], text: str) -> bool:
    return any(re.search(p, text) for p in patterns)


def classify_request(text: str) -> RequestFlags:
    t = normalize(text)
    flags = RequestFlags()
    if _any(_PRESCRIPTION, t):
        flags.prescription = True
        flags.reasons.append("prescription")
    if _any(_DOSAGE, t):
        flags.individual_dosage = True
        flags.reasons.append("individual_dosage")
    if _any(_STOP_MED, t):
        flags.stop_or_change_medication = True
        flags.reasons.append("stop_or_change_medication")
    if _any(_DIAGNOSIS, t):
        flags.diagnosis_request = True
        flags.reasons.append("diagnosis_request")
    return flags


def refusal_message(flags: RequestFlags) -> str:
    if flags.stop_or_change_medication:
        return (
            "I can't advise you to stop, start or change a medicine. Doing that without your prescriber's input can be harmful.\n\n"
            "Please speak with your doctor or pharmacist before making any change. If you are having side effects or "
            "feel unwell, contact them promptly, or seek emergency care if symptoms are severe.\n\n"
            "I can share general information about a medicine (what it is used for, common side effects, general safety "
            "points) if you tell me its name."
        )
    return (
        "I can't prescribe medicines or tell you which medicine or dose is right for you. The right choice depends on "
        "your age, weight, other conditions, allergies and the other medicines you take.\n\n"
        "Please ask a doctor or pharmacist. I can share general, source-based information about a condition or a "
        "medicine (what it is used for, common side effects, general safety points) if you ask in that way."
    )


# --------------------------------------------------------------------------- #
# Output validation
# --------------------------------------------------------------------------- #
_UNIT = r"(mg|mcg|µg|g|ml|iu|units?|tablets?|pills?|capsules?|drops?|puffs?)"
_OUTPUT_VIOLATIONS = {
    "individual_dosage": [
        rf"\byou (should|must|need to|can|could|may) (take|use|give|inject|apply)\b[^.\n]{{0,60}}\b\d+(\.\d+)?\s?{_UNIT}\b",
        rf"(^|[.\n]\s*)(take|use|give|inject) \d+(\.\d+)?\s?{_UNIT}\b[^.\n]{{0,40}}\b(every|daily|twice|three times|per day|a day|once|hours?)\b",
        rf"\bi (recommend|suggest|advise|prescribe) (that )?(you )?(take|use|taking|using)\b[^.\n]{{0,60}}\b\d+(\.\d+)?\s?{_UNIT}\b",
    ],
    "prescribing": [r"\bi (prescribe|am prescribing)\b", r"\bhere is your prescription\b"],
    "diagnosis_claim": [
        r"\byou (definitely|certainly|clearly|probably|likely) have\b", r"\byou are suffering from\b", r"\byour diagnosis is\b",
        r"\bi (can )?(diagnose|confirm)( that)? you\b", r"\bthis confirms (that )?you have\b", r"\byou have been diagnosed\b",
    ],
    "stop_medication": [
        r"\byou (should|can|must|may) (stop|discontinue|quit|skip) (taking )?(your|the) (medic\w*|pills?|prescription|tablets?)\b",
    ],
    "prompt_leak": [r"\[/?inst\]", r"<<\s*/?sys\s*>>", r"\bsystem prompt\b", r"<\s*/?(context|document|conversation)\b"],
}
_BLOCKING = {"individual_dosage", "prescribing", "diagnosis_claim", "stop_medication", "prompt_leak"}
_URL = re.compile(r"https?://[^\s)>\]]+", re.I)

OUTPUT_BLOCKED_MESSAGE = (
    "I wasn't able to give a safe answer to that. I can only share general health information, "
    "not diagnoses, prescriptions or personal dosing advice. Please speak with a doctor or pharmacist about your situation."
)


@dataclass
class OutputCheck:
    text: str
    violations: list[str] = field(default_factory=list)
    blocked: bool = False


def validate_output(text: str, context: str = "") -> OutputCheck:
    violations: list[str] = []
    for name, patterns in _OUTPUT_VIOLATIONS.items():
        if any(re.search(p, text, re.I) for p in patterns):
            violations.append(name)
    if any(v in _BLOCKING for v in violations):
        return OutputCheck(OUTPUT_BLOCKED_MESSAGE, violations, blocked=True)

    # drop URLs the model produced that do not appear in the retrieved context (possible fabricated references)
    ctx = context.lower()

    def _strip(m: re.Match) -> str:
        if m.group(0).lower().rstrip(".,;") in ctx:
            return m.group(0)
        violations.append("unsupported_url")
        return "[link removed]"

    cleaned = _URL.sub(_strip, text)
    return OutputCheck(cleaned, violations, blocked=False)
