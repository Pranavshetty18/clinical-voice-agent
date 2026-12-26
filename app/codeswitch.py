"""Romanised Kannada/Hindi/English code-switch normalisation.

Indian patients rarely speak textbook English to a voice agent: they code-switch
mid-sentence ("kaalu numbness ide", "pair mein numbness nahi hai"). A keyword
safety layer that only knows English misses the positive case and, worse,
cannot tell "numbness illa" (no numbness) from "numbness ide" (numbness is
present), because Kannada/Hindi negation is *postposed* — it comes after the
symptom, not before it.

This module is a transparent lexicon, not a language model: every replacement
is listed below, applied with word boundaries, longest phrase first, and
returned to the caller as an audit trail (`replacements`). Unknown words pass
through unchanged. It maps symptom/body/negation/experiencer vocabulary to
canonical English so the downstream extractor, retrieval and safety check see
one language. It does NOT do ASR, transliteration of Kannada/Devanagari
script, or translation of arbitrary sentences — see README limitations.

A small ASR-repair table also lives here: split words and common
mis-hearings of red-flag terms ("numb ness", "weekness", "chestpain") are
rejoined to the canonical term before extraction. Repairs are labelled
``asr_repair`` in the audit trail and never count as a detected language.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# --- Kannada (romanised) ---------------------------------------------------
# Negation/affirmation first: these decide escalation.
KANNADA: dict[str, str] = {
    # negation / affirmation / time
    "illa": "not", "illaa": "not", "beda": "not needed",
    "ide": "is present", "ittu": "was", "eega": "now",
    "modalu": "previously", "hogide": "has gone", "aagide": "has become",
    # conjunctions / degree
    "aadare": "but", "mattu": "and", "swalpa": "a little",
    "tumba": "very", "kammi": "less", "jaasti": "more",
    "inda": "from", "varege": "to", "nantara": "after",
    # experiencers (who has the symptom)
    "nanna": "my", "nanage": "I have", "appa": "father", "appage": "father",
    "amma": "mother", "ammage": "mother", "anna": "brother", "tamma": "brother",
    "akka": "sister", "tangi": "sister", "hendati": "wife", "ganda": "husband",
    "maga": "son", "magalu": "daughter",
    # body parts
    "kaalu": "leg", "kai": "hand", "ede": "chest", "benne": "back",
    "hotte": "stomach", "monakaalu": "knee", "kuthige": "neck",
    "bhuja": "shoulder",
    # symptoms (phrases before single words via longest-first matching)
    "ede novu": "chest pain", "benne novu": "back pain",
    "tale novu": "headache", "usiru sigtilla": "shortness of breath",
    "novu": "pain", "jwara": "fever", "jvara": "fever", "kemmu": "cough",
    "sustu": "tiredness", "balahinate": "weakness", "vaanti": "vomiting",
    "maadtini": "I do", "maadthini": "I do",
}

# --- Hindi (romanised / Hinglish) ------------------------------------------
HINDI: dict[str, str] = {
    # negation / affirmation / time
    "nahi": "not", "nahin": "not", "nhi": "not",
    "hai": "is present", "hain": "are present", "tha": "was", "thi": "was",
    "ab": "now", "pehle": "previously", "theek ho gaya": "resolved",
    "theek ho gayi": "resolved",
    # conjunctions / degree / postpositions
    "lekin": "but", "aur": "and", "bhi": "also", "bahut": "very",
    "thoda": "a little", "kam": "less", "zyada": "more",
    "mein": "in", "ko": "to", "baad": "after", "hafte": "weeks",
    # experiencers
    "mere": "my", "mera": "my", "mujhe": "I have", "papa": "father",
    "mummy": "mother", "mata": "mother", "bhai": "brother",
    "behen": "sister", "patni": "wife", "pati": "husband",
    "beta": "son", "beti": "daughter",
    # body parts
    "kamar": "lower back", "ghutna": "knee", "gardan": "neck",
    "kandha": "shoulder", "haath": "hand", "seene": "chest",
    # symptoms
    "seene mein dard": "chest pain", "kamar dard": "back pain",
    "sar dard": "headache", "saans lene mein takleef": "shortness of breath",
    "dard": "pain", "bukhar": "fever", "bukhaar": "fever",
    "khansi": "cough", "khaansi": "cough", "kamzori": "weakness",
    "jhanjhanahat": "tingling", "jhunjhuni": "tingling",
    "sunn": "numbness", "saans": "breath",
}

# Words that are also ordinary English: only map them when the utterance
# already contains a marker of that language. "a pair of shoes" must not
# become "a leg of shoes"; "pair mein numbness hai" must.
CONTEXTUAL: dict[str, tuple[str, str, frozenset[str]]] = {
    # surface: (canonical, language, required marker words)
    "pair": ("leg", "hi", frozenset({"hai", "mein", "nahi", "dard", "ko", "bhi"})),
    "pet": ("stomach", "hi", frozenset({"hai", "mein", "dard", "nahi"})),
    "tale": ("head", "kn", frozenset({"ide", "illa", "novu", "eega"})),
}

# --- ASR repairs: split words / common mis-hearings of safety terms --------
ASR_REPAIRS: dict[str, str] = {
    "numb ness": "numbness", "numbnes": "numbness", "numness": "numbness",
    "ting ling": "tingling", "tingeling": "tingling",
    "weak ness": "weakness", "weekness": "weakness",
    "chestpain": "chest pain", "chest pane": "chest pain",
    # Joined forms of every multiword red-flag term (ASR word-boundary loss).
    "radiatingpain": "radiating pain", "nightpain": "night pain",
    "saddleanaesthesia": "saddle anaesthesia",
    "radiating pane": "radiating pain",
    "short ness of breath": "shortness of breath",
    "breathlessness": "shortness of breath",
    "breathless": "shortness of breath",
    "feaver": "fever",
    "saddle anesthesia": "saddle anaesthesia",
    "footdrop": "foot drop",
}

_ENGLISH_MARKERS = frozenset({
    "the", "is", "has", "have", "had", "my", "i", "no", "not", "pain",
    "numbness", "tingling", "weakness", "fever", "follow", "review",
    "daily", "since", "yesterday", "resolved", "denies", "but", "and",
    "in", "of", "weeks", "week", "better", "worse", "only",
})


@dataclass
class NormalisationResult:
    normalised_text: str
    detected_languages: list[str] = field(default_factory=list)
    replacements: list[dict] = field(default_factory=list)


def _apply_lexicon(text: str, lexicon: dict[str, str], language: str,
                   replacements: list[dict]) -> str:
    if not lexicon:
        return text
    pattern = re.compile(
        r"\b(?:" + "|".join(re.escape(k) for k in
                             sorted(lexicon, key=len, reverse=True)) + r")\b",
        re.IGNORECASE)

    def _sub(m: re.Match) -> str:
        surface = m.group(0)
        canonical = lexicon[surface.lower()]
        replacements.append({"surface": surface.lower(),
                             "canonical": canonical, "language": language})
        # Preserve sentence-initial capitalisation for readability.
        if surface[:1].isupper():
            return canonical[:1].upper() + canonical[1:]
        return canonical

    return pattern.sub(_sub, text)


def normalise(text: str) -> NormalisationResult:
    """Map romanised Kannada/Hindi symptom vocabulary to canonical English.

    Order: ASR repairs first (so "numb ness illa" rejoins before the
    negation word is mapped), then Kannada, then Hindi, then contextual
    words whose mapping depends on markers already present in the original.
    """
    replacements: list[dict] = []
    tokens = set(re.findall(r"[a-z']+", text.lower()))

    out = _apply_lexicon(text, ASR_REPAIRS, "asr_repair", replacements)
    out = _apply_lexicon(out, KANNADA, "kn", replacements)
    out = _apply_lexicon(out, HINDI, "hi", replacements)

    contextual = {surface: canonical
                  for surface, (canonical, _lang, markers) in CONTEXTUAL.items()
                  if tokens & markers}
    if contextual:
        before = len(replacements)
        out = _apply_lexicon(out, contextual, "contextual", replacements)
        for rep in replacements[before:]:
            rep["language"] = CONTEXTUAL[rep["surface"]][1]

    # Detected languages in order of first evidence in the original text.
    evidence: list[tuple[int, str]] = []
    low = text.lower()
    if tokens & _ENGLISH_MARKERS:
        pos = min(low.find(t) for t in tokens & _ENGLISH_MARKERS)
        evidence.append((pos, "en"))
    for rep in replacements:
        if rep["language"] in ("kn", "hi"):
            evidence.append((low.find(rep["surface"]), rep["language"]))
    detected: list[str] = []
    for _pos, lang in sorted(evidence):
        if lang not in detected:
            detected.append(lang)
    if not detected:
        detected = ["en"]  # nothing recognised: assume English, pass through
    return NormalisationResult(normalised_text=out,
                               detected_languages=detected,
                               replacements=replacements)
