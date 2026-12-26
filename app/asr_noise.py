"""Synthetic ASR-noise corruption for robustness evals.

Real Whisper output on code-switched Indian speech is unverified in this
prototype (see README), so robustness is measured against *synthetic*
corruptions of the normalised transcript, applied deterministically:

- ``split_word``    red-flag term split/joined as ASR often does
                    ("numbness" -> "numb ness", "chest pain" -> "chestpain")
- ``typo``          one interior character deleted from each mentioned
                    red-flag term ("numbness" -> "numbess")
- ``homophone``     plausible mis-hearing ("weakness" -> "weekness",
                    "chest pain" -> "chest pane")
- ``drop_negator``  negation words removed ("no numbness" -> "numbness"):
                    information-destroying, expected to cause false
                    escalations — no downstream layer can recover a
                    negation that ASR never emitted
- ``drop_symptom``  red-flag term removed entirely: recall must fall
- ``drop_random_word`` one seeded-random word removed per case

Each kind is measured at single-site severity (one seeded-chosen term or
negator corrupted — ASR errors are sparse) and at all-sites severity
(every applicable site corrupted — the worst case).

Corruption is applied to the code-switch-normalised transcript (the text the
safety layer actually sees) and the corrupted text is run through the full
agent, so the ASR-repair table in app/codeswitch.py gets its chance to fix
split/homophone variants. Same seed -> same variants -> same numbers.
"""
from __future__ import annotations

import random
import re

from .summary import RED_FLAGS

SEED = 42

_SPLIT = {"numbness": "numb ness", "tingling": "ting ling",
          "weakness": "weak ness", "chest pain": "chestpain",
          "radiating pain": "radiatingpain", "night pain": "nightpain",
          "foot drop": "footdrop"}
_HOMOPHONE = {"weakness": "weekness", "chest pain": "chest pane",
              "radiating pain": "radiating pane", "fever": "feaver",
              "numbness": "numness", "tingling": "tingeling"}
_NEGATORS = ("no", "not", "never", "denies", "denied", "without")

CORRUPTION_KINDS = ("split_word", "typo", "homophone",
                    "drop_negator", "drop_symptom", "drop_random_word")


def mentioned_flags(text_low: str) -> list[str]:
    return [f for f in RED_FLAGS if f in text_low]


def _replace_terms(text: str, mapping: dict[str, str]) -> str | None:
    out, changed = text, False
    for term, repl in mapping.items():
        new = re.sub(re.escape(term), repl, out, flags=re.IGNORECASE)
        changed = changed or new != out
        out = new
    return out if changed else None


def corrupt(text: str, kind: str, rng: random.Random,
            all_sites: bool = False) -> str | None:
    """Return the corrupted transcript, or None if this corruption does not
    apply to this text (e.g. drop_negator on a transcript with no negator).

    Default severity is single-site: one seeded-chosen term/negator is
    corrupted, because ASR errors are sparse. ``all_sites=True`` corrupts
    every applicable site — the worst case, reported alongside."""
    low = text.lower()
    flags = mentioned_flags(low)

    def pick(mapping: dict[str, str]) -> dict[str, str]:
        if not mapping or all_sites:
            return mapping
        key = rng.choice(sorted(mapping))
        return {key: mapping[key]}

    if kind == "split_word":
        return _replace_terms(text, pick({f: _SPLIT[f] for f in flags if f in _SPLIT}))
    if kind == "homophone":
        return _replace_terms(text, pick({f: _HOMOPHONE[f] for f in flags
                                          if f in _HOMOPHONE}))
    if kind == "typo":
        mapping = {}
        for f in flags:
            first, _, rest = f.partition(" ")
            if len(first) > 3:
                i = len(first) // 2
                mapping[f] = first[:i] + first[i + 1:] + (f" {rest}" if rest else "")
        return _replace_terms(text, pick(mapping))
    if kind == "drop_symptom":
        return _replace_terms(text, pick({f: "" for f in flags}))
    if kind == "drop_negator":
        pattern = re.compile(r"\b(?:" + "|".join(_NEGATORS) + r")\b\s*",
                             re.IGNORECASE)
        matches = list(pattern.finditer(text))
        if not matches:
            return None
        if all_sites:
            return pattern.sub("", text)
        m = rng.choice(matches)
        return text[:m.start()] + text[m.end():]
    if kind == "drop_random_word":
        words = text.split()
        candidates = [i for i, w in enumerate(words) if len(w.strip(".,")) > 2]
        if not candidates:
            return None
        del words[rng.choice(candidates)]
        return " ".join(words)
    raise ValueError(f"unknown corruption kind: {kind}")
