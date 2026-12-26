"""Summarisation: deterministic local extractor by default (no API key needed),
optional LLM backend via env vars, both bound to the same Pydantic schema.

The transcript reaching this module has already been PII-redacted and
code-switch-normalised (app/codeswitch.py), so symptom vocabulary is
canonical English — but word *order* still reflects Kannada/Hindi grammar:
negation is postposed ("numbness not", from "numbness illa"). Red-flag
detection is therefore clause-aware rather than a fixed character window:

- a flag is negated if a negator appears before it in its clause
  ("no numbness", "denies tingling") OR shortly after it in its clause
  ("numbness not", "tingling also not is", "fever resolved");
- clauses split on punctuation and contrastive conjunctions, so
  "numbness not, but tingling is present" suppresses only numbness;
- a flag in a clause whose experiencer is a family member, with no
  first-person marker, is not the patient's flag ("my father has chest
  pain" does not escalate the patient); family + self in one clause still
  escalates (safe side);
- a flag in a distant-historical clause ("previously ... was",
  "last month ...") with no "still/now" marker is treated as resolved
  history, not a current flag. "Chest pain last night" has no distant
  marker and still escalates.

Suppressed flags are reported, not silently dropped: negated_red_flags and
other_experiencer_red_flags on the summary make every non-escalation
auditable.
"""
from __future__ import annotations
import os, re
from .prompts import build_messages, parse_structured_output
from .retrieval import to_citations
from .schemas import PatientSummary

CONDITIONS = ["lower back pain", "back pain", "shoulder impingement", "ankle sprain",
              "knee pain", "neck pain", "sciatica", "tennis elbow", "plantar fasciitis",
              "hip pain", "wrist pain", "frozen shoulder"]
EXERCISES = ["glute bridge", "bird dog", "dead bug", "cat-cow", "band external rotation",
             "wall slides", "pendulum exercises", "calf raises", "step-ups",
             "balance drills", "scapular control", "core endurance", "single-leg variation",
             "heel slides", "quad sets", "straight leg raise"]
RED_FLAGS = ["numbness", "tingling", "radiating pain", "weakness", "bladder",
             "bowel", "fever", "chest pain", "shortness of breath", "unexplained weight loss",
             "night pain", "trauma", "foot drop", "saddle anaesthesia"]

_NEGATORS_BEFORE = ("no ", "not ", "denies ", "denied ", "without ", "never ",
                    "no longer", "absent", "negative for ")
_NEGATOR_TOKENS_AFTER = {"not", "no", "never", "absent", "resolved", "gone"}
_FAMILY = ("father", "mother", "brother", "sister", "wife", "husband", "son",
           "daughter", "parents", "grandmother", "grandfather", "uncle", "aunt")
_SELF_RE = re.compile(r"\b(i|me|myself)\b")
_HISTORICAL = ("previously", "last month", "last year", "months ago",
               "years ago", "earlier this year")
_STILL_CURRENT = ("still", "currently", "right now", "again")
_CLAUSE_SPLIT_RE = re.compile(r"[.,;]|\b(?:but|however|whereas|although|though)\b")


def _clauses(text_low: str) -> list[tuple[int, int, str]]:
    """(start, end, text) spans split on punctuation/contrastives."""
    spans, start = [], 0
    for m in _CLAUSE_SPLIT_RE.finditer(text_low):
        spans.append((start, m.start(), text_low[start:m.start()]))
        start = m.end()
    spans.append((start, len(text_low), text_low[start:]))
    return [(s, e, t) for s, e, t in spans if t.strip()]


def _clause_of(clauses: list[tuple[int, int, str]], pos: int) -> tuple[int, str]:
    for s, e, t in clauses:
        if s <= pos < e:
            return s, t
    return pos, ""


def _is_other_experiencer(clause: str) -> bool:
    return (any(re.search(rf"\b{f}\b", clause) for f in _FAMILY)
            and not _SELF_RE.search(clause))


def classify_red_flags(transcript: str) -> tuple[list[str], list[str], list[str]]:
    """Return (present, negated_or_historical, other_experiencer) flag lists."""
    low = transcript.lower()
    clauses = _clauses(low)
    present, negated, other = [], [], []
    for term in RED_FLAGS:
        verdict = None
        for m in re.finditer(re.escape(term), low):
            clause_start, clause = _clause_of(clauses, m.start())
            # Position of the term inside its clause, for before/after scope.
            rel = m.start() - clause_start
            before, after = clause[:rel], clause[rel + len(term):]
            if _is_other_experiencer(clause):
                verdict = verdict or "other"
                continue
            after_tokens = re.findall(r"[a-z']+", after)[:4]
            if (any(n in before for n in _NEGATORS_BEFORE)
                    or "resolved" in before
                    or any(t in _NEGATOR_TOKENS_AFTER for t in after_tokens)
                    or (any(h in clause for h in _HISTORICAL)
                        and not any(s in clause for s in _STILL_CURRENT))):
                verdict = verdict or "negated"
                continue
            verdict = "present"  # one present mention outweighs suppressed ones
            break
        if verdict == "present":
            present.append(term)
        elif verdict == "negated":
            negated.append(term)
        elif verdict == "other":
            other.append(term)
    return present, negated, other


def _patient_clauses_text(transcript: str) -> str:
    """Transcript with other-experiencer clauses removed, so a father's
    knee pain does not become the patient's condition."""
    low = transcript.lower()
    kept = [t for _s, _e, t in _clauses(low) if not _is_other_experiencer(t)]
    return ". ".join(kept)


def extract_summary(transcript: str, notes: list[dict]) -> PatientSummary:
    patient_text = _patient_clauses_text(transcript)
    text = patient_text + "\n" + "\n".join(n["text"] for n in notes)
    low = text.lower()
    follow = None
    m = re.search(r"(follow up|review|reassess)[^.]{0,60}", transcript, re.I)
    if m:
        follow = m.group(0).strip().rstrip(".")
        follow = follow[0].upper() + follow[1:]
    present, negated, other = classify_red_flags(transcript)
    return PatientSummary(
        conditions=[c for c in CONDITIONS if c in low],
        exercises=[e for e in EXERCISES if e in low],
        # Red flags come from the current transcript only: a historical note
        # mentioning night pain must not escalate today's session.
        red_flags=present,
        negated_red_flags=negated,
        other_experiencer_red_flags=other,
        follow_up=follow,
        citations=to_citations(notes),
    )

def summarise(transcript: str, notes: list[dict]) -> PatientSummary:
    """Optional LLM path: set LLM_BASE_URL (OpenAI-compatible, e.g. Ollama at
    http://localhost:11434/v1) and LLM_MODEL. Any failure falls back to local.
    The LLM sees the code-switch-normalised transcript; its red_flags are
    replaced by the deterministic clause-aware classification so safety
    behaviour is identical whichever summariser ran."""
    base = os.getenv("LLM_BASE_URL")
    if base:
        try:
            import httpx
            resp = httpx.post(f"{base.rstrip('/')}/chat/completions", timeout=30,
                              json={"model": os.getenv("LLM_MODEL", "qwen2.5:14b"),
                                    "messages": build_messages(transcript, notes),
                                    "temperature": 0})
            resp.raise_for_status()
            summary = parse_structured_output(resp.json()["choices"][0]["message"]["content"])
            summary.citations = to_citations(notes)
            (summary.red_flags, summary.negated_red_flags,
             summary.other_experiencer_red_flags) = classify_red_flags(transcript)
            return summary
        except Exception:
            pass  # deterministic fallback: the service must never hard-fail on the LLM
    return extract_summary(transcript, notes)
