"""Summarisation: deterministic local extractor by default (no API key needed),
optional LLM backend via env vars, both bound to the same Pydantic schema."""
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
_NEGATORS = ("no ", "not ", "denies ", "denied ", "without ", "never ", "resolved",
             "no longer", "absent", "negative for ")

def _present(text_low: str, term: str) -> bool:
    """True if term occurs and is not negated in its local window.
    'no numbness' / 'night pain resolved' must NOT flag."""
    for m in re.finditer(re.escape(term), text_low):
        before = text_low[max(0, m.start() - 30):m.start()]
        after = text_low[m.end():m.end() + 20]
        if any(n in before for n in _NEGATORS) or "resolved" in after:
            continue
        return True
    return False

def extract_summary(transcript: str, notes: list[dict]) -> PatientSummary:
    text = transcript + "\n" + "\n".join(n["text"] for n in notes)
    low = text.lower()
    follow = None
    m = re.search(r"(follow up|review|reassess)[^.]{0,60}", text, re.I)
    if m:
        follow = m.group(0).strip().rstrip(".")
        follow = follow[0].upper() + follow[1:]
    return PatientSummary(
        conditions=[c for c in CONDITIONS if c in low],
        exercises=[e for e in EXERCISES if e in low],
        # Red flags come from the current transcript only: a historical note
        # mentioning night pain must not escalate today's session.
        red_flags=[r for r in RED_FLAGS if _present(transcript.lower(), r)],
        follow_up=follow,
        citations=to_citations(notes),
    )

def summarise(transcript: str, notes: list[dict]) -> PatientSummary:
    """Optional LLM path: set LLM_BASE_URL (OpenAI-compatible, e.g. Ollama at
    http://localhost:11434/v1) and LLM_MODEL. Any failure falls back to local."""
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
            return summary
        except Exception:
            pass  # deterministic fallback: the service must never hard-fail on the LLM
    return extract_summary(transcript, notes)
