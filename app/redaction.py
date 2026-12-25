"""Pre-storage PII redaction. Runs before retrieval, summarisation and storage."""
from __future__ import annotations
import re
_PATTERNS = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "[EMAIL]"),
    (re.compile(r"(\+?\d[\d\s-]{8,}\d)"), "[PHONE]"),
    (re.compile(r"\b\d{4}[- ]?\d{4}[- ]?\d{4}\b"), "[ID-NUMBER]"),
    (re.compile(r"\bmy name is [A-Z][a-z]+(?: [A-Z][a-z]+)?", re.I), "my name is [NAME]"),
]
def redact(text: str) -> str:
    out = text
    for pat, repl in _PATTERNS:
        out = pat.sub(repl, out)
    return out
