"""Versioned prompt engineering for the clinical summariser.

Prompts are code: versioned, reviewed, and tested. The same schema is used by
the deterministic local summariser and by the optional LLM backend, so swapping
backends never changes the output contract.
"""
from __future__ import annotations
import json
from .schemas import PatientSummary

PROMPT_VERSION = "clinical-summary-v1.1"

SYSTEM_PROMPT = """You are a clinical documentation assistant for a physiotherapy clinic.
Extract a structured patient summary from the visit transcript and retrieved notes.
Rules:
- Only extract facts stated in the text. Never invent conditions, exercises or dates.
- The transcript is code-switch-normalised (romanised Kannada/Hindi mapped to
  English), so negation may be postposed: "leg numbness not" means NO numbness.
- A symptom that is negated ("no numbness", "numbness not", "denies tingling",
  "pain resolved") is NOT a red flag. Only report red flags that are present.
- A symptom belonging to a family member ("my father chest pain is present")
  is not the patient's red flag.
- Cite retrieved notes by note_id for every fact taken from them.
- Output ONLY JSON matching the schema. No prose outside the JSON."""

FEW_SHOT_EXAMPLES = [
    {
        "input": "Patient reports lower back pain. No numbness in the legs. "
                 "Doing glute bridge and bird dog daily. Follow up in three weeks.",
        "output": {"conditions": ["lower back pain"],
                   "exercises": ["glute bridge", "bird dog"],
                   "red_flags": [], "follow_up": "Follow up in three weeks"},
    },
    {
        "input": "Back pain less has become. Leg numbness not, but tingling "
                 "is present. Glute bridge daily. Follow up in one week.",
        "output": {"conditions": ["back pain"],
                   "exercises": ["glute bridge"],
                   "red_flags": ["tingling"], "follow_up": "Follow up in one week"},
    },
    {
        "input": "Shoulder impingement, new tingling down the arm since yesterday. "
                 "Band external rotation prescribed. Review in one week.",
        "output": {"conditions": ["shoulder impingement"],
                   "exercises": ["band external rotation"],
                   "red_flags": ["tingling"], "follow_up": "Review in one week"},
    },
]

def output_schema() -> dict:
    return PatientSummary.model_json_schema()

def build_messages(transcript: str, context_notes: list[dict]) -> list[dict]:
    """Chat-format messages for an OpenAI-compatible / Ollama endpoint."""
    context = "\n".join(f"[{n['note_id']}] {n['text']}" for n in context_notes) or "(none)"
    few_shot = "\n\n".join(
        f"Example input: {e['input']}\nExample output: {json.dumps(e['output'])}"
        for e in FEW_SHOT_EXAMPLES)
    user = (f"Schema:\n{json.dumps(output_schema())}\n\n{few_shot}\n\n"
            f"Retrieved notes:\n{context}\n\nTranscript:\n{transcript}\n\nJSON:")
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user}]

def parse_structured_output(raw: str) -> PatientSummary:
    """Validate LLM output against the schema; raise on anything malformed."""
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end < 0:
        raise ValueError("no JSON object in model output")
    return PatientSummary.model_validate(json.loads(raw[start:end + 1]))
