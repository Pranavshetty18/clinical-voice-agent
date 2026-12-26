"""Pydantic schemas: structured output is enforced, never free-text parsed ad hoc."""
from __future__ import annotations
from typing import Dict, List, Optional
from pydantic import BaseModel, Field

class Citation(BaseModel):
    note_id: str
    patient_id: str
    score: float
    excerpt: str

class PatientSummary(BaseModel):
    """The structured-output contract every summariser (local or LLM) must satisfy."""
    conditions: List[str] = Field(default_factory=list)
    exercises: List[str] = Field(default_factory=list)
    red_flags: List[str] = Field(default_factory=list)
    # Suppressed flags, kept for audit: mentioned but negated/historical, or
    # belonging to a family member rather than the patient. Additive fields;
    # older payloads without them still validate.
    negated_red_flags: List[str] = Field(default_factory=list)
    other_experiencer_red_flags: List[str] = Field(default_factory=list)
    follow_up: Optional[str] = None
    citations: List[Citation] = Field(default_factory=list)

class TextSessionRequest(BaseModel):
    patient_id: str
    transcript: str = Field(min_length=1)
    speak_response: bool = False

class SessionResponse(BaseModel):
    session_id: str
    patient_id: str
    transcript_redacted: str
    # Code-switch normalisation audit trail (additive, backward-compatible).
    transcript_normalised: str = ""
    detected_languages: List[str] = Field(default_factory=list)
    normalisation_replacements: List[dict] = Field(default_factory=list)
    summary: PatientSummary
    escalation_required: bool
    response_text: str
    speech: Optional[dict] = None
    agent_trace: List[str]
    node_latencies_ms: Dict[str, float] = Field(default_factory=dict)
    storage_backend: str

class TTSRequest(BaseModel):
    text: str = Field(min_length=1, max_length=1000)
