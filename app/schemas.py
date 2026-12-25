"""Pydantic schemas: structured output is enforced, never free-text parsed ad hoc."""
from __future__ import annotations
from typing import List, Optional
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
    summary: PatientSummary
    escalation_required: bool
    response_text: str
    speech: Optional[dict] = None
    agent_trace: List[str]
    storage_backend: str

class TTSRequest(BaseModel):
    text: str = Field(min_length=1, max_length=1000)
