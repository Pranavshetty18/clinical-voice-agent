"""FastAPI service: clinical voice-agent prototype (synthetic data only)."""
from __future__ import annotations
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from .agent import build_agent
from .retrieval import NoteIndex
from .schemas import SessionResponse, TextSessionRequest, TTSRequest
from .speech import get_stt_backend, get_tts_backend
from .storage import SessionStore

app = FastAPI(title="Clinical Voice Agent (prototype, synthetic data only)")
index = NoteIndex()
store = SessionStore()
agent = build_agent(index, store)

def _run_session(patient_id: str, transcript: str, speak: bool = False) -> SessionResponse:
    result = agent.invoke({"patient_id": patient_id, "transcript": transcript, "trace": []})
    speech = get_tts_backend().synthesise(result["response_text"]) if speak else None
    return SessionResponse(
        session_id=result["session_id"], patient_id=patient_id,
        transcript_redacted=result["transcript_redacted"],
        transcript_normalised=result.get("transcript_normalised", ""),
        detected_languages=result.get("detected_languages", []),
        normalisation_replacements=result.get("normalisation_replacements", []),
        summary=result["summary"],
        escalation_required=result["escalation_required"],
        response_text=result["response_text"], speech=speech,
        agent_trace=result["trace"],
        node_latencies_ms=result.get("node_latencies_ms", {}),
        storage_backend=store.backend)

@app.get("/health")
def health():
    return {"status": "ok", "storage_backend": store.backend,
            "stt_backend": get_stt_backend().name, "tts_backend": get_tts_backend().name,
            "disclaimer": "Prototype on synthetic data. Not medical advice; not for clinical use."}

@app.post("/sessions/text", response_model=SessionResponse)
def create_text_session(req: TextSessionRequest):
    return _run_session(req.patient_id, req.transcript, req.speak_response)

@app.post("/sessions/audio", response_model=SessionResponse)
async def create_audio_session(patient_id: str = Form(...),
                               transcript_fallback: str | None = Form(None),
                               speak_response: bool = Form(False),
                               audio: UploadFile = File(...)):
    data = await audio.read()
    try:
        transcript = get_stt_backend().transcribe(data, audio.filename or "audio.wav")
    except Exception as exc:
        if not transcript_fallback:
            raise HTTPException(status_code=501, detail=str(exc))
        transcript = transcript_fallback
    return _run_session(patient_id, transcript, speak_response)

@app.get("/sessions/{session_id}")
def get_session(session_id: str):
    doc = store.get(session_id)
    if not doc:
        raise HTTPException(status_code=404, detail="session not found")
    return doc

@app.get("/patients/{patient_id}/sessions")
def list_sessions(patient_id: str):
    return store.list_for_patient(patient_id)

@app.post("/tts")
def text_to_speech(req: TTSRequest):
    return get_tts_backend().synthesise(req.text)
