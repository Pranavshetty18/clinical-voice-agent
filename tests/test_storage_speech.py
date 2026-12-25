from app.speech import FasterWhisperBackend, TextTTSBackend, TranscriptBackend, get_stt_backend
from app.storage import SessionStore

def test_mongomock_fallback_roundtrip():
    store = SessionStore(uri=None)
    sid = store.save({"patient_id": "patient-001", "summary": {"conditions": ["back pain"]}})
    assert store.get(sid)["summary"]["conditions"] == ["back pain"]
    assert "mongomock" in store.backend

def test_unreachable_mongo_falls_back():
    store = SessionStore(uri="mongodb://127.0.0.1:1")
    assert "mongomock" in store.backend

def test_stt_default_is_transcript_backend(monkeypatch):
    monkeypatch.delenv("STT_BACKEND", raising=False)
    assert isinstance(get_stt_backend(), TranscriptBackend)

def test_faster_whisper_backend_lazy_no_model_load():
    backend = FasterWhisperBackend("tiny")
    assert backend.name == "faster-whisper" and backend._model is None

def test_text_tts_fallback():
    out = TextTTSBackend().synthesise("hello")
    assert out == {"backend": "text", "audio_base64": None, "text": "hello"}
