from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health_reports_backends():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and "storage_backend" in body

def test_text_session_end_to_end_and_stored():
    r = client.post("/sessions/text", json={
        "patient_id": "patient-001",
        "transcript": "Lower back pain better. No tingling. Bird dog and glute bridge daily. Follow up in three weeks."})
    assert r.status_code == 200
    body = r.json()
    assert body["escalation_required"] is False
    assert body["summary"]["red_flags"] == []
    got = client.get(f"/sessions/{body['session_id']}")
    assert got.status_code == 200
    assert got.json()["patient_id"] == "patient-001"

def test_text_session_escalates_on_red_flags():
    r = client.post("/sessions/text", json={
        "patient_id": "patient-002",
        "transcript": "Shoulder impingement with new tingling and weakness in the arm."})
    assert r.json()["escalation_required"] is True

def test_audio_session_transcript_fallback():
    r = client.post("/sessions/audio",
                    data={"patient_id": "patient-003",
                          "transcript_fallback": "Ankle sprain healing. Calf raises daily. Follow up in two weeks."},
                    files={"audio": ("visit.wav", b"not-real-audio", "audio/wav")})
    assert r.status_code == 200
    assert "ankle sprain" in r.json()["summary"]["conditions"]

def test_audio_without_backend_or_fallback_is_501():
    r = client.post("/sessions/audio", data={"patient_id": "patient-003"},
                    files={"audio": ("visit.wav", b"x", "audio/wav")})
    assert r.status_code == 501

def test_tts_text_fallback_labelled():
    r = client.post("/tts", json={"text": "Your follow up is in three weeks."})
    assert r.status_code == 200
    assert r.json()["backend"] == "text" and r.json()["audio_base64"] is None

def test_speak_response_includes_speech_block():
    r = client.post("/sessions/text", json={
        "patient_id": "patient-001", "speak_response": True,
        "transcript": "Lower back pain mild. Cat-cow daily. Review in three weeks."})
    assert r.json()["speech"]["backend"] == "text"

def test_unknown_session_404():
    assert client.get("/sessions/does-not-exist").status_code == 404
