"""Demo script tests: in-process text sessions (Kannada/Hindi code-switch,
negation, red-flag escalation), summary/trace printing, and graceful
behaviour when the optional audio backend is unavailable."""
from app.agent import build_agent
from app.retrieval import NoteIndex
from app.storage import SessionStore
from scripts.demo import DEMO_CASES, format_result, main, run_demo, run_text_session


def _results():
    agent = build_agent(NoteIndex(), SessionStore())
    return [run_text_session(agent, "patient-001", case["transcript"])
            for case in DEMO_CASES]


def test_demo_cases_cover_kannada_hindi_negation_and_escalation():
    kn_negation, hi_red_flag, contrastive = _results()
    # 1. Kannada postposed negation: denied flags must not escalate.
    assert "kn" in kn_negation["detected_languages"]
    assert kn_negation["escalation_required"] is False
    assert kn_negation["summary"].red_flags == []
    assert set(kn_negation["summary"].negated_red_flags) == {"numbness", "tingling"}
    assert "escalate" not in kn_negation["trace"]
    # 2. Hindi code-switch red flags: must escalate via the escalate node.
    assert "hi" in hi_red_flag["detected_languages"]
    assert hi_red_flag["escalation_required"] is True
    assert set(hi_red_flag["summary"].red_flags) == {"numbness", "weakness"}
    assert "escalate" in hi_red_flag["trace"]
    # 3. Contrastive negation: only the present symptom escalates.
    assert contrastive["escalation_required"] is True
    assert contrastive["summary"].red_flags == ["tingling"]
    assert contrastive["summary"].negated_red_flags == ["numbness"]


def test_format_result_prints_summary_and_trace():
    result = _results()[1]
    text = format_result(DEMO_CASES[1]["title"], DEMO_CASES[1]["transcript"],
                         result, note=DEMO_CASES[1]["note"])
    for expected in ("transcript_normalised:", "summary:", "red_flags:",
                     "numbness, weakness", "negated_red_flags:",
                     "escalation_required:   True", "agent_trace:",
                     "codeswitch_normalise", "safety_check -> escalate",
                     "session_id:"):
        assert expected in text


def test_main_runs_text_demo_in_process(capsys):
    assert main([]) == 0
    out = capsys.readouterr().out
    assert "Kannada code-switch" in out and "Hindi code-switch" in out
    assert "escalation_required:   False" in out  # negation case
    assert "escalation_required:   True" in out   # red-flag cases
    assert "agent_trace:" in out


def test_main_custom_transcript(capsys):
    assert main(["--transcript", "Kaalu numbness ide."]) == 0
    out = capsys.readouterr().out
    assert "Custom text session" in out
    assert "escalation_required:   True" in out


def test_audio_without_stt_backend_falls_back_gracefully(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("STT_BACKEND", raising=False)  # default: no STT model
    audio = tmp_path / "visit.wav"
    audio.write_bytes(b"not-real-audio")
    assert main(["--audio", str(audio)]) == 0
    out = capsys.readouterr().out
    assert "Could not transcribe" in out
    assert "STT_BACKEND=faster-whisper" in out
    assert "requirements-optional.txt" in out
    assert "Falling back to the built-in text demo" in out
    assert "Kannada code-switch" in out  # text demo still ran, no crash


def test_audio_with_transcript_fallback_uses_it(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("STT_BACKEND", raising=False)
    audio = tmp_path / "visit.wav"
    audio.write_bytes(b"not-real-audio")
    assert main(["--audio", str(audio), "--transcript-fallback",
                 "Pair mein numbness nahi hai."]) == 0
    out = capsys.readouterr().out
    assert "transcript fallback" in out
    assert "escalation_required:   False" in out  # Hindi negation honoured


def test_audio_with_working_backend_runs_transcribed_session(tmp_path, capsys):
    class FakeSTT:
        name = "fake-stt"

        def transcribe(self, audio: bytes, filename: str = "audio.wav") -> str:
            assert audio == b"fake-audio-bytes" and filename == "visit.wav"
            return "Ede novu ide."  # Kannada: chest pain is present

    audio = tmp_path / "visit.wav"
    audio.write_bytes(b"fake-audio-bytes")
    assert run_demo(audio_path=audio, stt_backend=FakeSTT()) == 0
    out = capsys.readouterr().out
    assert "STT backend: fake-stt" in out
    assert "chest pain" in out
    assert "escalation_required:   True" in out


def test_audio_missing_file_is_a_clean_error(capsys):
    assert main(["--audio", "no-such-file.wav"]) == 2
    captured = capsys.readouterr()
    assert "audio file not found" in captured.err
    assert "Traceback" not in captured.err
