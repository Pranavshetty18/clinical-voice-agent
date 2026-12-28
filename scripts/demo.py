"""Easy in-process demo: no server, no API keys, no audio hardware needed.

Runs three synthetic text sessions through the real LangGraph agent
(app/agent.py) in this process -- the same code path the FastAPI service
uses, minus HTTP -- and prints each structured summary and agent trace:

1. Kannada code-switch with postposed negation ("numbness illa" = no
   numbness): must NOT escalate; the denied flags are reported as negated.
2. Hindi code-switch with red flags ("pair mein numbness hai aur kamzori
   bhi hai"): must escalate for clinician review.
3. Contrastive negation ("numbness illa, aadare tingling ide" = no
   numbness, but tingling is present): escalates tingling only.

Usage:
    python -m scripts.demo                 # built-in text demo (default)
    python scripts/demo.py                 # same thing
    python -m scripts.demo --transcript "Kaalu numbness ide."
    python -m scripts.demo --audio visit.wav   # optional, see below

Audio is optional: transcription needs the faster-whisper backend
(`pip install -r requirements-optional.txt` and
`STT_BACKEND=faster-whisper`). If that backend is unavailable or fails,
the demo says so plainly and falls back to the text demo (or to
--transcript-fallback if you pass one) instead of crashing.

Synthetic data only. Not medical advice; not for clinical use.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow both `python -m scripts.demo` and `python scripts/demo.py`.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.agent import build_agent  # noqa: E402
from app.retrieval import NoteIndex  # noqa: E402
from app.speech import get_stt_backend  # noqa: E402
from app.storage import SessionStore  # noqa: E402

DEMO_CASES = (
    {
        "title": "1. Kannada code-switch + postposed negation (no escalation)",
        "transcript": ("Benne novu kammi ide, kaalu numbness illa, tingling illa. "
                       "Glute bridge daily maadtini. Follow up in three weeks."),
        "note": "'illa' (not) comes AFTER the symptom: numbness/tingling are "
                "denied, so they land in negated_red_flags, not red_flags.",
    },
    {
        "title": "2. Hindi code-switch + red flags (escalation)",
        "transcript": "Pair mein numbness hai aur kamzori bhi hai. Kamar dard bhi hai.",
        "note": "'hai' = is present, 'kamzori' = weakness: numbness + weakness "
                "are red flags, so the trace goes through the escalate node.",
    },
    {
        "title": "3. Contrastive negation (escalates only what is present)",
        "transcript": "Kaalu numbness illa, aadare tingling ide. Benne novu ide.",
        "note": "No numbness, BUT ('aadare') tingling is present: only "
                "tingling escalates; numbness stays in negated_red_flags.",
    },
)


def run_text_session(agent, patient_id: str, transcript: str) -> dict:
    """One in-process session through the full agent graph."""
    return agent.invoke({"patient_id": patient_id, "transcript": transcript,
                         "trace": []})


def _join(values) -> str:
    return ", ".join(values) if values else "(none)"


def format_result(title: str, transcript: str, result: dict,
                  note: str | None = None,
                  storage_backend: str | None = None) -> str:
    """Human-readable summary + trace for one session result."""
    s = result["summary"]
    replacements = []
    for r in result.get("normalisation_replacements", []):
        item = f"{r['surface']}->{r['canonical']} ({r['language']})"
        if item not in replacements:
            replacements.append(item)
    latencies = result.get("node_latencies_ms", {})
    lines = [
        f"=== {title} ===",
        f"transcript:            {transcript}",
        f"detected_languages:    {_join(result.get('detected_languages', []))}",
        f"transcript_normalised: {result.get('transcript_normalised', '')}",
        f"normalisations:        {_join(replacements)}",
        "summary:",
        f"  conditions:                    {_join(s.conditions)}",
        f"  exercises:                     {_join(s.exercises)}",
        f"  red_flags:                     {_join(s.red_flags)}",
        f"  negated_red_flags:             {_join(s.negated_red_flags)}",
        f"  other_experiencer_red_flags:   {_join(s.other_experiencer_red_flags)}",
        f"  follow_up:                     {s.follow_up or '(none)'}",
        f"  citations:                     {_join([c.note_id for c in s.citations])}",
        f"escalation_required:   {result['escalation_required']}",
        f"response_text:         {result['response_text']}",
        f"agent_trace:           {' -> '.join(result['trace'])}",
        f"node_latencies_ms:     {latencies} "
        f"(total {round(sum(latencies.values()), 3)} ms)",
        f"session_id:            {result['session_id']}"
        + (f"  (storage: {storage_backend})" if storage_backend else ""),
    ]
    if note:
        lines.append(f"why: {note}")
    return "\n".join(lines)


def _run_and_print(agent, patient_id, title, transcript, note, storage_backend, out):
    result = run_text_session(agent, patient_id, transcript)
    out(format_result(title, transcript, result, note=note,
                      storage_backend=storage_backend))
    out("")
    return result


def run_demo(patient_id: str = "patient-001", transcript: str | None = None,
             audio_path: str | Path | None = None,
             transcript_fallback: str | None = None,
             stt_backend=None, out=print, err=None) -> int:
    """Run the demo. Returns a process exit code (0 = demo ran)."""
    if err is None:
        def err(msg):
            print(msg, file=sys.stderr)
    store = SessionStore()
    agent = build_agent(NoteIndex(), store)
    out("Clinical Voice Agent demo (in-process, synthetic data only; "
        "not medical advice)")
    out(f"storage backend: {store.backend}")
    out("")

    if audio_path is not None:
        path = Path(audio_path)
        if not path.is_file():
            err(f"error: audio file not found: {path}")
            return 2
        backend = stt_backend or get_stt_backend()
        try:
            heard = backend.transcribe(path.read_bytes(), path.name).strip()
            if not heard:
                raise RuntimeError("STT backend returned an empty transcript")
        except Exception as exc:  # backend missing/unconfigured/bad audio
            out(f"Could not transcribe {path.name} with STT backend "
                f"'{backend.name}': {exc}")
            out("Real audio transcription is optional. To enable it:")
            out("  pip install -r requirements-optional.txt")
            out(f"  STT_BACKEND=faster-whisper WHISPER_MODEL=tiny "
                f"python -m scripts.demo --audio {path}")
            if transcript_fallback:
                out("Using --transcript-fallback as the transcript instead "
                    "(labelled fallback, not real transcription).")
                out("")
                _run_and_print(agent, patient_id,
                               f"Audio session ({path.name}, transcript fallback)",
                               transcript_fallback, None, store.backend, out)
            else:
                out("Falling back to the built-in text demo below.")
                out("")
                for case in DEMO_CASES:
                    _run_and_print(agent, patient_id, case["title"],
                                   case["transcript"], case["note"],
                                   store.backend, out)
            return 0
        _run_and_print(agent, patient_id,
                       f"Audio session ({path.name}, STT backend: {backend.name})",
                       heard, None, store.backend, out)
        return 0

    if transcript is not None:
        if not transcript.strip():
            err("error: --transcript must not be empty")
            return 2
        _run_and_print(agent, patient_id, "Custom text session", transcript,
                       None, store.backend, out)
        return 0

    for case in DEMO_CASES:
        _run_and_print(agent, patient_id, case["title"], case["transcript"],
                       case["note"], store.backend, out)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="In-process demo of the clinical voice agent "
                    "(synthetic data only). No server required.")
    parser.add_argument("--patient-id", default="patient-001",
                        help="synthetic patient id (default: patient-001)")
    parser.add_argument("--transcript", default=None,
                        help="run one custom text session instead of the "
                             "built-in Kannada/Hindi demo cases")
    parser.add_argument("--audio", default=None, metavar="FILE",
                        help="optional audio file to transcribe first; needs "
                             "STT_BACKEND=faster-whisper (see README), "
                             "otherwise falls back to the text demo")
    parser.add_argument("--transcript-fallback", default=None,
                        help="with --audio: transcript to use if no STT "
                             "backend is available (mirrors the API)")
    args = parser.parse_args(argv)
    return run_demo(patient_id=args.patient_id, transcript=args.transcript,
                    audio_path=args.audio,
                    transcript_fallback=args.transcript_fallback)


if __name__ == "__main__":
    raise SystemExit(main())
