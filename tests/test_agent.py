from app.agent import build_agent
from app.prompts import PROMPT_VERSION, build_messages, parse_structured_output
from app.redaction import redact
from app.retrieval import NoteIndex
from app.storage import SessionStore
from app.summary import extract_summary

def make_agent():
    return build_agent(NoteIndex(), SessionStore())

def test_agent_clear_path_trace():
    r = make_agent().invoke({"patient_id": "patient-001", "trace": [],
        "transcript": "Lower back pain improving. No numbness. Glute bridge daily. Follow up in three weeks."})
    assert r["trace"] == ["intake", "redact", "codeswitch_normalise",
                          "retrieve", "summarise", "safety_check",
                          "store", "respond"]
    assert r["escalation_required"] is False

def test_agent_red_flag_escalation_branch():
    r = make_agent().invoke({"patient_id": "patient-001", "trace": [],
        "transcript": "Back pain with new numbness and radiating pain down the leg."})
    assert "escalate" in r["trace"]
    assert r["escalation_required"] is True
    assert "clinician review" in r["response_text"]

def test_negation_no_numbness_does_not_flag():
    s = extract_summary("Lower back pain. No numbness or tingling in the legs.", [])
    assert s.red_flags == []

def test_negation_resolved_and_denies():
    s = extract_summary("Night pain resolved. Denies weakness. Weakness has resolved.", [])
    assert s.red_flags == []

def test_positive_red_flags_flagged():
    s = extract_summary("Fever and chest pain since yesterday.", [])
    assert set(s.red_flags) == {"fever", "chest pain"}

def test_redaction_removes_email_and_phone():
    out = redact("Contact me at a.b@example.com or +91 98765 43210 please")
    assert "example.com" not in out and "98765" not in out

def test_retrieval_restricted_to_patient():
    notes = NoteIndex().search("shoulder impingement band external rotation",
                               patient_id="patient-001")
    assert all(n["patient_id"] == "patient-001" for n in notes)

def test_summary_structured_fields_and_citations():
    agent = make_agent()
    r = agent.invoke({"patient_id": "patient-002", "trace": [],
        "transcript": "Shoulder impingement, band external rotation going well. Review in four weeks."})
    s = r["summary"]
    assert "shoulder impingement" in s.conditions
    assert "band external rotation" in s.exercises
    assert s.citations and s.citations[0].note_id.startswith("p2-")

def test_prompt_versioning_and_few_shot():
    msgs = build_messages("test transcript", [])
    assert PROMPT_VERSION.startswith("clinical-summary-")
    assert "Example input" in msgs[1]["content"]
    assert "negated" in msgs[0]["content"]

def test_parse_structured_output_validates_schema():
    s = parse_structured_output('noise {"conditions": ["knee pain"], "exercises": [],'
                                ' "red_flags": [], "follow_up": null, "citations": []} tail')
    assert s.conditions == ["knee pain"]

def test_parse_structured_output_rejects_garbage():
    import pytest
    with pytest.raises(Exception):
        parse_structured_output("no json here")
