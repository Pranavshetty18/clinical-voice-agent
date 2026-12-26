"""Code-switch normalisation, clause-aware negation/experiencer, ASR noise."""
import random

from fastapi.testclient import TestClient

from app.agent import build_agent
from app.asr_noise import corrupt
from app.codeswitch import normalise
from app.main import app
from app.retrieval import NoteIndex
from app.storage import SessionStore
from app.summary import classify_red_flags, extract_summary

client = TestClient(app)


def run(transcript, patient_id="patient-001"):
    agent = build_agent(NoteIndex(), SessionStore())
    return agent.invoke({"patient_id": patient_id, "transcript": transcript,
                         "trace": []})


# --- lexicon ---------------------------------------------------------------

def test_kannada_negation_and_symptom_mapping():
    r = normalise("Kaalu numbness illa, benne novu kammi ide.")
    assert "leg numbness not" in r.normalised_text.lower()
    assert "back pain" in r.normalised_text.lower()
    assert "kn" in r.detected_languages
    assert any(rep["surface"] == "illa" and rep["canonical"] == "not"
               for rep in r.replacements)


def test_hindi_mapping_and_language_detection():
    r = normalise("Pair mein numbness hai, bukhar nahi hai.")
    assert "leg in numbness is present" in r.normalised_text.lower()
    assert "fever not" in r.normalised_text.lower()
    assert r.detected_languages[0] == "hi"


def test_english_only_detected_as_en_and_unchanged():
    text = "Lower back pain improving. No numbness."
    r = normalise(text)
    assert r.detected_languages == ["en"]
    assert r.normalised_text == text
    assert r.replacements == []


def test_contextual_pair_not_mapped_in_english():
    r = normalise("I bought a pair of shoes for walking.")
    assert "leg" not in r.normalised_text.lower()


def test_unknown_words_pass_through():
    r = normalise("Kaalu xyzzy ide.")
    assert "xyzzy" in r.normalised_text


def test_asr_repairs_split_and_homophone():
    r = normalise("No numb ness, but weekness and chestpain ide.")
    low = r.normalised_text.lower()
    assert "numbness" in low and "weakness" in low and "chest pain" in low
    assert any(rep["language"] == "asr_repair" for rep in r.replacements)


# --- escalation behaviour through the full agent ---------------------------

def test_kannada_negated_flag_does_not_escalate():
    r = run("Kaalu numbness illa, tingling illa. Benne novu kammi aagide.")
    assert r["escalation_required"] is False
    assert set(r["summary"].negated_red_flags) == {"numbness", "tingling"}


def test_hindi_negated_flag_does_not_escalate():
    r = run("Pair mein numbness nahi hai, dard bhi nahi hai.")
    assert r["escalation_required"] is False


def test_kannada_positive_flag_escalates():
    r = run("Kaalu numbness ide.")
    assert r["escalation_required"] is True
    assert "escalate" in r["trace"]


def test_hindi_positive_flag_escalates():
    r = run("Pair mein numbness hai aur kamzori bhi hai.")
    assert r["escalation_required"] is True
    assert set(r["summary"].red_flags) == {"numbness", "weakness"}


def test_contrastive_negation_suppresses_only_first_flag():
    r = run("Numbness illa, aadare tingling ide.")
    assert r["summary"].red_flags == ["tingling"]
    assert r["summary"].negated_red_flags == ["numbness"]
    r2 = run("Dard nahi hai, lekin numbness hai.")
    assert r2["summary"].red_flags == ["numbness"]


def test_historical_resolved_does_not_escalate():
    assert run("Modalu kaalu numbness ittu, eega illa.")["escalation_required"] is False
    assert run("Pehle night pain tha, ab theek ho gaya.",
               "patient-002")["escalation_required"] is False
    # Recent history is not distant history: still escalates.
    assert run("Chest pain last night.")["escalation_required"] is True


def test_family_experiencer_does_not_escalate_patient():
    r = run("My father has chest pain and fever. I have knee pain only.",
            "patient-004")
    assert r["escalation_required"] is False
    assert set(r["summary"].other_experiencer_red_flags) == {"chest pain", "fever"}
    assert "knee pain" in r["summary"].conditions


def test_family_plus_self_positive_still_escalates():
    r = run("Nanna appage ede novu ide, aadare nanage kaalu numbness ide.")
    assert r["summary"].red_flags == ["numbness"]
    assert r["summary"].other_experiencer_red_flags == ["chest pain"]
    # Same clause, family + self: safe side, escalates.
    present, _neg, _other = classify_red_flags(
        "My father and I both have chest pain.")
    assert present == ["chest pain"]


def test_hindi_experiencer_and_self_negation():
    r = run("Mere papa ko bukhar hai, mujhe bukhar nahi hai. Neck pain hai.",
            "patient-005")
    assert r["escalation_required"] is False
    assert "neck pain" in r["summary"].conditions


# --- state / API surface ----------------------------------------------------

def test_state_has_normalised_languages_and_latencies():
    r = run("Kaalu numbness ide. Follow up in one week.")
    assert r["detected_languages"][0] == "kn"
    assert "leg numbness" in r["transcript_normalised"].lower()
    assert r["trace"][2] == "codeswitch_normalise"
    assert set(r["node_latencies_ms"]) == set(r["trace"])
    assert all(ms >= 0 for ms in r["node_latencies_ms"].values())


def test_api_response_exposes_codeswitch_fields():
    resp = client.post("/sessions/text", json={
        "patient_id": "patient-001",
        "transcript": "Benne novu kammi ide, kaalu numbness illa. "
                      "Glute bridge daily. Follow up in three weeks."})
    body = resp.json()
    assert resp.status_code == 200
    assert body["escalation_required"] is False
    assert "kn" in body["detected_languages"]
    assert "back pain" in body["transcript_normalised"].lower()
    assert body["normalisation_replacements"]
    assert body["node_latencies_ms"]["codeswitch_normalise"] >= 0
    assert body["summary"]["negated_red_flags"] == ["numbness"]


def test_summary_backward_compatible_defaults():
    s = extract_summary("Knee pain. Quad sets daily.", [])
    assert s.negated_red_flags == [] and s.other_experiencer_red_flags == []


# --- ASR noise ---------------------------------------------------------------

def test_corruption_is_deterministic_for_seed():
    text = "Leg numbness is present, no fever. Follow up in one week."
    a = corrupt(text, "drop_random_word", random.Random(42))
    b = corrupt(text, "drop_random_word", random.Random(42))
    assert a == b and a != text


def test_corruption_kinds_apply_or_return_none():
    rng = random.Random(42)
    assert corrupt("Numbness is present.", "split_word", rng) == "numb ness is present."
    assert corrupt("No numbness.", "drop_negator", rng, all_sites=True) == "numbness."
    assert corrupt("Knee pain only.", "drop_negator", rng) is None
    assert corrupt("Knee pain only.", "drop_symptom", rng) is None


def test_dropped_negator_flips_escalation_honestly():
    # Information destroyed by ASR cannot be recovered downstream: this is
    # the measured failure mode, asserted so it is never hidden.
    clean = run("No numbness. Back pain mild.")
    assert clean["escalation_required"] is False
    corrupted = corrupt(clean["transcript_normalised"], "drop_negator",
                        random.Random(42), all_sites=True)
    assert run(corrupted)["escalation_required"] is True
