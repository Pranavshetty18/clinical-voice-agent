"""LangGraph agent orchestration for a clinical voice session.

Graph:  intake -> redact -> codeswitch_normalise -> retrieve -> summarise
        -> safety_check
        safety_check --(red flags)--> escalate -> store -> respond
        safety_check --(clear)-----> store -> respond

Order matters: PII redaction runs on the raw transcript first; code-switch
normalisation (romanised Kannada/Hindi -> canonical English, app/codeswitch.py)
runs on the *redacted* text, so retrieval, summarisation and the safety check
all see one language and never see PII. Each node is timed; the visited-node
trace and per-node latencies are returned to the caller so orchestration is
observable, which is what makes evals and debugging possible.
"""
from __future__ import annotations
import time
from typing import Dict, List, TypedDict
from langgraph.graph import END, START, StateGraph
from .codeswitch import normalise
from .redaction import redact
from .retrieval import NoteIndex
from .schemas import PatientSummary
from .storage import SessionStore
from .summary import summarise

class AgentState(TypedDict, total=False):
    patient_id: str
    transcript: str
    transcript_redacted: str
    transcript_normalised: str
    detected_languages: List[str]
    normalisation_replacements: list
    retrieved_notes: list
    summary: PatientSummary
    escalation_required: bool
    session_id: str
    response_text: str
    trace: List[str]
    node_latencies_ms: Dict[str, float]

def build_agent(index: NoteIndex, store: SessionStore):
    def timed(name, fn):
        def wrapper(state: AgentState) -> AgentState:
            start = time.perf_counter()
            update = fn(state)
            elapsed_ms = round((time.perf_counter() - start) * 1000, 3)
            update["node_latencies_ms"] = {
                **state.get("node_latencies_ms", {}), name: elapsed_ms}
            return update
        return wrapper

    def intake(state: AgentState) -> AgentState:
        if not state.get("transcript", "").strip():
            raise ValueError("empty transcript")
        return {"trace": state.get("trace", []) + ["intake"]}

    def redact_node(state: AgentState) -> AgentState:
        # PII is removed before retrieval, summarisation or storage ever see it.
        return {"transcript_redacted": redact(state["transcript"]),
                "trace": state["trace"] + ["redact"]}

    def codeswitch_normalise(state: AgentState) -> AgentState:
        result = normalise(state["transcript_redacted"])
        return {"transcript_normalised": result.normalised_text,
                "detected_languages": result.detected_languages,
                "normalisation_replacements": result.replacements,
                "trace": state["trace"] + ["codeswitch_normalise"]}

    def retrieve(state: AgentState) -> AgentState:
        notes = index.search(state["transcript_normalised"],
                             patient_id=state["patient_id"], k=3)
        return {"retrieved_notes": notes, "trace": state["trace"] + ["retrieve"]}

    def summarise_node(state: AgentState) -> AgentState:
        summary = summarise(state["transcript_normalised"], state["retrieved_notes"])
        return {"summary": summary, "trace": state["trace"] + ["summarise"]}

    def safety_check(state: AgentState) -> AgentState:
        return {"escalation_required": bool(state["summary"].red_flags),
                "trace": state["trace"] + ["safety_check"]}

    def escalate(state: AgentState) -> AgentState:
        flags = ", ".join(state["summary"].red_flags)
        return {"response_text": (f"Red-flag symptoms detected ({flags}). "
                                  "This session has been flagged for urgent clinician review. "
                                  "This prototype does not provide medical advice."),
                "trace": state["trace"] + ["escalate"]}

    def store_node(state: AgentState) -> AgentState:
        session_id = store.save({
            "patient_id": state["patient_id"],
            "transcript_redacted": state["transcript_redacted"],
            "transcript_normalised": state["transcript_normalised"],
            "detected_languages": state["detected_languages"],
            "summary": state["summary"].model_dump(),
            "escalation_required": state["escalation_required"],
        })
        return {"session_id": session_id, "trace": state["trace"] + ["store"]}

    def respond(state: AgentState) -> AgentState:
        if state.get("response_text"):
            return {"trace": state["trace"] + ["respond"]}
        s = state["summary"]
        parts = []
        if s.conditions: parts.append("Conditions noted: " + ", ".join(s.conditions) + ".")
        if s.exercises: parts.append("Exercises: " + ", ".join(s.exercises) + ".")
        if s.follow_up: parts.append(s.follow_up + ".")
        return {"response_text": " ".join(parts) or "Session recorded.",
                "trace": state["trace"] + ["respond"]}

    def route_after_safety(state: AgentState) -> str:
        return "escalate" if state["escalation_required"] else "store"

    graph = StateGraph(AgentState)
    for name, fn in [("intake", intake), ("redact", redact_node),
                     ("codeswitch_normalise", codeswitch_normalise),
                     ("retrieve", retrieve), ("summarise", summarise_node),
                     ("safety_check", safety_check), ("escalate", escalate),
                     ("store", store_node), ("respond", respond)]:
        graph.add_node(name, timed(name, fn))
    graph.add_edge(START, "intake")
    graph.add_edge("intake", "redact")
    graph.add_edge("redact", "codeswitch_normalise")
    graph.add_edge("codeswitch_normalise", "retrieve")
    graph.add_edge("retrieve", "summarise")
    graph.add_edge("summarise", "safety_check")
    graph.add_conditional_edges("safety_check", route_after_safety,
                                {"escalate": "escalate", "store": "store"})
    graph.add_edge("escalate", "store")
    graph.add_edge("store", "respond")
    graph.add_edge("respond", END)
    return graph.compile()
