"""AI evals on a small synthetic golden set.

Measures, per field, exact set-match accuracy for conditions/exercises and
red-flag precision/recall/F1 across all cases. Synthetic data only: these
numbers describe the prototype on this golden set, nothing clinical.
Run: python -m scripts.evaluate
"""
from __future__ import annotations
import json
from pathlib import Path
from app.agent import build_agent
from app.retrieval import NoteIndex
from app.storage import SessionStore

def main() -> dict:
    cases = json.loads((Path(__file__).parent.parent / "data" / "golden_cases.json")
                       .read_text())["cases"]
    agent = build_agent(NoteIndex(), SessionStore())
    field_hits = {"conditions": 0, "exercises": 0, "follow_up": 0}
    tp = fp = fn = 0
    rows = []
    for case in cases:
        result = agent.invoke({"patient_id": case["patient_id"],
                               "transcript": case["transcript"], "trace": []})
        s, exp = result["summary"], case["expected"]
        # Score transcript-derived fields; retrieved-note facts may add true
        # positives, so conditions/exercises use superset-tolerant scoring:
        # every expected item must be present.
        for field in ("conditions", "exercises"):
            if set(exp[field]) <= set(getattr(s, field)):
                field_hits[field] += 1
        if exp["follow_up_contains"].lower() in (s.follow_up or "").lower():
            field_hits["follow_up"] += 1
        # Red flags: score escalation-relevant flags from the transcript only is
        # impossible post-merge, so score the merged summary and report it as such.
        pred, gold = set(s.red_flags), set(exp["red_flags"])
        tp += len(pred & gold); fp += len(pred - gold); fn += len(gold - pred)
        rows.append({"id": case["id"], "predicted_red_flags": sorted(pred),
                     "expected_red_flags": sorted(gold),
                     "escalation": result["escalation_required"]})
    n = len(cases)
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    report = {
        "dataset": "synthetic golden set (fictional patients)",
        "cases": n,
        "conditions_recall_accuracy": round(field_hits["conditions"] / n, 3),
        "exercises_recall_accuracy": round(field_hits["exercises"] / n, 3),
        "follow_up_accuracy": round(field_hits["follow_up"] / n, 3),
        "red_flag_precision": round(precision, 3),
        "red_flag_recall": round(recall, 3),
        "red_flag_f1": round(f1, 3),
        "per_case": rows,
    }
    print(json.dumps(report, indent=2))
    return report

if __name__ == "__main__":
    main()
