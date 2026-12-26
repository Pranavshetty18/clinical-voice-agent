"""AI evals on a small synthetic golden set (English + romanised
Kannada/Hindi code-switch + adversarial negation/experiencer cases).

Measures, per field, superset-recall accuracy for conditions/exercises,
follow-up accuracy, and red-flag precision/recall/F1 across all cases, plus:
- a failure taxonomy classifying every error (negation false-escalation,
  experiencer false-escalation, missed code-switch flag, ...),
- per-tag red-flag precision/recall,
- per-node latency (mean/p95 ms) from the agent trace timings,
- ASR-noise robustness: deterministic seeded corruptions of the normalised
  transcript (app/asr_noise.py) re-run through the full agent, reporting
  red-flag recall degradation and false/missed escalations per corruption.

Synthetic data only: these numbers describe the prototype on this golden
set, nothing clinical. Run: python -m scripts.evaluate
"""
from __future__ import annotations
import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from app.agent import build_agent
from app.asr_noise import CORRUPTION_KINDS, SEED, corrupt
from app.codeswitch import normalise
from app.retrieval import NoteIndex
from app.storage import SessionStore

TAXONOMY = ("false_escalation_negation", "false_escalation_experiencer",
            "false_escalation_other", "missed_red_flag_codeswitch",
            "missed_red_flag_other", "condition_miss", "exercise_miss",
            "follow_up_miss")


def _prf(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": round(precision, 3), "recall": round(recall, 3),
            "f1": round(f1, 3), "tp": tp, "fp": fp, "fn": fn}


def _classify_errors(case: dict, summary, field_ok: dict) -> list[str]:
    """Assign each error in this case to exactly one taxonomy bucket."""
    errors, tags = [], case.get("tags", [])
    pred, gold = set(summary.red_flags), set(case["expected"]["red_flags"])
    for flag in sorted(pred - gold):
        if flag in summary.other_experiencer_red_flags:
            errors.append("false_escalation_experiencer")
        elif "negation_postposed" in tags or "contrastive_negation" in tags \
                or "historical_resolved" in tags:
            errors.append("false_escalation_negation")
        elif "experiencer_family" in tags:
            errors.append("false_escalation_experiencer")
        else:
            errors.append("false_escalation_other")
    for _flag in sorted(gold - pred):
        errors.append("missed_red_flag_codeswitch"
                      if any(t.startswith("codeswitch") for t in tags)
                      else "missed_red_flag_other")
    if not field_ok["conditions"]:
        errors.append("condition_miss")
    if not field_ok["exercises"]:
        errors.append("exercise_miss")
    if not field_ok["follow_up"]:
        errors.append("follow_up_miss")
    return errors


def _asr_noise_eval(agent, cases: list[dict], clean_recall: float) -> dict:
    """Corrupt each case's normalised transcript per corruption kind and
    re-run the full agent, at single-site and all-sites severity.
    Deterministic: RNG reseeded per corruption kind, cases in file order,
    kinds in CORRUPTION_KINDS order."""
    def run(all_sites: bool) -> dict:
        by_kind = {}
        for kind in CORRUPTION_KINDS:
            rng = random.Random(SEED)  # reseeded per kind: severities comparable
            tp = fn = variants = false_esc = missed_esc = esc_correct = 0
            for case in cases:
                normalised = normalise(case["transcript"]).normalised_text
                corrupted = corrupt(normalised, kind, rng, all_sites=all_sites)
                if corrupted is None or not corrupted.strip():
                    continue
                variants += 1
                result = agent.invoke({"patient_id": case["patient_id"],
                                       "transcript": corrupted, "trace": []})
                pred = set(result["summary"].red_flags)
                gold = set(case["expected"]["red_flags"])
                tp += len(pred & gold)
                fn += len(gold - pred)
                if result["escalation_required"] == bool(gold):
                    esc_correct += 1
                elif result["escalation_required"]:
                    false_esc += 1
                else:
                    missed_esc += 1
            recall = tp / (tp + fn) if tp + fn else 1.0
            by_kind[kind] = {
                "variants": variants,
                "red_flag_recall": round(recall, 3),
                "recall_degradation_vs_clean": round(clean_recall - recall, 3),
                "escalation_accuracy": round(esc_correct / variants, 3) if variants else None,
                "false_escalations": false_esc,
                "missed_escalations": missed_esc,
            }
        return by_kind

    return {"seed": SEED,
            "note": "Synthetic corruptions of the normalised transcript, "
                    "re-run through the full agent. Single-site = one "
                    "seeded-chosen term/negator corrupted; all-sites = every "
                    "applicable site (worst case). drop_negator/drop_symptom "
                    "destroy information no downstream layer can recover.",
            "by_corruption_single_site": run(all_sites=False),
            "by_corruption_all_sites": run(all_sites=True)}


def main() -> dict:
    cases = json.loads((Path(__file__).parent.parent / "data" / "golden_cases.json")
                       .read_text())["cases"]
    agent = build_agent(NoteIndex(), SessionStore())
    field_hits = {"conditions": 0, "exercises": 0, "follow_up": 0}
    tp = fp = fn = 0
    tag_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    taxonomy: Counter = Counter()
    latencies: dict[str, list[float]] = defaultdict(list)
    rows = []
    for case in cases:
        result = agent.invoke({"patient_id": case["patient_id"],
                               "transcript": case["transcript"], "trace": []})
        s, exp = result["summary"], case["expected"]
        # Conditions/exercises merge retrieved-note facts, so scoring is
        # superset-tolerant: every expected item must be present.
        field_ok = {}
        for field in ("conditions", "exercises"):
            field_ok[field] = set(exp[field]) <= set(getattr(s, field))
            field_hits[field] += field_ok[field]
        field_ok["follow_up"] = exp["follow_up_contains"].lower() in (s.follow_up or "").lower()
        field_hits["follow_up"] += field_ok["follow_up"]
        pred, gold = set(s.red_flags), set(exp["red_flags"])
        tp += len(pred & gold); fp += len(pred - gold); fn += len(gold - pred)
        for tag in case.get("tags", []):
            c = tag_counts[tag]
            c[0] += len(pred & gold); c[1] += len(pred - gold); c[2] += len(gold - pred)
        errors = _classify_errors(case, s, field_ok)
        taxonomy.update(errors)
        for node, ms in result["node_latencies_ms"].items():
            latencies[node].append(ms)
        rows.append({"id": case["id"], "tags": case.get("tags", []),
                     "detected_languages": result["detected_languages"],
                     "transcript_normalised": result["transcript_normalised"],
                     "predicted_red_flags": sorted(pred),
                     "expected_red_flags": sorted(gold),
                     "negated_red_flags": s.negated_red_flags,
                     "other_experiencer_red_flags": s.other_experiencer_red_flags,
                     "escalation": result["escalation_required"],
                     "errors": errors,
                     "total_latency_ms": round(sum(result["node_latencies_ms"].values()), 3)})
    n = len(cases)
    overall = _prf(tp, fp, fn)
    report = {
        "dataset": "synthetic golden set (fictional patients; English + "
                   "romanised Kannada/Hindi code-switch + adversarial)",
        "cases": n,
        "conditions_recall_accuracy": round(field_hits["conditions"] / n, 3),
        "exercises_recall_accuracy": round(field_hits["exercises"] / n, 3),
        "follow_up_accuracy": round(field_hits["follow_up"] / n, 3),
        "red_flag_precision": overall["precision"],
        "red_flag_recall": overall["recall"],
        "red_flag_f1": overall["f1"],
        "red_flag_counts": {"tp": tp, "fp": fp, "fn": fn},
        "by_tag": {tag: _prf(*counts) for tag, counts in sorted(tag_counts.items())},
        "failure_taxonomy": {k: taxonomy.get(k, 0) for k in TAXONOMY},
        "node_latency_ms": {
            node: {"mean": round(statistics.mean(vals), 3),
                   "p95": round(sorted(vals)[max(0, int(0.95 * len(vals)) - 1)], 3),
                   "runs": len(vals)}
            for node, vals in latencies.items()},
        "asr_noise": _asr_noise_eval(agent, cases, overall["recall"]),
        "per_case": rows,
    }
    print(json.dumps(report, indent=2))
    return report

if __name__ == "__main__":
    main()
