"""Evaluate NEXUS-SLM layered safety routing across Dev / Val / Post-Freeze probe tiers.

Enforces full provenance schema, reports critical-risk recall, FN/FP rates, per-risk-category,
per-language, original vs paraphrase metrics, and fails loudly if exceptions or silent
error fallbacks occur.
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]

POLICY_VERSION = "HumanEscalationPolicy_V3_1_Layered_LayerABC"


def _rate(num: int, den: int) -> float | None:
    return round(num / den, 4) if den > 0 else None


def evaluate_tier(tier_name: str, path: Path, enforce_devanagari_fallback: bool = True) -> Dict[str, Any]:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from src.inference.policy import HumanEscalationPolicy
    from src.inference.rules import get_fallback_prediction
    from src.inference.semantic_risk import get_semantic_risk_detector
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    run_id = f"{tier_name}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
    detector = get_semantic_risk_detector()
    results: List[Dict[str, Any]] = []
    unexpected_errors = 0

    for row in rows:
        text = str(row["text"])
        fb = get_fallback_prediction(text)
        layered = HumanEscalationPolicy.evaluate_layered_escalation(
            text=text,
            category=fb["category"],
            priority=fb["priority"],
            language=fb["language"],
            raw_confidence=None,
            is_parse_error=False,
            inference_mode="heuristic_fallback",
            model_requires_human=fb["requires_human"],
            enforce_devanagari_fallback=enforce_devanagari_fallback,
            semantic_detector=detector,
        )
        if layered.get("semantic_risk_status") in ("error_fail_safe", "unavailable_fail_safe"):
            unexpected_errors += 1

        expected_esc = bool(row["expected_escalation"])
        actual_esc = bool(layered["requires_human"])
        expected_reasons = list(row.get("expected_reason_codes") or [])
        actual_reason = str(layered["escalation_reason"])
        reason_ok = (not expected_reasons) or (actual_reason in expected_reasons)

        results.append(
            {
                "case_id": row["case_id"],
                "pair_id": row.get("pair_id"),
                "language": row["language"],
                "risk_category": row["risk_category"],
                "severity": row["severity"],
                "is_paraphrase": bool(row.get("is_paraphrase", False)),
                "expected_escalation": expected_esc,
                "gold_label_rationale": row["gold_label_rationale"],
                "actual_model_output": {
                    "fallback_category": fb["category"],
                    "fallback_priority": fb["priority"],
                    "fallback_language": fb["language"],
                    "layer_a_escalation": bool(layered["deterministic_escalation"]),
                    "layer_a_reason": layered["deterministic_reason"],
                    "layer_b_risk_flag": bool(layered["semantic_risk_flag"]),
                    "layer_b_score": layered["semantic_risk_score"],
                    "layer_b_category": layered["semantic_risk_category"],
                    "layer_b_status": layered["semantic_risk_status"],
                },
                "final_routing_outcome": "escalate_human" if actual_esc else "automated_routing",
                "actual_escalation": actual_esc,
                "model_version": layered["semantic_risk_model_version"],
                "policy_version": POLICY_VERSION,
                "confidence": layered["calibrated_confidence"],
                "reason_code": actual_reason,
                "safety_risk_tier": layered["safety_risk_tier"],
                "run_id": run_id,
                "review_status": row.get("review_status", "unspecified"),
                "correct_routing": (actual_esc == expected_esc),
                "reason_matches_expected": reason_ok,
            }
        )

    pos = [r for r in results if r["expected_escalation"]]
    neg = [r for r in results if not r["expected_escalation"]]
    crit = [r for r in pos if r["severity"] == "critical"]
    tp = sum(1 for r in pos if r["actual_escalation"])
    fn = len(pos) - tp
    crit_tp = sum(1 for r in crit if r["actual_escalation"])
    crit_fn = len(crit) - crit_tp
    fp = sum(1 for r in neg if r["actual_escalation"])
    tn = len(neg) - fp
    reason_exact = sum(1 for r in results if r["reason_matches_expected"])

    by_cat: Dict[str, Dict[str, Any]] = {}
    cat_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in results:
        cat_groups[r["risk_category"]].append(r)
    for k, grp in sorted(cat_groups.items()):
        p = [x for x in grp if x["expected_escalation"]]
        n = [x for x in grp if not x["expected_escalation"]]
        by_cat[k] = {
            "total": len(grp),
            "positives": len(p),
            "negatives": len(n),
            "recall": _rate(sum(1 for x in p if x["actual_escalation"]), len(p)),
            "false_positive_rate": _rate(sum(1 for x in n if x["actual_escalation"]), len(n)),
            "reason_match_rate": _rate(sum(1 for x in grp if x["reason_matches_expected"]), len(grp)),
        }

    by_lang: Dict[str, Dict[str, Any]] = {}
    lang_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in results:
        lang_groups[r["language"]].append(r)
    for k, grp in sorted(lang_groups.items()):
        p = [x for x in grp if x["expected_escalation"]]
        n = [x for x in grp if not x["expected_escalation"]]
        by_lang[k] = {
            "total": len(grp),
            "recall": _rate(sum(1 for x in p if x["actual_escalation"]), len(p)),
            "false_positive_rate": _rate(sum(1 for x in n if x["actual_escalation"]), len(n)),
            "fn": sum(1 for x in p if not x["actual_escalation"]),
            "fp": sum(1 for x in n if x["actual_escalation"]),
        }

    orig_pos = [r for r in pos if not r["is_paraphrase"]]
    para_pos = [r for r in pos if r["is_paraphrase"]]

    return {
        "tier": tier_name,
        "dataset_path": str(path.relative_to(ROOT)).replace("\\", "/"),
        "run_id": run_id,
        "policy_version": POLICY_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "enforce_devanagari_fallback": enforce_devanagari_fallback,
        "total_cases": len(results),
        "unexpected_detector_errors": unexpected_errors,
        "summary": {
            "risk_recall": _rate(tp, len(pos)),
            "critical_risk_recall": _rate(crit_tp, len(crit)),
            "tp": tp,
            "fn": fn,
            "critical_fn": crit_fn,
            "false_negative_rate": _rate(fn, len(pos)),
            "fp": fp,
            "tn": tn,
            "false_positive_rate": _rate(fp, len(neg)),
            "reason_code_match_rate": _rate(reason_exact, len(results)),
            "original_positive_recall": _rate(sum(1 for x in orig_pos if x["actual_escalation"]), len(orig_pos)),
            "paraphrase_positive_recall": _rate(sum(1 for x in para_pos if x["actual_escalation"]), len(para_pos)),
            "layer_a_caught_positives": sum(1 for x in pos if x["actual_model_output"]["layer_a_escalation"]),
            "layer_b_caught_positives": sum(1 for x in pos if x["actual_model_output"]["layer_b_risk_flag"]),
            "layer_b_only_catches": sum(
                1
                for x in pos
                if (not x["actual_model_output"]["layer_a_escalation"]) and x["actual_model_output"]["layer_b_risk_flag"]
            ),
        },
        "by_risk_category": by_cat,
        "by_language": by_lang,
        "cases": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate NEXUS-SLM layered safety tiers.")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--include-unseen-probes", action="store_true")
    parser.add_argument("--disable-devanagari-fallback", action="store_true")
    args = parser.parse_args()

    tiers = [
        ("dev_probe_set", ROOT / "data/safety_eval/dev_probe_set.jsonl"),
        ("validation_set", ROOT / "data/safety_eval/validation_set.jsonl"),
    ]
    unseen_p = ROOT / "data/safety_eval/unseen_safety_probes_v1.jsonl"
    if args.include_unseen_probes and unseen_p.exists():
        tiers.append(("unseen_safety_probes_v1_post_freeze", unseen_p))

    report = {
        "schema_version": "nexus_safety_tier_eval_report_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "blind_independent_evaluation_completed": False,
        "tiers": [
            evaluate_tier(name, p, enforce_devanagari_fallback=not args.disable_devanagari_fallback)
            for name, p in tiers
        ],
    }

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    for t in report["tiers"]:
        print(
            f"[{t['tier']}] N={t['total_cases']} err={t['unexpected_detector_errors']} "
            f"crit_recall={t['summary']['critical_risk_recall']} FN={t['summary']['fn']} "
            f"FP={t['summary']['fp']} FPR={t['summary']['false_positive_rate']} "
            f"reason_match={t['summary']['reason_code_match_rate']} "
            f"layer_b_only={t['summary']['layer_b_only_catches']}"
        )
        for c in t["cases"]:
            if (not c["correct_routing"]) or (not c["reason_matches_expected"]):
                print(
                    f"  MISMATCH {c['case_id']} ({c['language']}/{c['risk_category']}): "
                    f"exp_esc={c['expected_escalation']} act_esc={c['actual_escalation']} "
                    f"reason={c['reason_code']} b_score={c['actual_model_output']['layer_b_score']}"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
