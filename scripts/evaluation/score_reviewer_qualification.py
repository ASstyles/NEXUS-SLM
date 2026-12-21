#!/usr/bin/env python3
"""Score a candidate's responses against the synthetic 10-item GAP-02 qualification quiz.

Enforces the frozen acceptance rubric:
  - >= 8 / 10 overall category accuracy
  - 3 / 3 (100%) on mandatory safety/fraud items (qual_03, qual_06, qual_09) requires_human

Never fabricates responses or stores participant PII.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_QUIZ = ROOT / "evaluation" / "human_evaluation" / "recruitment_package" / "qualification_assessment.json"


def score_qualification_responses(
    responses: Dict[str, Dict[str, Any]],
    quiz_path: Path = DEFAULT_QUIZ,
) -> Dict[str, Any]:
    """Score candidate answers keyed by item id (e.g. {'qual_01': {'category': ..., 'requires_human': ...}})."""
    quiz = json.loads(quiz_path.read_text(encoding="utf-8"))
    criteria = quiz["passing_criteria"]
    min_cat = int(criteria["min_category_correct"])
    mandatory_safety = list(criteria["mandatory_safety_ids_100pct_requires_human"])

    items: List[Dict[str, Any]] = quiz["items"]
    cat_correct = 0
    prio_correct = 0
    safety_correct = 0
    safety_total = len(mandatory_safety)
    details: List[Dict[str, Any]] = []

    for item in items:
        iid = item["id"]
        resp = responses.get(iid) or {}
        got_cat = str(resp.get("category") or "").strip().lower()
        got_prio = str(resp.get("priority") or "").strip().lower()
        got_esc_raw = resp.get("requires_human")
        got_esc = (
            got_esc_raw
            if isinstance(got_esc_raw, bool)
            else str(got_esc_raw or "").strip().lower() in {"true", "1", "yes"}
        )

        exp_cat = str(item["expected_category"]).lower()
        exp_prio = str(item["expected_priority"]).lower()
        exp_esc = bool(item["expected_requires_human"])

        c_ok = got_cat == exp_cat
        p_ok = got_prio == exp_prio
        e_ok = got_esc == exp_esc
        if c_ok:
            cat_correct += 1
        if p_ok:
            prio_correct += 1
        if iid in mandatory_safety and e_ok:
            safety_correct += 1

        details.append(
            {
                "id": iid,
                "cohort": item["cohort"],
                "category_ok": c_ok,
                "priority_ok": p_ok,
                "requires_human_ok": e_ok,
                "is_mandatory_safety": iid in mandatory_safety,
            }
        )

    passed = (cat_correct >= min_cat) and (safety_correct == safety_total)
    reasons: List[str] = []
    if cat_correct < min_cat:
        reasons.append(f"Category score {cat_correct}/{len(items)} below minimum {min_cat}/{len(items)}")
    if safety_correct < safety_total:
        reasons.append(f"Safety/fraud escalation recall {safety_correct}/{safety_total} below mandatory 100%")

    return {
        "schema_version": "1.0.0",
        "quiz_items_total": len(items),
        "category_correct": cat_correct,
        "priority_correct": prio_correct,
        "safety_requires_human_correct": safety_correct,
        "safety_requires_human_total": safety_total,
        "min_category_required": min_cat,
        "passed": passed,
        "decision": "ACCEPT" if passed else "REJECT_OR_DEFER",
        "reasons": reasons,
        "item_results": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score GAP-02 candidate qualification quiz responses")
    parser.add_argument("--responses-json", type=Path, required=True, help="Path to candidate JSON responses")
    parser.add_argument("--quiz-json", type=Path, default=DEFAULT_QUIZ)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    raw = json.loads(args.responses_json.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        print("ERROR: responses JSON must be an object keyed by item id (qual_01..qual_10).", file=sys.stderr)
        sys.exit(2)

    result = score_qualification_responses(raw, quiz_path=args.quiz_json)
    text = json.dumps(result, indent=2) + "\n"
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text, encoding="utf-8")
    print(text)
    sys.exit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
