#!/usr/bin/env python3
"""Human Evaluation Administrative Operations & Readiness CLI (GAP-02 + V6).

Integrates existing evaluation components without duplicating them:
  - evaluation.canonical_store.CanonicalAnnotationStore
  - scripts.evaluation.reviewer_progress_dashboard.build_reviewer_progress_report
  - evidence/research/locked_eval_protocol_v6.json
  - reports/human_evaluation/RECRUITMENT_TRACKER.csv

Subcommands:
  - status: unified live readout of GAP-02, V6, and institutional recruitment tracker.
  - draft-reminders: emit polite reminder drafts strictly by pseudonymous ID for ACTIVE
    reviewers with outstanding assignments (excludes WITHDRAWN/REVOKED; never sends mail).
  - validate-readiness: anti-fabrication validator for reports/human_evaluation/human_evaluation_readiness.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluation.reviewer_progress_dashboard import build_reviewer_progress_report  # noqa: E402

DEFAULT_CSV = ROOT / "evaluation" / "annotation_dataset_template.csv"
DEFAULT_TRACKER = ROOT / "reports" / "human_evaluation" / "RECRUITMENT_TRACKER.csv"
DEFAULT_V6 = ROOT / "evidence" / "research" / "locked_eval_protocol_v6.json"
DEFAULT_READINESS = ROOT / "reports" / "human_evaluation" / "human_evaluation_readiness.json"

ALLOWED_STATUSES = {
    "COMPLETE_VERIFIED",
    "IN_PROGRESS",
    "BLOCKED_EXTERNAL",
    "FAILED",
    "NOT_STARTED",
}


def summarize_recruitment_tracker(tracker_path: Path) -> Dict[str, Any]:
    if not tracker_path.is_file():
        return {
            "tracker_exists": False,
            "prospects_total": 0,
            "outreach_sent": 0,
            "responses_received": 0,
            "accepted": 0,
            "declined": 0,
        }
    with tracker_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    sent = sum(1 for r in rows if (r.get("outreach_status") or "").strip().upper() in {"SENT", "DELIVERED", "REPLIED"})
    replied = sum(1 for r in rows if (r.get("response_status") or "").strip().upper() not in {"", "NOT_CONTACTED", "PENDING", "NONE"})
    accepted = sum(1 for r in rows if (r.get("response_status") or "").strip().upper() == "ACCEPTED")
    declined = sum(1 for r in rows if (r.get("response_status") or "").strip().upper() == "DECLINED")
    return {
        "tracker_exists": True,
        "prospects_total": len(rows),
        "outreach_sent": sent,
        "responses_received": replied,
        "accepted": accepted,
        "declined": declined,
    }


def build_combined_status(
    *,
    csv_path: Path = DEFAULT_CSV,
    db_path: Optional[Path] = None,
    tracker_path: Path = DEFAULT_TRACKER,
    v6_path: Path = DEFAULT_V6,
) -> Dict[str, Any]:
    gap02 = build_reviewer_progress_report(csv_path=csv_path, db_path=db_path)
    recruitment = summarize_recruitment_tracker(tracker_path)
    v6: Dict[str, Any] = {}
    if v6_path.is_file():
        v6 = json.loads(v6_path.read_text(encoding="utf-8"))
    return {
        "gap02_primary": {
            "lifecycle_status": gap02["lifecycle_status"],
            "active_primary_reviewers": gap02["active_primary_reviewers"],
            "active_adjudicators": gap02["active_adjudicators"],
            "withdrawn_reviewers": gap02["withdrawn_reviewers"],
            "revoked_reviewers": gap02["revoked_reviewers"],
            "individual_submissions": gap02["total_individual_submissions"],
            "required_individual_submissions": gap02["required_individual_submissions"],
            "paired_annotations": gap02["paired_independent_annotations"],
            "required_paired_annotations": gap02["total_samples"],
            "pending_adjudications": gap02["pending_adjudication_count"],
            "category_kappa": gap02["category_kappa"],
            "priority_linear_kappa": gap02["priority_linear_kappa"],
            "audit_chain_valid": bool(gap02["audit_chain"].get("valid")),
        },
        "v6_blind": {
            "status": v6.get("status", "UNKNOWN"),
            "custodian_role": v6.get("custodian_role", "INDEPENDENT_EVALUATION_CUSTODIAN_TBD"),
            "collected_blind_rows": int(v6.get("collected_blind_rows", 0) or 0),
            "minimum_target_rows": int(v6.get("minimum_target_rows", 2400) or 2400),
            "required_double_annotations": int(v6.get("minimum_target_rows", 2400) or 2400) * 2,
        },
        "recruitment": recruitment,
        "external_send_performed": False,
    }


def generate_reminder_drafts(
    *,
    csv_path: Path = DEFAULT_CSV,
    db_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Build polite, non-deceptive reminder drafts ONLY for ACTIVE reviewers with outstanding work."""
    rep = build_reviewer_progress_report(csv_path=csv_path, db_path=db_path)
    drafts: List[Dict[str, Any]] = []
    for r in rep.get("reviewers", []):
        if r.get("status") != "ACTIVE":
            continue
        outstanding = int(r.get("outstanding_assignments", 0) or 0)
        if outstanding <= 0:
            continue
        aid = r["annotator_id"]
        drafts.append({
            "annotator_id": aid,
            "role": r["role"],
            "languages": r["languages"],
            "outstanding_assignments": outstanding,
            "send_authorized": False,
            "subject": f"NEXUS-SLM Study Reminder: {outstanding} pending ticket(s) for {aid}",
            "body": (
                f"Hello {aid},\n\n"
                f"This is a gentle reminder that you currently have {outstanding} unassigned/unsubmitted ticket(s) "
                "in your blind NEXUS-SLM evaluation queue. Please complete them at your own pace with no AI tools.\n"
                "If your availability has changed or you wish to withdraw at any time, simply reply to the study "
                "coordinator and completed work will be handled per the approved policy.\n\n"
                "Thank you for your contribution."
            ),
        })
    return drafts


def validate_human_eval_readiness(
    readiness_path: Path = DEFAULT_READINESS,
    *,
    csv_path: Path = DEFAULT_CSV,
    db_path: Optional[Path] = None,
    v6_path: Path = DEFAULT_V6,
    strict: bool = False,
) -> Dict[str, Any]:
    errors: List[str] = []
    if not readiness_path.is_file():
        return {"valid": False, "release_ready": False, "errors": [f"Missing readiness file: {readiness_path}"]}

    data = json.loads(readiness_path.read_text(encoding="utf-8"))
    gates = data.get("gates")
    if not isinstance(gates, dict):
        return {"valid": False, "release_ready": False, "errors": ["Missing 'gates' mapping"]}

    gap02 = build_reviewer_progress_report(csv_path=csv_path, db_path=db_path)
    v6 = json.loads(v6_path.read_text(encoding="utf-8")) if v6_path.is_file() else {}
    v6_rows = int(v6.get("collected_blind_rows", 0) or 0)
    v6_target = int(v6.get("minimum_target_rows", 2400) or 2400)

    incomplete: List[str] = []
    for gname, g in gates.items():
        st = str(g.get("status", ""))
        if st not in ALLOWED_STATUSES:
            errors.append(f"{gname}: invalid status '{st}'")
        elif st != "COMPLETE_VERIFIED":
            incomplete.append(gname)
        ev = str(g.get("evidence_path", "")).strip()
        if not ev or not (ROOT / ev).is_file():
            errors.append(f"{gname}: missing evidence_path '{ev}'")

    # Anti-fabrication enforcement against live canonical store & V6 protocol
    p_gate = gates.get("primary_human_evaluation", {})
    if p_gate.get("status") == "COMPLETE_VERIFIED":
        if gap02["total_individual_submissions"] < 600 or gap02["paired_independent_annotations"] < 300:
            errors.append(
                f"primary_human_evaluation: CANNOT be COMPLETE_VERIFIED with "
                f"{gap02['total_individual_submissions']}/600 individual and "
                f"{gap02['paired_independent_annotations']}/300 paired"
            )
        if not gap02["gate_checks"]["kappa_ge_080"]:
            errors.append("primary_human_evaluation: CANNOT be COMPLETE_VERIFIED with kappa < 0.80 or null")
        if not gap02["gate_checks"]["roster_6_primary_1_adjudicator"]:
            errors.append("primary_human_evaluation: CANNOT be COMPLETE_VERIFIED without 6 primary + >=1 adjudicator")

    v_gate = gates.get("v6_blind_evaluation", {})
    if v_gate.get("status") == "COMPLETE_VERIFIED":
        if v6_rows < v6_target:
            errors.append(f"v6_blind_evaluation: CANNOT be COMPLETE_VERIFIED with {v6_rows}/{v6_target} blind rows")
        if "TBD" in str(v6.get("custodian_role", "TBD")).upper():
            errors.append("v6_blind_evaluation: CANNOT be COMPLETE_VERIFIED with unappointed custodian")

    e_gate = gates.get("ethics_and_governance", {})
    if e_gate.get("status") == "COMPLETE_VERIFIED" and not bool(e_gate.get("irb_determination_recorded", False)):
        errors.append("ethics_and_governance: CANNOT be COMPLETE_VERIFIED without irb_determination_recorded=true")

    r_gate = gates.get("reviewer_recruitment", {})
    if r_gate.get("status") == "COMPLETE_VERIFIED" and (
        gap02["active_primary_reviewers"] < 6 or gap02["active_adjudicators"] < 1
    ):
        errors.append("reviewer_recruitment: CANNOT be COMPLETE_VERIFIED without 6 active primary + >=1 adjudicator")

    release_ready = (len(errors) == 0) and (len(incomplete) == 0)
    if strict and incomplete:
        for gn in incomplete:
            errors.append(f"STRICT BLOCK: '{gn}' status='{gates[gn].get('status')}' != COMPLETE_VERIFIED")

    return {
        "valid": len(errors) == 0,
        "release_ready": release_ready,
        "total_gates": len(gates),
        "complete_gates": len(gates) - len(incomplete),
        "incomplete_gates": incomplete,
        "errors": errors,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Human Evaluation Ops & Governance CLI (GAP-02 + V6)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_st = sub.add_parser("status")
    p_st.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    p_st.add_argument("--db", type=Path, default=None)
    p_st.add_argument("--tracker", type=Path, default=DEFAULT_TRACKER)
    p_st.add_argument("--v6", type=Path, default=DEFAULT_V6)

    p_rem = sub.add_parser("draft-reminders")
    p_rem.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    p_rem.add_argument("--db", type=Path, default=None)

    p_val = sub.add_parser("validate-readiness")
    p_val.add_argument("--path", type=Path, default=DEFAULT_READINESS)
    p_val.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    p_val.add_argument("--db", type=Path, default=None)
    p_val.add_argument("--v6", type=Path, default=DEFAULT_V6)
    p_val.add_argument("--strict", action="store_true")

    args = ap.parse_args()
    if args.cmd == "status":
        print(json.dumps(build_combined_status(csv_path=args.csv, db_path=args.db, tracker_path=args.tracker, v6_path=args.v6), indent=2))
        return 0
    if args.cmd == "draft-reminders":
        print(json.dumps({"send_authorized": False, "drafts": generate_reminder_drafts(csv_path=args.csv, db_path=args.db)}, indent=2))
        return 0
    if args.cmd == "validate-readiness":
        res = validate_human_eval_readiness(args.path, csv_path=args.csv, db_path=args.db, v6_path=args.v6, strict=args.strict)
        print(json.dumps(res, indent=2))
        return 0 if res["valid"] else 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
