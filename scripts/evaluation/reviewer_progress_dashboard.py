"""Live Reviewer Progress & Workload Dashboard for GAP-02 (read-only reporting)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.canonical_store import CanonicalAnnotationStore  # noqa: E402


def build_reviewer_progress_report(
    csv_path: Path = ROOT / "evaluation" / "annotation_dataset_template.csv",
    db_path: Path | None = None,
    min_kappa: float = 0.80,
) -> Dict[str, Any]:
    store = CanonicalAnnotationStore(csv_path, db_path=db_path)
    summary = store.get_progress_summary(sync_csv=False)
    reviewers = store.list_reviewers()
    active_reviewers = [r for r in reviewers if r["status"] == "ACTIVE"]
    active_primary = [r for r in active_reviewers if r["role"] in {"annotator_a", "annotator_b"}]
    active_adjudicators = [r for r in active_reviewers if r["role"] == "adjudicator"]
    withdrawn = [r for r in reviewers if r["status"] == "WITHDRAWN"]
    revoked = [r for r in reviewers if r["status"] == "REVOKED"]

    paired = int(summary["paired_independent_annotations"])
    total = int(summary["required_annotations"])
    total_ind = int(summary.get("total_individual_submissions", 0))
    ck = (summary.get("iaa") or {}).get("cohen_kappa") or {}
    cat_k = (ck.get("category_unweighted") or {}).get("kappa")
    prio_k = (ck.get("priority_linear_weighted") or {}).get("kappa")
    kappa_passed = bool(cat_k is not None and cat_k >= min_kappa and prio_k is not None and prio_k >= min_kappa)

    adjudication_done = bool(
        paired >= 300
        and summary["pending_adjudication_count"] == 0
        and summary["completed_final_annotations"] >= 300
        and summary["provenance_error_count"] == 0
        and summary["audit_chain"].get("valid")
    )
    roster_ok = len(active_primary) >= 6 and len(active_adjudicators) >= 1
    gap02_gate_passed = bool(adjudication_done and roster_ok and kappa_passed)

    if gap02_gate_passed:
        lifecycle_status = "GAP02_COMPLETED_AND_GATE_PASSED"
        gap_status = "COMPLETED"
    elif adjudication_done and not kappa_passed:
        lifecycle_status = "GAP02_COMPLETED_BUT_GATE_FAILED"
        gap_status = "COMPLETED_GATE_FAILED"
    elif paired >= 300 and summary["pending_adjudication_count"] == 0:
        lifecycle_status = "ADJUDICATION_COMPLETE"
        gap_status = "NOT_COMPLETED"
    elif paired >= 300:
        lifecycle_status = "COLLECTION_COMPLETE"
        gap_status = "NOT_COMPLETED"
    elif total_ind > 0 or int(summary.get("drafts_started_count", 0)) > 0:
        lifecycle_status = "COLLECTION_IN_PROGRESS"
        gap_status = "NOT_COMPLETED"
    elif len(active_primary) > 0:
        lifecycle_status = "REVIEWERS_ONBOARDED"
        gap_status = "NOT_COMPLETED"
    else:
        lifecycle_status = "BLOCKED_EXTERNAL_DEPENDENCY"
        gap_status = "NOT_COMPLETED"

    return {
        "gap_id": "GAP-02",
        "gap_status": gap_status,
        "lifecycle_status": lifecycle_status,
        "total_samples": total,
        "required_individual_submissions": total * 2,
        "total_individual_submissions": total_ind,
        "paired_independent_annotations": paired,
        "completion_rate": round(paired / max(1, total), 4),
        "assignments_created": summary["assignments_created"],
        "assignments_accepted": summary.get("assignments_accepted", 0),
        "drafts_started": summary.get("drafts_started_count", 0),
        "outstanding_assignments": summary.get("outstanding_assignments_count", 0),
        "first_annotations_completed": summary["first_annotations_completed"],
        "disagreement_count": summary["disagreement_count"],
        "pending_adjudication_count": summary["pending_adjudication_count"],
        "adjudications_completed": summary["adjudications_completed"],
        "flagged_questionable_count": summary.get("flagged_questionable_count", 0),
        "rejected_count": summary.get("rejected_count", 0),
        "onboarded_reviewers_total": len(reviewers),
        "active_reviewers": len(active_reviewers),
        "active_primary_reviewers": len(active_primary),
        "active_adjudicators": len(active_adjudicators),
        "withdrawn_reviewers": len(withdrawn),
        "revoked_reviewers": len(revoked),
        "category_kappa": cat_k,
        "priority_linear_kappa": prio_k,
        "gate_checks": {
            "roster_6_primary_1_adjudicator": roster_ok,
            "paired_300": paired >= 300,
            "individual_600": total_ind >= 600,
            "zero_pending_adjudications": summary["pending_adjudication_count"] == 0,
            "zero_provenance_errors": summary["provenance_error_count"] == 0,
            "audit_chain_valid": bool(summary["audit_chain"].get("valid")),
            "kappa_ge_080": kappa_passed,
        },
        "cohort_progress": summary["cohort_progress"],
        "audit_chain": summary["audit_chain"],
        "reviewers": reviewers,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Render GAP-02 reviewer progress dashboard")
    parser.add_argument("--csv", type=Path, default=ROOT / "evaluation" / "annotation_dataset_template.csv")
    parser.add_argument("--db", type=Path, default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    rep = build_reviewer_progress_report(csv_path=args.csv, db_path=args.db)
    if args.json:
        print(json.dumps(rep, indent=2))
        return
    print(
        f"GAP-02 Status: {rep['gap_status']} ({rep['lifecycle_status']}) | "
        f"Individual: {rep['total_individual_submissions']}/{rep['required_individual_submissions']} | "
        f"Paired: {rep['paired_independent_annotations']}/{rep['total_samples']} | "
        f"Primary Reviewers: {rep['active_primary_reviewers']} | Adjudicators: {rep['active_adjudicators']} | "
        f"Pending Adj: {rep['pending_adjudication_count']} | "
        f"Audit Chain Valid: {rep['audit_chain'].get('valid')}"
    )


if __name__ == "__main__":
    main()
