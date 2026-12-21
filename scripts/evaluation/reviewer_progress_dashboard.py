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
) -> Dict[str, Any]:
    store = CanonicalAnnotationStore(csv_path, db_path=db_path)
    summary = store.get_progress_summary()
    reviewers = store.list_reviewers()
    active_reviewers = [r for r in reviewers if r["status"] == "ACTIVE"]
    paired = int(summary["paired_independent_annotations"])
    total = int(summary["required_annotations"])
    gap02_completed = bool(
        paired >= 300
        and len(active_reviewers) >= 2
        and summary["pending_adjudication_count"] == 0
        and summary["audit_chain"].get("valid")
    )
    return {
        "gap_id": "GAP-02",
        "gap_status": "COMPLETED" if gap02_completed else "NOT_COMPLETED",
        "total_samples": total,
        "paired_independent_annotations": paired,
        "completion_rate": round(paired / max(1, total), 4),
        "assignments_created": summary["assignments_created"],
        "first_annotations_completed": summary["first_annotations_completed"],
        "disagreement_count": summary["disagreement_count"],
        "pending_adjudication_count": summary["pending_adjudication_count"],
        "adjudications_completed": summary["adjudications_completed"],
        "onboarded_reviewers_total": len(reviewers),
        "active_reviewers": len(active_reviewers),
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
        f"GAP-02 Status: {rep['gap_status']} | Paired: {rep['paired_independent_annotations']}/{rep['total_samples']} "
        f"| Active Reviewers: {rep['active_reviewers']} | Pending Adj: {rep['pending_adjudication_count']} "
        f"| Audit Chain Valid: {rep['audit_chain'].get('valid')}"
    )


if __name__ == "__main__":
    main()
