"""Unit tests for Human Evaluation Administrative Operations CLI (synthetic fixtures under tmp_path)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from evaluation.canonical_store import CanonicalAnnotationStore
from evaluation.inter_annotator_agreement import write_annotation_template_csv
from scripts.evaluation.human_eval_ops import (
    build_combined_status,
    generate_reminder_drafts,
    summarize_recruitment_tracker,
    validate_human_eval_readiness,
)


def _seed_store(tmp_path: Path) -> tuple[Path, Path, CanonicalAnnotationStore]:
    csv_p = tmp_path / "ann.csv"
    db_p = tmp_path / "ann.sqlite3"
    write_annotation_template_csv(csv_p)
    store = CanonicalAnnotationStore(csv_p, db_path=db_p)
    return csv_p, db_p, store


@pytest.mark.unit
def test_reminder_drafts_exclude_withdrawn_and_revoked_reviewers(tmp_path: Path) -> None:
    csv_p, db_p, store = _seed_store(tmp_path)
    store.onboard_reviewer(
        annotator_id="rev_en_active",
        role="annotator_a",
        languages=["english"],
        consent_acknowledged=True,
        coi_declared=True,
        no_ai_agreed=True,
        eligibility_verified=True,
        qualification_score=9,
        qualification_safety_passed=True,
        enforce_qualification=True,
    )
    store.onboard_reviewer(
        annotator_id="rev_en_withdrawn",
        role="annotator_b",
        languages=["english"],
        consent_acknowledged=True,
        coi_declared=True,
        no_ai_agreed=True,
        eligibility_verified=True,
        qualification_score=9,
        qualification_safety_passed=True,
        enforce_qualification=True,
    )
    store.onboard_reviewer(
        annotator_id="rev_en_revoked",
        role="annotator_b",
        languages=["english"],
        consent_acknowledged=True,
    )
    store.assign_balanced_cohort(seed=42, target_cohorts=["english"])
    store.withdraw_reviewer(annotator_id="rev_en_withdrawn", reason="schedule_conflict")
    store.revoke_reviewer_token(annotator_id="rev_en_revoked", reason="test_revoke")

    drafts = generate_reminder_drafts(csv_path=csv_p, db_path=db_p)
    ids = [d["annotator_id"] for d in drafts]
    assert "rev_en_active" in ids
    assert "rev_en_withdrawn" not in ids
    assert "rev_en_revoked" not in ids
    assert all(d["send_authorized"] is False for d in drafts)


@pytest.mark.unit
def test_summarize_tracker_and_combined_status_never_inflate(tmp_path: Path) -> None:
    csv_p, db_p, _ = _seed_store(tmp_path)
    tr_p = tmp_path / "tracker.csv"
    with tr_p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["organization", "outreach_status", "response_status"])
        w.writeheader()
        w.writerow({"organization": "Org A", "outreach_status": "NOT_CONTACTED", "response_status": "NOT_CONTACTED"})
        w.writerow({"organization": "Org B", "outreach_status": "SENT", "response_status": "ACCEPTED"})
    v6_p = tmp_path / "v6.json"
    v6_p.write_text(json.dumps({"status": "PROTOCOL_DEFINED_AWAITING_GENUINE_DATA", "collected_blind_rows": 0, "minimum_target_rows": 2400}), encoding="utf-8")

    rec = summarize_recruitment_tracker(tr_p)
    assert rec["prospects_total"] == 2 and rec["outreach_sent"] == 1 and rec["accepted"] == 1

    st = build_combined_status(csv_path=csv_p, db_path=db_p, tracker_path=tr_p, v6_path=v6_p)
    assert st["gap02_primary"]["individual_submissions"] == 0
    assert st["v6_blind"]["required_double_annotations"] == 4800
    assert st["external_send_performed"] is False


@pytest.mark.unit
def test_validate_human_eval_readiness_blocks_premature_complete(tmp_path: Path) -> None:
    csv_p, db_p, _ = _seed_store(tmp_path)
    v6_p = tmp_path / "v6.json"
    v6_p.write_text(json.dumps({"collected_blind_rows": 0, "minimum_target_rows": 2400, "custodian_role": "INDEPENDENT_EVALUATION_CUSTODIAN_TBD"}), encoding="utf-8")
    r_p = tmp_path / "readiness.json"
    r_p.write_text(json.dumps({
        "gates": {
            "primary_human_evaluation": {"status": "COMPLETE_VERIFIED", "evidence_path": "evaluation/iaa_summary.json"},
            "v6_blind_evaluation": {"status": "COMPLETE_VERIFIED", "evidence_path": "evidence/research/locked_eval_protocol_v6.json"},
            "ethics_and_governance": {"status": "COMPLETE_VERIFIED", "evidence_path": "docs/human_evaluation/CONSENT_AND_ETHICS_CHECKLIST.md", "irb_determination_recorded": False},
            "reviewer_recruitment": {"status": "COMPLETE_VERIFIED", "evidence_path": "docs/human_evaluation/RECRUITMENT_PROTOCOL.md"},
        }
    }), encoding="utf-8")
    res = validate_human_eval_readiness(r_p, csv_path=csv_p, db_path=db_p, v6_path=v6_p, strict=True)
    assert res["valid"] is False
    joined = "\n".join(res["errors"])
    for key in ("primary_human_evaluation", "v6_blind_evaluation", "ethics_and_governance", "reviewer_recruitment"):
        assert key in joined
