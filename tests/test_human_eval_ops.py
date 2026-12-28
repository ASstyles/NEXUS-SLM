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
    evaluate_v6_completion,
    generate_reminder_drafts,
    render_outreach_packets,
    render_v6_final_report_md,
    screen_applicant_batch,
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


def _passing_quiz() -> dict[str, dict[str, object]]:
    quiz = json.loads(
        (Path(__file__).resolve().parents[1] / "evaluation" / "human_evaluation" / "recruitment_package" / "qualification_assessment.json").read_text(encoding="utf-8")
    )
    return {
        it["id"]: {
            "category": it["expected_category"],
            "priority": it["expected_priority"],
            "requires_human": it["expected_requires_human"],
        }
        for it in quiz["items"]
    }


@pytest.mark.unit
def test_screen_applicant_batch_enforces_pii_synthetic_dedup_safety_and_pairing() -> None:
    good_q = _passing_quiz()
    unsafe_q = _passing_quiz()
    unsafe_q["qual_03"]["requires_human"] = False

    apps = [
        {"annotator_id": "rev_en_01", "role": "annotator_a", "languages": ["english"], "consent_acknowledged": True, "coi_declared": True, "no_ai_agreed": True, "eligibility_verified": True, "quiz_responses": good_q},
        {"annotator_id": "rev_en_02", "role": "annotator_b", "languages": ["english"], "consent_acknowledged": True, "coi_declared": True, "no_ai_agreed": True, "eligibility_verified": True, "quiz_responses": good_q},
        {"annotator_id": "rev_en_01", "role": "annotator_b", "languages": ["english"], "consent_acknowledged": True, "coi_declared": True, "no_ai_agreed": True, "eligibility_verified": True, "quiz_responses": good_q},  # duplicate
        {"annotator_id": "gpt_helper_01", "role": "annotator_a", "languages": ["hindi"], "consent_acknowledged": True, "coi_declared": True, "no_ai_agreed": True, "eligibility_verified": True, "quiz_responses": good_q},  # synthetic
        {"annotator_id": "rev_hi_pii", "email": "leak@example.com", "role": "annotator_a", "languages": ["hindi"], "consent_acknowledged": True, "coi_declared": True, "no_ai_agreed": True, "eligibility_verified": True, "quiz_responses": good_q},  # raw PII
        {"annotator_id": "rev_hi_unsafe", "role": "annotator_a", "languages": ["hindi"], "consent_acknowledged": True, "coi_declared": True, "no_ai_agreed": True, "eligibility_verified": True, "quiz_responses": unsafe_q},  # safety fail
        {"annotator_id": "adj_01", "role": "adjudicator", "languages": ["english", "hindi", "hinglish"], "consent_acknowledged": True, "coi_declared": True, "no_ai_agreed": True, "eligibility_verified": True, "quiz_responses": good_q},
    ]
    res = screen_applicant_batch(apps)
    assert res["qualified_count"] == 3
    assert res["rejected_or_deferred_count"] == 4
    assert res["db_modified"] is False
    assert res["language_pairing_plan"]["english"]["ready"] is True
    assert len(set(res["language_pairing_plan"]["english"]["assigned_reviewers"])) == 2
    assert res["staffing_deficits"] == {"english": 0, "hindi": 2, "hinglish": 2, "adjudicator": 0}
    assert res["gap02_roster_ready"] is False
    assert "leak@example.com" not in json.dumps(res)


@pytest.mark.unit
def test_render_outreach_packets_covers_tracker_without_sending(tmp_path: Path) -> None:
    tr = tmp_path / "tracker.csv"
    tr.write_text(
        "prospect_id,organization,department_or_group,official_public_contact,language_expertise,channel_type,v6_custodian_candidate,public_pricing_or_terms\n"
        "REC-01,Test University,NLP Lab,lab@test.edu,\"Hindi, Hinglish\",academic_govt,yes,Academic\n"
        "PRO-01,Test Vendor,Data Ops,sales@vendor.com,\"English, Hindi\",professional_vendor,no,$8/hr + 33.3%\n",
        encoding="utf-8",
    )
    pkts = render_outreach_packets(tr)
    assert len(pkts) == 2
    assert all(p["send_authorized"] is False and p["sent"] is False for p in pkts)
    assert "arm's-length" in pkts[0]["body"]
    assert "RFP Inquiry" in pkts[1]["subject"] and "$8/hr + 33.3%" in pkts[1]["body"]


@pytest.mark.unit
def test_v6_status_report_refuses_premature_final_and_passes_when_complete(tmp_path: Path) -> None:
    v6 = tmp_path / "v6.json"
    v6.write_text(json.dumps({"status": "PROTOCOL_DEFINED_AWAITING_GENUINE_DATA", "custodian_role": "INDEPENDENT_EVALUATION_CUSTODIAN_TBD", "minimum_target_rows": 2400, "collected_blind_rows": 0}), encoding="utf-8")
    blocked = evaluate_v6_completion(v6_path=v6)
    assert blocked["all_gates_passed"] is False
    assert blocked["status"] == "BLOCKED_EXTERNAL"
    with pytest.raises(ValueError, match="REFUSED"):
        render_v6_final_report_md(blocked)

    # Now verify full pass on isolated synthetic fixture under tmp_path
    v6.write_text(json.dumps({"status": "ACTIVE_BLIND_LOCKED", "custodian_role": "External University Lab QA", "minimum_target_rows": 2400, "collected_blind_rows": 2400}), encoding="utf-8")
    cv = tmp_path / "cohort_val.json"
    cv.write_text(json.dumps({
        "valid": True,
        "row_count": 2400,
        "slice_counts": {
            "v6_blind_natural_en": 500,
            "v6_blind_natural_hi": 500,
            "v6_blind_natural_hg": 500,
            "v6_blind_unseen_org": 300,
            "v6_blind_future_time": 300,
            "v6_blind_safety_redteam": 300,
        },
    }), encoding="utf-8")
    iaa = tmp_path / "iaa.json"
    iaa.write_text(json.dumps({"completed_pairs": 2400, "kappa_category": 0.85, "kappa_priority_linear": 0.83, "kappa_requires_human": 0.88, "passes_iaa_gate": True}), encoding="utf-8")
    lock = tmp_path / "lock.json"
    lock.write_text(json.dumps([{"exposure_status": "BLIND_LOCKED_SINGLE_USE", "study_freeze_id": "v6_r1"}]), encoding="utf-8")

    ok = evaluate_v6_completion(v6_path=v6, cohort_validation_path=cv, iaa_path=iaa, lock_file=lock)
    assert ok["all_gates_passed"] is True
    assert ok["status"] == "COMPLETE_VERIFIED"
    md = render_v6_final_report_md(ok)
    assert "4800" in md and "External University Lab QA" in md
