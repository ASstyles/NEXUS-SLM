"""Synthetic-fixture unit tests for Independent Blind Evaluation V6 Custodian CLI.

All fixtures live strictly under pytest tmp_path and are NEVER counted as real V6 blind rows.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.evaluation.v6_blind_custodian import (
    assign_double_blind,
    compute_double_blind_iaa,
    record_one_use_invocation,
    validate_cohort,
)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


@pytest.mark.unit
def test_v6_validate_cohort_blocks_pii_synthetic_nc_and_leakage(tmp_path: Path) -> None:
    train_p = tmp_path / "train.jsonl"
    _write_jsonl(train_p, [
        {"id": "tr1", "text": "my payment failed twice for order 1234", "org_id": "org_a"},
    ])
    bad_cohort = tmp_path / "bad_cohort.jsonl"
    _write_jsonl(bad_cohort, [
        {
            "id": "v1",
            "text": "my payment failed twice for order 1234",  # exact overlap
            "language": "english",
            "slice": "v6_blind_natural_en",
            "origin": "synthetic_generated",  # disallowed
            "license": "CC-BY-NC-SA-4.0",  # disallowed
            "ai_judge_label": True,  # disallowed
            "org_id": "org_a",
        },
        {
            "id": "v2",
            "text": "please reach me at alice@example.com or 9876543210",  # unredacted PII
            "language": "hinglish",
            "slice": "v6_blind_unseen_org",
            "origin": "authentic_first_party",
            "license": "first_party_consented",
            "org_id": "org_a",  # overlaps train org
        },
    ])
    res = validate_cohort(bad_cohort, [train_p], enforce_slice_minimums=True)
    assert res["valid"] is False
    assert res["violations"]["origin_or_ai_or_synthetic"] >= 1
    assert res["violations"]["license"] == 1
    assert res["violations"]["pii"] == 1
    assert res["violations"]["exact_overlap"] == 1
    assert res["violations"]["unseen_org_overlap"] == 1
    assert any("2,400" in e or "2400" in e for e in res["errors"])


@pytest.mark.unit
def test_v6_validate_cohort_accepts_clean_minimal_fixture(tmp_path: Path) -> None:
    train_p = tmp_path / "train.jsonl"
    _write_jsonl(train_p, [{"id": "tr1", "text": "cannot log into dashboard portal", "org_id": "org_train"}])
    ok_cohort = tmp_path / "ok_cohort.jsonl"
    _write_jsonl(ok_cohort, [
        {
            "id": "c1",
            "text": "mera account login khul nahi raha otp ke baad",
            "language": "hinglish",
            "slice": "v6_blind_unseen_org",
            "origin": "authentic_first_party",
            "license": "partner_dpa_authorized",
            "org_id": "org_new_partner",
        }
    ])
    res = validate_cohort(ok_cohort, [train_p], enforce_slice_minimums=False)
    assert res["valid"] is True, res["errors"]


@pytest.mark.unit
def test_v6_assign_double_blind_strips_labels_and_separates_reviewers() -> None:
    rows = [
        {"id": "x1", "text": "refund pending", "language": "english", "slice": "v6_blind_natural_en", "category": "refund_request", "model_pred": "billing"},
        {"id": "x2", "text": "mera paisa kat gaya", "language": "hinglish", "slice": "v6_blind_natural_hg", "category": "payment_failure"},
    ]
    assigned = assign_double_blind(rows, {"english": ["r_en1", "r_en2"], "hinglish": ["r_hg1", "r_hg2"]})
    for a in assigned:
        assert "category" not in a and "model_pred" not in a
        assert len(set(a["blind_reviewers"])) == 2

    with pytest.raises(ValueError, match=">= 2"):
        assign_double_blind(rows, {"english": ["only_one"]})


@pytest.mark.unit
def test_v6_iaa_excludes_ai_and_flags_disagreements() -> None:
    anns = [
        {"id": "1", "reviewer_id": "r1", "category": "billing", "priority": "low", "requires_human": False},
        {"id": "1", "reviewer_id": "r2", "category": "billing", "priority": "low", "requires_human": False},
        {"id": "2", "reviewer_id": "r1", "category": "fraud_report", "priority": "critical", "requires_human": True},
        {"id": "2", "reviewer_id": "r2", "category": "fraud_report", "priority": "critical", "requires_human": True},
        # AI-generated record must be excluded
        {"id": "3", "reviewer_id": "ai", "category": "billing", "priority": "low", "requires_human": False, "ai_generated": True},
        {"id": "3", "reviewer_id": "r2", "category": "order_cancel", "priority": "high", "requires_human": True},
    ]
    res = compute_double_blind_iaa(anns, min_kappa=0.80)
    assert res["completed_pairs"] == 2
    assert res["excluded_flagged_or_nonhuman"] == 1
    assert res["passes_iaa_gate"] is True


@pytest.mark.unit
def test_v6_one_use_blind_invocation_lock(tmp_path: Path) -> None:
    lock_p = tmp_path / "lock.json"
    coh = tmp_path / "coh.jsonl"
    pred = tmp_path / "pred.jsonl"
    coh.write_text('{"id":"1"}\n', encoding="utf-8")
    pred.write_text('{"id":"1","pred":"billing"}\n', encoding="utf-8")

    r1 = record_one_use_invocation(lock_p, coh, pred, study_freeze_id="v6_freeze_01")
    assert r1["exposure_status"] == "BLIND_LOCKED_SINGLE_USE"

    with pytest.raises(RuntimeError, match="ONE-USE BLIND LOCK VIOLATION"):
        record_one_use_invocation(lock_p, coh, pred, study_freeze_id="v6_freeze_01")

    r2 = record_one_use_invocation(lock_p, coh, pred, study_freeze_id="v6_freeze_01", allow_exposed_rerun=True)
    assert r2["exposure_status"] == "EXPOSED_BENCHMARK_NOT_BLIND"
    assert r2["invocation_index"] == 2
