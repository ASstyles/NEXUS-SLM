"""Phase A4 full-system GAP-02 human-evaluation verification tests (isolated TEST_FIXTURE only)."""

from __future__ import annotations

import csv
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from evaluation.annotation_dashboard import BlindAnnotationStore, build_fastapi_app
from evaluation.canonical_store import CanonicalAnnotationStore
from evaluation.inter_annotator_agreement import CSV_COLUMNS
from scripts.evaluation.reviewer_progress_dashboard import build_reviewer_progress_report


def _write_fixture_csv(csv_path: Path, n_per_cohort: int = 2) -> None:
    rows = []
    idx = 0
    for cohort in ("english", "hindi", "hinglish"):
        for j in range(n_per_cohort):
            idx += 1
            rows.append({
                "sample_id": f"fix_{cohort[:2]}_{idx:03d}",
                "split": "multilingual_test",
                "cohort": cohort,
                "anonymized_ticket": f"[TEST_FIXTURE] {cohort} ticket #{idx}: UPI payment issue",
                "ground_truth_category": "payment_failure",
                "ground_truth_priority": "high",
                "ground_truth_language": cohort,
                "ground_truth_sentiment": "UNANNOTATED_IN_UPSTREAM_V5",
                "ground_truth_requires_human": "true",
                "nexus_slm_pred_category": "payment_failure",
                "nexus_slm_pred_priority": "high",
                "nexus_slm_pred_language": cohort,
                "nexus_slm_pred_requires_human": "true",
                "nexus_slm_confidence": "0.93",
                "human_annotation_category": "",
                "human_annotation_priority": "",
                "human_annotation_language": "",
                "human_annotation_sentiment": "",
                "human_annotation_requires_human": "",
                "annotator_a_id": "",
                "annotator_a_category": "",
                "annotator_a_priority": "",
                "annotator_a_language": "",
                "annotator_a_sentiment": "",
                "annotator_a_requires_human": "",
                "annotator_a_timestamp": "",
                "annotator_b_id": "",
                "annotator_b_category": "",
                "annotator_b_priority": "",
                "annotator_b_language": "",
                "annotator_b_sentiment": "",
                "annotator_b_requires_human": "",
                "annotator_b_timestamp": "",
                "annotator_id": "",
                "annotation_timestamp": "",
                "adjudication_status": "PENDING",
                "adjudication_notes": "",
            })
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        w.writerows(rows)


def test_gap02_auth_rbac_isolation_and_unauthorized_access(tmp_path: Path, monkeypatch):
    admin_secret = "nexus-test-environment-key-min-32-chars-long"
    monkeypatch.setenv("NEXUS_ADMIN_KEY", admin_secret)
    monkeypatch.setenv("NEXUS_ENFORCE_ADMIN_AUTH", "true")
    from src.utils.config import get_config
    # In case config singleton was already initialized, use its active key or update via env before reload
    cfg_key = get_config().admin_api_key or admin_secret
    admin_headers = {"Authorization": f"Bearer {cfg_key}"}

    csv_p = tmp_path / "fixture.csv"
    db_p = tmp_path / "fixture.sqlite3"
    _write_fixture_csv(csv_p, n_per_cohort=2)
    app = build_fastapi_app(csv_p, db_path=db_p, require_auth=True)
    client = TestClient(app)

    # Unauthorized admin call rejected
    r_no_admin = client.post("/api/admin/reviewers/onboard", json={"annotator_id": "rev_en_01", "role": "annotator_a", "languages": ["english"]})
    assert r_no_admin.status_code in (401, 403)
    r_bad_admin = client.post(
        "/api/admin/reviewers/onboard",
        headers={"Authorization": "Bearer wrong-admin-token-0000"},
        json={"annotator_id": "rev_en_01", "role": "annotator_a", "languages": ["english"]},
    )
    assert r_bad_admin.status_code == 403

    # Consent requirement enforced
    r_no_consent = client.post(
        "/api/admin/reviewers/onboard",
        headers=admin_headers,
        json={"annotator_id": "rev_en_01", "role": "annotator_a", "languages": ["english"], "consent_acknowledged": False},
    )
    assert r_no_consent.status_code == 400

    # Onboard reviewers + adjudicator
    r_a = client.post(
        "/api/admin/reviewers/onboard",
        headers=admin_headers,
        json={"annotator_id": "rev_all_a", "role": "annotator_a", "languages": ["english", "hindi", "hinglish"], "consent_acknowledged": True},
    )
    assert r_a.status_code == 200
    tok_a = r_a.json()["api_token"]

    r_b = client.post(
        "/api/admin/reviewers/onboard",
        headers=admin_headers,
        json={"annotator_id": "rev_all_b", "role": "annotator_b", "languages": ["english", "hindi", "hinglish"], "consent_acknowledged": True},
    )
    assert r_b.status_code == 200
    tok_b = r_b.json()["api_token"]

    r_adj = client.post(
        "/api/admin/reviewers/onboard",
        headers=admin_headers,
        json={"annotator_id": "adj_ind_01", "role": "adjudicator", "languages": ["english", "hindi", "hinglish"], "consent_acknowledged": True},
    )
    assert r_adj.status_code == 200
    tok_adj = r_adj.json()["api_token"]

    # Missing header / wrong token / cross-reviewer isolation
    assert client.get("/api/next", params={"annotator_id": "rev_all_a"}).status_code == 401
    assert client.get("/api/next", params={"annotator_id": "rev_all_a"}, headers={"X-Reviewer-Token": "bad"}).status_code == 403
    assert client.get("/api/next", params={"annotator_id": "rev_all_b"}, headers={"X-Reviewer-Token": tok_a}).status_code == 403
    # Adjudicator cannot call reviewer submit route
    assert client.get("/api/next", params={"annotator_id": "adj_ind_01"}, headers={"X-Reviewer-Token": tok_adj}).status_code == 403

    # Balanced assignment + blinding check
    asgn_r = client.post("/api/admin/assign/balanced", headers=admin_headers, json={"seed": 42})
    assert asgn_r.status_code == 200
    assert asgn_r.json()["assigned_slots"] == 12
    assert asgn_r.json()["unassignable_slots"] == []

    next_a = client.get("/api/next", params={"annotator_id": "rev_all_a"}, headers={"X-Reviewer-Token": tok_a})
    assert next_a.status_code == 200
    item_a = next_a.json()["sample"]
    assert item_a is not None
    assert not any(k.startswith("nexus_slm") or k.startswith("ground_truth") for k in item_a)

    # Cannot submit for someone else's assigned slot
    bad_slot = client.post(
        "/api/submit",
        headers={"X-Reviewer-Token": tok_b},
        json={
            "sample_id": item_a["sample_id"],
            "annotator_id": "rev_all_b",
            "slot": "annotator_a",
            "category": "payment_failure",
            "priority": "high",
            "language": item_a["cohort"],
            "sentiment": "frustrated",
            "requires_human": True,
        },
    )
    assert bad_slot.status_code == 403


def test_gap02_labels_timestamps_duplicates_withdrawal_backup_audit(tmp_path: Path):
    csv_p = tmp_path / "fixture.csv"
    db_p = tmp_path / "fixture.sqlite3"
    _write_fixture_csv(csv_p, n_per_cohort=2)
    store = BlindAnnotationStore(csv_p, db_path=db_p)

    # Session expiration check
    exp_past = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat()
    rev_exp = store.onboard_reviewer(
        annotator_id="rev_expired_01",
        role="annotator_a",
        languages=["english"],
        consent_acknowledged=True,
        expires_at=exp_past,
    )
    with pytest.raises(PermissionError, match="expired"):
        store.authenticate_reviewer(rev_exp["api_token"])

    # Active reviewers
    rev_a1 = store.onboard_reviewer(annotator_id="rev_active_a1", role="annotator_a", languages=["english", "hindi", "hinglish"], token_ttl_hours=24)
    store.onboard_reviewer(annotator_id="rev_active_a2", role="annotator_a", languages=["english", "hindi", "hinglish"], token_ttl_hours=24)
    store.onboard_reviewer(annotator_id="rev_active_b1", role="annotator_b", languages=["english", "hindi", "hinglish"], token_ttl_hours=24)
    store.onboard_reviewer(annotator_id="adj_active_01", role="adjudicator", languages=["english", "hindi", "hinglish"], token_ttl_hours=24)
    assert store.authenticate_reviewer(rev_a1["api_token"])["annotator_id"] == "rev_active_a1"

    # Missing assignment check
    with pytest.raises(KeyError):
        store.accept_assignment(sample_id="fix_en_001", annotator_id="rev_active_a1")

    res = store.assign_balanced_cohort(seed=7)
    assert res["assigned_slots"] == 12

    # Invalid label & invalid timestamp checks
    q_a1 = store.get_assigned_queue("rev_active_a1")
    assert len(q_a1) >= 1
    target_item = q_a1[0]
    with pytest.raises(ValueError, match="Invalid category"):
        store.submit_blind_annotation(
            sample_id=target_item["sample_id"],
            annotator_id="rev_active_a1",
            slot=target_item["assigned_slot"],
            category="made_up_label",
            priority="high",
            language="english",
            sentiment="neutral",
            requires_human=False,
        )
    with pytest.raises(ValueError, match="Invalid ISO-8601"):
        store.submit_blind_annotation(
            sample_id=target_item["sample_id"],
            annotator_id="rev_active_a1",
            slot=target_item["assigned_slot"],
            category="payment_failure",
            priority="high",
            language="english",
            sentiment="neutral",
            requires_human=True,
            submitted_at="not-a-timestamp",
        )
    with pytest.raises(ValueError, match="outside valid collection bounds"):
        store.submit_blind_annotation(
            sample_id=target_item["sample_id"],
            annotator_id="rev_active_a1",
            slot=target_item["assigned_slot"],
            category="payment_failure",
            priority="high",
            language="english",
            sentiment="neutral",
            requires_human=True,
            submitted_at="2099-01-01T00:00:00+00:00",
        )

    # Valid submission + duplicate rejection
    store.submit_blind_annotation(
        sample_id=target_item["sample_id"],
        annotator_id="rev_active_a1",
        slot=target_item["assigned_slot"],
        category="payment_failure",
        priority="high",
        language=target_item["cohort"],
        sentiment="frustrated",
        requires_human=True,
    )
    with pytest.raises(ValueError, match="already has an immutable submission"):
        store.submit_blind_annotation(
            sample_id=target_item["sample_id"],
            annotator_id="rev_active_a1",
            slot=target_item["assigned_slot"],
            category="billing",
            priority="low",
            language=target_item["cohort"],
            sentiment="neutral",
            requires_human=False,
        )

    # Withdrawal preserves submitted annotation, revokes token, releases unsubmitted slots, and reassigns
    w_res = store.withdraw_reviewer(annotator_id="rev_active_a1", reason="schedule_conflict")
    assert w_res["status"] == "WITHDRAWN"
    assert w_res["preserved_submissions"] == 1
    assert w_res["released_assignments"] >= 1
    with pytest.raises(PermissionError, match="WITHDRAWN"):
        store.authenticate_reviewer(rev_a1["api_token"])

    reassigned = store.assign_balanced_cohort(seed=9)
    assert reassigned["assigned_slots"] == w_res["released_assignments"]

    # Second annotator submits disagreeing label on target_item -> PENDING_ADJUDICATION -> Adjudicate
    store.submit_blind_annotation(
        sample_id=target_item["sample_id"],
        annotator_id="rev_active_b1",
        slot="annotator_b",
        category="billing",
        priority="medium",
        language=target_item["cohort"],
        sentiment="negative",
        requires_human=False,
    )
    adj_q = store.get_adjudication_queue("adj_active_01")
    assert any(x["sample_id"] == target_item["sample_id"] for x in adj_q)

    # COI: primary annotator cannot adjudicate
    with pytest.raises(PermissionError, match="independent"):
        store.submit_adjudication(
            sample_id=target_item["sample_id"],
            adjudicator_id="rev_active_b1",
            category="payment_failure",
            priority="high",
            language=target_item["cohort"],
            sentiment="frustrated",
            requires_human=True,
        )

    store.submit_adjudication(
        sample_id=target_item["sample_id"],
        adjudicator_id="adj_active_01",
        category="payment_failure",
        priority="high",
        language=target_item["cohort"],
        sentiment="frustrated",
        requires_human=True,
        notes="Confirmed UPI failure in ticket text.",
    )

    # Export check: original A & B labels preserved separately from adjudicated final label
    exported = json.loads(store.export_records(fmt="json", include_model_predictions=False))
    rec = [r for r in exported["records"] if r["sample_id"] == target_item["sample_id"]][0]
    assert len(rec["independent_annotations"]) == 2
    assert rec["adjudication"]["final_category"] == "payment_failure"
    assert "nexus_slm_prediction" not in rec

    # Progress dashboard check (fixture has <300 samples so NOT_COMPLETED)
    dash = build_reviewer_progress_report(csv_path=csv_p, db_path=db_p)
    assert dash["gap_status"] == "NOT_COMPLETED"
    assert dash["audit_chain"]["valid"] is True

    # Backup and restore round-trip
    bak_p = tmp_path / "backup.sqlite3"
    bak_meta = store.backup_store(bak_p)
    restored = CanonicalAnnotationStore.restore_store(
        bak_p,
        csv_path=tmp_path / "restored.csv",
        target_db_path=tmp_path / "restored.sqlite3",
        expected_sha256=bak_meta["sha256"],
    )
    assert restored.verify_audit_chain()["valid"] is True

    # Audit chain tampering defense-in-depth: trigger blocks direct UPDATE, and dropping trigger still trips hash chain check
    conn = sqlite3.connect(str(db_p))
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        conn.execute("UPDATE audit_log SET actor_id = 'tampered' WHERE seq = 1")
    conn.execute("DROP TRIGGER IF EXISTS trg_audit_log_no_update")
    conn.execute("UPDATE audit_log SET actor_id = 'tampered' WHERE seq = 1")
    conn.commit()
    conn.close()
    assert store.verify_audit_chain()["valid"] is False
