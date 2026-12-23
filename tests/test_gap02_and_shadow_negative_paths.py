"""Negative, boundary, immutability, non-mutation, and tamper-detection tests for GAP-02 & Shadow mode."""

from __future__ import annotations

import csv
import secrets
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import app as main_app
from api.shadow import reset_shadow_pipeline, set_shadow_pipeline
from evaluation.annotation_dashboard import build_fastapi_app
from evaluation.canonical_store import CanonicalAnnotationStore
from evaluation.inter_annotator_agreement import CSV_COLUMNS
from src.pilot.shadow_pipeline import ShadowPipeline
from src.utils.config import reload_config


def _write_gap02_fixture_csv(csv_path: Path, n_per_cohort: int = 2) -> None:
    rows = []
    idx = 0
    for cohort in ("english", "hindi", "hinglish"):
        for _ in range(n_per_cohort):
            idx += 1
            rows.append({
                "sample_id": f"neg_{cohort[:2]}_{idx:03d}",
                "split": "multilingual_test",
                "cohort": cohort,
                "anonymized_ticket": f"[TEST_FIXTURE] {cohort} negative-path ticket #{idx}: payment debit issue",
                "ground_truth_category": "payment_failure",
                "ground_truth_priority": "high",
                "ground_truth_language": cohort,
                "ground_truth_sentiment": "UNANNOTATED_IN_UPSTREAM_V5",
                "ground_truth_requires_human": "true",
                "nexus_slm_pred_category": "payment_failure",
                "nexus_slm_pred_priority": "high",
                "nexus_slm_pred_language": cohort,
                "nexus_slm_pred_requires_human": "true",
                "nexus_slm_confidence": "0.91",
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
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def _setup_admin_env(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    key = secrets.token_urlsafe(32)
    monkeypatch.setenv("ENFORCE_ADMIN_AUTH", "true")
    monkeypatch.setenv("NEXUS_ADMIN_KEY", key)
    reload_config()
    return {"Authorization": f"Bearer {key}"}


# ---------------------------------------------------------------------------
# 1. GAP-02 Authentication, Revocation, Expiration, and Cohort Isolation
# ---------------------------------------------------------------------------


def test_gap02_unauth_invalid_bearer_revoked_expired_and_wrong_cohort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    admin_headers = _setup_admin_env(monkeypatch)
    csv_p = tmp_path / "gap02_neg.csv"
    db_p = tmp_path / "gap02_neg.sqlite3"
    _write_gap02_fixture_csv(csv_p, n_per_cohort=1)

    gap_app = build_fastapi_app(csv_p, db_path=db_p, require_auth=True)
    store = CanonicalAnnotationStore(csv_p, db_path=db_p)
    client = TestClient(gap_app)

    # Unauthenticated & invalid Bearer token on admin routes
    assert client.post("/api/admin/reviewers/onboard", json={"annotator_id": "rev_a", "role": "annotator_a"}).status_code == 401
    assert (
        client.post(
            "/api/admin/reviewers/onboard",
            headers={"Authorization": "Bearer definitely-invalid-token"},
            json={"annotator_id": "rev_a", "role": "annotator_a"},
        ).status_code
        == 403
    )
    assert client.get("/api/admin/audit/verify").status_code == 401
    assert client.get("/api/admin/audit/verify", headers={"Authorization": "Bearer wrong"}).status_code == 403

    # Onboard an English-only reviewer (cannot access Hindi/Hinglish cohorts)
    en_resp = client.post(
        "/api/admin/reviewers/onboard",
        headers=admin_headers,
        json={
            "annotator_id": "rev_en_only",
            "role": "annotator_a",
            "languages": ["english"],
            "consent_acknowledged": True,
            "token_ttl_hours": 24,
        },
    )
    assert en_resp.status_code == 200
    en_token = en_resp.json()["api_token"]

    # Unauthenticated & invalid reviewer token on /api/submit and /api/next
    payload_en = {
        "sample_id": "neg_en_001",
        "annotator_id": "rev_en_only",
        "slot": "annotator_a",
        "category": "payment_failure",
        "priority": "high",
        "language": "english",
        "sentiment": "frustrated",
        "requires_human": True,
    }
    assert client.post("/api/submit", json=payload_en).status_code == 401
    assert client.post("/api/submit", headers={"X-Reviewer-Token": "bad-token"}, json=payload_en).status_code == 403
    assert client.get("/api/next", params={"annotator_id": "rev_en_only"}).status_code == 401

    # Wrong-cohort isolation: balanced assignment must NOT assign Hindi/Hinglish samples to English-only reviewer
    asgn = store.assign_balanced_cohort(seed=11)
    assigned_en = store.get_assigned_queue("rev_en_only")
    assert all(item["cohort"] == "english" for item in assigned_en)
    assert len(asgn["unassignable_slots"]) >= 4  # hi and hg slots cannot be assigned to en-only reviewer

    # Reviewer cannot receive unassigned wrong-cohort sample via get_next_blind_sample either
    assert store.get_next_blind_sample("rev_en_only")["cohort"] == "english"
    # Consume/assign English slot, then confirm get_next_blind_sample returns None for English-only reviewer
    store.submit_blind_annotation(
        sample_id="neg_en_001",
        annotator_id="rev_en_only",
        slot="annotator_a",
        category="payment_failure",
        priority="high",
        language="english",
        sentiment="frustrated",
        requires_human=True,
    )
    assert store.get_next_blind_sample("rev_en_only") is None

    # Revoke token -> subsequent /api/next and /api/submit must fail closed with 403
    rev_resp = client.post(
        "/api/admin/reviewers/revoke",
        headers=admin_headers,
        json={"annotator_id": "rev_en_only", "reason": "security_test_revocation"},
    )
    assert rev_resp.status_code == 200
    assert client.get("/api/next", params={"annotator_id": "rev_en_only"}, headers={"X-Reviewer-Token": en_token}).status_code == 403
    assert client.post("/api/submit", headers={"X-Reviewer-Token": en_token}, json=payload_en).status_code == 403

    # Expired token -> HTTP 403 via API and PermissionError via store
    past_iso = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
    exp_rev = store.onboard_reviewer(
        annotator_id="rev_exp_api",
        role="annotator_a",
        languages=["english"],
        consent_acknowledged=True,
        expires_at=past_iso,
    )
    with pytest.raises(PermissionError, match="expired"):
        store.authenticate_reviewer(exp_rev["api_token"])
    exp_submit = client.post(
        "/api/submit",
        headers={"X-Reviewer-Token": exp_rev["api_token"]},
        json={**payload_en, "annotator_id": "rev_exp_api"},
    )
    assert exp_submit.status_code == 403
    assert "expired" in exp_submit.json()["detail"].lower()


def test_gap02_duplicate_rejection_and_wrong_cohort_unassigned_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    admin_headers = _setup_admin_env(monkeypatch)
    csv_p = tmp_path / "gap02_dup.csv"
    db_p = tmp_path / "gap02_dup.sqlite3"
    _write_gap02_fixture_csv(csv_p, n_per_cohort=1)

    gap_app = build_fastapi_app(csv_p, db_path=db_p, require_auth=True)
    store = CanonicalAnnotationStore(csv_p, db_path=db_p)
    client = TestClient(gap_app)

    r_a = client.post(
        "/api/admin/reviewers/onboard",
        headers=admin_headers,
        json={"annotator_id": "rev_dup_a", "role": "annotator_a", "languages": ["english", "hindi", "hinglish"], "consent_acknowledged": True},
    )
    r_b = client.post(
        "/api/admin/reviewers/onboard",
        headers=admin_headers,
        json={"annotator_id": "rev_dup_b", "role": "annotator_b", "languages": ["english", "hindi", "hinglish"], "consent_acknowledged": True},
    )
    r_adj = client.post(
        "/api/admin/reviewers/onboard",
        headers=admin_headers,
        json={"annotator_id": "adj_imm_01", "role": "adjudicator", "languages": ["english", "hindi", "hinglish"], "consent_acknowledged": True},
    )
    tok_a = r_a.json()["api_token"]
    store.assign_sample(sample_id="neg_en_001", annotator_id="rev_dup_a", slot="annotator_a")
    store.assign_sample(sample_id="neg_en_001", annotator_id="rev_dup_b", slot="annotator_b")

    # Wrong-cohort reviewer explicitly blocked when sample slot is assigned to another reviewer
    en_only = store.onboard_reviewer(
        annotator_id="rev_wrong_cohort",
        role="annotator_a",
        languages=["english"],
        consent_acknowledged=True,
    )
    with pytest.raises(PermissionError, match="assigned to"):
        store.submit_blind_annotation(
            sample_id="neg_en_001",
            annotator_id=en_only["annotator_id"],
            slot="annotator_a",
            category="payment_failure",
            priority="high",
            language="english",
            sentiment="frustrated",
            requires_human=True,
        )

    # First submission succeeds; duplicate submission rejected with HTTP 400
    body = {
        "sample_id": "neg_en_001",
        "annotator_id": "rev_dup_a",
        "slot": "annotator_a",
        "category": "payment_failure",
        "priority": "high",
        "language": "english",
        "sentiment": "frustrated",
        "requires_human": True,
    }
    first = client.post("/api/submit", headers={"X-Reviewer-Token": tok_a}, json=body)
    assert first.status_code == 200
    dup = client.post("/api/submit", headers={"X-Reviewer-Token": tok_a}, json={**body, "category": "billing"})
    assert dup.status_code == 400
    assert "immutable" in dup.json()["detail"].lower()

    # Disagreeing B submission triggers adjudication queue
    tok_b = r_b.json()["api_token"]
    second = client.post(
        "/api/submit",
        headers={"X-Reviewer-Token": tok_b},
        json={**body, "annotator_id": "rev_dup_b", "slot": "annotator_b", "category": "billing"},
    )
    assert second.status_code == 200
    tok_adj = r_adj.json()["api_token"]
    adj = client.post(
        "/api/adjudication/submit",
        headers={"X-Reviewer-Token": tok_adj},
        json={
            "sample_id": "neg_en_001",
            "adjudicator_id": "adj_imm_01",
            "category": "payment_failure",
            "priority": "high",
            "language": "english",
            "sentiment": "frustrated",
            "requires_human": True,
            "notes": "Confirmed payment debit failure from ticket text.",
        },
    )
    assert adj.status_code == 200

    # Verify SQLite immutability triggers block UPDATE and DELETE on all 3 immutable tables
    conn = sqlite3.connect(str(db_p))
    try:
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            conn.execute("UPDATE independent_annotations SET category = 'general_query' WHERE sample_id = 'neg_en_001'")
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            conn.execute("DELETE FROM independent_annotations WHERE sample_id = 'neg_en_001'")
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            conn.execute("UPDATE adjudications SET final_category = 'general_query' WHERE sample_id = 'neg_en_001'")
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            conn.execute("DELETE FROM adjudications WHERE sample_id = 'neg_en_001'")
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute("UPDATE audit_log SET action = 'FORGED' WHERE seq = 1")
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute("DELETE FROM audit_log WHERE seq = 1")
    finally:
        conn.close()

    # Audit chain valid before tampering, broken after dropping trigger and mutating payload
    assert store.verify_audit_chain()["valid"] is True
    conn = sqlite3.connect(str(db_p))
    try:
        conn.execute("DROP TRIGGER IF EXISTS trg_audit_log_no_update")
        conn.execute("UPDATE audit_log SET details_json = '{\"tampered\": true}' WHERE seq = 1")
        conn.commit()
    finally:
        conn.close()
    tamper_check = store.verify_audit_chain()
    assert tamper_check["valid"] is False
    assert tamper_check["broken_at_index"] == 0


def test_gap02_wrong_cohort_get_next_excludes_unqualified_samples(tmp_path: Path):
    csv_p = tmp_path / "gap02_cohort.csv"
    db_p = tmp_path / "gap02_cohort.sqlite3"
    _write_gap02_fixture_csv(csv_p, n_per_cohort=1)
    store = CanonicalAnnotationStore(csv_p, db_path=db_p)

    store.onboard_reviewer(
        annotator_id="rev_hi_only",
        role="annotator_a",
        languages=["hindi"],
        consent_acknowledged=True,
    )
    first_item = store.get_next_blind_sample("rev_hi_only")
    assert first_item is not None
    assert first_item["cohort"] == "hindi"


# ---------------------------------------------------------------------------
# 2. Shadow Mode Non-Mutation, Idempotency & Audit-Chain Tamper Detection
# ---------------------------------------------------------------------------


def test_shadow_non_mutation_headers_and_execute_customer_action_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    admin_headers = _setup_admin_env(monkeypatch)
    pipeline = ShadowPipeline(
        predictor_fn=None,
        audit_log_path=str(tmp_path / "esc.jsonl"),
        predictions_log_path=str(tmp_path / "pred.jsonl"),
        reviews_log_path=str(tmp_path / "rev.jsonl"),
        pseudonymize=True,
        environment_mode="LOCAL_SIMULATION",
        authorization_granted=False,
    )
    with pytest.raises(PermissionError, match="CRITICAL SAFETY VIOLATION"):
        pipeline.execute_customer_action("refund", ticket_id="T-999", amount=5000)

    set_shadow_pipeline(pipeline)
    try:
        with TestClient(main_app) as client:
            resp = client.post(
                "/shadow/ingest",
                headers=admin_headers,
                json={
                    "ticket_id": "SHADOW-NEG-001",
                    "text": "My credit card had an unauthorized charge of 1200 INR.",
                    "process_immediately": True,
                },
            )
            assert resp.status_code == 200
            assert resp.headers.get("X-Nexus-Shadow-Mode") == "true"
            assert resp.headers.get("X-Nexus-Ticket-Mutated") == "false"
            body = resp.json()
            assert body["accepted"] is True
            assert body["customer_ticket_mutated"] is False

            # Idempotent duplicate replay via identical ticket must be dropped
            dup_resp = client.post(
                "/shadow/ingest",
                headers=admin_headers,
                json={
                    "ticket_id": "SHADOW-NEG-001",
                    "text": "My credit card had an unauthorized charge of 1200 INR.",
                    "process_immediately": True,
                },
            )
            assert dup_resp.status_code == 200
            assert dup_resp.headers.get("X-Nexus-Ticket-Mutated") == "false"
            dup_body = dup_resp.json()
            assert dup_body["ingest_status"] == "DUPLICATE_DROPPED"
            assert dup_body["accepted"] is False
            assert dup_body["shadow_prediction"] is None

            # Idempotent duplicate replay via explicit idempotency_key across different text
            idem_first = client.post(
                "/shadow/ingest",
                headers=admin_headers,
                json={
                    "ticket_id": "SHADOW-IDEM-A",
                    "text": "Order #101 not delivered yet.",
                    "idempotency_key": "idem-key-shared-001",
                    "process_immediately": True,
                },
            )
            assert idem_first.status_code == 200
            assert idem_first.json()["accepted"] is True

            idem_second = client.post(
                "/shadow/ingest",
                headers=admin_headers,
                json={
                    "ticket_id": "SHADOW-IDEM-B",
                    "text": "Different text same idempotency key.",
                    "idempotency_key": "idem-key-shared-001",
                    "process_immediately": True,
                },
            )
            assert idem_second.status_code == 200
            assert idem_second.json()["ingest_status"] == "DUPLICATE_DROPPED"
            assert idem_second.json()["accepted"] is False
    finally:
        reset_shadow_pipeline()

    # Restart persistence: fresh ShadowPipeline against same SQLite DB must still drop replay
    restarted = ShadowPipeline(
        predictor_fn=None,
        audit_log_path=str(tmp_path / "esc.jsonl"),
        predictions_log_path=str(tmp_path / "pred.jsonl"),
        reviews_log_path=str(tmp_path / "rev.jsonl"),
        pseudonymize=True,
        environment_mode="LOCAL_SIMULATION",
        authorization_granted=False,
        db_path=str(pipeline.db_path),
    )
    status_code, accepted = restarted.ingest_ticket(
        ticket_id="SHADOW-IDEM-RESTART",
        text="Replay after restart",
        idempotency_key="idem-key-shared-001",
    )
    assert status_code == "DUPLICATE_DROPPED"
    assert accepted is False
    assert restarted.metrics["idempotent_replays"] >= 1


def test_shadow_unauthorized_production_mode_fails_closed_with_non_mutation_header(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    admin_headers = _setup_admin_env(monkeypatch)
    # Use a randomly generated >=32-char salt so persistent-HMAC validation passes while auth stays denied
    ephemeral_salt = secrets.token_hex(24)
    prod_pipeline = ShadowPipeline(
        predictor_fn=None,
        audit_log_path=str(tmp_path / "prod_esc.jsonl"),
        predictions_log_path=str(tmp_path / "prod_pred.jsonl"),
        reviews_log_path=str(tmp_path / "prod_rev.jsonl"),
        pseudonymize=True,
        hmac_salt=ephemeral_salt,
        environment_mode="AUTHORIZED_PRODUCTION_SHADOW",
        authorization_granted=False,
    )
    set_shadow_pipeline(prod_pipeline)
    try:
        with TestClient(main_app) as client:
            resp = client.post(
                "/shadow/ingest",
                headers=admin_headers,
                json={"ticket_id": "PROD-BLOCKED-1", "text": "Refund delayed for order 55."},
            )
            assert resp.status_code == 403
            assert "authorization" in resp.json()["detail"].lower()
            assert prod_pipeline.metrics["rejected_requests"] == 1
    finally:
        reset_shadow_pipeline()


@pytest.mark.asyncio
async def test_shadow_audit_chain_tamper_and_corrupted_db_detection(tmp_path: Path):
    pipeline = ShadowPipeline(
        predictor_fn=None,
        audit_log_path=str(tmp_path / "esc.jsonl"),
        predictions_log_path=str(tmp_path / "pred.jsonl"),
        reviews_log_path=str(tmp_path / "rev.jsonl"),
        pseudonymize=True,
        environment_mode="LOCAL_SIMULATION",
        authorization_granted=False,
    )
    for i in range(2):
        st, ok = pipeline.ingest_ticket(ticket_id=f"CHAIN-{i}", text=f"Payment failed for txn {i}")
        assert st == "ENQUEUED" and ok is True
        item = await pipeline.queue.get()
        await pipeline.process_item(item)
        pipeline.queue.task_done()

    valid_before = pipeline.verify_audit_chain()
    assert valid_before["valid"] is True
    assert valid_before["entries"] >= 2

    # Direct UPDATE/DELETE must be blocked by SQLite append-only immutability triggers
    conn = sqlite3.connect(str(pipeline.db_path))
    try:
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute("UPDATE shadow_events SET details_json = '{\"tampered\": 1}' WHERE seq = 1")
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute("DELETE FROM shadow_events WHERE seq = 1")
        # Simulate offline tampering with triggers removed — hash chain must still detect it
        conn.execute("DROP TRIGGER trg_shadow_events_no_update")
        conn.execute("UPDATE shadow_events SET details_json = '{\"tampered\": 1}' WHERE seq = 1")
        conn.commit()
    finally:
        conn.close()

    broken = pipeline.verify_audit_chain()
    assert broken["valid"] is False
    assert broken["broken_at_index"] == 0

    # Corrupting SQLite file bytes entirely must raise sqlite3.DatabaseError on verification
    corrupt_db = tmp_path / "corrupt.sqlite3"
    corrupt_db.write_bytes(b"NOT_A_VALID_SQLITE_HEADER_BYTES_0123456789")
    pipeline.db_path = corrupt_db
    with pytest.raises(sqlite3.DatabaseError):
        pipeline.verify_audit_chain()

    # Missing DB file: verify_audit_chain connects to empty DB (no shadow_events table) -> OperationalError
    missing_db = tmp_path / "nonexistent_dir" / "missing.sqlite3"
    pipeline.db_path = missing_db
    with pytest.raises(sqlite3.OperationalError):
        pipeline.verify_audit_chain()
