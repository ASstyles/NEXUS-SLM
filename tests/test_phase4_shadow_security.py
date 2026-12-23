"""Phase 4 security, HMAC persistence, PII, failure isolation, DB auditability & reliability tests.

All tests run exclusively on synthetic test fixtures without external network or production access.
"""

from __future__ import annotations

import json
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import app
from api.middleware import reset_active_rate_limiter
from api.shadow import reset_shadow_pipeline, set_shadow_pipeline
from src.pilot.privacy_redactor import PrivacyRedactor
from src.pilot.shadow_pipeline import ShadowPipeline
from src.utils.config import AppConfig, reload_config


STRONG_SALT_V1 = "prod-persistent-hmac-salt-v1-min-32-chars-ok"
STRONG_SALT_V2 = "prod-persistent-hmac-salt-v2-rotated-32-chars"
ADMIN_KEY = "test-phase4-shadow-admin-key-min-32-chars"


def _make_pipeline(tmp_path: Path, **kwargs) -> ShadowPipeline:
    defaults = dict(
        predictor_fn=None,
        audit_log_path=str(tmp_path / "esc.jsonl"),
        predictions_log_path=str(tmp_path / "pred.jsonl"),
        reviews_log_path=str(tmp_path / "rev.jsonl"),
        db_path=str(tmp_path / "shadow_store.sqlite3"),
        pseudonymize=True,
        environment_mode="LOCAL_SIMULATION",
        authorization_granted=False,
        hmac_salt=STRONG_SALT_V1,
    )
    defaults.update(kwargs)
    return ShadowPipeline(**defaults)


def test_admin_auth_enforced_across_all_shadow_endpoints(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("NEXUS_ENFORCE_ADMIN_AUTH", "true")
    monkeypatch.setenv("NEXUS_ADMIN_KEY", ADMIN_KEY)
    reload_config()

    pipe = _make_pipeline(tmp_path)
    set_shadow_pipeline(pipe)
    try:
        with TestClient(app) as client:
            # Public health stays minimal & non-sensitive
            h = client.get("/shadow/health")
            assert h.status_code == 200
            assert set(h.json().keys()) == {
                "status",
                "shadow_mode",
                "customer_action_blocked",
                "pii_redaction_enabled",
            }

            protected = [
                ("GET", "/shadow/status", None),
                ("GET", "/shadow/metrics", None),
                ("POST", "/shadow/ingest", {"ticket_id": "T-1", "text": "Refund help"}),
                (
                    "POST",
                    "/shadow/review",
                    {"ticket_id": "T-1", "reviewer_id": "rev1", "agreed_with_prediction": True},
                ),
                ("POST", "/shadow/purge", {"retention_days": 30}),
            ]
            for method, path, payload in protected:
                r_no_auth = client.request(method, path, json=payload)
                assert r_no_auth.status_code == 401, f"{method} {path} must reject missing token"
                r_bad_auth = client.request(
                    method,
                    path,
                    json=payload,
                    headers={"Authorization": "Bearer wrong-admin-token-value"},
                )
                assert r_bad_auth.status_code == 403, f"{method} {path} must reject bad token"
                assert STRONG_SALT_V1 not in r_bad_auth.text
                assert ADMIN_KEY not in r_bad_auth.text

            hdr = {"Authorization": f"Bearer {ADMIN_KEY}"}
            ok_st = client.get("/shadow/status", headers=hdr)
            assert ok_st.status_code == 200
            assert STRONG_SALT_V1 not in ok_st.text
            assert ok_st.json()["hmac_persistence"]["is_persistent"] is True

            ok_m = client.get("/shadow/metrics", headers=hdr)
            assert ok_m.status_code == 200
            assert STRONG_SALT_V1 not in ok_m.text
    finally:
        reset_shadow_pipeline()


def test_hmac_fail_closed_in_staging_prod_and_stable_with_rotation(tmp_path: Path, monkeypatch):
    # Missing salt must fail closed in AUTHORIZED_STAGING and AUTHORIZED_PRODUCTION_SHADOW
    monkeypatch.delenv("NEXUS_PILOT_HMAC_SALT", raising=False)
    for mode in ("AUTHORIZED_STAGING", "AUTHORIZED_PRODUCTION_SHADOW"):
        with pytest.raises(ValueError, match="NEXUS_PILOT_HMAC_SALT"):
            _make_pipeline(tmp_path / mode, environment_mode=mode, hmac_salt=None)
        with pytest.raises(ValueError, match="too short"):
            _make_pipeline(tmp_path / f"{mode}_short", environment_mode=mode, hmac_salt="too-short")
        with pytest.raises(ValueError, match="insecure or placeholder"):
            _make_pipeline(
                tmp_path / f"{mode}_placeholder",
                environment_mode=mode,
                hmac_salt="nexus-pilot-hmac-salt-change-in-prod",
            )
        with pytest.raises(ValueError, match="NEXUS_PILOT_HMAC_SALT"):
            AppConfig(env="production", admin_api_key=ADMIN_KEY, pilot_environment_mode=mode, pilot_hmac_salt="")

    # Persistent secret yields identical pseudonyms across restarts
    p1 = _make_pipeline(tmp_path / "restart", environment_mode="AUTHORIZED_STAGING", hmac_salt=STRONG_SALT_V1)
    p2 = _make_pipeline(tmp_path / "restart", environment_mode="AUTHORIZED_STAGING", hmac_salt=STRONG_SALT_V1)
    tag1 = p1.pseudonymize_ticket_id("EXT-TICKET-555")
    tag2 = p2.pseudonymize_ticket_id("EXT-TICKET-555")
    assert tag1 == tag2
    assert p2.verify_ticket_pseudonym("EXT-TICKET-555", tag1)["matched"] is True

    # Controlled key rotation verifies both new v2 key and previous v1 key cleanly
    p_rot = _make_pipeline(
        tmp_path / "restart",
        environment_mode="AUTHORIZED_STAGING",
        hmac_salt=STRONG_SALT_V2,
        hmac_key_version="v2",
        previous_hmac_salt=STRONG_SALT_V1,
    )
    ver_old = p_rot.verify_ticket_pseudonym("EXT-TICKET-555", tag1)
    assert ver_old["matched"] is True
    assert ver_old["rotated_previous"] is True
    assert p_rot.verify_ticket_pseudonym("EXT-TICKET-555", "anon_000000000000000000000000")["matched"] is False


def test_webhook_signature_validation_request_bounds_and_rate_limiting(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("NEXUS_ENFORCE_ADMIN_AUTH", "true")
    monkeypatch.setenv("NEXUS_ADMIN_KEY", ADMIN_KEY)
    monkeypatch.setenv("NEXUS_PILOT_REQUIRE_SIGNATURE", "true")
    reload_config()

    pipe = _make_pipeline(tmp_path)
    set_shadow_pipeline(pipe)
    hdr = {"Authorization": f"Bearer {ADMIN_KEY}"}
    try:
        reset_active_rate_limiter(limit_per_minute=100)
        with TestClient(app) as client:
            ts = "2026-12-14T10:00:00Z"
            payload = {"ticket_id": "SIG-100", "text": "Refund delayed 7 days"}

            # Missing signature rejected 401
            r_miss = client.post("/shadow/ingest", json=payload, headers=hdr)
            assert r_miss.status_code == 401

            # Invalid signature rejected 403 without leaking expected HMAC
            r_bad = client.post(
                "/shadow/ingest",
                json=payload,
                headers={**hdr, "X-Nexus-Signature": "v1=deadbeef", "X-Nexus-Timestamp": ts},
            )
            assert r_bad.status_code == 403
            assert STRONG_SALT_V1 not in r_bad.text

            # Blank / control-char payload rejected 422 before hitting pipeline
            sig_blank = pipe.compute_payload_signature("   ", "valid", ts)
            r_blank = client.post(
                "/shadow/ingest",
                json={"ticket_id": "   ", "text": "valid"},
                headers={**hdr, "X-Nexus-Signature": sig_blank, "X-Nexus-Timestamp": ts},
            )
            assert r_blank.status_code == 422

            # Valid signed request accepted with non-mutating headers
            sig_ok = pipe.compute_payload_signature(payload["ticket_id"], payload["text"], ts)
            r_ok = client.post(
                "/shadow/ingest",
                json=payload,
                headers={**hdr, "X-Nexus-Signature": sig_ok, "X-Nexus-Timestamp": ts},
            )
            assert r_ok.status_code == 200
            assert r_ok.headers["X-Nexus-Ticket-Mutated"] == "false"

            # Oversized body (>64 KB) rejected cleanly with HTTP 413
            big = {"ticket_id": "BIG-1", "text": "A" * 70000}
            r_big = client.post("/shadow/ingest", json=big, headers=hdr)
            assert r_big.status_code == 413

            # Burst over rate limit returns 429 cleanly
            reset_active_rate_limiter(limit_per_minute=2)
            client.get("/shadow/status", headers=hdr)
            client.get("/shadow/status", headers=hdr)
            r_rl = client.get("/shadow/status", headers=hdr)
            assert r_rl.status_code == 429
            assert r_rl.json()["error_code"] == "RATE_LIMIT_EXCEEDED"
    finally:
        reset_active_rate_limiter(limit_per_minute=120)
        reset_shadow_pipeline()


def test_pii_redactor_extended_patterns_and_zero_log_leakage(tmp_path: Path):
    raw_text = (
        "Customer Name: Priya Sharma. Shipping Address: 42 MG Road, Bengaluru 560001. "
        "Account ID: ACCT-998811. Email priya.sharma@example.com, phone +91-9876501234, "
        "card 4532-1111-2222-3333 cvv: 882, UPI priya@okicici, password: SecretPass99!"
    )
    redacted, counts = PrivacyRedactor.redact_sensitive_data(raw_text)
    for sensitive in (
        "Priya Sharma",
        "42 MG Road",
        "ACCT-998811",
        "priya.sharma@example.com",
        "9876501234",
        "4532-1111-2222-3333",
        "882",
        "priya@okicici",
        "SecretPass99!",
    ):
        assert sensitive not in redacted
    assert counts["name"] >= 1
    assert counts["address"] >= 1
    assert counts["account_id"] >= 1
    assert counts["email"] == 1
    assert counts["phone"] == 1
    assert counts["credit_card"] == 1
    assert counts["cvv"] == 1
    assert counts["upi_vpa"] == 1
    assert counts["password"] == 1

    # Also verify raw PII never leaks into persisted SQLite/JSONL/metrics logs
    pipe = _make_pipeline(tmp_path)
    st, ok = pipe.ingest_ticket("PII-TICKET-1", raw_text)
    assert ok is True and st == "ENQUEUED"
    pred_txt = (tmp_path / "pred.jsonl").read_text(encoding="utf-8") if (tmp_path / "pred.jsonl").exists() else ""
    assert "priya.sharma@example.com" not in pred_txt
    assert "Priya Sharma" not in pred_txt
    metrics_json = json.dumps(pipe.get_operational_metrics())
    for secret_str in (STRONG_SALT_V1, "priya.sharma@example.com", "ACCT-998811"):
        assert secret_str not in metrics_json


@pytest.mark.asyncio
async def test_failure_isolation_retries_malformed_outputs_and_db_restart_recovery(tmp_path: Path):
    # 1. Bounded retry recovers from single transient exception
    attempts = {"n": 0}

    class FlakyModel:
        def __call__(self, text: str):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise RuntimeError("Transient CUDA hiccup for alice@example.com")

            class Out:
                category = "refund_request"
                priority = "medium"
                language = "english"
                confidence = 0.88
                inference_mode = "neural"

            return Out()

    pipe = _make_pipeline(tmp_path, predictor_fn=FlakyModel(), max_inference_retries=1)
    st, ok = pipe.ingest_ticket("FLAKY-1", "Where is my refund?", idempotency_key="idem-flaky-1")
    assert ok is True and st == "ENQUEUED"
    item = await pipe.queue.get()
    rec = await pipe.process_item(item)
    assert rec["status"] == "COMPLETED"
    assert rec["processing_attempts"] == 2

    # 2. Duplicate replay blocked both before restart AND after SQLite restart recovery
    st_dup, ok_dup = pipe.ingest_ticket("FLAKY-1", "Where is my refund?", idempotency_key="idem-flaky-1")
    assert st_dup == "DUPLICATE_DROPPED" and ok_dup is False

    pipe_restarted = _make_pipeline(tmp_path, predictor_fn=FlakyModel(), max_inference_retries=1)
    assert pipe_restarted.metrics["processed_success"] == 1
    st_dup_after = pipe_restarted.ingest_ticket("FLAKY-1", "Where is my refund?", idempotency_key="idem-flaky-1")
    assert st_dup_after == ("DUPLICATE_DROPPED", False)

    # 3. Malformed model output safely triggers unsupported_inputs & requires_human=True
    class MalformedModel:
        def __call__(self, text: str):
            class BadOut:
                category = "unknown_garbage_cat"
                priority = "medium"
                language = "english"
                confidence = float("nan")
                inference_mode = "neural"

            return BadOut()

    pipe_bad = _make_pipeline(tmp_path, predictor_fn=MalformedModel())
    _, ok_bad = pipe_bad.ingest_ticket("MAL-1", "Payment problem")
    assert ok_bad is True
    bad_item = await pipe_bad.queue.get()
    bad_rec = await pipe_bad.process_item(bad_item)
    assert bad_rec["status"] == "COMPLETED"
    assert bad_rec["output_validity"] is False
    assert bad_rec["requires_human"] is True
    assert bad_rec["confidence"] is None
    assert pipe_bad.metrics["unsupported_inputs"] >= 1

    # 4. Unhandled exception & timeout persist into SQLite + audit chain remains valid
    def crash_fn(_: str):
        raise ValueError("Failure containing secret@example.com")

    def slow_fn(_: str):
        time.sleep(0.5)
        return None

    pipe_err = _make_pipeline(tmp_path, predictor_fn=crash_fn, timeout_seconds=0.1)
    _, _ = pipe_err.ingest_ticket("ERR-1", "Broken model test")
    err_rec = await pipe_err.process_item(await pipe_err.queue.get())
    assert err_rec["status"] == "ERROR"
    assert "secret@example.com" not in err_rec["error_msg"]
    assert err_rec["requires_human"] is True
    assert err_rec["db_persisted"] is True

    pipe_to = _make_pipeline(tmp_path, predictor_fn=slow_fn, timeout_seconds=0.05)
    _, _ = pipe_to.ingest_ticket("TO-1", "Timeout test")
    to_rec = await pipe_to.process_item(await pipe_to.queue.get())
    assert to_rec["status"] == "TIMEOUT"
    assert to_rec["requires_human"] is True
    assert pipe_to.verify_audit_chain()["valid"] is True

    # 5. Environment isolation: AUTHORIZED_STAGING counters do not mix with LOCAL_SIMULATION
    staging = _make_pipeline(
        tmp_path,
        environment_mode="AUTHORIZED_STAGING",
        hmac_salt=STRONG_SALT_V1,
    )
    assert staging.metrics["processed_success"] == 0
    m_staging = staging.get_operational_metrics()
    assert m_staging["environment_mode"] == "AUTHORIZED_STAGING"
    assert m_staging["per_environment_prediction_counts"]["LOCAL_SIMULATION"] == 4
    assert m_staging["per_environment_prediction_counts"]["AUTHORIZED_STAGING"] == 0

    # 6. Audit tampering protection: append-only trigger + offline hash-chain detection
    with sqlite3.connect(str(tmp_path / "shadow_store.sqlite3")) as conn:
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute("UPDATE shadow_events SET ticket_id = 'tampered' WHERE seq = 1")
        conn.execute("DROP TRIGGER trg_shadow_events_no_update")
        conn.execute("UPDATE shadow_events SET ticket_id = 'tampered' WHERE seq = 1")
    assert staging.verify_audit_chain()["valid"] is False

    # 7. Customer action strictly prohibited
    with pytest.raises(PermissionError, match="CRITICAL SAFETY VIOLATION"):
        staging.execute_customer_action("auto_close", "TO-1")

    # 8. Retention purge cleans old DB rows too
    with sqlite3.connect(str(tmp_path / "shadow_store.sqlite3")) as conn:
        old_ts = (datetime.now(timezone.utc) - timedelta(days=40)).isoformat()
        conn.execute("UPDATE shadow_predictions SET created_at = ? WHERE ticket_id LIKE 'anon_%'", (old_ts,))
    purged = pipe_to.purge_expired_records(retention_days=30)
    assert purged["db_rows_removed"] >= 1
