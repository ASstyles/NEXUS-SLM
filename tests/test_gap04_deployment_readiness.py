"""GAP-04 Automated Deployment Readiness Tests for NEXUS-SLM Shadow Pilot.

Covers production config validation, missing/weak secret rejection, Vault/KMS/TLS 1.3 checks,
Redis readiness checks, SQLite WAL persistence/backup/single-writer constraints, PII redaction,
QA reviewer roster & sanitized queue isolation, non-mutating inference, monitoring separation,
and rollback controls using exclusively isolated `tmp_path` synthetic fixtures.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID
from fastapi.testclient import TestClient

from api.main import app
from api.shadow import reset_shadow_pipeline, set_shadow_pipeline
from src.pilot.preflight import run_deployment_preflight
from src.pilot.privacy_redactor import PrivacyRedactor
from src.pilot.qa_roster import ShadowQARoster
from src.pilot.secret_manager import (
    resolve_secret_value,
    validate_kms_configuration,
    validate_tls_certificate,
)
from src.pilot.shadow_pipeline import ShadowPipeline
from src.utils.config import AppConfig, reload_config

ADMIN_KEY = "gap04-test-admin-secret-key-min-32-chars"
HMAC_V1 = "gap04-test-hmac-secret-v1-min-32-chars"
HMAC_V2 = "gap04-test-hmac-secret-v2-min-32-chars"


def _write_self_signed_cert(cert_path: Path, *, days_valid: int = 90) -> None:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = issuer = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "nexus-staging.internal")])
    now = datetime.now(timezone.utc)
    if days_valid >= 0:
        not_before = now - timedelta(days=1)
        not_after = now + timedelta(days=days_valid)
    else:
        not_before = now + timedelta(days=days_valid - 30)
        not_after = now + timedelta(days=days_valid)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(not_before)
        .not_valid_after(not_after)
        .sign(key, hashes.SHA256())
    )
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))


def test_gap04_production_config_and_missing_secret_rejection(monkeypatch):
    monkeypatch.setenv("NEXUS_ENV", "production")
    monkeypatch.setenv("NEXUS_ENFORCE_ADMIN_AUTH", "true")
    monkeypatch.setenv("NEXUS_ADMIN_KEY", "")
    monkeypatch.setenv("NEXUS_VAULT_SECRETS_DIR", "/nonexistent_vault_dir_test")
    monkeypatch.setenv("NEXUS_PILOT_ENVIRONMENT_MODE", "LOCAL_SIMULATION")
    with pytest.raises(ValueError, match="NEXUS_ADMIN_KEY"):
        AppConfig()

    monkeypatch.setenv("NEXUS_ADMIN_KEY", ADMIN_KEY)
    monkeypatch.setenv("NEXUS_PILOT_ENVIRONMENT_MODE", "AUTHORIZED_STAGING")
    monkeypatch.setenv("NEXUS_PILOT_HMAC_SALT", "replace_with_secure_random_hmac_salt_min_32_chars")
    with pytest.raises(ValueError, match="NEXUS_PILOT_HMAC_SALT"):
        AppConfig()

    with pytest.raises(ValueError, match="NEXUS_PILOT_HMAC_SALT"):
        ShadowPipeline(environment_mode="AUTHORIZED_PRODUCTION_SHADOW", hmac_salt="")


def test_gap04_vault_file_secret_resolution_and_kms_validation(tmp_path: Path, monkeypatch):
    vault_dir = tmp_path / "vault_secrets"
    vault_dir.mkdir(parents=True, exist_ok=True)
    (vault_dir / "NEXUS_ADMIN_KEY").write_text(ADMIN_KEY + "\n", encoding="utf-8")
    (vault_dir / "nexus_pilot_hmac_salt").write_text(HMAC_V1, encoding="utf-8")

    monkeypatch.delenv("NEXUS_ADMIN_KEY", raising=False)
    monkeypatch.delenv("ADMIN_API_KEY", raising=False)
    monkeypatch.setenv("NEXUS_VAULT_SECRETS_DIR", str(vault_dir))
    monkeypatch.setenv("NEXUS_KMS_KEY_ID", "vault:transit/nexus-staging-key")

    val, meta = resolve_secret_value("NEXUS_ADMIN_KEY", vault_secrets_dir=vault_dir)
    assert val == ADMIN_KEY
    safe_meta = meta.to_safe_dict()
    assert safe_meta["present"] is True
    assert safe_meta["entropy_ok"] is True
    assert safe_meta["source"] == "vault_file:NEXUS_ADMIN_KEY"
    assert ADMIN_KEY not in str(safe_meta)

    kms_bad = validate_kms_configuration(
        kms_key_id="",
        kms_rotation_enabled=False,
        storage_encryption_at_rest=False,
        backup_encryption_enabled=False,
    )
    assert kms_bad["status"] == "BLOCKED_EXTERNAL_INFRASTRUCTURE"

    kms_ok = validate_kms_configuration(
        kms_key_id="arn:aws:kms:ap-south-1:123456789012:key/test-staging-key",
        kms_rotation_enabled=True,
        storage_encryption_at_rest=True,
        backup_encryption_enabled=True,
    )
    assert kms_ok["status"] == "VERIFIED"


def test_gap04_tls13_nginx_and_certificate_expiry(tmp_path: Path):
    valid_cert = tmp_path / "valid.crt"
    expired_cert = tmp_path / "expired.crt"
    _write_self_signed_cert(valid_cert, days_valid=90)
    _write_self_signed_cert(expired_cert, days_valid=-5)

    res_ok = validate_tls_certificate(
        cert_path=valid_cert,
        min_tls_version="1.3",
        nginx_conf_path=Path("deploy/nginx/staging_tls13.conf"),
    )
    assert res_ok["status"] == "VERIFIED"
    assert res_ok["nginx_tls13_only_verified"] is True
    assert res_ok["cert_valid"] is True

    res_weak_tls = validate_tls_certificate(
        cert_path=valid_cert,
        min_tls_version="1.2",
        nginx_conf_path=Path("deploy/nginx/staging_tls13.conf"),
    )
    assert res_weak_tls["status"] == "BLOCKED_EXTERNAL_INFRASTRUCTURE"

    res_expired = validate_tls_certificate(
        cert_path=expired_cert,
        min_tls_version="1.3",
        nginx_conf_path=Path("deploy/nginx/staging_tls13.conf"),
    )
    assert res_expired["status"] == "BLOCKED_EXTERNAL_INFRASTRUCTURE"
    assert res_expired["cert_valid"] is False


def test_gap04_preflight_fail_closed_and_full_synthetic_staging_pass(tmp_path: Path, monkeypatch):
    # Unconfigured baseline must stay AUTHORIZATION_PENDING without claiming readiness
    monkeypatch.delenv("NEXUS_PARTNER_AUTH_REF", raising=False)
    monkeypatch.setenv("NEXUS_PILOT_AUTHORIZED", "false")
    monkeypatch.setenv("NEXUS_DPA_APPROVED", "false")
    baseline_rep = run_deployment_preflight(target_environment="AUTHORIZED_STAGING")
    assert baseline_rep["all_passed"] is False
    assert baseline_rep["overall_status"] == "AUTHORIZATION_PENDING"

    # Provision full synthetic staging environment inside tmp_path
    vault_dir = tmp_path / "secrets"
    vault_dir.mkdir(parents=True, exist_ok=True)
    (vault_dir / "NEXUS_ADMIN_KEY").write_text(ADMIN_KEY, encoding="utf-8")
    (vault_dir / "NEXUS_PILOT_HMAC_SALT").write_text(HMAC_V1, encoding="utf-8")
    cert_path = tmp_path / "staging.crt"
    _write_self_signed_cert(cert_path, days_valid=90)
    log_dir = tmp_path / "staging_store"
    log_dir.mkdir(parents=True, exist_ok=True)

    roster = ShadowQARoster(log_dir / "qa_roster.sqlite3")
    roster.register_reviewer(reviewer_id="qa_stage_rev1", role="shadow_reviewer", assignment_scope="AUTHORIZED_STAGING")
    roster.register_reviewer(reviewer_id="qa_stage_lead1", role="shadow_lead", assignment_scope="AUTHORIZED_STAGING")

    monkeypatch.setenv("NEXUS_PILOT_AUTHORIZED", "true")
    monkeypatch.setenv("NEXUS_PARTNER_AUTH_REF", "SYNTHETIC-TEST-AUTH-001")
    monkeypatch.setenv("NEXUS_DPA_APPROVED", "true")
    monkeypatch.setenv("NEXUS_ENFORCE_ADMIN_AUTH", "true")
    monkeypatch.setenv("ALLOWED_ORIGINS", "https://nexus-staging.internal")
    monkeypatch.setenv("NEXUS_PILOT_REQUIRE_SIGNATURE", "true")
    monkeypatch.setenv("NEXUS_VAULT_SECRETS_DIR", str(vault_dir))
    monkeypatch.setenv("NEXUS_TLS_CERT_PATH", str(cert_path))
    monkeypatch.setenv("NEXUS_INGRESS_TLS_MIN_VERSION", "1.3")
    monkeypatch.setenv("NEXUS_KMS_KEY_ID", "vault:transit/nexus-staging")
    monkeypatch.setenv("NEXUS_KMS_ROTATION_ENABLED", "true")
    monkeypatch.setenv("NEXUS_STORAGE_ENCRYPTION_AT_REST", "true")
    monkeypatch.setenv("NEXUS_BACKUP_ENCRYPTION_ENABLED", "true")
    monkeypatch.setenv("REDIS_URL", "rediss://:strongpass@redis-staging.internal:6379/0")
    monkeypatch.setenv("NEXUS_RATE_LIMITING_BACKEND", "redis")
    monkeypatch.setenv("RATE_LIMIT_FAIL_CLOSED", "true")
    monkeypatch.setenv("NEXUS_SHADOW_DB_BACKEND", "sqlite_wal")
    monkeypatch.setenv("NEXUS_REPLICA_COUNT", "1")

    full_ok = run_deployment_preflight(target_environment="AUTHORIZED_STAGING", shadow_log_dir=log_dir)
    assert full_ok["all_passed"] is True
    assert full_ok["overall_status"] == "STAGING_PREFLIGHT_PASSED"
    assert full_ok["passed_checks"] == 12

    # Horizontal scaling >1 with sqlite_wal must fail preflight explicitly
    monkeypatch.setenv("NEXUS_REPLICA_COUNT", "2")
    multi_rep_fail = run_deployment_preflight(target_environment="AUTHORIZED_STAGING", shadow_log_dir=log_dir)
    assert multi_rep_fail["all_passed"] is False
    assert multi_rep_fail["checks"]["9_database_persistence_and_scaling"]["passed"] is False


def test_gap04_qa_roster_sanitized_queue_hmac_rotation_and_env_isolation(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("NEXUS_ENFORCE_ADMIN_AUTH", "true")
    monkeypatch.setenv("NEXUS_ADMIN_KEY", ADMIN_KEY)
    monkeypatch.setenv("NEXUS_PILOT_HMAC_SALT", HMAC_V1)
    monkeypatch.setenv("NEXUS_PILOT_REQUIRE_SIGNATURE", "true")
    reload_config()

    shared_db = tmp_path / "shadow_store.sqlite3"
    local_pipe = ShadowPipeline(
        audit_log_path=str(tmp_path / "esc.jsonl"),
        predictions_log_path=str(tmp_path / "pred.jsonl"),
        reviews_log_path=str(tmp_path / "rev.jsonl"),
        db_path=str(shared_db),
        pseudonymize=True,
        environment_mode="LOCAL_SIMULATION",
        hmac_salt=HMAC_V1,
    )
    staging_pipe = ShadowPipeline(
        audit_log_path=str(tmp_path / "esc.jsonl"),
        predictions_log_path=str(tmp_path / "pred.jsonl"),
        reviews_log_path=str(tmp_path / "rev.jsonl"),
        db_path=str(shared_db),
        pseudonymize=True,
        environment_mode="AUTHORIZED_STAGING",
        authorization_granted=True,
        hmac_salt=HMAC_V2,
        hmac_key_version="v2",
        previous_hmac_salt=HMAC_V1,
    )
    # Verify rotation validates both v2 and v1 signatures/pseudonyms
    old_sig = local_pipe.compute_payload_signature("T-100", "Customer Jane Doe email jane@example.com")
    assert staging_pipe.verify_payload_signature("T-100", "Customer Jane Doe email jane@example.com", old_sig) is True
    with pytest.raises(PermissionError, match="CRITICAL SAFETY VIOLATION"):
        staging_pipe.execute_customer_action("auto_refund")

    # PII redaction check
    scrubbed, _ = PrivacyRedactor.redact_sensitive_data("Card 4111-2222-3333-4444 email jane@example.com")
    assert "4111" not in scrubbed and "jane@example.com" not in scrubbed

    set_shadow_pipeline(staging_pipe)
    try:
        with TestClient(app) as client:
            hdr = {"Authorization": f"Bearer {ADMIN_KEY}"}

            # Reject synthetic model-named reviewer ID in roster
            r_syn = client.post(
                "/shadow/roster/register",
                headers=hdr,
                json={"reviewer_id": "gpt_auto_reviewer", "role": "shadow_reviewer"},
            )
            assert r_syn.status_code == 403

            r_reg = client.post(
                "/shadow/roster/register",
                headers=hdr,
                json={
                    "reviewer_id": "qa_staging_01",
                    "role": "shadow_reviewer",
                    "assignment_scope": "AUTHORIZED_STAGING",
                },
            )
            assert r_reg.status_code == 200
            assert r_reg.json()["role"] == "shadow_reviewer"

            # Ingest signed ticket in staging without mutating original workflow
            raw_text = "Debited twice for order #99812, customer Ms. Priya Sharma phone +919876543210"
            sig = staging_pipe.compute_payload_signature("SYN-STG-01", raw_text, "2026-12-15T20:00:00Z")
            r_ing = client.post(
                "/shadow/ingest",
                headers={
                    **hdr,
                    "X-Nexus-Signature": sig,
                    "X-Nexus-Timestamp": "2026-12-15T20:00:00Z",
                },
                json={"ticket_id": "SYN-STG-01", "text": raw_text, "process_immediately": True},
            )
            assert r_ing.status_code == 200
            assert r_ing.headers["X-Nexus-Ticket-Mutated"] == "false"
            assert r_ing.json()["customer_ticket_mutated"] is False

            # Queue returns pseudonymized ticket without leaking raw text
            r_q = client.get("/shadow/review/queue", headers=hdr)
            assert r_q.status_code == 200
            q_items = r_q.json()["queue"]
            assert len(q_items) == 1
            assert q_items[0]["ticket_id"].startswith("anon_")
            assert "Priya" not in str(q_items[0])
            assert "9876543210" not in str(q_items[0])

            # Record operational disagreement override (fail-closed without per-reviewer X-Nexus-QA-Token)
            r_rev_unauth = client.post(
                "/shadow/review",
                headers=hdr,
                json={
                    "ticket_id": "SYN-STG-01",
                    "reviewer_id": "qa_staging_01",
                    "agreed_with_prediction": False,
                    "corrected_category": "payment_failure",
                    "disagreement_reason": "missed_double_debit_signal",
                    "escalated_to_lead": True,
                },
            )
            assert r_rev_unauth.status_code == 401
            assert r_rev_unauth.headers.get("X-Nexus-Ticket-Mutated") == "false"

            r_rev = client.post(
                "/shadow/review",
                headers={**hdr, "X-Nexus-QA-Token": r_reg.json()["api_token"]},
                json={
                    "ticket_id": "SYN-STG-01",
                    "reviewer_id": "qa_staging_01",
                    "agreed_with_prediction": False,
                    "corrected_category": "payment_failure",
                    "disagreement_reason": "missed_double_debit_signal",
                    "escalated_to_lead": True,
                },
            )
            assert r_rev.status_code == 200
            assert r_rev.json()["review"]["disagreement_reason"] == "missed_double_debit_signal"
            assert r_rev.json()["review"]["escalated_to_lead"] is True

            # Monitoring counters isolate AUTHORIZED_STAGING from LOCAL_SIMULATION / AUTHORIZED_PRODUCTION_SHADOW
            metrics = client.get("/shadow/metrics", headers=hdr).json()
            assert metrics["counts"]["authorized_requests"] == 1
            assert metrics["per_environment_prediction_counts"]["AUTHORIZED_STAGING"] == 1
            assert metrics["per_environment_prediction_counts"]["LOCAL_SIMULATION"] == 0
            assert metrics["per_environment_prediction_counts"]["AUTHORIZED_PRODUCTION_SHADOW"] == 0

            # Backup + audit-chain verify round-trip
            b_res = staging_pipe.backup_database(tmp_path / "staging_backup.sqlite3")
            assert b_res["valid"] is True
            assert b_res["predictions"] == 1
            assert b_res["reviews"] == 1

            # Revoke QA reviewer token and confirm fail-closed rejection (HTTP 403)
            r_revoke = client.post(
                "/shadow/roster/revoke",
                headers=hdr,
                json={"reviewer_id": "qa_staging_01", "reason": "shift_ended"},
            )
            assert r_revoke.status_code == 200
            assert r_revoke.json()["active"] is False

            r_rev_after = client.post(
                "/shadow/review",
                headers={**hdr, "X-Nexus-QA-Token": r_reg.json()["api_token"]},
                json={
                    "ticket_id": "SYN-STG-01",
                    "reviewer_id": "qa_staging_01",
                    "agreed_with_prediction": True,
                },
            )
            assert r_rev_after.status_code == 403
            r_status = client.get("/shadow/roster/status", headers=hdr).json()
            assert r_status["active_reviewer_count"] == 0
    finally:
        reset_shadow_pipeline()
