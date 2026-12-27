"""Staging and Production Shadow Deployment Preflight Validator (GAP-04C)."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.pilot.privacy_redactor import PrivacyRedactor
from src.pilot.qa_roster import ShadowQARoster
from src.pilot.secret_manager import (
    resolve_secret_value,
    validate_kms_configuration,
    validate_tls_certificate,
)
from src.pilot.shadow_pipeline import ShadowPipeline
from src.utils.config import VALID_PILOT_ENVIRONMENTS, validate_hmac_secret


def _check_redis_readiness(*, require_tls: bool, ping_live: bool = False) -> Dict[str, Any]:
    redis_url = (os.getenv("REDIS_URL") or os.getenv("NEXUS_REDIS_URL") or "").strip()
    backend = (os.getenv("NEXUS_RATE_LIMITING_BACKEND") or ("redis" if redis_url else "memory")).strip().lower()
    failure_mode = (
        os.getenv("NEXUS_RATE_LIMIT_FAILURE_MODE")
        or ("strict_reject" if os.getenv("RATE_LIMIT_FAIL_CLOSED", "").lower() in {"1", "true", "yes"} else "degraded_local")
    ).strip().lower()
    issues: List[str] = []

    if backend != "redis":
        issues.append(f"NEXUS_RATE_LIMITING_BACKEND='{backend}' must be 'redis' for isolated staging/production.")
    if not redis_url:
        issues.append("REDIS_URL is not configured.")
    else:
        if require_tls and not redis_url.startswith("rediss://"):
            issues.append("Strict TLS staging/production requires REDIS_URL with 'rediss://' scheme.")
        if "@" not in redis_url:
            issues.append("REDIS_URL should configure authentication credentials (`:password@host`) for non-local deployments.")
    if failure_mode != "strict_reject":
        issues.append("RATE_LIMIT_FAIL_CLOSED / NEXUS_RATE_LIMIT_FAILURE_MODE must fail closed (`strict_reject`) in staging/prod.")

    ping_ok: Optional[bool] = None
    ping_error: Optional[str] = None
    if ping_live and redis_url:
        try:
            import redis

            client = redis.from_url(redis_url, socket_connect_timeout=2.0, socket_timeout=2.0)
            ping_ok = bool(client.ping())
        except Exception as exc:
            ping_ok = False
            ping_error = str(exc)
            issues.append(f"Live Redis ping failed: {exc}")

    return {
        "passed": len(issues) == 0,
        "backend": backend,
        "redis_url_configured": bool(redis_url),
        "tls_scheme": redis_url.startswith("rediss://") if redis_url else False,
        "failure_mode": failure_mode,
        "ping_ok": ping_ok,
        "ping_error": ping_error,
        "issues": issues,
    }


def _check_artifact_manifest_integrity(manifest_path: Path = Path("models/artifact_manifest.json")) -> Dict[str, Any]:
    if not manifest_path.exists():
        return {"passed": False, "issues": [f"Missing artifact manifest: {manifest_path}"], "verified_present": 0}
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    verified_present = 0
    mismatches: List[str] = []
    absent_gitignored = 0
    for item in data.get("local_weight_artifacts", []):
        p = Path(item["path"])
        if p.exists():
            h = hashlib.sha256()
            with p.open("rb") as f:
                for chunk in iter(lambda: f.read(65536), b""):
                    h.update(chunk)
            if h.hexdigest() == item.get("sha256"):
                verified_present += 1
            else:
                mismatches.append(item["key"])
        else:
            absent_gitignored += 1

    return {
        "passed": len(mismatches) == 0,
        "production_active_engine": data.get("production_active_engine"),
        "verified_present_artifacts": verified_present,
        "absent_gitignored_artifacts": absent_gitignored,
        "hash_mismatches": mismatches,
        "primary_eval_comparator_status": "hing_roberta_cls (EXPERIMENTAL_NOT_PROMOTED)",
        "issues": [f"SHA-256 mismatch for {m}" for m in mismatches],
    }


def run_deployment_preflight(
    *,
    target_environment: str = "AUTHORIZED_STAGING",
    shadow_log_dir: Optional[Path | str] = None,
    nginx_conf_path: Path | str = Path("deploy/nginx/staging_tls13.conf"),
    artifact_manifest_path: Path | str = Path("models/artifact_manifest.json"),
    ping_live_redis: bool = False,
) -> Dict[str, Any]:
    """Run all 12 security, governance, infrastructure, and operational deployment preflight checks."""
    env_mode = (target_environment or os.getenv("NEXUS_PILOT_ENVIRONMENT_MODE", "AUTHORIZED_STAGING")).strip().upper()
    log_dir = (
        Path(shadow_log_dir)
        if shadow_log_dir is not None
        else Path(os.getenv("NEXUS_SHADOW_LOG_DIR") or "experiments/artifacts/shadow_staging")
    )
    require_strict_external = env_mode in {"AUTHORIZED_STAGING", "AUTHORIZED_PRODUCTION_SHADOW"}

    # 1. Partner Authorization & DPA
    auth_granted = os.getenv("NEXUS_PILOT_AUTHORIZED", "false").strip().lower() in {"1", "true", "yes"}
    auth_ref = (os.getenv("NEXUS_PARTNER_AUTH_REF") or "").strip()
    dpa_ok = os.getenv("NEXUS_DPA_APPROVED", "false").strip().lower() in {"1", "true", "yes"}
    auth_issues: List[str] = []
    if not auth_granted:
        auth_issues.append("NEXUS_PILOT_AUTHORIZED is false (external written partner approval required).")
    if not auth_ref:
        auth_issues.append("NEXUS_PARTNER_AUTH_REF is missing.")
    if not dpa_ok:
        auth_issues.append("NEXUS_DPA_APPROVED is false (signed Data Processing Agreement required).")
    auth_check = {
        "passed": len(auth_issues) == 0,
        "authorization_granted": auth_granted,
        "partner_auth_ref_present": bool(auth_ref),
        "dpa_approved": dpa_ok,
        "issues": auth_issues,
    }

    # 2. Environment Mode & Isolation
    env_issues: List[str] = []
    if env_mode not in VALID_PILOT_ENVIRONMENTS:
        env_issues.append(f"Invalid environment mode '{env_mode}'.")
    if env_mode == "AUTHORIZED_STAGING" and "prod" in str(log_dir).lower():
        env_issues.append("Staging storage directory must not reference production paths.")
    env_check = {
        "passed": len(env_issues) == 0,
        "target_environment": env_mode,
        "shadow_log_dir": str(log_dir.as_posix()),
        "issues": env_issues,
    }

    # 3. Admin Auth & CORS
    admin_auth_enforced = os.getenv("NEXUS_ENFORCE_ADMIN_AUTH", "true").strip().lower() in {"1", "true", "yes"}
    admin_key_val, admin_key_meta = resolve_secret_value(
        "NEXUS_ADMIN_KEY", env_vars=("NEXUS_ADMIN_KEY", "ADMIN_API_KEY"), min_length=32
    )
    allowed_origins = (os.getenv("ALLOWED_ORIGINS") or "").strip()
    has_wildcard_origin = any(o.strip() == "*" for o in allowed_origins.split(",") if o.strip())
    auth_sec_issues: List[str] = []
    if not admin_auth_enforced:
        auth_sec_issues.append("NEXUS_ENFORCE_ADMIN_AUTH must be true.")
    if not admin_key_meta.entropy_ok:
        auth_sec_issues.append(f"NEXUS_ADMIN_KEY failed entropy/placeholder validation (source={admin_key_meta.source}).")
    if has_wildcard_origin:
        auth_sec_issues.append("ALLOWED_ORIGINS must not contain wildcard '*' in staging/production.")
    admin_check = {
        "passed": len(auth_sec_issues) == 0,
        "enforce_admin_auth": admin_auth_enforced,
        "admin_key_meta": admin_key_meta.to_safe_dict(),
        "cors_wildcard_blocked": not has_wildcard_origin,
        "issues": auth_sec_issues,
    }

    # 4. HMAC Persistent Secret & Webhook Signatures
    hmac_val, hmac_meta = resolve_secret_value("NEXUS_PILOT_HMAC_SALT", min_length=32)
    req_sig = os.getenv("NEXUS_PILOT_REQUIRE_SIGNATURE", "false").strip().lower() in {"1", "true", "yes"}
    hmac_issues: List[str] = []
    try:
        validate_hmac_secret(hmac_val, context=env_mode)
    except ValueError as exc:
        hmac_issues.append(str(exc))
    if require_strict_external and not req_sig:
        hmac_issues.append("NEXUS_PILOT_REQUIRE_SIGNATURE should be true for external partner webhooks.")
    hmac_check = {
        "passed": len(hmac_issues) == 0,
        "hmac_meta": hmac_meta.to_safe_dict(),
        "key_version": os.getenv("NEXUS_PILOT_HMAC_KEY_VERSION", "v1"),
        "require_webhook_signature": req_sig,
        "issues": hmac_issues,
    }

    # 5. TLS 1.3 Configuration
    tls_check = validate_tls_certificate(nginx_conf_path=nginx_conf_path)
    tls_check["passed"] = tls_check["status"] == "VERIFIED"

    # 6. KMS Encryption at Rest
    kms_check = validate_kms_configuration()
    kms_check["passed"] = kms_check["status"] == "VERIFIED"

    # 7. Vault Secret Resolution Summary (never treat bare VAULT_ADDR or an empty secrets dir as verified)
    vault_dir = (os.getenv("NEXUS_VAULT_SECRETS_DIR") or "/run/secrets").strip()
    vault_dir_path = Path(vault_dir)
    vault_dir_exists = vault_dir_path.exists()
    vault_addr_set = bool(os.getenv("VAULT_ADDR"))
    vault_source_active = admin_key_meta.source.startswith("vault_") and hmac_meta.source.startswith("vault_")
    vault_issues: List[str] = []
    if require_strict_external and not vault_source_active:
        if vault_addr_set and not vault_dir_exists:
            vault_issues.append(
                f"VAULT_ADDR is set, but resolve_secret_value() does not perform live Vault HTTP calls and secrets dir '{vault_dir}' is absent."
            )
        elif vault_dir_exists:
            vault_issues.append(
                f"Vault secrets dir '{vault_dir}' exists, but required secrets did not resolve from vault_* sources (admin={admin_key_meta.source}, hmac={hmac_meta.source})."
            )
        else:
            vault_issues.append(
                f"External Vault integration not active (secrets dir '{vault_dir}' absent and no vault_* secret source resolved)."
            )
    vault_check = {
        "passed": len(vault_issues) == 0,
        "vault_secrets_dir": vault_dir,
        "vault_dir_present": vault_dir_exists,
        "vault_addr_set": vault_addr_set,
        "vault_source_active": vault_source_active,
        "resolved_secrets": {
            "admin_key": admin_key_meta.to_safe_dict(),
            "hmac_salt": hmac_meta.to_safe_dict(),
        },
        "issues": vault_issues,
    }

    # 8. Redis Readiness
    redis_check = _check_redis_readiness(require_tls=require_strict_external, ping_live=ping_live_redis)

    # 9. Persistent Storage & SQLite Single-Writer Constraint
    replica_count = int(os.getenv("NEXUS_REPLICA_COUNT", "1"))
    db_backend = os.getenv("NEXUS_SHADOW_DB_BACKEND", "sqlite_wal").strip().lower()
    storage_issues: List[str] = []
    if db_backend == "sqlite_wal" and replica_count > 1:
        storage_issues.append(
            f"SQLite WAL supports single-writer nodes only (NEXUS_REPLICA_COUNT={replica_count} > 1 requires external PostgreSQL)."
        )
    storage_check = {
        "passed": len(storage_issues) == 0,
        "db_backend": db_backend,
        "replica_count": replica_count,
        "horizontal_scaling_supported": db_backend != "sqlite_wal",
        "issues": storage_issues,
    }

    # 10. Model Artifact Integrity
    artifact_check = _check_artifact_manifest_integrity(Path(artifact_manifest_path))

    # 11. PII Redaction Self-Test
    sample_pii = "Customer Alice Test card 4111-2222-3333-4444 email test@example.com upi user@okicici phone +919876543210"
    scrubbed, counts = PrivacyRedactor.redact_sensitive_data(sample_pii)
    pii_ok = (
        "4111" not in scrubbed
        and "test@example.com" not in scrubbed
        and "user@okicici" not in scrubbed
        and "9876543210" not in scrubbed
        and counts.get("credit_card", 0) >= 1
    )
    pii_check = {
        "passed": pii_ok,
        "patterns_verified": [k for k, v in counts.items() if v > 0],
        "issues": [] if pii_ok else ["PrivacyRedactor self-test failed to redact synthetic tokens."],
    }

    # 12. Monitoring, SQLite WAL Backup Roundtrip & QA Roster
    telemetry_path = Path(os.getenv("TELEMETRY_LOG_FILE", "monitoring/telemetry.jsonl"))
    telemetry_dir_writable = False
    if telemetry_path.parent.exists() and os.access(telemetry_path.parent, os.W_OK):
        try:
            with tempfile.NamedTemporaryFile(dir=str(telemetry_path.parent), prefix=".write_probe_", delete=True):
                telemetry_dir_writable = True
        except OSError:
            telemetry_dir_writable = False
    qa_db_path = log_dir / "qa_roster.sqlite3"
    if qa_db_path.exists():
        roster_summary = ShadowQARoster(qa_db_path).get_roster_summary()
    else:
        roster_summary = {
            "active_reviewer_count": 0,
            "by_role": {"shadow_reviewer": 0, "shadow_lead": 0, "incident_responder": 0},
            "by_scope": {},
            "staffing_ready": False,
            "members": [],
        }

    # Functional backup verification in an isolated temp directory without leaving repository DB artifacts
    backup_verified = False
    backup_err: Optional[str] = None
    try:
        probe_salt = hmac_val if not hmac_issues else "preflight-local-probe-hmac-salt-min-32-chars"
        with tempfile.TemporaryDirectory() as tmp_probe_dir:
            probe_dir = Path(tmp_probe_dir)
            probe_pipe = ShadowPipeline(
                audit_log_path=str(probe_dir / "esc.jsonl"),
                predictions_log_path=str(probe_dir / "pred.jsonl"),
                reviews_log_path=str(probe_dir / "rev.jsonl"),
                db_path=str(probe_dir / "probe.sqlite3"),
                environment_mode="LOCAL_SIMULATION",
                authorization_granted=False,
                hmac_salt=probe_salt,
            )
            b_res = probe_pipe.backup_database(probe_dir / "probe_backup.sqlite3")
            backup_verified = bool(b_res.get("valid"))
    except Exception as exc:
        backup_err = str(exc)

    ops_issues: List[str] = []
    if not telemetry_dir_writable:
        ops_issues.append(f"Telemetry directory is missing or not writable: '{telemetry_path.parent}'.")
    if not backup_verified:
        ops_issues.append(f"SQLite backup/audit-chain probe failed: {backup_err}")
    if not roster_summary["staffing_ready"]:
        ops_issues.append(
            f"QA reviewer roster unstaffed (active={roster_summary['active_reviewer_count']}; requires >=1 shadow_reviewer and >=1 shadow_lead)."
        )
    ops_check = {
        "passed": len(ops_issues) == 0,
        "telemetry_dir_ready": telemetry_dir_writable,
        "backup_restore_audit_chain_verified": backup_verified,
        "qa_roster": roster_summary,
        "issues": ops_issues,
    }

    checks = {
        "1_partner_authorization_and_dpa": auth_check,
        "2_environment_mode_and_isolation": env_check,
        "3_admin_authentication_and_cors": admin_check,
        "4_hmac_secret_and_signatures": hmac_check,
        "5_tls_ingress_configuration": tls_check,
        "6_kms_encryption_at_rest": kms_check,
        "7_vault_secret_management": vault_check,
        "8_redis_readiness": redis_check,
        "9_database_persistence_and_scaling": storage_check,
        "10_model_artifact_integrity": artifact_check,
        "11_pii_redaction_self_test": pii_check,
        "12_monitoring_backup_and_qa_roster": ops_check,
    }
    passed_count = sum(1 for c in checks.values() if c.get("passed"))
    all_passed = passed_count == len(checks)

    if all_passed and env_mode == "AUTHORIZED_PRODUCTION_SHADOW":
        overall_status = "AUTHORIZED_PRODUCTION_SHADOW"
    elif all_passed:
        overall_status = "STAGING_PREFLIGHT_PASSED"
    elif not auth_check["passed"]:
        overall_status = "AUTHORIZATION_PENDING"
    else:
        overall_status = "BLOCKED_EXTERNAL_INFRASTRUCTURE"

    return {
        "schema_version": "gap04_preflight_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "target_environment": env_mode,
        "overall_status": overall_status,
        "passed_checks": passed_count,
        "total_checks": len(checks),
        "all_passed": all_passed,
        "checks": checks,
    }
