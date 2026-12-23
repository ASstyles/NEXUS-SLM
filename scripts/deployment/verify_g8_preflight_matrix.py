"""Canonical G8 12-item deployment preflight matrix verifier and empirical security probe runner.

Executes the real `src.pilot.preflight.run_deployment_preflight` validator against the
current repository/environment (read-only, zero fabricated secrets or tickets), performs
isolated `TemporaryDirectory` empirical checks for fail-closed authorization (`403`) and
non-mutation response headers (`X-Nexus-Shadow-Mode: true`, `X-Nexus-Ticket-Mutated: false`),
audits preserved local log counts without counting them toward the 5,000 live ticket gate,
and inspects staging deployment configuration for code-vs-infra mismatches.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from src.pilot.preflight import run_deployment_preflight  # noqa: E402
from src.pilot.shadow_pipeline import ShadowPipeline  # noqa: E402


CANONICAL_CHECK_METADATA: Dict[str, Dict[str, str]] = {
    "1_partner_authorization_and_dpa": {
        "exact_description": "Partner Authorization & DPA approval gate (NEXUS_PILOT_AUTHORIZED, NEXUS_PARTNER_AUTH_REF, NEXUS_DPA_APPROVED).",
        "required_evidence": "Signed written partner authorization referencing NEXUS_PARTNER_AUTH_REF and executed DPA (NEXUS_DPA_APPROVED=true, NEXUS_PILOT_AUTHORIZED=true).",
        "code_fix": "Already applied: ShadowPipeline.ingest_ticket() fails closed with AUTHORIZATION_REQUIRED and POST /shadow/ingest returns HTTP 403 when authorization_granted=False in AUTHORIZED_STAGING/AUTHORIZED_PRODUCTION_SHADOW.",
        "external_dependency": "Partner Sponsor written authorization + Partner Legal & DPO signed Data Processing Agreement (DPA).",
        "exact_retest_command": ".venv/Scripts/python.exe scripts/deployment/run_staging_preflight.py --target AUTHORIZED_PRODUCTION_SHADOW --strict",
    },
    "2_environment_mode_and_isolation": {
        "exact_description": "Environment mode validity (VALID_PILOT_ENVIRONMENTS) and staging/production storage path isolation.",
        "required_evidence": "target_environment in {LOCAL_SIMULATION, AUTHORIZED_STAGING, AUTHORIZED_PRODUCTION_SHADOW} and staging log dir isolated from production paths.",
        "code_fix": "Already applied: VALID_PILOT_ENVIRONMENTS enforced in src/utils/config.py and src/pilot/shadow_pipeline.py; SQLite queries scoped by environment_mode.",
        "external_dependency": "None locally (for production rollout, SRE must provision separate isolated staging and production PVCs/volumes).",
        "exact_retest_command": ".venv/Scripts/python.exe -c \"from src.pilot.preflight import run_deployment_preflight; print(run_deployment_preflight(target_environment='AUTHORIZED_PRODUCTION_SHADOW')['checks']['2_environment_mode_and_isolation'])\"",
    },
    "3_admin_authentication_and_cors": {
        "exact_description": "Admin authentication enforcement (NEXUS_ENFORCE_ADMIN_AUTH=true), >=32-char non-placeholder NEXUS_ADMIN_KEY entropy validation, and non-wildcard ALLOWED_ORIGINS.",
        "required_evidence": "NEXUS_ADMIN_KEY (>=32 chars, not in KNOWN_INSECURE_KEYS) injected via Vault/secret store, NEXUS_ENFORCE_ADMIN_AUTH=true, explicit ALLOWED_ORIGINS allowlist.",
        "code_fix": "Already applied: fail-closed Bearer auth with hmac.compare_digest in api/auth.py; AppConfig rejects empty/weak keys in production and fails closed to ALLOWED_ORIGINS=[]. Proposed patch: check comma-separated '*' tokens in src/pilot/preflight.py:159.",
        "external_dependency": "Provisioned high-entropy NEXUS_ADMIN_KEY in external secret store and approved partner origin allowlist in ALLOWED_ORIGINS.",
        "exact_retest_command": ".venv/Scripts/python.exe -c \"from src.pilot.preflight import run_deployment_preflight; print(run_deployment_preflight(target_environment='AUTHORIZED_PRODUCTION_SHADOW')['checks']['3_admin_authentication_and_cors'])\"",
    },
    "4_hmac_secret_and_signatures": {
        "exact_description": "Persistent >=32-char NEXUS_PILOT_HMAC_SALT validation, key versioning (v1/v2 rotation), and mandatory X-Nexus-Signature verification in staging/prod.",
        "required_evidence": "Persistent >=32-char NEXUS_PILOT_HMAC_SALT from Vault/KMS, NEXUS_PILOT_HMAC_KEY_VERSION set, and NEXUS_PILOT_REQUIRE_SIGNATURE=true.",
        "code_fix": "Already applied: validate_hmac_secret() in src/utils/config.py; constant-time signature & dual-key rotation verification in src/pilot/shadow_pipeline.py; HTTP 401/403 enforcement in api/shadow.py.",
        "external_dependency": "Partner SecOps/SRE provisioned persistent HMAC secret shared securely with webhook mirror relay and rotation schedule.",
        "exact_retest_command": ".venv/Scripts/python.exe -c \"from src.pilot.preflight import run_deployment_preflight; print(run_deployment_preflight(target_environment='AUTHORIZED_PRODUCTION_SHADOW')['checks']['4_hmac_secret_and_signatures'])\"",
    },
    "5_tls_ingress_configuration": {
        "exact_description": "Strict TLS 1.3 minimum version, NGINX TLSv1.3-only config verification, and valid non-expired X.509 PEM certificate (>=14 days remaining).",
        "required_evidence": "deploy/nginx/staging_tls13.conf enforces TLSv1.3-only (no legacy TLSv1.0-1.2) and NEXUS_TLS_CERT_PATH points to valid CA-signed PEM certificate with >=14 days remaining.",
        "code_fix": "Already applied: deploy/nginx/staging_tls13.conf enforces strict TLSv1.3 + HSTS/nosniff/DENY headers; validate_tls_certificate() parses PEM expiry via cryptography.x509. Proposed patch: expose read-only public cert path or NEXUS_TLS_CERT_PATH to nexus-staging-api in docker-compose.staging.yml if running preflight inside the container.",
        "external_dependency": "External CA-issued TLS 1.3 certificate and private key provisioned at host cert mount and NEXUS_TLS_CERT_PATH.",
        "exact_retest_command": ".venv/Scripts/python.exe -c \"from src.pilot.preflight import run_deployment_preflight; print(run_deployment_preflight(target_environment='AUTHORIZED_PRODUCTION_SHADOW')['checks']['5_tls_ingress_configuration'])\"",
    },
    "6_kms_encryption_at_rest": {
        "exact_description": "KMS key identifier validation (AWS KMS ARN, GCP KMS resource, Azure Key Vault URI, or Vault Transit URI), key rotation, and storage/backup encryption flags.",
        "required_evidence": "Valid NEXUS_KMS_KEY_ID plus NEXUS_KMS_ROTATION_ENABLED=true, NEXUS_STORAGE_ENCRYPTION_AT_REST=true, and NEXUS_BACKUP_ENCRYPTION_ENABLED=true backed by actual cloud/host encryption.",
        "code_fix": "Already applied: validate_kms_configuration() in src/pilot/secret_manager.py validates identifier format and encryption/rotation flags. Note: code checks env flags/format only; it does not call cloud KMS APIs to attest disk encryption.",
        "external_dependency": "Cloud KMS/Vault Transit key provisioned with automated rotation, encrypted PVC/EBS volume at rest, and encrypted backup bucket.",
        "exact_retest_command": ".venv/Scripts/python.exe -c \"from src.pilot.preflight import run_deployment_preflight; print(run_deployment_preflight(target_environment='AUTHORIZED_PRODUCTION_SHADOW')['checks']['6_kms_encryption_at_rest'])\"",
    },
    "7_vault_secret_management": {
        "exact_description": "External Vault / mounted Docker secrets integration check (NEXUS_VAULT_SECRETS_DIR=/run/secrets, vault_* resolved secret source, or VAULT_ADDR).",
        "required_evidence": "Active Vault Agent / Docker secrets mount at /run/secrets containing admin/HMAC secrets with entropy validation (zero plaintext repo secrets).",
        "code_fix": "Already applied: resolve_secret_value() prioritizes mounted secret files under NEXUS_VAULT_SECRETS_DIR before env vars and emits safe metadata without plaintext. Proposed patch: either implement Vault HTTP API client when VAULT_ADDR is set or stop passing Check 7 on VAULT_ADDR alone without verified secret source.",
        "external_dependency": "Provisioned HashiCorp Vault / cloud secret manager + Vault Agent injector or Docker secrets mount on target host.",
        "exact_retest_command": ".venv/Scripts/python.exe -c \"from src.pilot.preflight import run_deployment_preflight; print(run_deployment_preflight(target_environment='AUTHORIZED_PRODUCTION_SHADOW')['checks']['7_vault_secret_management'])\"",
    },
    "8_redis_readiness": {
        "exact_description": "Distributed Redis rate limiter readiness (NEXUS_RATE_LIMITING_BACKEND=redis, REDIS_URL with rediss:// TLS and auth credentials, strict_reject fail-closed mode, optional live PING).",
        "required_evidence": "Live TLS-enabled authenticated Redis instance (rediss://:pass@host:port/db), RATE_LIMIT_FAIL_CLOSED=true / strict_reject, and passing --ping-redis check.",
        "code_fix": "Already applied: RedisSlidingWindowRateLimiter with Lua atomic script and strict_reject HTTP 503 outage behavior in api/middleware.py. Proposed patch: update docker-compose.staging.yml REDIS_URL from redis:// to rediss:// with Redis TLS configuration/certs so staging compose satisfies preflight Check 8.",
        "external_dependency": "Provisioned external/staging Redis server with TLS 1.3/1.2 (`rediss://`), AUTH password, and network reachability for live PING.",
        "exact_retest_command": ".venv/Scripts/python.exe scripts/deployment/run_staging_preflight.py --target AUTHORIZED_PRODUCTION_SHADOW --ping-redis",
    },
    "9_database_persistence_and_scaling": {
        "exact_description": "Shadow store persistence backend and single-writer scaling safety check (SQLite WAL allowed strictly for NEXUS_REPLICA_COUNT=1; >1 requires external PostgreSQL).",
        "required_evidence": "NEXUS_SHADOW_DB_BACKEND=sqlite_wal with NEXUS_REPLICA_COUNT=1, or migration to external HA PostgreSQL when scaling >1 replica.",
        "code_fix": "Already applied: ShadowPipeline uses SQLite WAL + UNIQUE(environment_mode, idempotency_key) + preflight fails Check 9 if sqlite_wal with NEXUS_REPLICA_COUNT > 1.",
        "external_dependency": "None for single-writer staging (external managed PostgreSQL required only if horizontal scaling >1 replica is needed).",
        "exact_retest_command": ".venv/Scripts/python.exe -c \"from src.pilot.preflight import run_deployment_preflight; print(run_deployment_preflight(target_environment='AUTHORIZED_PRODUCTION_SHADOW')['checks']['9_database_persistence_and_scaling'])\"",
    },
    "10_model_artifact_integrity": {
        "exact_description": "SHA-256 integrity verification of present local weight artifacts listed in models/artifact_manifest.json.",
        "required_evidence": "models/artifact_manifest.json exists and every present artifact matches recorded SHA-256 with 0 hash mismatches.",
        "code_fix": "Already applied: _check_artifact_manifest_integrity() computes streaming SHA-256 checks; api/main.py also runs _verify_runtime_manifests() on /ready and /model/rollback.",
        "external_dependency": "None locally (for neural prod deployment, external artifact registry must supply matching SHA-256 verified weights).",
        "exact_retest_command": ".venv/Scripts/python.exe -c \"from src.pilot.preflight import run_deployment_preflight; print(run_deployment_preflight(target_environment='AUTHORIZED_PRODUCTION_SHADOW')['checks']['10_model_artifact_integrity'])\"",
    },
    "11_pii_redaction_self_test": {
        "exact_description": "Synthetic PII redaction self-test via PrivacyRedactor.redact_sensitive_data() on credit card, email, UPI VPA, and phone tokens.",
        "required_evidence": "Synthetic tokens fully stripped from output text and credit_card redaction count >= 1.",
        "code_fix": "Already applied: PrivacyRedactor redacts 17 PII/secret categories with O(n) OTP/account scanners and 100,000-char fail-closed cap. Proposed patch: run PHONE_REGEX (or +country-code 12-digit phone pattern) before AADHAAR_REGEX so '+919876543210' is tagged as phone instead of '+[REDACTED_AADHAAR]'.",
        "external_dependency": "None locally (external InfoSec sign-off required for partner-specific PII field catalog prior to live traffic).",
        "exact_retest_command": ".venv/Scripts/python.exe -c \"from src.pilot.preflight import run_deployment_preflight; print(run_deployment_preflight(target_environment='AUTHORIZED_PRODUCTION_SHADOW')['checks']['11_pii_redaction_self_test'])\"",
    },
    "12_monitoring_backup_and_qa_roster": {
        "exact_description": "Monitoring telemetry directory readiness, isolated SQLite WAL online backup/restore audit hash-chain probe, and ShadowQARoster staffing (>=1 shadow_reviewer and >=1 shadow_lead).",
        "required_evidence": "monitoring/ writable, online SQLite backup + verify_backup() returns valid=true, and qa_roster.sqlite3 contains >=1 active shadow_reviewer and >=1 active shadow_lead (non-synthetic IDs).",
        "code_fix": "Already applied: ShadowPipeline.backup_database()/verify_backup() and ShadowQARoster PBKDF2-HMAC token auth implemented. Proposed patches: (a) check actual write permission and fail Check 12 if telemetry dir missing/unwritable in src/pilot/preflight.py:252; (b) enforce QA reviewer token auth on POST /shadow/review instead of shared admin key alone; (c) extend purge_expired_records() to handle shadow_reviews retention policy and rotated .1 JSONL files.",
        "external_dependency": "Real named human QA staffing (>=1 shadow_reviewer, >=1 shadow_lead, plus incident_responder) onboarded into qa_roster.sqlite3.",
        "exact_retest_command": ".venv/Scripts/python.exe -c \"from src.pilot.preflight import run_deployment_preflight; print(run_deployment_preflight(target_environment='AUTHORIZED_PRODUCTION_SHADOW')['checks']['12_monitoring_backup_and_qa_roster'])\"",
    },
}


def inspect_preserved_logs() -> Dict[str, Any]:
    pred_p = WORKSPACE_ROOT / "experiments" / "artifacts" / "shadow_predictions.jsonl"
    esc_p = WORKSPACE_ROOT / "experiments" / "artifacts" / "shadow_escalations.jsonl"
    rev_p = WORKSPACE_ROOT / "experiments" / "artifacts" / "shadow_reviews.jsonl"
    tel_p = WORKSPACE_ROOT / "monitoring" / "telemetry.jsonl"

    pred_rows = (
        [json.loads(line) for line in pred_p.read_text(encoding="utf-8").splitlines() if line.strip()]
        if pred_p.exists()
        else []
    )
    esc_rows = (
        [json.loads(line) for line in esc_p.read_text(encoding="utf-8").splitlines() if line.strip()]
        if esc_p.exists()
        else []
    )
    rev_rows = (
        [json.loads(line) for line in rev_p.read_text(encoding="utf-8").splitlines() if line.strip()]
        if rev_p.exists()
        else []
    )
    tel_rows = (
        [json.loads(line) for line in tel_p.read_text(encoding="utf-8").splitlines() if line.strip()]
        if tel_p.exists()
        else []
    )

    env_counts: Counter[str] = Counter()
    dedup_live = set()
    for r in pred_rows:
        env = str(r.get("environment_mode") or "LOCAL_SIMULATION_UNLABELLED")
        env_counts[env] += 1
        if env == "AUTHORIZED_PRODUCTION_SHADOW":
            idem = r.get("idempotency_key") or r.get("ticket_id") or r.get("record_id")
            if idem:
                dedup_live.add(str(idem))

    return {
        "authorized_production_shadow_unique_tickets": len(dedup_live),
        "target_tickets": 5000,
        "target_days": 14,
        "shadow_predictions_rows": len(pred_rows),
        "shadow_escalations_rows": len(esc_rows),
        "shadow_reviews_rows": len(rev_rows),
        "monitoring_telemetry_rows": len(tel_rows),
        "predictions_by_environment": dict(env_counts),
        "local_simulations_excluded_from_g8": True,
    }


def run_empirical_security_probes() -> Dict[str, Any]:
    """Run isolated in-process FastAPI TestClient probes for fail-closed auth & non-mutation headers."""
    from fastapi.testclient import TestClient

    prev_env = {k: os.environ.get(k) for k in ("NEXUS_ENV", "NEXUS_ADMIN_KEY", "NEXUS_ENFORCE_ADMIN_AUTH", "DISABLE_RATE_LIMIT")}
    test_admin_key = "g8-verify-probe-admin-key-min-32-chars-ok"
    test_hmac_salt = "g8-verify-probe-hmac-salt-min-32-chars-ok"
    try:
        os.environ["NEXUS_ENV"] = "test"
        os.environ["NEXUS_ADMIN_KEY"] = test_admin_key
        os.environ["NEXUS_ENFORCE_ADMIN_AUTH"] = "true"
        os.environ["DISABLE_RATE_LIMIT"] = "1"

        from src.utils.config import reload_config

        reload_config()
        from api.main import app
        from api.shadow import reset_shadow_pipeline, set_shadow_pipeline

        with tempfile.TemporaryDirectory() as tmpdir:
            td = Path(tmpdir)

            # 1. Fail-closed probe on AUTHORIZED_PRODUCTION_SHADOW with authorization_granted=False
            unauth_pipe = ShadowPipeline(
                predictor_fn=None,
                audit_log_path=str(td / "esc_u.jsonl"),
                predictions_log_path=str(td / "pred_u.jsonl"),
                reviews_log_path=str(td / "rev_u.jsonl"),
                db_path=str(td / "shadow_u.sqlite3"),
                pseudonymize=True,
                environment_mode="AUTHORIZED_PRODUCTION_SHADOW",
                authorization_granted=False,
                hmac_salt=test_hmac_salt,
            )
            execute_blocked = False
            try:
                unauth_pipe.execute_customer_action("refund")
            except PermissionError:
                execute_blocked = True

            set_shadow_pipeline(unauth_pipe)
            with TestClient(app) as client:
                r_health = client.get("/shadow/health")
                r_no_auth_status = client.get("/shadow/status")
                r_no_auth_metrics = client.get("/shadow/metrics")
                r_no_auth_ingest = client.post(
                    "/shadow/ingest",
                    json={"ticket_id": "PROBE-NOAUTH", "text": "Synthetic probe"},
                )
                r_bad_bearer = client.post(
                    "/shadow/ingest",
                    headers={"Authorization": "Bearer wrong-key-000000000000000000000000"},
                    json={"ticket_id": "PROBE-BADAUTH", "text": "Synthetic probe"},
                )
                r_unauth_prod = client.post(
                    "/shadow/ingest",
                    headers={"Authorization": f"Bearer {test_admin_key}"},
                    json={"ticket_id": "PROBE-UNAUTH-PROD", "text": "Synthetic probe"},
                )

            # 2. Isolated LOCAL_SIMULATION probe verifying non-mutation headers on HTTP 200
            local_pipe = ShadowPipeline(
                predictor_fn=None,
                audit_log_path=str(td / "esc_l.jsonl"),
                predictions_log_path=str(td / "pred_l.jsonl"),
                reviews_log_path=str(td / "rev_l.jsonl"),
                db_path=str(td / "shadow_l.sqlite3"),
                pseudonymize=True,
                environment_mode="LOCAL_SIMULATION",
                authorization_granted=False,
                hmac_salt=test_hmac_salt,
            )
            set_shadow_pipeline(local_pipe)
            with TestClient(app) as client:
                r_local_ok = client.post(
                    "/shadow/ingest",
                    headers={"Authorization": f"Bearer {test_admin_key}"},
                    json={"ticket_id": "PROBE-LOCAL-1", "text": "Synthetic refund query test@example.com"},
                )

            reset_shadow_pipeline()

            return {
                "probe_isolation": "tempfile.TemporaryDirectory (zero repo artifacts mutated)",
                "execute_customer_action_raises_permission_error": execute_blocked,
                "shadow_health_status": r_health.status_code,
                "shadow_health_payload": r_health.json(),
                "unauthenticated_status_code": r_no_auth_status.status_code,
                "unauthenticated_metrics_code": r_no_auth_metrics.status_code,
                "unauthenticated_ingest_code": r_no_auth_ingest.status_code,
                "invalid_bearer_ingest_code": r_bad_bearer.status_code,
                "unauthorized_prod_ingest": {
                    "status_code": r_unauth_prod.status_code,
                    "detail": r_unauth_prod.json().get("detail"),
                    "header_shadow_mode": r_unauth_prod.headers.get("X-Nexus-Shadow-Mode"),
                    "header_ticket_mutated": r_unauth_prod.headers.get("X-Nexus-Ticket-Mutated"),
                    "queue_depth_after": unauth_pipe.queue.qsize(),
                    "rejected_requests_metric": unauth_pipe.metrics["rejected_requests"],
                },
                "local_sim_ingest_headers": {
                    "status_code": r_local_ok.status_code,
                    "header_shadow_mode": r_local_ok.headers.get("X-Nexus-Shadow-Mode"),
                    "header_ticket_mutated": r_local_ok.headers.get("X-Nexus-Ticket-Mutated"),
                    "body_customer_ticket_mutated": r_local_ok.json().get("customer_ticket_mutated"),
                    "pseudonymized_ticket_id_prefix": (
                        str(r_local_ok.json().get("shadow_prediction", {}).get("ticket_id", ""))[:5]
                    ),
                },
            }
    finally:
        for k, v in prev_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        from src.utils.config import reload_config

        try:
            reload_config()
        except ValueError:
            # Expected when restoring unconfigured production environment (fail-closed validation)
            pass


def inspect_static_infra_findings() -> List[Dict[str, str]]:
    """Read-only inspection of staging deployment config vs preflight requirements."""
    findings: List[Dict[str, str]] = []
    staging_compose = WORKSPACE_ROOT / "docker-compose.staging.yml"
    if staging_compose.exists():
        txt = staging_compose.read_text(encoding="utf-8")
        if "REDIS_URL=redis://:" in txt:
            findings.append({
                "id": "INFRA-CFG-01",
                "severity": "HIGH",
                "file": "docker-compose.staging.yml:77",
                "finding": "REDIS_URL uses plaintext 'redis://' scheme instead of 'rediss://' TLS, which fails preflight Check 8 under AUTHORIZED_STAGING/AUTHORIZED_PRODUCTION_SHADOW.",
                "proposed_fix": "Configure Redis server with TLS (--tls-port 6379 --port 0 --tls-cert-file ... --tls-key-file ... --tls-ca-cert-file ...) and change REDIS_URL to rediss://:${NEXUS_STAGING_REDIS_PASSWORD}@nexus-staging-redis:6379/0.",
            })
        if "NEXUS_TLS_CERT_PATH" not in txt:
            findings.append({
                "id": "INFRA-CFG-02",
                "severity": "MEDIUM",
                "file": "docker-compose.staging.yml:50-84",
                "finding": "NEXUS_TLS_CERT_PATH is not passed into nexus-staging-api (certs are mounted only into nexus-staging-ingress), so running preflight inside the API container fails Check 5.",
                "proposed_fix": "Mount public cert tls.crt read-only into nexus-staging-api (not tls.key) and set NEXUS_TLS_CERT_PATH=/etc/nginx/certs/tls.crt for in-container preflight validation.",
            })

    nginx_conf = WORKSPACE_ROOT / "deploy" / "nginx" / "staging_tls13.conf"
    if nginx_conf.exists():
        ntxt = nginx_conf.read_text(encoding="utf-8")
        if "ssl_protocols TLSv1.3;" in ntxt and not any(v in ntxt for v in ("TLSv1 ", "TLSv1.0", "TLSv1.1", "TLSv1.2")):
            findings.append({
                "id": "INFRA-CFG-03",
                "severity": "INFO",
                "file": "deploy/nginx/staging_tls13.conf:18",
                "finding": "TLSv1.3-only ingress verified (HSTS, nosniff, DENY, no-referrer, Permissions-Policy, Cache-Control: no-store, server_tokens off, client_max_body_size 1m). Internal upstream hop uses plaintext HTTP over isolated internal Docker bridge.",
                "proposed_fix": "For multi-node/cluster deployments beyond single-host compose, enable service-mesh mTLS on the internal hop.",
            })

    findings.extend([
        {
            "id": "CODE-AUDIT-01",
            "severity": "MEDIUM",
            "file": "src/pilot/preflight.py:159",
            "finding": "CORS wildcard check compares allowed_origins == '*' literally; comma-separated entries containing '*' (e.g. 'https://a.example,*') would not be flagged.",
            "proposed_fix": "Check any(o.strip() == '*' for o in allowed_origins.split(',')).",
        },
        {
            "id": "CODE-AUDIT-02",
            "severity": "MEDIUM",
            "file": "src/pilot/secret_manager.py:39-107 & src/pilot/preflight.py:201",
            "finding": "Preflight Check 7 treats VAULT_ADDR being set as sufficient to pass, while resolve_secret_value() only reads files from NEXUS_VAULT_SECRETS_DIR, optional kms_decrypt_fn, or env vars (never queries VAULT_ADDR over HTTP).",
            "proposed_fix": "Require vault_dir_exists or admin_key_meta.source.startswith('vault_') (or implement Vault KV HTTP client with token/AppRole auth).",
        },
        {
            "id": "CODE-AUDIT-03",
            "severity": "MEDIUM",
            "file": "api/shadow.py:208-235 & src/pilot/qa_roster.py:160",
            "finding": "POST /shadow/review relies solely on shared verify_admin_access Bearer key and accepts caller-supplied reviewer_id without verifying individual ShadowQARoster.authenticate_reviewer() PBKDF2 tokens.",
            "proposed_fix": "Require and verify per-reviewer QA token header (e.g. X-Nexus-QA-Token) via ShadowQARoster.authenticate_reviewer() in AUTHORIZED_STAGING/AUTHORIZED_PRODUCTION_SHADOW.",
        },
        {
            "id": "CODE-AUDIT-04",
            "severity": "MEDIUM",
            "file": "src/pilot/shadow_pipeline.py:1147-1204",
            "finding": "purge_expired_records() removes expired shadow_predictions and shadow_escalations, but does not purge expired shadow_reviews (which hold reviewer_id/notes/pseudonymized ticket_id) or rotated JSONL backup files (*.jsonl.1).",
            "proposed_fix": "Document retention SLA for shadow_reviews (delete or anonymize after DPA window while keeping hash-chained shadow_events metadata) and prune rotated .1 JSONL backups.",
        },
        {
            "id": "CODE-AUDIT-05",
            "severity": "LOW",
            "file": "src/pilot/privacy_redactor.py:279-286",
            "finding": "AADHAAR_REGEX runs before PHONE_REGEX, so '+919876543210' in Check 11 self-test is redacted as '+[REDACTED_AADHAAR]' instead of '[PHONE_REDACTED]' (digits are scrubbed, classification label is inaccurate).",
            "proposed_fix": "Run international phone regex (leading +country-code 11-13 digits) before AADHAAR_REGEX.",
        },
        {
            "id": "CODE-AUDIT-06",
            "severity": "LOW",
            "file": "src/pilot/preflight.py:252-279",
            "finding": "Check 12 assigns telemetry_dir_writable = telemetry_path.parent.exists() without testing write permission and does not append to ops_issues if False.",
            "proposed_fix": "Verify os.access(telemetry_path.parent, os.W_OK) (or temp write probe) and append to ops_issues on failure.",
        },
        {
            "id": "CODE-AUDIT-07",
            "severity": "LOW",
            "file": "api/shadow.py:160-200",
            "finding": "Non-mutation headers (X-Nexus-Shadow-Mode, X-Nexus-Ticket-Mutated) are attached after verify_admin_access and X-Nexus-Signature checks, so 401/403 signature/auth failures omit them.",
            "proposed_fix": "Include headers={'X-Nexus-Shadow-Mode': 'true', 'X-Nexus-Ticket-Mutated': 'false'} on 401/403 signature HTTPExceptions as well.",
        },
    ])
    return findings


def build_matrix(target_env: str = "AUTHORIZED_PRODUCTION_SHADOW") -> Dict[str, Any]:
    preflight = run_deployment_preflight(target_environment=target_env)
    rows: List[Dict[str, Any]] = []

    for check_id, result in preflight["checks"].items():
        meta = CANONICAL_CHECK_METADATA[check_id]
        passed = bool(result.get("passed"))
        issues = result.get("issues", [])
        root_cause = "None (passed locally)." if passed else "; ".join(str(x) for x in issues)
        final_status = "PASS" if passed else "BLOCKED_EXTERNAL_DEPENDENCY"
        rows.append({
            "check_id": check_id,
            "exact_description": meta["exact_description"],
            "required_evidence": meta["required_evidence"],
            "existing_status": "PASS" if passed else "FAIL",
            "root_cause_of_failure": root_cause,
            "code_fix": meta["code_fix"],
            "external_dependency": meta["external_dependency"],
            "exact_retest_command": meta["exact_retest_command"],
            "final_status": final_status,
            "validator_details": result,
        })

    return {
        "schema_version": "g8_preflight_12_matrix_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "target_environment": preflight["target_environment"],
        "validator_overall_status": preflight["overall_status"],
        "g8_gate_status": "BLOCKED_EXTERNAL_DEPENDENCY",
        "passed_checks": preflight["passed_checks"],
        "total_checks": preflight["total_checks"],
        "all_passed": preflight["all_passed"],
        "preserved_logs_audit": inspect_preserved_logs(),
        "empirical_security_probes": run_empirical_security_probes(),
        "static_config_and_code_findings": inspect_static_infra_findings(),
        "matrix_12_checks": rows,
        "raw_validator_output": preflight,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify canonical G8 12-item preflight matrix")
    parser.add_argument(
        "--target",
        default="AUTHORIZED_PRODUCTION_SHADOW",
        choices=("LOCAL_SIMULATION", "AUTHORIZED_STAGING", "AUTHORIZED_PRODUCTION_SHADOW"),
    )
    parser.add_argument(
        "--output",
        default="evidence/shadow/g8_preflight_12_matrix.json",
    )
    args = parser.parse_args()

    report = build_matrix(target_env=args.target)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(
        f"G8 Preflight Matrix | Target={report['target_environment']} | "
        f"Validator={report['validator_overall_status']} | "
        f"Gate={report['g8_gate_status']} | "
        f"Passed={report['passed_checks']}/{report['total_checks']} | "
        f"LiveTickets={report['preserved_logs_audit']['authorized_production_shadow_unique_tickets']}/5000"
    )
    for row in report["matrix_12_checks"]:
        print(f"  [{row['existing_status']}] {row['check_id']} -> {row['final_status']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
