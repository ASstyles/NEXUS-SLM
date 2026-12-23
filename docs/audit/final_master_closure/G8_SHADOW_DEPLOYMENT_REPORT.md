# G8 Shadow Deployment & Operational Infrastructure Report

**Status:** **`BLOCKED_EXTERNAL_DEPENDENCY`** (Preflight validator: `AUTHORIZATION_PENDING`)  
**Branch / HEAD:** `feat/nexus-slm-comprehensive-closure` / `f8ec485`  
**Authorized Production Shadow Tickets:** **`0 / 5,000`** (`0 / 14` days)  
**Canonical Preflight Result:** **`4 / 12` PASS, `8 / 12` BLOCKED_EXTERNAL_DEPENDENCY**  
**Machine-Readable Evidence:** [`evidence/shadow/g8_preflight_12_matrix.json`](../../../evidence/shadow/g8_preflight_12_matrix.json) | [`G8_FINAL_STATUS.json`](./G8_FINAL_STATUS.json)  
**Verifier Script:** [`scripts/deployment/verify_g8_preflight_matrix.py`](../../../scripts/deployment/verify_g8_preflight_matrix.py)

---

## 1. Environment Isolation & Preserved Local Log Audit

Local simulations, dry runs, and test fixtures are strictly excluded from the `G8` live shadow counter (`5,000` deduplicated `AUTHORIZED_PRODUCTION_SHADOW` tickets):

| Artifact | Rows Observed | Breakdown | Counts Toward `G8` (`5,000`)? |
|---|---:|---|---|
| `experiments/artifacts/shadow_predictions.jsonl` | `7` | `LOCAL_SIMULATION_UNLABELLED: 7` | **No (`0` live tickets)** |
| `experiments/artifacts/shadow_escalations.jsonl` | `6` | Local/test escalation records | **No (`0` live tickets)** |
| `experiments/artifacts/shadow_reviews.jsonl` | `0` | None | **No (`0` live tickets)** |
| `monitoring/telemetry.jsonl` | `285` | Local API & test telemetry | **No (`0` live tickets)** |

Confirmed independently by both `scripts/evaluation/shadow_pilot_monitor.py --json` and `scripts/deployment/verify_g8_preflight_matrix.py`: **`0 / 5,000` authorized production shadow tickets**.

---

## 2. Canonical 12-Item Preflight Matrix (`AUTHORIZED_PRODUCTION_SHADOW`)

Executed via the real `src/pilot/preflight.py::run_deployment_preflight(target_environment="AUTHORIZED_PRODUCTION_SHADOW")` validator (zero fabricated secrets, certs, DPAs, or reviewer records):

| Check ID | Description | Required Evidence | Existing | Root Cause of Failure | Code Fix (Applied vs Proposed) | External Dependency | Exact Retest Command | Final Status |
|---|---|---|---|---|---|---|---|---|
| `1_partner_authorization_and_dpa` | Partner Authorization & DPA approval gate (`NEXUS_PILOT_AUTHORIZED`, `NEXUS_PARTNER_AUTH_REF`, `NEXUS_DPA_APPROVED`) | Signed written partner auth + executed DPA | `FAIL` | `NEXUS_PILOT_AUTHORIZED=false`, `NEXUS_PARTNER_AUTH_REF` missing, `NEXUS_DPA_APPROVED=false` | Applied: `ShadowPipeline.ingest_ticket()` returns `AUTHORIZATION_REQUIRED`; `POST /shadow/ingest` returns HTTP `403` | Partner Sponsor written auth + Legal/DPO signed DPA | `.venv/Scripts/python.exe scripts/deployment/run_staging_preflight.py --target AUTHORIZED_PRODUCTION_SHADOW --strict` | `BLOCKED_EXTERNAL_DEPENDENCY` |
| `2_environment_mode_and_isolation` | Environment mode validity (`VALID_PILOT_ENVIRONMENTS`) & staging/prod path isolation | Valid mode; staging dir isolated from prod paths | `PASS` | None | Applied: `VALID_PILOT_ENVIRONMENTS` enforced; SQLite queries scoped by `environment_mode` | None locally (separate PVCs required in prod) | `.venv/Scripts/python.exe -c "from src.pilot.preflight import run_deployment_preflight; print(run_deployment_preflight(target_environment='AUTHORIZED_PRODUCTION_SHADOW')['checks']['2_environment_mode_and_isolation'])"` | `PASS` |
| `3_admin_authentication_and_cors` | Admin auth enforcement, `>=32`-char `NEXUS_ADMIN_KEY` entropy, non-wildcard `ALLOWED_ORIGINS` | Secret-store `NEXUS_ADMIN_KEY` + explicit `ALLOWED_ORIGINS` | `FAIL` | `NEXUS_ADMIN_KEY` missing (`source=missing`, `entropy_ok=false`) | Applied: constant-time Bearer auth (`api/auth.py`), fail-closed prod `ALLOWED_ORIGINS=[]`. Proposed (`CODE-AUDIT-01`): detect comma-separated `*` in `preflight.py:159` | High-entropy `NEXUS_ADMIN_KEY` in secret store + approved CORS origins | `.venv/Scripts/python.exe -c "from src.pilot.preflight import run_deployment_preflight; print(run_deployment_preflight(target_environment='AUTHORIZED_PRODUCTION_SHADOW')['checks']['3_admin_authentication_and_cors'])"` | `BLOCKED_EXTERNAL_DEPENDENCY` |
| `4_hmac_secret_and_signatures` | Persistent `>=32`-char `NEXUS_PILOT_HMAC_SALT`, key versioning, mandatory `X-Nexus-Signature` | Persistent HMAC secret from Vault/KMS + `NEXUS_PILOT_REQUIRE_SIGNATURE=true` | `FAIL` | `NEXUS_PILOT_HMAC_SALT` missing; `NEXUS_PILOT_REQUIRE_SIGNATURE=false` | Applied: `validate_hmac_secret()`, constant-time signature & dual-key `v1`/`v2` rotation, HTTP `401`/`403` checks | Partner SecOps/SRE provisioned persistent HMAC secret shared with webhook relay | `.venv/Scripts/python.exe -c "from src.pilot.preflight import run_deployment_preflight; print(run_deployment_preflight(target_environment='AUTHORIZED_PRODUCTION_SHADOW')['checks']['4_hmac_secret_and_signatures'])"` | `BLOCKED_EXTERNAL_DEPENDENCY` |
| `5_tls_ingress_configuration` | Strict TLS 1.3 minimum, NGINX `TLSv1.3`-only check, PEM cert expiry (`>=14` days) | `deploy/nginx/staging_tls13.conf` TLSv1.3-only + valid CA PEM at `NEXUS_TLS_CERT_PATH` | `FAIL` | `NEXUS_TLS_CERT_PATH` not configured (`nginx_tls13_only_verified=true`) | Applied: strict `TLSv1.3` NGINX config + `cryptography.x509` expiry parser. Proposed (`INFRA-CFG-02`): expose read-only `tls.crt` & `NEXUS_TLS_CERT_PATH` to `nexus-staging-api` | External CA-issued TLS 1.3 cert & private key | `.venv/Scripts/python.exe -c "from src.pilot.preflight import run_deployment_preflight; print(run_deployment_preflight(target_environment='AUTHORIZED_PRODUCTION_SHADOW')['checks']['5_tls_ingress_configuration'])"` | `BLOCKED_EXTERNAL_DEPENDENCY` |
| `6_kms_encryption_at_rest` | KMS key ID format, rotation flag, storage & backup encryption flags | Valid `NEXUS_KMS_KEY_ID` + rotation/storage/backup flags `true` backed by real encryption | `FAIL` | `NEXUS_KMS_KEY_ID` missing; rotation, storage, and backup encryption flags `false` | Applied: `validate_kms_configuration()` format & flag check (note: validates env flags only, no cloud KMS attestation) | Cloud KMS / Vault Transit key with rotation, encrypted PVCs & backup bucket | `.venv/Scripts/python.exe -c "from src.pilot.preflight import run_deployment_preflight; print(run_deployment_preflight(target_environment='AUTHORIZED_PRODUCTION_SHADOW')['checks']['6_kms_encryption_at_rest'])"` | `BLOCKED_EXTERNAL_DEPENDENCY` |
| `7_vault_secret_management` | External Vault / mounted Docker secrets integration (`/run/secrets`, `vault_*`, `VAULT_ADDR`) | Active `/run/secrets` mount supplying entropy-checked admin/HMAC secrets | `FAIL` | `VAULT_ADDR` unset and `/run/secrets` absent | Applied: `resolve_secret_value()` checks `/run/secrets` first. Proposed (`CODE-AUDIT-02`): implement Vault HTTP client or stop passing on `VAULT_ADDR` alone | HashiCorp Vault / cloud secret manager + Vault Agent or Docker secrets mount | `.venv/Scripts/python.exe -c "from src.pilot.preflight import run_deployment_preflight; print(run_deployment_preflight(target_environment='AUTHORIZED_PRODUCTION_SHADOW')['checks']['7_vault_secret_management'])"` | `BLOCKED_EXTERNAL_DEPENDENCY` |
| `8_redis_readiness` | Distributed Redis backend, `rediss://` TLS + auth, `strict_reject`, optional live PING | Live `rediss://:pass@host:port/db`, `RATE_LIMIT_FAIL_CLOSED=true`, passing `--ping-redis` | `FAIL` | `backend=memory`, `REDIS_URL` unset, `failure_mode=degraded_local` | Applied: Lua atomic `RedisSlidingWindowRateLimiter` + `strict_reject` `503`. Proposed (`INFRA-CFG-01`): change `docker-compose.staging.yml:77` from `redis://` to `rediss://` with Redis TLS | External/staging TLS-enabled authenticated Redis server | `.venv/Scripts/python.exe scripts/deployment/run_staging_preflight.py --target AUTHORIZED_PRODUCTION_SHADOW --ping-redis` | `BLOCKED_EXTERNAL_DEPENDENCY` |
| `9_database_persistence_and_scaling` | SQLite WAL single-writer safety (`replica_count=1`; `>1` requires PostgreSQL) | `sqlite_wal` + `NEXUS_REPLICA_COUNT=1` or external PostgreSQL | `PASS` | None (`sqlite_wal`, `replica_count=1`, `horizontal_scaling_supported=false`) | Applied: WAL mode, `UNIQUE(environment_mode, idempotency_key)`, preflight blocks `replica_count > 1` | None for single-writer (external HA PostgreSQL if scaling `>1`) | `.venv/Scripts/python.exe -c "from src.pilot.preflight import run_deployment_preflight; print(run_deployment_preflight(target_environment='AUTHORIZED_PRODUCTION_SHADOW')['checks']['9_database_persistence_and_scaling'])"` | `PASS` |
| `10_model_artifact_integrity` | SHA-256 verification of local artifacts in `models/artifact_manifest.json` | `0` SHA-256 mismatches | `PASS` | None (`8` verified present artifacts, `0` mismatches) | Applied: streaming SHA-256 check in preflight + `/ready` + `/model/rollback` | None locally (external registry in prod) | `.venv/Scripts/python.exe -c "from src.pilot.preflight import run_deployment_preflight; print(run_deployment_preflight(target_environment='AUTHORIZED_PRODUCTION_SHADOW')['checks']['10_model_artifact_integrity'])"` | `PASS` |
| `11_pii_redaction_self_test` | Synthetic PII redaction check (`PrivacyRedactor.redact_sensitive_data`) | Card, email, UPI, phone scrubbed; `credit_card >= 1` | `PASS` | None (`credit_card`, `email`, `aadhaar`, `upi_vpa` verified) | Applied: 17-category redactor, O(n) scanners, 100k char cap. Proposed (`CODE-AUDIT-05`): run international phone regex before `AADHAAR_REGEX` | None locally (InfoSec catalog sign-off for prod) | `.venv/Scripts/python.exe -c "from src.pilot.preflight import run_deployment_preflight; print(run_deployment_preflight(target_environment='AUTHORIZED_PRODUCTION_SHADOW')['checks']['11_pii_redaction_self_test'])"` | `PASS` |
| `12_monitoring_backup_and_qa_roster` | Telemetry dir, isolated SQLite WAL online backup/audit-chain probe, QA roster staffing | Writable `monitoring/`, `verify_backup()["valid"]==true`, `>=1 shadow_reviewer` & `>=1 shadow_lead` | `FAIL` | Backup probe **passed** (`true`), `telemetry_dir_ready=true`, but QA roster `active=0` | Applied: `backup_database()`/`verify_backup()` + `ShadowQARoster`. Proposed (`CODE-AUDIT-03/04/06`): enforce QA token on `/shadow/review`, prune `shadow_reviews`/`.1` logs, test write permission in Check 12 | Real named human QA reviewers (`shadow_reviewer`, `shadow_lead`, `incident_responder`) | `.venv/Scripts/python.exe -c "from src.pilot.preflight import run_deployment_preflight; print(run_deployment_preflight(target_environment='AUTHORIZED_PRODUCTION_SHADOW')['checks']['12_monitoring_backup_and_qa_roster'])"` | `BLOCKED_EXTERNAL_DEPENDENCY` |

---

## 3. Automated Test Verification & Empirical Probes

### 3.1 Pytest Suite (15 Shadow, Pilot, Preflight, Privacy & Security Files)
- **Exit Code:** `0`
- **Result:** **`125 passed, 1 skipped, 1 warning in 246.61s (0:04:06)`**
- **Skipped Test:** `tests/test_security_remediation.py:243` — live Redis instance unreachable locally on Windows (`NEXUS_REDIS_TEST_REQUIRED=true` in CI turns unreachable Redis into a hard failure).
- **Warning:** `StarletteDeprecationWarning` (`httpx` with `starlette.testclient`).
- **Command:**
  ```powershell
  .venv\Scripts\python.exe -m pytest tests/test_shadow_fail_closed_auth.py tests/test_shadow_endpoints.py tests/test_shadow_pilot.py tests/test_gap04_deployment_readiness.py tests/test_gap02_and_shadow_negative_paths.py tests/test_phase4_shadow_security.py tests/test_pilot_cli.py tests/test_security_remediation.py tests/test_codeql_security_remediation.py tests/test_phase6_security_perf_reliability.py tests/test_ci_security_scripts.py tests/test_gap06_dependency_security.py tests/test_gap07_security_and_typing.py tests/test_redis_production_acceptance.py tests/test_gap05_redis_and_trivy.py -q
  ```

### 3.2 Empirical Fail-Closed & Non-Mutation Probes (Isolated `TemporaryDirectory`)
Verified directly in `scripts/deployment/verify_g8_preflight_matrix.py` (exit code `0`, zero repo artifacts mutated):

| Probe | Observed Result |
|---|---|
| `ShadowPipeline.execute_customer_action("refund")` | Raises `PermissionError` (`true`) |
| `GET /shadow/health` | HTTP `200`, `{"status": "ok", "shadow_mode": true, "customer_action_blocked": true, "pii_redaction_enabled": true}` |
| Unauthenticated `GET /shadow/status`, `GET /shadow/metrics`, `POST /shadow/ingest` | HTTP `401` on all three |
| Invalid Bearer `POST /shadow/ingest` | HTTP `403` |
| Unauthorized `AUTHORIZED_PRODUCTION_SHADOW` (`authorization_granted=False`) `POST /shadow/ingest` | HTTP `403` (`AUTHORIZATION_REQUIRED`), `X-Nexus-Shadow-Mode: true`, `X-Nexus-Ticket-Mutated: false`, `queue_depth_after: 0`, `rejected_requests_metric: 1` |
| Isolated `LOCAL_SIMULATION` `POST /shadow/ingest` | HTTP `200`, `X-Nexus-Shadow-Mode: true`, `X-Nexus-Ticket-Mutated: false`, `customer_ticket_mutated: false`, `ticket_id` prefix `anon_` |

---

## 4. Operational Infrastructure Review (Implemented vs External vs Proposed Patches)

| Area | Implemented in Repository | External Infrastructure Dependency | Findings / Proposed Patches (for Integration Coordinator) |
|---|---|---|---|
| **Monitoring & Alerts** | `GET /shadow/metrics`, `GET /metrics?format=prometheus`, `GET /monitoring/drift`, `GET /monitoring/alerts`, `monitoring/telemetry.py`, `scripts/evaluation/shadow_pilot_monitor.py` | Live Prometheus/Alertmanager scrape target and 7-day production baseline | `CODE-AUDIT-06` (LOW): `src/pilot/preflight.py:252-279` checks `.exists()` rather than write permission and does not append to `ops_issues` |
| **Retention & Deletion** | `POST /shadow/purge` -> `purge_expired_records()` prunes `shadow_predictions` and `shadow_escalations` + active JSONL files; logs `RETENTION_PURGE` event | DPA-approved retention schedule & certificate of destruction | `CODE-AUDIT-04` (MEDIUM): `purge_expired_records()` does not prune expired `shadow_reviews` or rotated `*.jsonl.1` backup files |
| **Incident Handling & Rollback** | `pilot/GAP04_INCIDENT_RESPONSE_PLAN.md` (9-step protocol, 13 scenarios), `pilot/OPERATIONAL_RUNBOOK.md`, `POST /model/rollback`, `NEXUS_SHADOW_SAMPLING_RATE=0.0` kill switch, online SQLite `backup_database()`/`verify_backup()` | Named primary on-call `incident_responder` & partner SecOps channel | Ready in code; runbook verified |
| **Vault / KMS Integration** | `src/pilot/secret_manager.py` resolves `/run/secrets` files before env vars, validates KMS URI format & flags without logging plaintext | Live HashiCorp Vault / secret manager, Vault Agent mount, Cloud KMS / Vault Transit key with rotation, encrypted PVCs & backup storage | `CODE-AUDIT-02` (MEDIUM): Check 7 passes when `VAULT_ADDR` is set even though `resolve_secret_value()` does not call Vault over HTTP; KMS check validates env flags only (no cloud API attestation) |
| **Redis TLS** | `RedisSlidingWindowRateLimiter` Lua atomic script, `strict_reject` HTTP `503` outage mode, `rediss://` check in preflight | Live TLS-enabled authenticated Redis server | `INFRA-CFG-01` (HIGH): `docker-compose.staging.yml:77` uses plaintext `redis://` instead of `rediss://` (would fail Check 8 even with password set) |
| **TLS 1.3 Ingress** | `deploy/nginx/staging_tls13.conf` enforces `TLSv1.3`-only + HSTS, `nosniff`, `DENY`, `no-referrer`, `Permissions-Policy`, `Cache-Control: no-store`, `server_tokens off`, `client_max_body_size 1m`; X.509 expiry validator | External CA-issued `tls.crt`/`tls.key`; service-mesh mTLS if multi-node | `INFRA-CFG-02` (MEDIUM): `docker-compose.staging.yml` mounts certs only in `nexus-staging-ingress` and omits `NEXUS_TLS_CERT_PATH` in `nexus-staging-api` |
| **Data Minimization** | `PrivacyRedactor` (17 PII/secret categories, O(n) OTP/account scanners, 100k char fail-closed cap), `HMAC-SHA256` `anon_*` pseudonymization, sanitized `/shadow/review/queue` without raw text | Partner InfoSec sign-off on approved ticket field catalog | `CODE-AUDIT-05` (LOW): `AADHAAR_REGEX` precedes `PHONE_REGEX` in `src/pilot/privacy_redactor.py:279-286`, rewriting `+919876543210` as `+[REDACTED_AADHAAR]` (digits redacted, label inaccurate) |
| **Access Control** | Fail-closed Bearer admin auth (`api/auth.py`), `hmac.compare_digest`, `X-Nexus-Signature` verification, `ShadowQARoster` PBKDF2-HMAC tokens, synthetic reviewer ID block | Real human QA staffing (`shadow_reviewer`, `shadow_lead`) | `CODE-AUDIT-01` (MEDIUM): Check 3 checks `allowed_origins == '*'` literally; `CODE-AUDIT-03` (MEDIUM): `POST /shadow/review` checks shared admin key rather than per-reviewer QA token; `CODE-AUDIT-07` (LOW): non-mutation headers omitted on 401/403 auth/sig failures |

> Note: Shared files (`src/*`, `api/*`, `docker-compose*.yml`, `deploy/*`) were inspected **read-only** by Agent 5; the 9 recommended patches (`INFRA-CFG-01/02`, `CODE-AUDIT-01..07`) are handed off cleanly to the Integration Coordinator.

---

## 5. Exact External Requirements Remaining to Close G8

1. Signed written partner authorization (`NEXUS_PARTNER_AUTH_REF`, `NEXUS_PILOT_AUTHORIZED=true`) and executed DPA (`NEXUS_DPA_APPROVED=true`).
2. Provisioned `NEXUS_ADMIN_KEY` (`>=32` chars, high entropy) and approved `ALLOWED_ORIGINS` allowlist.
3. Provisioned persistent `NEXUS_PILOT_HMAC_SALT` (`>=32` chars) with key versioning and `NEXUS_PILOT_REQUIRE_SIGNATURE=true`.
4. CA-issued TLS 1.3 certificate and key configured at NGINX mount and `NEXUS_TLS_CERT_PATH`.
5. Cloud KMS / Vault Transit key with automated rotation, encrypted volumes at rest, and encrypted backup storage.
6. Active Vault Agent / Docker secrets mount at `/run/secrets` injecting runtime secrets.
7. Reachable TLS-enabled authenticated Redis instance (`rediss://`) with `RATE_LIMIT_FAIL_CLOSED=true` / `strict_reject` and passing `--ping-redis`.
8. Real human QA roster (`>=1 shadow_reviewer`, `>=1 shadow_lead`, plus `incident_responder`) onboarded into `qa_roster.sqlite3`.
9. Collection of **`5,000`** deduplicated live `AUTHORIZED_PRODUCTION_SHADOW` tickets over `>=14` days (currently **`0 / 5,000`**).
