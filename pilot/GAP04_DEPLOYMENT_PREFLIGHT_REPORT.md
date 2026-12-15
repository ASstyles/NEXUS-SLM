# NEXUS-SLM GAP-04 Deployment Preflight Report

**Preflight CLI:** [`scripts/deployment/run_staging_preflight.py`](file:///c:/Users/avira/Desktop/NEXUS-SLM/scripts/deployment/run_staging_preflight.py)  
**Machine-Readable Evidence:** [`evidence/shadow_pilot/gap04/staging_preflight_results.json`](file:///c:/Users/avira/Desktop/NEXUS-SLM/evidence/shadow_pilot/gap04/staging_preflight_results.json)  
**Current Environment Evaluation (`AUTHORIZED_STAGING` Target):** **`AUTHORIZATION_PENDING`** (`4 / 12` local checks passed; `8 / 12` require external secrets, certs, KMS, Redis, QA staffing, or written partner authorization)

---

## 1. Local Preflight Audit Matrix (`AUTHORIZATION_PENDING`)

| # | Preflight Gate | Observed Result | Detail / Remaining Blocker |
|---:|---|---|---|
| 1 | Partner authorization & DPA | `FAIL` (`AUTHORIZATION_PENDING`) | `NEXUS_PILOT_AUTHORIZED=false`, `NEXUS_PARTNER_AUTH_REF` unset, `NEXUS_DPA_APPROVED=false` |
| 2 | Environment mode & isolation | `PASS` | `AUTHORIZED_STAGING` isolated from local/production paths (`experiments/artifacts/shadow_staging`) |
| 3 | Admin authentication & CORS | `FAIL` | `NEXUS_ADMIN_KEY` missing locally (`Vault` secret not mounted); wildcard CORS blocked |
| 4 | HMAC secret & webhook signatures | `FAIL` | Persistent `>= 32`-char `NEXUS_PILOT_HMAC_SALT` unset; `NEXUS_PILOT_REQUIRE_SIGNATURE=false` |
| 5 | TLS 1.3 ingress & certificate expiry | `FAIL` (`BLOCKED_EXTERNAL_INFRASTRUCTURE`) | [`deploy/nginx/staging_tls13.conf`](file:///c:/Users/avira/Desktop/NEXUS-SLM/deploy/nginx/staging_tls13.conf) enforces `TLSv1.3` only, but `NEXUS_TLS_CERT_PATH` PEM cert is absent locally |
| 6 | KMS encryption at rest | `FAIL` (`BLOCKED_EXTERNAL_INFRASTRUCTURE`) | `NEXUS_KMS_KEY_ID`, `NEXUS_KMS_ROTATION_ENABLED`, `NEXUS_STORAGE_ENCRYPTION_AT_REST`, and `NEXUS_BACKUP_ENCRYPTION_ENABLED` unprovisioned |
| 7 | Vault secret management | `FAIL` | Neither `VAULT_ADDR` nor `/run/secrets` secret files are mounted locally |
| 8 | Redis readiness (auth, `rediss://`, fail-closed) | `FAIL` | `NEXUS_RATE_LIMITING_BACKEND=memory`, `REDIS_URL` unset, `RATE_LIMIT_FAIL_CLOSED` inactive locally |
| 9 | Database persistence & single-writer scaling | `PASS` | `sqlite_wal` single-writer (`replica_count=1`); `horizontal_scaling_supported=false` enforced in code |
| 10 | Model artifact manifest integrity | `PASS` | `8 / 8` tracked local manifests verified (`0` hash mismatches); `hing_roberta_cls` remains `EXPERIMENTAL_NOT_PROMOTED` |
| 11 | PII redaction self-test | `PASS` | `PrivacyRedactor.redact_sensitive_data()` scrubbed synthetic card/email/UPI/Aadhaar patterns |
| 12 | Monitoring, WAL backup round-trip & QA roster | `FAIL` | `telemetry` dir ready & SQLite WAL backup+audit-chain verified `valid=true`, but QA roster staffed = `0` |

---

## 2. Isolated Synthetic Full-Pass Verification

In [`tests/test_gap04_deployment_readiness.py`](file:///c:/Users/avira/Desktop/NEXUS-SLM/tests/test_gap04_deployment_readiness.py), provisioning all 12 dependencies inside an isolated `tmp_path` fixture (mounted Vault secret files, valid TLS 1.3 self-signed PEM cert, Vault Transit KMS flags, `rediss://` URL, `replica_count=1`, and synthetic QA roster `shadow_reviewer` + `shadow_lead`) passes **`12 / 12`** gates (`overall_status = STAGING_PREFLIGHT_PASSED`), while toggling `NEXUS_REPLICA_COUNT=2` on `sqlite_wal` fails Gate 9 cleanly.
