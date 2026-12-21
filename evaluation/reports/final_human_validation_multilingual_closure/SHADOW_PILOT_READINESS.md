# Shadow Pilot Readiness Report (`G8` Prospective Live Shadow)

**Date (UTC):** `2026-12-18`  
**Audit Tool:** `scripts/evaluation/shadow_pilot_monitor.py` (`src/pilot/preflight.py`)  
**Current Live Shadow Tickets (`AUTHORIZED_PRODUCTION_SHADOW`):** **`0 / 5,000`** (`0` / `14` days)  
**Preflight Overall Status:** **`AUTHORIZATION_PENDING`** (`4 / 12` automated checks pass locally; `8 / 12` require external authorization, credentials, and staging/production infrastructure)

---

## 1. Preserved Historical Logs (Strict Environment Isolation)

| Artifact | Observed Rows | Environment Breakdown | Counts Toward G8 (`5,000`)? |
|---|---:|---|---|
| `experiments/artifacts/shadow_predictions.jsonl` | `7` | `LOCAL_SIMULATION_UNLABELLED: 7` | **No (`0` live tickets)** |
| `experiments/artifacts/shadow_escalations.jsonl` | `6` | Local/test fixture escalations | **No (`0` live tickets)** |
| `monitoring/telemetry.jsonl` | `285` | Local API & test telemetry | **No (`0` live tickets)** |

Dry runs, replayed samples, generated traffic, and `LOCAL_SIMULATION` records are strictly excluded by `shadow_pilot_monitor.py` and `ShadowPipeline.get_operational_metrics()`.

---

## 2. Deployment Preflight Audit (`AUTHORIZED_PRODUCTION_SHADOW` Target)

- **Passing Locally (`4 / 12`):**
  - `2_environment_mode_and_isolation`
  - `9_database_persistence_and_scaling` (`sqlite_wal`, single-writer guard)
  - `10_model_artifact_integrity` (`models/artifact_manifest.json` SHA-256 verified)
  - `11_pii_redaction_self_test` (`PrivacyRedactor` verified on credit card, email, UPI, phone)
- **Blocked by External Authorization & Production Infrastructure (`8 / 12`):**
  1. `1_partner_authorization_and_dpa`: `NEXUS_PILOT_AUTHORIZED=false`, `NEXUS_PARTNER_AUTH_REF` unset, `NEXUS_DPA_APPROVED=false`.
  2. `3_admin_authentication_and_cors`: `NEXUS_ADMIN_KEY` secret not provisioned in environment/vault.
  3. `4_hmac_secret_and_signatures`: `NEXUS_PILOT_HMAC_SALT` missing and `NEXUS_PILOT_REQUIRE_SIGNATURE=false`.
  4. `5_tls_ingress_configuration`: `NEXUS_TLS_CERT_PATH` not configured (`deploy/nginx/staging_tls13.conf` ready).
  5. `6_kms_encryption_at_rest`: `NEXUS_KMS_KEY_ID` and rotation/encryption flags unset.
  6. `7_vault_secret_management`: `VAULT_ADDR` / `/run/secrets` absent.
  7. `8_redis_readiness`: `REDIS_URL` (`rediss://`) and fail-closed `RATE_LIMIT_FAIL_CLOSED` not provisioned.
  8. `12_monitoring_backup_and_qa_roster`: SQLite online backup/restore probe **passed**, `monitoring/` dir ready, but `ShadowQARoster` has `0` staffed active reviewers (`>=1 shadow_reviewer` + `>=1 shadow_lead` required).

---

## 3. Ticket Counting, Deduplication, Monitoring & Rollback

- **Deduplication:** `ShadowPipeline` enforces `UNIQUE(environment_mode, idempotency_key)` in SQLite plus an in-memory LRU dedup cache (`dedup_cache_size=10000`) and HMAC-pseudonymized `ticket_id` when `pseudonymize=True`.
- **Non-Mutation Guarantee:** `/shadow/ingest` sets `X-Nexus-Shadow-Mode: true` and `X-Nexus-Ticket-Mutated: false` and never alters customer ticket state.
- **Monitoring:** `scripts/evaluation/shadow_pilot_monitor.py --json` + `GET /shadow/metrics` (admin Bearer protected) track P50/P95/P99 latency, confidence drift, error rate, queue depth, and deduplicated `AUTHORIZED_PRODUCTION_SHADOW` counts.
- **Incident & Rollback:** `pilot/GAP04_INCIDENT_RESPONSE_PLAN.md`, `pilot/OPERATIONAL_RUNBOOK.md`, and `POST /model/rollback` (`NEXUS_ADMIN_KEY` + SHA-256 verification).
