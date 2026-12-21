# NEXUS-SLM Shadow Pilot Readiness & Simulation Report

**Deployment Status:** `READY FOR AUTHORIZED DEPLOYMENT — NOT YET RUNNING IN PRODUCTION`  
**Authorized Production Traffic Processed (`AUTHORIZED_PRODUCTION_SHADOW`):** `0` live tickets  
**Authorized Staging Traffic Processed (`AUTHORIZED_STAGING`):** `0` staging tickets  
**Local Integration Simulation Executed (`LOCAL_SIMULATION`):** `10` synthetic test tickets

---

## 1. Environment Distinction & Authorization Boundary

This report strictly separates three validation tiers and SQLite/metric counters are isolated by `environment_mode`:

| Environment Tier | Status | Ticket Count | Evidence Reference |
|---|---|---|---|
| **1. Local Simulation (`LOCAL_SIMULATION`)** | `VERIFIED` | `10` synthetic/test tickets | [`local_simulation_results.json`](../evidence/shadow_pilot/local_simulation_results.json), [`phase4_shadow_test_results.txt`](../evidence/security/phase4_shadow_test_results.txt) |
| **2. Authorized Staging Evaluation (`AUTHORIZED_STAGING`)** | `BLOCKED_EXTERNAL_INFRASTRUCTURE` | `0` | Requires partner sandbox webhook mirroring, TLS infra, and KMS secret injection |
| **3. Authorized Production Shadow Pilot (`AUTHORIZED_PRODUCTION_SHADOW`)** | `BLOCKED_EXTERNAL_AUTHORIZATION` | `0` | Requires written leadership/security authorization, DPA, and production QA staffing |

---

## 2. Phase 4 Security & Reliability Engineering Hardening

- **`TD-06` Resolved (`api/shadow.py`):** Protected `GET /shadow/status` and `GET /shadow/metrics` with `Depends(verify_admin_access)`. Added minimal non-sensitive public probe `GET /shadow/health` returning only static safety flags.
- **`TD-07` Resolved (`src/pilot/shadow_pipeline.py`, `src/utils/config.py`):** Eliminated silent ephemeral HMAC fallback in `AUTHORIZED_STAGING`, `AUTHORIZED_PRODUCTION_SHADOW`, `authorization_granted=True`, and when `NEXUS_PILOT_REQUIRE_PERSISTENT_HMAC=true`. Added `validate_hmac_secret` (`>= 32` chars, placeholder blocklist), constant-time `verify_ticket_pseudonym` & webhook `X-Nexus-Signature` verification (`verify_payload_signature`), and key-version rotation support (`NEXUS_PILOT_HMAC_KEY_VERSION` + `NEXUS_PILOT_HMAC_SALT_PREVIOUS`).
- **Transactional Persistence & Restart Recovery:** Added SQLite WAL store (`shadow_store.sqlite3`) with `UNIQUE(environment_mode, idempotency_key)`, SHA-256 hash-chained `shadow_events` (`verify_audit_chain()`), environment-scoped restart hydration (`_hydrate_state_from_db()`), bounded transient retries, and malformed model output isolation (`unsupported_inputs` + `requires_human=True`).
- **Extended PII Redaction:** Expanded `PrivacyRedactor` to scrub names, postal addresses, account IDs, and ingestion metadata recursively alongside cards, CVV, emails, phones, UPI VPAs, PAN, IFSC, Aadhaar, URLs, and credentials.

---

## 3. Verified Local Simulation Measurements (`LOCAL_SIMULATION`)

Executed via `python scripts/deployment/run_shadow_local_simulation.py` (`2026-12-14T10:12:53Z`) against the hardened FastAPI router + `ShadowPipeline`:

| Verification Signal | Observed Result |
|---|---|
| Environment mode | `LOCAL_SIMULATION` (`is_live_production_evidence: false`) |
| Unauthenticated `POST /shadow/ingest` blocked (HTTP 401) | `true` (`verify_admin_access` active) |
| Public `GET /shadow/health` non-sensitive payload | `200 OK` (`{"status": "ok", "shadow_mode": true, ...}`) |
| Customer action hard-block (`execute_customer_action`) | `true` (`PermissionError` raised) |
| Non-mutating response headers | `X-Nexus-Shadow-Mode: true`, `X-Nexus-Ticket-Mutated: false` |
| PII leakage into shadow logs (emails, cards, phones, UPI, names, addresses, account IDs) | `false` (all scrubbed prior to logging/queue) |
| Simulated tickets ingested & completed | `10 / 10` (`successful_inference_rate = 1.0`, `failed_inference_rate = 0.0`) |
| Latency (heuristic fallback active in API process) | `P50 = 0.35 ms`, `P95 = 34.46 ms`, `P99 = 55.42 ms`, `Mean = 6.66 ms` |
| Human reviewer concordance simulated | `4` reviews logged, `1` override (`human_override_rate = 0.25`, `pending_review_backlog = 6`) |
| API process memory RSS & CPU sample | `211.83 MB` RSS (`queue_depth = 0 / 500`, `resource_failures = 0`) |
| Drift indicator (`category_psi_vs_uniform`) | `null` (`N = 10 < psi_min_sample_threshold = 20`) |

---

## 4. Remaining External Blockers Before Production Activation

1. Written partner authorization, Data Processing Agreement (DPA), and read-only webhook subscription approval (`EXT-01`).
2. TLS 1.3 ingress reverse proxy, KMS-encrypted volume (`NEXUS_SHADOW_LOG_DIR`), Vault/KMS secret provisioning (`NEXUS_ADMIN_KEY`, `NEXUS_PILOT_HMAC_SALT`, `REDIS_URL`) (`EXT-02`, `EXT-03`).
3. Authorized staging replay sign-off (`NEXUS_PILOT_ENVIRONMENT_MODE=AUTHORIZED_STAGING`) using partner-redacted ticket history (`EXT-05`).
4. Designated QA reviewers onboarded per `pilot/REVIEWER_GUIDELINES.md` (`EXT-04`).
