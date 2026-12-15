# NEXUS-SLM GAP-04 Production Shadow Deployment Guide (`AUTHORIZED_PRODUCTION_SHADOW`)

**Current Activation Status:** `BLOCKED — PRODUCTION APPROVAL PENDING` (`0` live production tickets)  
**Model Governance State:** `EXPERIMENTAL_NOT_PROMOTED` (primary research comparator: `hing_roberta_cls`, safe production ingress fallback/ONNX mode controlled via `ACTIVE_MODEL_VERSION` & `NEXUS_FALLBACK_ONLY`)

---

## 1. Mandatory Go / No-Go Gate Before Enabling `AUTHORIZED_PRODUCTION_SHADOW`

All 15 prerequisites below MUST be independently verified prior to switching `NEXUS_PILOT_ENVIRONMENT_MODE=AUTHORIZED_PRODUCTION_SHADOW`:

1. **Written partner authorization & DPA executed** (`NEXUS_PILOT_AUTHORIZED=true`, `NEXUS_PARTNER_AUTH_REF`, `NEXUS_DPA_APPROVED=true`).
2. **`AUTHORIZED_STAGING` replay sign-off** (`failed_inference_rate < 0.01`, `latency_ms.p95 <= 500 ms`, `audit_chain.valid=true`, zero PII leakage, zero upstream ticket mutation).
3. **TLS 1.3 ingress & certificate automation** (external CA certs valid `>= 14` days; internal multi-node hops protected via mTLS).
4. **KMS encryption at rest verified** (`NEXUS_KMS_KEY_ID`, `NEXUS_KMS_ROTATION_ENABLED=true`, encrypted PVC & backup volume).
5. **Vault secrets injected** (`NEXUS_ADMIN_KEY`, `NEXUS_PILOT_HMAC_SALT`, `REDIS_URL`, DB credentials rotated via Vault without `.env` files).
6. **Isolated Redis cluster ready** (`rediss://` TLS + password auth + AOF + `RATE_LIMIT_FAIL_CLOSED=true`).
7. **Storage architecture verified** (single-writer SQLite WAL capped at `1` replica OR migrated to external multi-writer PostgreSQL if `NEXUS_REPLICA_COUNT > 1`).
8. **QA reviewer roster staffed** (`>= 1` `shadow_reviewer`, `>= 1` `shadow_lead`, `>= 1` `incident_responder` registered in `qa_roster.sqlite3`).
9. **Separated production monitoring dashboards & alerting live** (`ingestion`, `inference`, `model`, `review`, `infrastructure` counters partitioned cleanly from `LOCAL_SIMULATION` & `AUTHORIZED_STAGING`).
10. **Backup & WAL restore drill passed** on target encrypted volume.
11. **Incident response & unilateral rollback drill completed** ([`GAP04_INCIDENT_RESPONSE_PLAN.md`](file:///c:/Users/avira/Desktop/NEXUS-SLM/pilot/GAP04_INCIDENT_RESPONSE_PLAN.md)).

---

## 2. Hard Non-Invasive Invariants

- NEXUS-SLM **never** issues automated customer responses, closes tickets, reassigns queues, or mutates partner database records.
- Inbound mirroring runs asynchronously via webhook/queue fire-and-forget mirroring; any timeout, error, or total NEXUS-SLM outage leaves the partner's primary helpdesk workflow 100% unaffected.
- `python scripts/deployment/run_staging_preflight.py --target AUTHORIZED_PRODUCTION_SHADOW --ping-redis --strict` must exit `0` (`12 / 12` passed) prior to startup.
