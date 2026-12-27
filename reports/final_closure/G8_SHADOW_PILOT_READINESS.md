# G8 Real-World Shadow Pilot Readiness Report

**Generated (UTC):** `2026-12-27`  
**Gate Status:** **`BLOCKED_EXTERNAL`** (`AUTHORIZATION_PENDING`)  
**Authoritative Evidence:** [`evidence/shadow/g8_preflight_12_matrix.json`](../../evidence/shadow/g8_preflight_12_matrix.json), [`docs/shadow/SHADOW_PARTNER_ONBOARDING.md`](../../docs/shadow/SHADOW_PARTNER_ONBOARDING.md), [`docker-compose.staging.yml`](../../docker-compose.staging.yml)

---

## 1. Live Counters (Strictly Segregated from Local Simulations)

| Metric | Current Verified Value | Required Target | Notes |
|---|---:|---:|---|
| Authorized live tickets (`AUTHORIZED_PRODUCTION_SHADOW`) | **`0`** | **`5,000`** | Unique pseudonymized partner tickets |
| Continuous pilot days observed | **`0`** | **`14`** | Consecutive calendar days |
| Infrastructure preflight checks passing | **`4 / 12`** | **`12 / 12`** | `8` blocked on external auth/infra/staffing |
| Sev-1 safety/security/privacy incidents | `0` | `0` | No live pilot traffic yet |
| Excluded local simulation rows | `7` (`6` escalations, `285` telemetry) | Excluded | `LOCAL_SIMULATION_UNLABELLED`; never counted toward G8 |

## 2. Preflight 12-Item Matrix Summary

| # | Check | Status | Blocker / Detail |
|---:|---|---|---|
| 1 | Partner authorization & DPA | `BLOCKED_EXTERNAL` | `NEXUS_PILOT_AUTHORIZED=false`, missing `NEXUS_PARTNER_AUTH_REF`, `NEXUS_DPA_APPROVED=false` |
| 2 | Environment mode & isolation | **`PASS`** | Validated mode scoping & isolated staging dir |
| 3 | Admin auth & CORS | `BLOCKED_EXTERNAL` | Production `NEXUS_ADMIN_KEY` missing (fail-closed) |
| 4 | HMAC secret & webhook signatures | `BLOCKED_EXTERNAL` | Persistent `NEXUS_PILOT_HMAC_SALT` & `NEXUS_PILOT_REQUIRE_SIGNATURE=true` required |
| 5 | TLS 1.3 ingress config | `BLOCKED_EXTERNAL` | NGINX TLSv1.3-only config verified; CA-signed `NEXUS_TLS_CERT_PATH` absent |
| 6 | KMS encryption at rest | `BLOCKED_EXTERNAL` | `NEXUS_KMS_KEY_ID`, rotation, storage & backup encryption flags unset |
| 7 | Vault secret management | `BLOCKED_EXTERNAL` | `/run/secrets` / `vault_*` source absent (bare `VAULT_ADDR` no longer passes) |
| 8 | Redis TLS readiness | `BLOCKED_EXTERNAL` | `memory` backend active locally; managed `rediss://` + `strict_reject` required |
| 9 | DB persistence & scaling | **`PASS`** | SQLite WAL verified strictly for `NEXUS_REPLICA_COUNT=1` |
| 10 | Model artifact integrity | **`PASS`** | `8` present manifest artifacts SHA-256 verified, `0` mismatches |
| 11 | PII redaction self-test | **`PASS`** | Card, email, phone (`+91` before Aadhaar), UPI VPA stripped cleanly |
| 12 | Monitoring, backup & QA roster | `BLOCKED_EXTERNAL` | Telemetry dir & online WAL backup hash-chain pass; QA roster `0` staffed |

## 3. Non-Mutating Security Boundary Verification

Empirical probes recorded in [`g8_preflight_12_matrix.json`](../../evidence/shadow/g8_preflight_12_matrix.json) (isolated temp dir) confirmed:
- `execute_customer_action()` raises `PermissionError` — zero capability to send replies, modify accounts, issue refunds, close tickets, or mutate ticket state.
- Unauthenticated requests to `/shadow/metrics` and `/shadow/ingest` return HTTP `401`; invalid Bearer returns HTTP `403`; `AUTHORIZED_PRODUCTION_SHADOW` ingestion with `NEXUS_PILOT_AUTHORIZED=false` fails closed with HTTP `403` and sets `X-Nexus-Shadow-Mode: true`, `X-Nexus-Ticket-Mutated: false`.
- `POST /shadow/review` requires per-reviewer PBKDF2 `X-Nexus-QA-Token` in staging/production.
- All `10/10` static config/code findings (`INFRA-CFG-01..03`, `CODE-AUDIT-01..07`) are `REMEDIATED_VERIFIED` or `VERIFIED`.

## 4. Partner Onboarding Package & Remaining Actions

Ready-to-send materials exist under [`docs/shadow/`](../../docs/shadow/) (zero external outreach sent): incubator partner routes (SINE IIT-B, CIE IIIT-H, NSRCEL IIM-B, T-Hub), partner proposal draft, `PARTNER_AUTHORIZATION_TEMPLATE.md`, DPA checklist, security architecture & runbooks, and TLS 1.3 staging Compose (`docker-compose.staging.yml`).

**Required to close G8:** Written partner authorization (`NEXUS_PARTNER_AUTH_REF`), executed DPA, InfoSec approval, CA TLS 1.3 cert + Vault + KMS + managed `rediss://`, named QA reviewer roster (`>= 1 shadow_reviewer`, `>= 1 shadow_lead`), `12/12` preflight PASS, `5,000` authorized live tickets over `14` consecutive days with `0` Sev-1 incidents, and verified hash-chained audit export.
