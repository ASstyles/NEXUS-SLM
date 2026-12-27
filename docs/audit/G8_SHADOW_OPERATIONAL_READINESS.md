# G8 Shadow Pilot — Operational Readiness Report

**Date (UTC):** `2026-12-27`  
**Status:** **`BLOCKED_EXTERNAL` (`AUTHORIZATION_PENDING — 4 / 12 LOCAL PREFLIGHT PASS, 0 / 5,000 LIVE TICKETS`)**  
**Canonical Evidence:** [`evidence/shadow/g8_preflight_12_matrix.json`](../../evidence/shadow/g8_preflight_12_matrix.json), [`evidence/readiness/external_readiness.json`](../../evidence/readiness/external_readiness.json)

## 1. Live Counter & Provenance Purity Audit

| Metric | Current Value | Target |
|---|---:|---:|
| `AUTHORIZED_PRODUCTION_SHADOW` unique tickets | **`0`** | **`5,000`** |
| `LOCAL_SIMULATION_UNLABELLED` preserved rows *(excluded)* | `7` | Excluded from G8 |
| Continuous pilot duration observed | **`0 days`** | **`≥ 14 days`** |
| Confirmed Sev-1 safety/security/privacy incidents | `0` | `0` |
| 12-item deployment preflight score (local env) | **`4 / 12` PASS** | **`12 / 12` PASS** |

## 2. Stale Audit Reconciliation & New Engineering Fixes (`2026-12-27`)

- **Reconciled `verify_g8_preflight_matrix.py`:** Previous `g8_preflight_12_matrix.json` (`2026-12-23`) hardcoded `CODE-AUDIT-01..07` and reported `INFRA-CFG-01..02` as open even though all 9 had already been patched in code. The verifier now inspects live code dynamically and reports all 9 accurately as `REMEDIATED_VERIFIED` (`deploy/nginx/staging_tls13.conf` TLS 1.3-only `VERIFIED`).
- **Added `GET /shadow/audit/verify`** (`api/shadow.py`): Admin-protected SHA-256 `shadow_events` hash-chain integrity endpoint emitting `X-Nexus-Shadow-Mode: true` and `X-Nexus-Ticket-Mutated: false`.
- **Operational Shadow Dashboard Panel** (`dashboard/pages/index.tsx`, `dashboard/types/dashboard.ts`): Integrated into the Monitoring tab showing authorized vs local ticket provenance separation, processed/escalated counts, model/policy version, review backlog/override rate, confidence/uncertainty, P50/P95/P99 latency, error rate, Redis mode, audit-chain status, incidents, and pilot duration — zero hardcoded fake metrics.
- **Complete 7-file partner onboarding kit:** [`docs/shadow/`](../shadow/) (`SHADOW_PARTNER_ONBOARDING.md`, `PARTNER_AUTHORIZATION_TEMPLATE.md`, `SHADOW_PILOT_PROTOCOL.md`, `SECURITY_REQUIREMENTS.md`, `INCIDENT_RESPONSE_PLAYBOOK.md`, `ROLLBACK_PLAN.md`, `14_DAY_PILOT_OPERATIONS.md`).

## 3. Remaining External Dependencies (`8 / 12` Preflight Items)

1. Partner written authorization + executed DPA (`1_partner_authorization_and_dpa`).
2. High-entropy `NEXUS_ADMIN_KEY` & origin allowlist (`3_admin_authentication_and_cors`).
3. Persistent HMAC salt & webhook signature key (`4_hmac_secret_and_signatures`).
4. External CA-issued TLS 1.3 certificate (`5_tls_ingress_configuration`).
5. Cloud KMS / Vault Transit key + encrypted storage/backups (`6_kms_encryption_at_rest`).
6. Active HashiCorp Vault / Docker secrets mount (`7_vault_secret_management`).
7. Live TLS Redis (`rediss://`) + AUTH + `strict_reject` (`8_redis_readiness`).
8. Named human QA roster (`≥ 1 shadow_reviewer`, `≥ 1 shadow_lead`) (`12_monitoring_backup_and_qa_roster`).
