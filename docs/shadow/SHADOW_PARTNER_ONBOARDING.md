# G8 Shadow Pilot — Partner Onboarding Guide

**Pilot Target:** `5,000` authorized real tickets over `>= 14` continuous calendar days with `0` Sev-1 safety incidents.  
**Current Status:** `AUTHORIZATION_PENDING` (`0 / 5,000` authorized tickets; do **not** contact partners or ingest live data without explicit authorization).  
**Related Docs:** [`PARTNER_AUTHORIZATION_TEMPLATE.md`](PARTNER_AUTHORIZATION_TEMPLATE.md), [`SHADOW_PILOT_PROTOCOL.md`](SHADOW_PILOT_PROTOCOL.md), [`SECURITY_REQUIREMENTS.md`](SECURITY_REQUIREMENTS.md), [`INCIDENT_RESPONSE_PLAYBOOK.md`](INCIDENT_RESPONSE_PLAYBOOK.md), [`ROLLBACK_PLAN.md`](ROLLBACK_PLAN.md), [`14_DAY_PILOT_OPERATIONS.md`](14_DAY_PILOT_OPERATIONS.md)

## Onboarding Sequence

1. **Written Sponsorship & Legal Gate:** Execute [`PARTNER_AUTHORIZATION_TEMPLATE.md`](PARTNER_AUTHORIZATION_TEMPLATE.md) and signed DPA ([`docs/legal/DPA_REQUIREMENTS.md`](../legal/DPA_REQUIREMENTS.md)).
2. **Infrastructure Provisioning:** Partner SRE/SecOps deploys isolated [`docker-compose.staging.yml`](../../docker-compose.staging.yml) with TLS 1.3 certs, Redis TLS (`rediss://`), KMS-encrypted volumes/backups, and Vault/Docker secrets (`/run/secrets`).
3. **Secret Exchange (Out-of-Band):** Provision `NEXUS_ADMIN_KEY`, persistent `NEXUS_PILOT_HMAC_SALT` (v1), and webhook signing key (`X-Nexus-Signature` + `X-Nexus-Timestamp`). Never commit or email secrets.
4. **QA Roster Staffing:** Register `>= 1` `shadow_reviewer`, `>= 1` `shadow_lead`, and `>= 1` `incident_responder` via `POST /shadow/roster/register`, delivering PBKDF2-backed `X-Nexus-QA-Token` credentials out-of-band.
5. **12-Point Preflight Gate:** Run `python scripts/deployment/run_staging_preflight.py --target AUTHORIZED_PRODUCTION_SHADOW --ping-redis --strict`. Require **`12 / 12` PASS** before flipping `NEXUS_PILOT_AUTHORIZED=true`.
6. **Read-Only Webhook Mirror Test:** Mirror 10 synthetic canary tickets in `AUTHORIZED_STAGING`, verifying HTTP `200`, `X-Nexus-Shadow-Mode: true`, `X-Nexus-Ticket-Mutated: false`, PII scrubbing, and `GET /shadow/audit/verify`.
7. **Go-Live (`Day 1 / 14`):** Enable one-way read-only webhook mirroring into `AUTHORIZED_PRODUCTION_SHADOW`.
