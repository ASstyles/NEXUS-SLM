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

---

## Candidate Partner-Discovery Channels & Target Verticals (NOT Contacted)

> **Authorization Notice:** Zero partner relationships exist today, and none of the organizations below have been contacted. Only publicly listed official contact pages/emails are documented. Do **not** send outreach, share credentials, or ingest customer tickets without explicit user authorization, written sponsorship, and an executed DPA.

### A. Verified University-Backed Incubators & Industry Research Gateways (Best Route for Student-Led Pilots)

| Organization | Why Relevant | Public Official Contact Channel | Proposed Pilot Scope |
|---|---|---|---|
| **SINE — IIT Bombay** | Early-stage D2C, SaaS & fintech startups with English/Hindi/Hinglish support queues | `https://www.sineiitb.org` · `sine@sineiitb.org` · `+91-22-25767016` | Read-only shadow triage (≥5,000 tickets, 14 days, `0` customer actions) |
| **CIE — IIIT Hyderabad** | Deep-tech/SaaS ventures adjacent to Indian-language NLP ecosystem | `https://cie.iiit.ac.in` · `incubation@iiit.ac.in` | Same read-only shadow pilot + optional DPA-cleared data addendum |
| **NSRCEL — IIM Bangalore** | E-commerce, SMB SaaS & consumer-ops startups scaling multilingual CX | `https://nsrcel.org` · `+91-80-26993000` / `+91-80-26993701` | Read-only shadow evaluation of escalation recall & reviewer concordance |
| **T-Hub — Hyderabad** | Broad corporate & startup innovation hub connecting CX/fintech ops teams | `https://t-hub.co` · `contact@t-hub.co` | Facilitated intro to 1 compliant SaaS or e-commerce support team |

### B. Target Partner Vertical Criteria
- **Preferred:** Small/medium e-commerce ops, B2B/B2C SaaS support teams, or regulated fintech teams **with formal compliance/DPO oversight** processing ≥360 tickets/day in EN/HI/Hinglish.
- **Partner Contribution:** Written authorization + signed DPA, one-way read-only webhook relay (TLS 1.3 + `X-Nexus-Signature`), Vault/KMS/managed Redis TLS host (or joint staging tenant), and 1–2 named QA reviewers (`shadow_reviewer` + `shadow_lead`) spending ~2–3 hrs/week reviewing escalated sample queues.
- **Security & Privacy Guarantee:** Strict non-mutating boundary (`execute_customer_action()` raises `PermissionError`), linear-time PII scrubbing, SHA-256 hash-chained audit trail, 30-day default purge retention, fail-closed HTTP 403/401/503.

## Ready-to-Send Partner Shadow Pilot Proposal Draft (DO NOT SEND WITHOUT AUTHORIZATION)

```text
Subject: Proposal: 14-Day Read-Only Multilingual Support Triage Shadow Pilot (NEXUS-SLM)

Dear [Incubator Program Lead / Head of Customer Experience],

We are reaching out regarding NEXUS-SLM, an open-source (Apache-2.0 code) research platform for safety-gated customer-support ticket triage across English, Devanagari Hindi, and Romanized Hinglish (https://github.com/ASstyles/NEXUS-SLM).

We are seeking one design partner for a strictly read-only, 14-day shadow evaluation pilot (target: 5,000 mirrored tickets):
- Zero customer impact: NEXUS-SLM NEVER replies to customers, closes tickets, issues refunds, or alters account records (enforced at API and code level).
- Privacy & Security: TLS 1.3 ingress, Vault/KMS secrets, HMAC pseudonymized ticket IDs, automated PII scrubbing (phone/email/card/UPI/PAN/Aadhaar/OTP), SHA-256 hash-chained audit logs, 30-day retention purge, and full DPA compliance (DPDP Act 2023 / GDPR).
- Partner ask: Written authorization + signed DPA, one-way webhook mirror, and 1-2 QA reviewers to log concordance/override feedback via authenticated RBAC tokens.
- Deliverable: Complete per-language latency, calibration, escalation recall, and human-override benchmark report tailored to your queue.

No training on partner data occurs unless separately authorized in a written addendum. Please let us know if you would like to review our Security Requirements and DPA Checklist.

Best regards,
[Pilot Owner Name, Affiliation, Official Contact Email]
```
