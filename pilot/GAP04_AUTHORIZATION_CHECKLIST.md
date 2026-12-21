# NEXUS-SLM GAP-04 Partner Authorization & Governance Checklist

> **DRAFT — REQUIRES LEGAL AND PARTNER APPROVAL**

**Authorization Status:** `AUTHORIZATION_PENDING` (`authorization_granted = false`, `NEXUS_DPA_APPROVED = false`)  
**Editable Template:** [`evidence/shadow_pilot/gap04/partner_authorization_template.json`](file:///c:/Users/avira/Desktop/NEXUS-SLM/evidence/shadow_pilot/gap04/partner_authorization_template.json)  
**Policy Rule:** Zero external partner ticketing data access is permitted while `AUTHORIZATION_PENDING` persists.

---

## 1. Mandatory Partner Authorization Gates (12 Requirements)

| # | Requirement | Required Artifact / Field | Current State | Blocking Owner |
|---:|---|---|---|---|
| 1 | Written partner authorization | Signed approval + `NEXUS_PARTNER_AUTH_REF` | `PENDING` (unset) | Partner Sponsor / Security |
| 2 | Applicable Data Processing Agreement (DPA) | Executed DPA + `NEXUS_DPA_APPROVED=true` | `PENDING` (`false`) | Partner Legal & DPO |
| 3 | Approved data-processing purpose | Restricted to read-only shadow triage classification (`category`, `priority`, `language`, `requires_human`) | `DRAFTED` (template ready) | Partner Legal / Operations |
| 4 | Approved ticket data fields | `ticket_id` (HMAC pseudonymized), redacted body text, non-customer channel metadata | `DRAFTED` (`PrivacyRedactor` active) | Partner InfoSec |
| 5 | Data retention & deletion requirements | Max `NEXUS_SHADOW_RETENTION_DAYS=30` + `POST /shadow/purge` schedule | `IMPLEMENTED_LOCAL` | Partner DPO / SRE |
| 6 | Access permissions | Least-privilege webhook signer + bearer admin API + RBAC QA roster | `IMPLEMENTED_LOCAL` | Partner SecOps / NEXUS SRE |
| 7 | Security review & sign-off | External review of ingress TLS 1.3, Vault, KMS, Redis, Bandit/Trivy outputs | `PENDING_EXTERNAL_SIGNOFF` | Partner AppSec / InfoSec |
| 8 | Incident escalation responsibilities | Named primary on-call + 15-min acknowledgment + kill-switch authority | `DRAFTED` (`GAP04_INCIDENT_RESPONSE_PLAN.md`) | Partner Ops + NEXUS Lead |
| 9 | Authorized staging environment (`AUTHORIZED_STAGING`) | Isolated sandbox mirror + test replay sign-off | `AUTHORIZATION_PENDING` (`0` tickets) | Partner Platform Team |
| 10 | Authorized production shadow scope (`AUTHORIZED_PRODUCTION_SHADOW`) | Separate second gate after staging pass (`fail_rate < 0.01`, `P95 <= 500 ms`) | `AUTHORIZATION_PENDING` (`0` tickets) | VP Engineering + Partner Legal |
| 11 | QA reviewer responsibilities | Post-hoc pseudonymized review under SLA (`ShadowQARoster`), no customer outreach | `INFRA_READY / 0_STAFFED` | Partner Support QA Lead |
| 12 | Production rollback authority | Immediate unilateral webhook kill-switch + `NEXUS_SHADOW_SAMPLING_RATE=0.0` + `/model/rollback` | `IMPLEMENTED` | On-Call SRE / Partner SecOps |

---

## 2. Structural Isolation Guarantee (Non-Invasive Boundary)

Regardless of downstream workflow authorization state:
- `ShadowPipeline.execute_customer_action()` unconditionally raises `PermissionError`.
- `POST /shadow/ingest` sets `X-Nexus-Shadow-Mode: true`, `X-Nexus-Ticket-Mutated: false`, and `customer_ticket_mutated: false`.
- The external partner support system remains the sole authoritative system of record; disconnecting NEXUS-SLM causes zero interruption to live customer ticket routing or responses.
