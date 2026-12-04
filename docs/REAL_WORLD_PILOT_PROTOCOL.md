# Real-World Shadow Pilot Protocol & Readiness Gates — NEXUS-SLM

**Current Deployment Status:** **`NOT_DEPLOYED / PENDING_EXTERNAL_DEPENDENCY`**  
**Active Operational Blockers (`BLK-01..03`):** Missing partner CRM DPA (`BLK-01`), unprovisioned production cloud cluster (`BLK-02`), and unstaffed independent reviewer panel (`BLK-03`)  
**Implementation:** [`nexus/pilot_cli.py`](../nexus/pilot_cli.py), [`src/pilot/shadow_pipeline.py`](../src/pilot/shadow_pipeline.py), [`src/pilot/privacy_redactor.py`](../src/pilot/privacy_redactor.py), [`src/pilot/evaluation_protocol.py`](../src/pilot/evaluation_protocol.py)  
**Partner Kit:** [`docs/pilot/PARTNER_PROPOSAL.md`](pilot/PARTNER_PROPOSAL.md), [`PILOT_ONBOARDING.md`](pilot/PILOT_ONBOARDING.md), [`DATA_PRIVACY_PROTOCOL.md`](pilot/DATA_PRIVACY_PROTOCOL.md), [`SHADOW_MODE_GUIDE.md`](pilot/SHADOW_MODE_GUIDE.md)

---

## 1. Honest Telemetry Baseline

No real enterprise CRM tickets have been processed (`observation_days_elapsed = 0`, `production_tickets_ingested = 0`, `blinded_human_labels_collected = 0`, `canary_rollout_permitted = false`). All pilot metrics in [`experiments/artifacts/pilot_metrics.json`](../experiments/artifacts/pilot_metrics.json) remain zero-initialized.

---

## 2. Architecture of Passive Shadow Mode

1. **Zero Customer-Facing Mutation:** `ShadowPipeline` runs asynchronously off-path; predictions are written strictly to shadow evaluation logs and **never** alter live CRM queues, agent SLAs, or automated customer replies.
2. **Pre-Inference PII Redaction & HMAC Pseudonymization:** Every ingested ticket passes through unified `PrivacyRedactor.redact_sensitive_data()` (cards, CVVs, emails, phones, Indian PAN, Aadhaar, UPI VPAs, OTPs, API keys, bearer tokens, passwords, URLs) BEFORE model inference or disk storage, and ticket IDs are keyed-HMAC hashed (`pseudonymize_ticket_id`) with a mandatory production `NEXUS_PSEUDONYM_SALT`.
3. **Fault Isolation & Backpressure:** Enforces per-request timeouts (`latency` ceiling) and bounded queue dropping so shadow scoring cannot degrade primary CRM ingestion even under burst traffic.

---

## 3. Six Mandatory Pre-Canary Promotion Gates

Canary routing remains hard-blocked (`canary_rollout_permitted = false`) until all six criteria pass under signed prospective monitoring:

| Gate | Requirement | Current Verified Value | Status |
|---|---|---|---|
| **Gate 1 — Duration** | `>= 14` consecutive calendar days in passive shadow | `0 / 14` days | **PENDING** |
| **Gate 2 — Volume** | `>= 5,000` deduplicated prospective tickets scored | `0 / 5,000` tickets | **PENDING** |
| **Gate 3 — Prospective High-Risk Recall** | Blind prospective escalation recall `>= 98.0%` (Wilson lower bound reported) | `null` | **PENDING** |
| **Gate 4 — Zero Sev-1 Escapes** | `0` missed escalations on fraud, safety hazard, lockout, or legal threats | `0` (no traffic) | **PENDING** |
| **Gate 5 — Human-Model Agreement** | Prospective blind category agreement `>= 60.0%` + calibration check | `null` | **PENDING** |
| **Gate 6 — Infrastructure & CI** | Hardened Docker + API + Prometheus telemetry + `5 min` rollback verified | Verified in tests & CI | **READY (Infra)** |

---

## 4. Incident & Rollback SLAs

- **Sev-1 (Safety Escape / PII Leak):** Immediate shadow circuit-breaker trip (`POST /model/rollback` `< 30 s` API RTO; container rollback `< 2 min`; full triage `< 5 min`), purge affected shadow batch, retain SHA-256 incident audit log.
- **Sev-2 (Distribution / Escalation Drift):** Triggered automatically if escalation rate exits `[20%, 65%]`, language PSI `> 0.25`, or 5xx error rate `> 1.0%` (`1-hour` engineering triage SLA).
