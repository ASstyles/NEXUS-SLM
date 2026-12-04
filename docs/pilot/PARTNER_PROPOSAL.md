# Partner Proposal — NEXUS-SLM Shadow-Mode Customer Support Triage Pilot

> **Operational Status:** **PROPOSAL / PENDING PARTNER AGREEMENT (`0` live external organizations onboarded; `0` production tickets ingested).**

## 1. Objective

NEXUS-SLM invites an external customer-support or grievance-redressal partner to conduct a **zero-risk shadow-mode evaluation** on anonymized English, Hindi, and Hinglish support tickets. During the pilot phase, NEXUS-SLM runs **read-only alongside existing agent triage**, never sends automated replies to end users, and measures real-world agreement, escalation recall, latency, calibration, and agent correction rates.

## 2. Value to Partner Organization

1. **Zero Customer Disruption:** Shadow mode operates passively on post-intake or buffered ticket streams; customer-facing SLAs remain 100% controlled by your existing workflow.
2. **Privacy-First In-House Anonymization:** All ingestion runs locally through `src/pilot/privacy_redactor.py` (deterministic SHA-256 pseudonymous IDs + regex redaction of Aadhaar, PAN, emails, phones, card numbers, OTPs, UPI IDs, and URL tokens) *before* model inference or storage.
3. **Critical Risk Safety Net:** Deterministic policy safeguards (`HumanEscalationPolicy`) flag account takeover, unauthorized debits, physical hazards, systemic outages, and prompt injection attempts for priority human review.
4. **Actionable Operational Audit:** Partner receives per-category agreement reports, false-escalation burden analysis, and sub-second latency telemetry with full human override logs.

## 3. Pilot Phases & Minimal Footprint

| Phase | Duration | Mode | Partner Action Required |
|---|---|---|---|
| **Phase 0: DPA & Onboarding** | Week 1 | Legal + taxonomy mapping | Execute DPA/consent; share historical anonymized sample for label mapping |
| **Phase 1: Offline Batch Backtest** | Week 2 | Local anonymized batch JSONL | Run `nexus.pilot_cli ingest-anonymize` + `nexus.pilot_cli shadow-run` inside partner perimeter |
| **Phase 2: Live Shadow Triage** | Weeks 3-4 | Non-blocking shadow webhook/batch | Agents triage as usual; record overrides via `nexus.pilot_cli log-override` |
| **Phase 3: Post-Pilot Exit Review** | Week 5 | Quantitative readout | Decide Go / Hold / No-Go against pre-agreed KPIs (`Macro-F1 >= 0.85`, `Critical Recall >= 0.95`) |

## 4. Non-Negotiable Commitments

- No raw PII leaves partner-controlled infrastructure.
- Partner data is NEVER mixed into public repositories or open weights without explicit written release.
- Model performance on partner data is reported honestly—including category gaps and calibration failures.
