# Shadow-Mode Deployment & Human-Assisted Triage Guide

> **Operational Status:** **INFRASTRUCTURE VERIFIED / LIVE PILOT PENDING EXTERNAL PARTNER DATA (`0` production deployments)**

## 1. Architecture Overview

Shadow mode runs NEXUS-SLM asynchronously on anonymized customer support streams without altering agent workflows or sending responses to customers:

1. **Step 1 — Ingest & Redact (`nexus.pilot_cli ingest-anonymize`):**
   Reads partner `CSV`/`JSONL`, applies `redact_pilot_text` (`PrivacyRedactor.redact_sensitive_data` + PAN/Aadhaar/UPI/OTP/URL redactors), hashes `ticket_id`, rejects empty/malformed rows, and writes anonymized `tickets_anonymized.jsonl`.
2. **Step 2 — Shadow Inference (`nexus.pilot_cli shadow-run`):**
   Executes configured production backend (`svm` or `heuristic_v3`) via `ShadowPipeline`, records category, priority, calibrated confidence, latency (`ms`), human-escalation flag, escalation reason, and prompt-injection warnings.
3. **Step 3 — Human-Assisted Triage & Override Logging (`nexus.pilot_cli log-override`):**
   Supports recording agent final disposition (`final_category`, `final_priority`, `final_escalation`, `override_reason`) alongside shadow predictions so over-escalation vs. under-escalation errors can be audited continuously.
4. **Step 4 — Operational Evaluation (`nexus.pilot_cli evaluate-pilot`):**
   Computes actionable operational metrics using `src/pilot/evaluation_protocol.py` + group/calibration diagnostics:
   - Category Accuracy & Macro-F1
   - Priority Macro-F1 & Ordinal MAE
   - Critical / High-Risk Recall (`zero missed critical tickets` check)
   - Automation Coverage vs. Escalation Rate & Override Rate
   - Expected Calibration Error (ECE), Brier Score, P50/P95 Latency (ms)
   - Explicit Go / Hold / No-Go gate assessment.

## 2. Example Commands (Verified Offline Safe)

```powershell
# 1. Anonymize & validate a partner export (local dry-run)
.venv\Scripts\python.exe -m nexus.pilot_cli ingest-anonymize --input path\to\raw.jsonl --out path\to\anon.jsonl

# 2. Run read-only shadow inference
.venv\Scripts\python.exe -m nexus.pilot_cli shadow-run --input path\to\anon.jsonl --out path\to\shadow_log.jsonl --model-mode svm

# 3. Record human agent ground-truth / triage override
.venv\Scripts\python.exe -m nexus.pilot_cli log-override --overrides path\to\overrides.jsonl --ticket-id <ID> --category billing --priority high --escalation true --reason "Confirmed double charge"

# 4. Evaluate pilot KPIs & generate Go/No-Go report
.venv\Scripts\python.exe -m nexus.pilot_cli evaluate-pilot --shadow-log path\to\shadow_log.jsonl --overrides path\to\overrides.jsonl --out-report path\to\pilot_eval.json
```

## 3. Rollback & Circuit Breakers

Because shadow mode is strictly decoupled from ticket routing APIs, disabling the cron/worker stops shadow consumption immediately with zero impact on customer SLAs. If CPU/RAM telemetry exceeds threshold or PII redaction self-checks fail, ingestion aborts fail-closed.
