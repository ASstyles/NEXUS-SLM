# Real-World Pilot Data Privacy & Security Protocol

> **Status:** `ACTIVE_POLICY` | **Applies To:** All Shadow-Mode & Batch Pilot Engagements

## 1. Core Privacy Principles

1. **Data Minimization:** Ingest ONLY ticket text, pseudonymous `ticket_id`, timestamp (truncated to day/hour if needed), source queue/language tag, and post-triage operational label. Drop customer names, emails, phones, IP addresses, account numbers, and attachments before storage.
2. **Pre-Ingestion Mandatory Redaction (`src/pilot/privacy_redactor.py` + `nexus/pilot_cli.py`):**
   Every record MUST pass through `redact_pilot_text()` (composing `PrivacyRedactor.redact_sensitive_data()` + extended Indian/financial redactors) prior to logging or shadow inference:
   - Email addresses -> `[EMAIL_REDACTED]`
   - Phone numbers -> `[PHONE_REDACTED]`
   - Credit/Debit card 13–19 digit sequences -> `[CARD_REDACTED_ENDING_XXXX]`
   - Indian Aadhaar 12-digit numbers & PAN identifiers -> `[REDACTED_AADHAAR]`, `[REDACTED_PAN]`
   - OTPs, UPI VPAs -> `[REDACTED_OTP]`, `[REDACTED_UPI]`
   - Bearer/JWT/API tokens & URLs -> `[REDACTED_TOKEN]`, `[REDACTED_URL]`
3. **Salted Irreversible Pseudonymization:**
   Original partner `ticket_id` is replaced via salted `HMAC-SHA256` / `SHA-256` (`pseudonymize_id`) so downstream logs cannot be joined back without partner-held salt.

## 2. Security & Prompt-Injection Controls

- All pilot payloads pass through `inspect_prompt_injection` (`src/utils/security.py`). Prompt injection markers trigger immediate human escalation (`tier_4_adversarial_injection`) without instruction execution.
- Administrative and pilot reporting routes require authenticated Bearer credentials (`api/auth.py`).
- Retention limit: temporary JSONL logs in `scratch/pilot_staging/` or partner volumes MUST be wiped at pilot completion per DPA certificate of destruction.

## 3. Prohibition on Fabrication & Unconsented Publication

Under no circumstances may synthetic tickets or scraped public complaints be mislabeled as "Partner Pilot Data". Public benchmark repositories (CFPB, Banking77, Flipkart) remain strictly segregated in `data/v5/` with full source attribution.
