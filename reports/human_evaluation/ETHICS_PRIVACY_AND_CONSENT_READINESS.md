# Ethics, Privacy, Consent & Compensation Readiness

**Generated (UTC):** `2026-12-27`  
**Status:** **`BLOCKED_EXTERNAL`** (`IRB / ethics determination NOT yet issued`)  
**Existing Package:** [`evaluation/human_evaluation/study_package/`](../../evaluation/human_evaluation/study_package/), [`docs/human_evaluation/CONSENT_AND_ETHICS_CHECKLIST.md`](../../docs/human_evaluation/CONSENT_AND_ETHICS_CHECKLIST.md)

| Governance Item | Artifact Ready? | External Approval / Evidence | Status |
|---|---|---|---|
| IRB / Ethics submission or exemption packet | **Yes** (`01_ETHICS_IRB_APPLICATION_EXEMPTION_PACKAGE.md`) | Written IRB letter missing | `BLOCKED_EXTERNAL` |
| Informed consent form & versioned logging | **Yes** (`02_PARTICIPANT_INFORMATION_AND_CONSENT_FORM.md`; `consent_version="v2.2.0"` in DB) | Signed participant consents (`0`) | `BLOCKED_EXTERNAL` |
| Privacy notice, confidentiality & COI | **Yes** (`03_PRIVACY_NOTICE_AND_CONFIDENTIALITY_AGREEMENT.md`) | Signed agreements (`0`) | `BLOCKED_EXTERNAL` |
| Compensation & withdrawal policy | **Yes** (`04_COMPENSATION_WITHDRAWAL_AND_RETENTION_POLICY.md`) | Budget / rate approval `[TBD]` | `BLOCKED_EXTERNAL` |
| Sensitive self-harm content guidance & support | **Yes** (documented in study package + ethics checklist) | Ethics board review pending | `BLOCKED_EXTERNAL` |
| Ticket PII scrubbing | **Yes** (`PrivacyRedactor`: `0/300` residual triggers in template CSV) | Verified locally | `COMPLETE_VERIFIED` |
| Identity / data separation | **Yes** (pseudonymous IDs only in SQLite/CSV; real names/emails kept off-repo) | Operationalized | `COMPLETE_VERIFIED` |
| TLS 1.3 hosting & access security | **Yes** (`deploy/annotation_portal/Caddyfile`, `docker-compose.annotation.yml`) | Production domain & CA cert pending | `BLOCKED_EXTERNAL` |

*Do NOT launch live participant collection until written ethics clearance/exemption, budget approval, and TLS 1.3 hosting are confirmed.*
