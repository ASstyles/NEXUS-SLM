# Data Processing Agreement (DPA) Requirements — Pre-Pilot Checklist

**Status:** `REQUIREMENTS SPECIFICATION — NOT AN EXECUTED DPA`  
**Applicable Frameworks:** India Digital Personal Data Protection (DPDP) Act 2023; GDPR (where EU/EEA/UK data subjects are in scope); PCI-DSS hygiene (no raw PAN/CVV storage).

Before ingesting **any** real partner ticket (`AUTHORIZED_STAGING` or `AUTHORIZED_PRODUCTION_SHADOW`), an executed DPA signed by both parties MUST define:

1. **Roles & Purpose Limitation:** Partner acts as Data Fiduciary/Controller; NEXUS-SLM deployment acts as Data Processor limited strictly to read-only shadow triage classification, safety escalation logging, and human QA concordance. **Zero** autonomous customer actions, replies, refunds, or account mutations.
2. **Categories of Data & Exclusions:** Unstructured support ticket text and minimal routing metadata; explicit prohibition on sending passwords, CVVs, OTPs, raw Aadhaar/PAN images, or unmasked financial credentials.
3. **De-Identification & Pseudonymization:** Mandatory pre-inference scrubbing (`PrivacyRedactor`) and versioned persistent HMAC-SHA256 ticket ID pseudonymization (secret salt held in Vault/KMS).
4. **Encryption & Access Controls:** TLS 1.3 in transit (`deploy/nginx/staging_tls13.conf`), `rediss://` TLS for Redis, KMS-backed encryption at rest for SQLite WAL volumes and backups, RBAC + per-reviewer PBKDF2 QA tokens (`ShadowQARoster`).
5. **Data Localization & Cross-Border Transfers:** Exact hosting region/cloud account specified (`[TBD — Approved Region]`); Standard Contractual Clauses (SCCs) or statutory transfer mechanism where required.
6. **Subprocessors:** Complete approved list (`[TBD — Cloud/Redis/KMS/Monitoring Vendors]`) with advance notification clause.
7. **Retention & Deletion SLA:** Default 30-day rolling purge (`POST /shadow/purge`) including `shadow_predictions`, `shadow_escalations`, `shadow_reviews`, and rotated `.jsonl.1` files; erasure confirmation SLA `<= 30 days`.
8. **Breach Notification:** Mandatory written notification within `[TBD — e.g., 24–72 hours]` of confirmed Sev-1 privacy/security incident (`docs/shadow/INCIDENT_RESPONSE_PLAYBOOK.md`).
9. **Audit & Right to Inspect:** Access to SHA-256 hash-chained `shadow_events` verification logs and preflight reports.
10. **Model Training Restriction:** Explicit statement whether anonymized shadow tickets may or may **not** be retained for model retraining (default: **NO training use without separate signed addendum**).
