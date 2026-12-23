# Privacy Notice & Confidentiality / Non-Disclosure Agreement — NEXUS-SLM GAP-02

**Document Status:** `[TEMPLATE — PENDING IRB/OWNER FILL-IN]`  
**Consent / Privacy Notice Version:** `v2.2.0`  
**Applicable Jurisdiction / Law:** `[TEMPLATE — PENDING IRB/OWNER FILL-IN: e.g., GDPR / India DPDP Act 2023 / Institutional Privacy Policy]`

---

## 1. Privacy Notice (Data Collected & Legal Basis)

### 1.1 Data Controller & Contact
- **Data Controller / Principal Investigator:** `[TEMPLATE — PENDING IRB/OWNER FILL-IN: Name, Institution, Address]`
- **Privacy / DPO Contact:** `[TEMPLATE — PENDING IRB/OWNER FILL-IN: Email]`

### 1.2 Categories of Personal Data Processed
| Store Location | Data Elements | Purpose |
|---|---|---|
| **Off-repo encrypted admin store** (NEVER in Git) | Participant name, email, language verification note, signed consent form, payment/credit reference (if applicable) | Eligibility verification, consent proof, credential delivery, compensation/credit, withdrawal handling |
| **Portal SQLite database** (`annotation_dataset_template.sqlite3`, gitignored) | Pseudonymous ID (`ann_en_01`, etc.), role, qualified languages, salted PBKDF2-HMAC-SHA256 token hash, consent version, COI/no-AI boolean flags, qualification score, UTC timestamps, immutable annotations & audit hash chain | Research execution, RBAC authentication, provenance integrity, IAA computation |
| **Reverse proxy logs** (Caddy JSON stdout) | Timestamp, HTTP method/path/status, anonymized metadata; **`X-Reviewer-Token`, `Authorization`, and `Cookie` headers explicitly stripped** | Security monitoring & abuse prevention |

### 1.3 Data Minimization & Third-Party Processing
- **No Analytics / Tracking Cookies:** The annotation portal sets zero third-party cookies, embeds zero external scripts/fonts, and holds `X-Reviewer-Token` solely in browser DOM memory (never `localStorage` or `sessionStorage`).
- **No External LLM Transfers:** Participant inputs and ticket texts are **never** sent to external AI/LLM/translation vendors.
- **No Public Release of PII:** Research outputs publish only aggregate statistics and pseudonymous labels (`ann_01`, etc.).

### 1.4 Data Subject Rights
Participants may request access to, correction of off-repo contact details, or deletion of off-repo identity mappings (subject to IRB/legal recordkeeping rules and the immutability disclosure in `04_COMPENSATION_WITHDRAWAL_AND_RETENTION_POLICY.md`) by emailing `[TEMPLATE — PENDING IRB/OWNER FILL-IN: Privacy / PI Email]`.

---

## 2. Technical & Organizational Security Safeguards

- TLS 1.3 encryption in transit with HSTS preload (`max-age=63072000; includeSubDomains; preload`).
- Encrypted host block storage at rest (LUKS / cloud volume encryption) — `[TEMPLATE — PENDING IRB/OWNER FILL-IN: Host provider & encryption standard]`.
- Salted PBKDF2-HMAC-SHA256 (`120,000` iterations) token hashing, configurable TTL (`336` hours default), instant revocation/rotation, and sliding-window rate limiting (`60` req/min default).
- Strict separation of duties (`annotator_a`, `annotator_b`, `adjudicator`, `study_admin`) and blind payload serialization stripping `ground_truth_*`, `nexus_slm_pred_*`, and peer annotations.
- Deterministic `PrivacyRedactor` pre-scan (`0/300` residual regex triggers on the frozen template); heuristic limits mitigated by mandatory `FLAG_QUESTIONABLE:` reporting for any unstructured PII discovered.

---

## 3. Participant Confidentiality & Non-Disclosure Terms

By accepting portal credentials, the Participant agrees to:

1. **Strict Confidentiality:** Treat all ticket texts, portal interfaces, taxonomy drafts, and study communications as confidential research materials.
2. **No Extraction or Redistribution:** Do not copy, download, screenshot, screen-record, scrape, publish, or share ticket text or portal data outside the authenticated HTTPS session.
3. **No Automated or Third-Party Disclosure:** Do not paste ticket text into ChatGPT, Gemini, Claude, Copilot, Google Translate, or any external cloud/AI tool.
4. **Incident Reporting:** If you accidentally expose a ticket text, suspect your reviewer token was compromised, or discover unredacted personal data inside a ticket, notify `[TEMPLATE — PENDING IRB/OWNER FILL-IN: PI / Security Email]` immediately (within `24` hours target).
5. **Credential Hygiene:** Do not share your `X-Reviewer-Token`, do not save it in shared browsers, and click **Clear Token / Logout** after each session.
6. **Survival:** Confidentiality obligations survive study completion and withdrawal.
