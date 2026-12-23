# Compensation, Withdrawal & Data Retention/Deletion Policy — NEXUS-SLM GAP-02

**Document Status:** `[TEMPLATE — PENDING IRB/OWNER FILL-IN]`  
**Policy Version:** `v1.0.0` (aligned to Protocol `v2.2.1` / Consent `v2.2.0`)

---

## 1. Compensation / Academic Credit Disclosure

Select and complete **one** option before publishing recruitment materials (delete unused rows once approved):

| Item | Approved Terms |
|---|---|
| **Compensation Type** | `[TEMPLATE — PENDING IRB/OWNER FILL-IN: Volunteer (Uncompensated) / Fixed Stipend / Per-Ticket Stipend / Academic Course Credit / Gift Voucher]` |
| **Total Rate / Value** | `[TEMPLATE — PENDING IRB/OWNER FILL-IN: Amount + Currency OR Credits/Hours]` |
| **Expected Time Commitment** | Primary Annotator: `100` tickets (~`4.2` hours at `2.5` min/ticket) | Adjudicator: disagreements only (`[TEMPLATE — PENDING IRB/OWNER FILL-IN: max hours cap]`) |
| **Payment / Credit Trigger** | `[TEMPLATE — PENDING IRB/OWNER FILL-IN: e.g., Completion of assigned batch + provenance/integrity check]` |
| **Proration for Partial Withdrawal** | `[TEMPLATE — PENDING IRB/OWNER FILL-IN: e.g., Pro-rated per genuinely submitted ticket if withdrawing voluntarily; no penalty]` |
| **Disqualification for Protocol Breach** | Confirmed use of prohibited LLMs/translation tools, credential sharing, or coordinated labeling forfeits eligibility for completion incentives: `[TEMPLATE — PENDING IRB/OWNER FILL-IN: Confirm policy with IRB]` |
| **Payment Timeline & Tax Responsibility** | `[TEMPLATE — PENDING IRB/OWNER FILL-IN: e.g., Within 30 days of close; recipient responsible for local tax reporting]` |

> **Anti-Coercion Rule:** Compensation must be reasonable for time spent and must never discourage a participant from withdrawing or honestly flagging unintelligible/ambiguous tickets.

---

## 2. Voluntary Withdrawal Policy & Procedure

1. **Right to Withdraw:** Any participant may withdraw at any time prior to study closure without providing a reason and without penalty.
2. **How to Request Withdrawal:** Send an email (from the registered contact address) to `[TEMPLATE — PENDING IRB/OWNER FILL-IN: PI Email]` with subject `GAP-02 Withdrawal Request — <PSEUDONYMOUS_ID>`.
3. **Immediate System Actions (Admin Runbook — within 24 hours):**
   - Execute `POST /api/admin/reviewers/withdraw` with `{"annotator_id": "<PSEUDONYMOUS_ID>", "reason": "voluntary_withdrawal"}` (or `CanonicalAnnotationStore.withdraw_reviewer(...)`).
   - Verified system effects in `evaluation/canonical_store.py`:
     1. Sets reviewer `status = 'WITHDRAWN'`, immediately blocking authentication on all portal routes (`403`).
     2. Deletes all **unsubmitted** `assignments` for that reviewer (releasing those slots cleanly).
     3. Deletes all saved **`annotation_drafts`** for that reviewer.
     4. Appends an immutable `WITHDRAW_REVIEWER` record to the SHA-256 hash-chained `audit_log`.
     5. Preserves already-submitted **`independent_annotations`** immutably (protected by SQLite `BEFORE DELETE` / `BEFORE UPDATE` triggers).
   - Admin runs `POST /api/admin/assign/balanced` to reassign freed slots to another active qualified reviewer (still enforcing `annotator_a != annotator_b`).
4. **Pre-Seal Erasure Exception:** If an applicable IRB determination or legal mandate explicitly requires erasure of already-submitted pseudonymous annotations from a withdrawing participant prior to dataset sealing, document the legal directive off-repo and follow the formal IRB-directed remediation process (note: requires regenerating the SQLite database cleanly from retained records rather than mutating the audit chain silently).

---

## 3. Data Retention & Deletion Schedule

| Artifact Class | Storage Location | Retention Period | Deletion / Disposal Method |
|---|---|---|---|
| **Off-repo identity mapping & contact list** | Encrypted off-repo admin vault | `[TEMPLATE — PENDING IRB/OWNER FILL-IN: Default target 90 days after study closure & compensation completion]` | Cryptographic deletion / secure shred; log completion date off-repo |
| **Signed consent forms** | Encrypted off-repo institutional archive | `[TEMPLATE — PENDING IRB/OWNER FILL-IN: Per institutional/IRB requirement, e.g., 3–7 years]` | Secure disposal after mandatory retention period expires |
| **Reviewer qualification quiz submissions** (off-repo copies) | Encrypted off-repo folder | `[TEMPLATE — PENDING IRB/OWNER FILL-IN: Default 90 days post-close]` | Secure shred (aggregate/pseudonymous pass/fail scores remain in DB) |
| **Portal operational SQLite backups** | Encrypted off-host backup volume | `[TEMPLATE — PENDING IRB/OWNER FILL-IN: e.g., 90 days post-seal, keep 1 final archived snapshot]` | Secure deletion + rotate encryption keys |
| **Caddy reverse proxy access logs** | Host log storage (headers redacted) | `30` days rolling (`[TEMPLATE — PENDING IRB/OWNER FILL-IN: Confirm with IT]`) | Automated log rotation & overwrite |
| **Pseudonymous final dataset & IAA outputs** | Frozen research archive (`reference_labels`, `independent_annotations`, `adjudications`, `iaa_summary.json`) | Indefinite for scientific reproducibility (no personal identities, subject to upstream dataset licensing terms) | N/A — archived read-only with SHA-256 manifest |
