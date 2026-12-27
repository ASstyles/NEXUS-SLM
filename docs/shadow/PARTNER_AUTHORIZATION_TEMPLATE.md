# Partner Shadow Pilot Authorization Template (Unsigned)

> **Unsigned Template:** Do **not** set `NEXUS_PILOT_AUTHORIZED=true` or `NEXUS_DPA_APPROVED=true` until genuinely signed by authorized partner executives and legal representatives.

- **Authorization Reference ID (`NEXUS_PARTNER_AUTH_REF`):** `[TBD]`
- **Partner Legal Entity:** `[TBD]`
- **Target Environment Mode:** `AUTHORIZED_STAGING` / `AUTHORIZED_PRODUCTION_SHADOW`
- **Pilot Window:** Start `[TBD UTC]` — Minimum 14 continuous days (`>= 5,000` tickets)
- **Approved Data Scope:** One-way mirrored support tickets (`english` / `hindi` / `hinglish`), excluding raw passwords, CVVs, OTPs, and identity scans.
- **Explicit Read-Only Warranty:** NEXUS-SLM **never** replies to customers, updates ticket status, issues refunds, modifies accounts, changes financial records, or closes tickets (`execute_customer_action()` raises `PermissionError`).
- **Retention Window (`NEXUS_SHADOW_RETENTION_DAYS`):** `[TBD — default 30 days]`
- **Training Use Permission:** `[ ] NO training use (shadow eval only)` | `[ ] Separate signed addendum attached`
- **DPA Reference Executed:** `[TBD — Link / DocuSign ID]`

## Signatures (Blank — Unsigned)

| Role | Name & Title | Signature / Ref | Date (UTC) |
|---|---|---|---|
| Partner Executive Sponsor | `[TBD]` | `[UNSIGNED]` | `[TBD]` |
| Partner DPO / Legal Counsel | `[TBD]` | `[UNSIGNED]` | `[TBD]` |
| Partner SecOps Lead | `[TBD]` | `[UNSIGNED]` | `[TBD]` |
| NEXUS-SLM Pilot Owner | `[TBD]` | `[UNSIGNED]` | `[TBD]` |
