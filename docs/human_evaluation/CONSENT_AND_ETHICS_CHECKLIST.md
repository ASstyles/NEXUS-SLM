# GAP-02 Consent, Ethics & Privacy Readiness Checklist

**Status:** `TEMPLATE PREPARED — EXTERNAL APPROVAL PENDING`  
**Existing Package:** [`docs/human_eval/CONSENT_FORM.md`](../human_eval/CONSENT_FORM.md), [`evaluation/human_evaluation/study_package/01_ETHICS_IRB_APPLICATION_EXEMPTION_PACKAGE.md`](../../evaluation/human_evaluation/study_package/01_ETHICS_IRB_APPLICATION_EXEMPTION_PACKAGE.md)

> **Important:** No ethics board approval, institutional review exemption, or participant consent has been issued yet. Do **not** launch recruitment until all blocking items below are signed off by authorized reviewers.

---

## Pre-Collection Ethics & Privacy Gate

- [ ] **IRB / Ethics Review:** Formal determination obtained (`[TBD — Institution / Committee / Protocol ID / Date]`). *(Not yet obtained.)*
- [ ] **Informed Consent Form finalized:** Covers purpose, voluntary participation, risks (exposure to redacted fraud/distress/self-harm customer-support text), withdrawal rights, compensation, retention, and contact email.
- [ ] **Distress & Safety Exposure Safeguard:** Reviewers informed in advance that some tickets reference fraud, burns, legal threats, or self-harm; clear opt-out/break guidance and crisis helpline links provided where appropriate.
- [ ] **Confidentiality & Data Protection Agreement:** Participants agree not to screenshot, copy, download, or share ticket text outside the portal.
- [ ] **No-AI / No-External-Paste Notice:** Explicit prohibition against pasting ticket text into third-party LLMs or translation websites.
- [ ] **PII Redaction Verification:** Frozen 300-row cohort pre-scrubbed via `PrivacyRedactor`; instructions provided to prefix unexpected residual PII with `FLAG_QUESTIONABLE:` in notes.
- [ ] **Pseudonymization & Offline Mapping:** Real names/emails/payment records isolated from `annotation_dataset_template.sqlite3`; database stores only `rev_*` / `ann_*` / `adj_*` IDs.
- [ ] **Portal Security Verified:** Production deployment uses `--require-auth`, TLS 1.3 (`deploy/annotation_portal/`), `Cache-Control: no-store`, rate limiting, CSP, HSTS, and encrypted backups.
- [ ] **Token Expiry & Withdrawal Tested:** `revoke_reviewer_token()`, `rotate_reviewer_token()`, and `withdraw_reviewer()` preserve immutably submitted annotations while removing unsubmitted slots and drafts.
- [ ] **Retention & Deletion Schedule Approved:** `[TBD — Retention Duration]` documented for offline consent logs, personal contact records, and pseudonymous exported benchmark artifacts.
- [ ] **Data Licensing Verified for Third-Party Sharing:** Verify terms for presenting `CC-BY-NC-SA-4.0` / `LICENSE_UNVERIFIED` research rows inside the 300-row study cohort to external annotators prior to launch (`docs/legal/COMMERCIAL_REVIEW_PACKAGE.md`).

## Sign-Off Record (Leave Blank Until Executed)

- **Study Lead:** `[TBD]` | Date: `[TBD]`
- **Ethics / IRB Representative:** `[TBD]` | Ref: `[TBD]` | Date: `[TBD]`
- **Data Protection / Privacy Officer:** `[TBD]` | Date: `[TBD]`
