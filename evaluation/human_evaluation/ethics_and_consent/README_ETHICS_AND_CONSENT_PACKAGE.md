# NEXUS-SLM GAP-02 Institutional Ethics, Consent & Data Protection Package

**Status:** `TEMPLATE_READY — PENDING RESEARCH OWNER & ETHICS/IRB CLEARANCE`  
**Protocol Authority:** `evaluation/human_evaluation_protocol.md` (`v2.2.1`) | `evaluation/annotation_schema.json` (`v2.2.0`)

> [!IMPORTANT]
> Do **not** enroll external human participants until the research owner obtains and archives the required institutional ethics approval, IRB exemption determination, or other documented authorization applicable to their jurisdiction/institution. **Never** commit signed consent forms, participant names, emails, phone numbers, payment details, or authentication tokens to Git.

---

## 1. Participant Information Sheet

- **Study Title:** Independent Multilingual Human Evaluation of Customer-Support Ticket Triage (`NEXUS-SLM GAP-02`)
- **Purpose:** Measure inter-annotator agreement among independent bilingual reviewers and evaluate a frozen research triage model (`hing_roberta_cls`, seed `42`) against consensus human judgments across **300 anonymized support tickets** (`100` English, `100` Hindi, `100` Hinglish).
- **What You Will See:** Only a unique sample ID, language cohort tag, PII-redacted ticket text, annotation instructions, and your own drafts/progress. You will **never** see model predictions, confidence scores, reference labels, or other reviewers' annotations.
- **What You Must Submit:** Five labels per ticket (`category`, `priority`, `language`, `sentiment`, `requires_human`) plus optional notes (`FLAG_QUESTIONABLE:` if residual PII or corrupted text is spotted).
- **Expected Time:** ~100 tickets per primary reviewer (~2.5 min/ticket, ~4.2 hours self-paced with draft-save).
- **Risks & Discomforts:** Minimal; anonymized support texts may include frustrating complaints or descriptions of fraud/billing stress.

## 2. Voluntary Participation & Withdrawal Statement

- Participation is **strictly voluntary**. You may decline any ticket, pause anytime using **Save Draft**, or withdraw completely at any time without penalty or loss of accrued academic credit/compensation (if applicable).
- Upon withdrawal, notify the Study Lead; your authentication token is immediately deactivated (`status = 'WITHDRAWN'`), unsubmitted assignments and drafts are deleted, and already-submitted pseudonymous annotations remain immutably preserved (unless withdrawal terms/IRB determination explicitly mandate erasure prior to sealing).

## 3. Confidentiality, Blinding & Prohibited Tools Agreement

By participating, you agree to:
1. Keep all ticket texts strictly confidential; do not copy, screenshot, export, or redistribute portal content.
2. **Never** paste ticket text into external LLMs (ChatGPT, Gemini, Claude, etc.), translation APIs, or automated classifiers.
3. Work strictly independently without discussing or coordinating labels with other participants.
4. Do not access repository evaluation files containing `ground_truth_*` or `nexus_slm_pred_*`.
5. Flag any unexpected personal identifier immediately using `FLAG_QUESTIONABLE:` in Notes.

## 4. Conflict-of-Interest (COI) Declaration

- Confirm you have **no prior involvement** in authoring NEXUS-SLM code, heuristics, synthetic prompts, or Dataset V5 reference labels.
- Confirm you have **no financial, supervisory, or personal relationship** that compromises independent judgment.
- Adjudicators confirm they will never adjudicate samples they personally annotated (enforced programmatically in SQLite).

## 5. Data Protection & Privacy Policy

- **Data Minimization:** Only your assigned pseudonymous handle (`ann_en_01`, etc.), role, qualified languages, consent version, COI/no-AI acknowledgement, quiz score, and submission timestamps are stored in the annotation portal database.
- **Identity Separation:** Real names, email addresses, and signed consent forms are stored **exclusively outside this Git repository** in a restricted encrypted operational record controlled by the Study Lead.
- **Security Controls:** TLS 1.3 HTTPS transport, salted PBKDF2-HMAC-SHA256 tokens with TTL and revocation, encrypted host disk volume at rest, online backups, and zero ticket text/tokens in logs.
- **Retention & Deletion:** Off-repo identity mappings are deleted once participant administration/compensation concludes (default target: 90 days post-study close unless longer retention is required by IRB/institution). Pseudonymous annotations remain archived for scientific reproducibility.

## 6. Compensation / Academic Credit Disclosure

- `<INSERT BEFORE LAUNCH: e.g., Volunteer / Uncompensated OR Stipend amount & currency OR Course credit details, payment trigger, and partial-completion proration policy>`

## 7. Research Contact & Grievance Procedure

- **Study Lead / Principal Investigator:** `<INSERT NAME, INSTITUTION, EMAIL>`
- **Ethics / IRB Office / Grievance Contact:** `<INSERT IRB/ETHICS OFFICE EMAIL & REFERENCE NUMBER>`
- Concerns about privacy, coercion, or protocol violations may be raised directly with the Ethics/IRB contact without retaliation.

## 8. Informed Consent Acknowledgement Form (Store Signed Copy OFF-REPO ONLY)

```text
Study: NEXUS-SLM GAP-02 Independent Human Evaluation (Consent Version: v2.2.0)
Ethics Approval / Exemption Ref: <INSERT REF BEFORE USE>

[ ] I have read and understood the Participant Information Sheet.
[ ] I understand participation is voluntary and I may withdraw at any time.
[ ] I agree to keep all ticket texts confidential and NOT redistribute them.
[ ] I agree NOT to use ChatGPT, Gemini, Claude, translation APIs, or automated tools.
[ ] I confirm I have NO conflict of interest or prior involvement with NEXUS-SLM labels/code.
[ ] I understand my annotations will be stored pseudonymously and immutably under server UTC timestamps.

Assigned Pseudonymous Handle: ______________________
Role: [ ] Primary Annotator   [ ] Independent Adjudicator
Date (UTC): YYYY-MM-DD   Participant Signature (OFF-REPO ONLY): ______________________
```
