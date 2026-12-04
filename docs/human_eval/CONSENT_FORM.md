# NEXUS-SLM Human Evaluation V2 — Informed Consent & Privacy Notice

> **Guideline Version:** `2.0.0` | **Status:** Active Governance Template (Pending External Cohort)

---

## 1. Purpose of the Study

You are invited to participate as an independent **Scenario Author**, **Blind Annotator**, or **Third-Party Adjudicator** in the **NEXUS-SLM Human Evaluation V2** research programme. The goal is to build an unbiased, high-agreement ($\kappa \ge 0.80$) multilingual evaluation benchmark for customer-support ticket classification across **English**, **Devanagari Hindi**, **Romanized Hinglish**, and **Mixed-Script** messages.

## 2. Voluntary Participation & Withdrawal

- Participation is strictly voluntary.
- You may decline to participate or withdraw at any time prior to final dataset sealing without penalty.
- Upon withdrawal request before publication, your private onboarding record will be purged; pseudonymous aggregate agreement statistics already computed may be retained or recomputed without your ID.

## 3. Privacy, Confidentiality & PII Handling

1. **Reviewer Identity Protection:** Your real name, email address, and institutional affiliation are stored in a private, access-controlled coordinator registry excluded from version control and public artifacts. Public manifests use only non-identifying pseudonymous IDs (e.g., `rev_ext_a01`).
2. **Zero Customer PII Policy (Mandatory):** Scenario authors must **never** include real names, phone numbers, email addresses, credit/debit card numbers, bank account numbers, UPI handles, government IDs, order tracking numbers linked to real individuals, or authentication secrets. All submissions undergo automated PII scanning (`sanitize_pii`) and manual review; violations are rejected immediately.
3. **No Confidential Employer Data Without DPA:** Contributors from organizations or helpdesks must never paste internal company tickets unless covered by an executed Data Processing Agreement (DPA) and explicit customer consent.

## 4. Blindness & Integrity Obligations

- Do not use automated LLMs, scripts, or external classifiers to generate scenarios or labels.
- Do not discuss specific `slot_id` labels with other annotators during active blind annotation rounds.
- Report any suspected PII, ambiguous rubric clauses, or offensive/unsafe content to the study coordinator immediately.

## 5. Consent Acknowledgment Record

```text
Participant Pseudonym (assigned by coordinator): ______________________
Assigned Role(s): [ ] Scenario Author   [ ] Blind Annotator   [ ] Adjudicator
Languages Proficient In: [ ] English   [ ] Devanagari Hindi   [ ] Romanized Hinglish
I confirm I have read and agree to the privacy, zero-PII, non-LLM, and blind-protocol terms:
Signature / Digital Acknowledgment: ______________________   Date (UTC): ______________
```
