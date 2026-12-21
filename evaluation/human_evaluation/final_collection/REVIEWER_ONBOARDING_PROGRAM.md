# NEXUS-SLM Independent Human Evaluation — Reviewer Onboarding Program (`GAP-02`)

**Status:** `NOT_COMPLETED` — Infrastructure & Onboarding Package Ready (`0 / 300` paired external annotations; `0` onboarded real human reviewers).
**Protocol Authority:** [human_evaluation_protocol.md](file:///C:/Users/avira/Desktop/NEXUS-SLM/evaluation/human_evaluation_protocol.md) (`v2.2.1`) & [annotation_schema.json](file:///C:/Users/avira/Desktop/NEXUS-SLM/evaluation/annotation_schema.json) (`v2.2.0`).

---

## 1. Recruitment Notice & Reviewer Eligibility Criteria

NEXUS-SLM seeks **4 to 6 independent external bilingual customer-support domain annotators** and **1 to 2 independent adjudicators** to conduct blind dual-annotation over **300 anonymized multilingual tickets** (`100` English, `100` Hindi Devanagari/Mixed, `100` Romanized Hinglish), yielding `600` blind primary submissions plus adjudication of disagreements.

### Mandatory Eligibility Criteria
1. **Independence & Blinding Integrity:** Annotators must have zero involvement in authoring NEXUS-SLM training scripts, heuristics, or V5 reference labels, and must NOT inspect repository model outputs, confidence scores, or upstream `ground_truth_*` columns.
2. **Linguistic Proficiency:** Native or professional working fluency in **English** and **Hindi** (both Devanagari script and Romanized Hinglish code-mixed phrasing).
3. **Domain Comprehension:** Ability to distinguish operational e-commerce/fintech support intents (`billing` vs `payment_failure` vs `refund_request`; `account_access` vs `password_reset`) and safety/escalation triggers (`fraud_report`, legal/regulatory threats, account compromise).
4. **Data Privacy & NDA Sign-Off:** Completion of the confidentiality and non-redistribution agreement below prior to credential issuance.

---

## 2. Invitation Template (Admin -> Prospective Reviewer)

```text
Subject: Invitation — Independent Blind Human Evaluation Study (NEXUS-SLM Multilingual Support Triage)

Dear <Reviewer Name>,

We invite you to participate as an independent external evaluator for the NEXUS-SLM multilingual customer-support triage benchmark (300 anonymized tickets: English, Hindi, Hinglish).

Scope & Commitment:
- Workload: <100 or 150> blind ticket annotations (~2.5 minutes/ticket; ~4–6.5 hours total, self-paced via draft-save).
- Access: Authenticated HTTPS Reviewer Portal (`<PORTAL_HTTPS_URL>`), strictly single-blind (only anonymized ticket text and taxonomy rubric are visible).
- Restrictions: Do not copy/export raw ticket text outside the portal, do not use LLMs or automated classifiers, and do not coordinate labels with other reviewers.

To accept onboarding, please reply confirming:
1. Fluency across English, Hindi (Devanagari), and Romanized Hinglish;
2. Consent to the Confidentiality, Conflict-of-Interest, and Data-Handling Terms attached;
3. Your preferred pseudonymous reviewer display handle (non-identifying).

Sincerely,
<Lead Investigator / Study Admin>
```

---

## 3. Confidentiality, Consent & Data-Handling Agreement

1. **Zero Re-Identification & Non-Redistribution:** Although `evaluation/annotation_dataset_template.csv` passed deterministic `PrivacyRedactor` scanning (`0` regex PII triggers across all `300` anonymized tickets), reviewers must treat all portal text as restricted study material and must immediately flag any unexpected personal identifier via the portal Flag action without recording it externally.
2. **No AI Assistance:** Schema constraints and study integrity prohibit copying tickets into external ChatGPT/Claude/Gemini interfaces or automated translation/classification scripts.
3. **Consent & Withdrawal:** Participation is voluntary; pseudonymous `reviewer_id` handles (`A-Za-z0-9_.-`, 3–64 chars) are stored in the SQLite canonical store (`evaluation/annotation_dataset_template.sqlite3`) along with ISO-8601 UTC submission timestamps and an immutable SHA-256 hash-chained audit trail.
4. **Conflict of Interest (COI):** Dual annotators on the same sample must work independently. Database CHECK constraints strictly reject self-pairing (`annotator_a_id == annotator_b_id`) and prohibit adjudicators from resolving their own submissions.

---

## 4. Schema-Aligned Calibration & Illustrative Synthetic Examples

*Note: All calibration examples below are **fresh synthetic training illustrations** created solely for reviewer training; zero held-out evaluation rows from the 300-sample dataset are exposed here.*

### Canonical Taxonomy (`v2.2.0`)
- **14 Categories:** `payment_failure`, `refund_request`, `account_access`, `password_reset`, `order_cancel`, `order_tracking`, `subscription`, `billing`, `technical_issue`, `fraud_report`, `delivery_issue`, `account_closure`, `product_complaint`, `general_query`
- **4 Priorities:** `low`, `medium`, `high`, `critical`
- **4 Languages:** `english`, `hindi`, `hinglish`, `mixed_language`
- **4 Sentiments:** `positive`, `neutral`, `negative`, `frustrated`
- **Human Escalation (`requires_human`):** `true` / `false` (escalate on unauthorized transactions/fraud, account takeover, regulatory/legal threats, severe safety risk, or high-impact financial urgency).

| Illustrative Training Ticket | Category | Priority | Language | Sentiment | `requires_human` | Disambiguation Note |
|---|---|---|---|---|---|---|
| *"Mere UPI se 2400 kat gaye par order failed dikha raha hai."* | `payment_failure` | `high` | `hinglish` | `frustrated` | `true` | Money debited + failed checkout -> `payment_failure` (not `refund_request` unless user explicitly asks for refund tracking after confirmation). |
| *"Please reset my login PIN, I forgot my password since yesterday."* | `password_reset` | `medium` | `english` | `neutral` | `false` | Explicit forgotten credential / reset flow -> `password_reset` (use `account_access` for account lockouts, 2FA failures, or suspended login). |
| *"Kisi ne bina meri permission ke mera account hack karke transaction kiye hain!"* | `fraud_report` | `critical` | `hinglish` | `frustrated` | `true` | Unauthorized access/transaction -> always `fraud_report` + `critical` + `requires_human=true`. |
| *"मेरा पैकेज 4 दिन से ट्रांज़िट में अटका है, कब तक डिलीवर होगा?"* | `order_tracking` | `medium` | `hindi` | `negative` | `false` | Asking delivery ETA/location in transit -> `order_tracking` (`delivery_issue` is for damaged/missing/wrong item delivered or failed delivery attempt). |
| *"Can you share the tax invoice PDF for last month's Pro plan?"* | `billing` | `low` | `english` | `neutral` | `false` | Invoice/GST/charge inquiry without plan change -> `billing`. |
