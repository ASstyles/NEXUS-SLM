# Formal Reviewer Recruitment Announcement — NEXUS-SLM Multilingual Support Triage Study

**Study Identifier:** `NEXUS-SLM-GAP02-HUMAN-EVAL-V2`  
**Status:** `RECRUITMENT_PACKAGE_READY (NOT YET PUBLISHED — PENDING ACCOUNT OWNER AUTHORIZATION)`  
**Rubric & Schema:** `evaluation/human_evaluation_protocol.md` (`v2.2.1`), `evaluation/annotation_schema.json` (`v2.2.0`)

---

## 1. Research Task Overview

NEXUS-SLM is an open-research multilingual customer-support triage benchmark covering **English**, **Hindi (Devanagari & Mixed-Script)**, and **Romanized Hinglish** tickets. We are recruiting independent external human evaluators to establish a verified **300-sample dual-annotated human gold benchmark** (`600` blind primary submissions + independent third-party adjudication of disagreements).

Every ticket must be annotated independently across:
- **Category** (`14` operational customer-support intents)
- **Priority** (`low`, `medium`, `high`, `critical`)
- **Language** (`english`, `hindi`, `hinglish`, `mixed_language`)
- **Sentiment** (`positive`, `neutral`, `negative`, `frustrated`)
- **Human Escalation Requirement** (`requires_human`: `true` / `false`)

---

## 2. Mandatory Reviewer Qualifications

1. **Independence:** No prior involvement in developing NEXUS-SLM models, heuristics, or Dataset V5 reference labels.
2. **Linguistic Proficiency:**
   - **English-capable cohort:** Native or CEFR C1+ professional fluency in written English support interactions.
   - **Hindi-capable cohort:** Native or professional reading comprehension in Devanagari Hindi (`हिन्दी`) and mixed-script Hindi.
   - **Hinglish-capable cohort:** Fluent comprehension of Romanized Hindi/English code-mixed customer phrasing (phonetic spellings, colloquialisms, abbreviations).
3. **Domain Comprehension:** Demonstrated ability to distinguish operational intents (`payment_failure` vs `refund_request` vs `billing`; `account_access` vs `password_reset`) and safety-critical escalation triggers (`fraud_report`, account takeover, legal/GDPR threats, physical safety hazards).
4. **Qualification Assessment:** Candidates must score `>= 80%` overall and `100%` on safety/fraud items on the 10-item synthetic calibration test (`qualification_assessment.json`).

---

## 3. Workload, Compensation / Credit & Blinding Rules

- **Target Cohort Staffing:** `6` primary reviewers (`2` EN, `2` HI, `2` HG, or bilingual across cohorts) + `1–2` independent adjudicators.
- **Workload:** `100` tickets per reviewer (6-reviewer plan) or `150` tickets per reviewer (4-reviewer plan), at ~2.5 minutes/ticket (`~4.2–6.3 hours` self-paced via draft-save).
- **Strict Blinding & No-AI Rule:** Reviewers receive ONLY anonymized ticket text and taxonomy definitions. Copying tickets into external LLMs (ChatGPT/Claude/Gemini) or translation APIs is strictly prohibited and grounds for immediate removal.

---

## 4. Privacy, Consent & Confidentiality

- All 300 evaluation rows passed deterministic `PrivacyRedactor` PII scanning (`0` regex PII triggers).
- Reviewers operate under pseudonymous handles (`[A-Za-z0-9_.-]{3,64}`) authenticated with unique per-reviewer scoped HTTPS bearer tokens.
- Participation is voluntary; reviewers may withdraw at any time (see withdrawal procedure in `04_ONBOARDING_CHECKLIST.md`).
