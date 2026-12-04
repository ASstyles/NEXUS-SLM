# NEXUS-SLM Independent Human Evaluation V2 — External Participation & Recruitment Kit

> **Distribution Status:** **DRAFT — DO NOT SEND OR PUBLISH WITHOUT EXPLICIT PRINCIPAL APPROVAL**  
> **Governance Target:** $\ge 300$ unique scenarios (`320` sealed + `80` dev-calibration slots), dual-blind annotation, independent third-party adjudication, $\kappa \ge 0.80$

---

## 1. Eligible Reviewer & Author Cohorts

To eliminate developer circularity and ensure domain validity, external contributors are recruited across five independent profiles, strictly partitioned by role (`author`, `annotator`, `adjudicator`):

| Cohort Profile | Target Roles | Language / Domain Qualification | Conflict-of-Interest Rule |
|---|---|---|---|
| **A. University & NLP Researchers** | Blind Annotator, Adjudicator, Scenario Author | Graduate/faculty researchers in multilingual NLP, Indian languages, or computational linguistics | No prior access to NEXUS-SLM training splits or model code |
| **B. Customer-Support Domain Experts** | Blind Annotator, Adjudicator | $\ge 2$ years frontline or QA experience in fintech, e-commerce, telecom, or SaaS support | Never shown model predictions, heuristic rules, or confidence scores |
| **C. College & University Helpdesks** | Scenario Author (De-identified), Blind Annotator | IT / student-service desk coordinators handling English/Hindi/Hinglish tickets | Must complete PII redaction checklist before submitting any real-inspired text |
| **D. Small Business & SaaS Support Teams** | Scenario Author, Blind Annotator | Operations managers handling billing, refunds, cancellations, and fraud escalations | Only authorized, anonymized scenarios; zero proprietary customer PII |
| **E. Independent Multilingual Annotators** | Blind Annotator | Verified native/fluent comprehension of English, Devanagari Hindi, and Romanized Hinglish | Assigned distinct annotator IDs; never paired with self-authored items unless masked |

---

## 2. Outreach Email Template A — University / NLP Researchers

```text
Subject: Invitation to Participate in Blind Multilingual NLP Benchmark Validation (NEXUS-SLM Human Eval V2)

Dear [Name / Professor / Dr. LastName],

We are conducting an independent external validation study for NEXUS-SLM, an open-source research benchmark investigating multilingual customer-support triage across English, Devanagari Hindi, and Romanized Hinglish.

Because model-derived or developer-authored benchmarks cannot establish independent generalization, we are recruiting qualified NLP researchers to participate in one of two strictly separated roles:
1. Blind Annotator (~2–3 hours, ~100–160 short support tickets): Classify anonymized support tickets across 14 operational categories, 4 severity tiers, language/script modality, safety-risk tier, and human-escalation necessity under a standardized rubric.
2. Independent Adjudicator (~1–2 hours): Resolve inter-annotator disagreements on a blinded queue without exposure to any model outputs.

Protocol safeguards:
- Strictly blind: You will never see model predictions, confidence scores, or other reviewers' labels.
- Privacy-safe: All scenarios are screened to remove PII before distribution.
- Transparent attribution: Co-authorship acknowledgment / contributor credit (or anonymised ID per your preference) and open release of aggregate inter-annotator agreement (Cohen's Kappa) metrics.

If you or members of your lab are interested, please reply to receive the Participant Consent Notice and Reviewer Onboarding Guide.

Sincerely,
[Authorized Coordinator Name — DO NOT SEND WITHOUT APPROVAL]
```

---

## 3. Outreach Email Template B — Helpdesk & Customer-Support Domain Experts

```text
Subject: External Domain Review Invitation — Multilingual Support Ticket Triage Study

Hello [Name / Team],

We are assembling an independent validation cohort of customer-support practitioners (e-commerce, fintech, SaaS, and university helpdesks) to establish human ground-truth benchmarks for English, Hindi, and Hinglish support triage.

Participation options:
- Option 1 — Independent Scenario Authoring: Contribute de-identified, non-confidential support scenarios reflecting realistic customer phrasing (typos, code-switching, ambiguous multi-intent requests) with zero customer PII.
- Option 2 — Blind Triage Annotation: Label randomized support scenarios using our operational SLA and safety-escalation rubric.

No confidential organizational data should ever be shared without a signed Data Processing Agreement (DPA). All participant identifiers remain private and pseudonymous in published artifacts.

Please let us know if you would like to review the onboarding packet and consent documentation.

Best regards,
[Authorized Coordinator Name — DO NOT SEND WITHOUT APPROVAL]
```

---

## 4. Onboarding & Separation Checklist

Before issuing any reviewer access token via `scripts/data/human_eval_v2_manager.py onboard-reviewer`:
1. Confirm signed consent (`CONSENT_FORM.md`) and role assignment (`author` vs `annotator` vs `adjudicator`).
2. Assign a pseudonymous `reviewer_id` (private identity mapping stored strictly outside Git).
3. Run 10-item **onboarding calibration check** using development-only examples (`dev_calibration` partition only — never `sealed_final_eval`).
4. Verify conflict-of-interest separation: an `author` must not annotate their own authored `slot_id`, an `annotator` cannot be paired with themselves, and an `adjudicator` must be distinct from both Annotator A and Annotator B.
5. Verify no outreach has been recorded as accepted until explicit signed consent exists on file.
