# NEXUS-SLM GAP-02 Communication Templates

> **Draft Notice — Do NOT send any message without explicit research owner approval and institutional ethics clearance.**
> **Never commit filled-in participant emails, names, or plaintext tokens to Git.**

---

## 1. Acceptance Message (Send After Qualification >= 8/10 + 3/3 Safety + Consent)

```text
Subject: Welcome — NEXUS-SLM GAP-02 Independent Human Evaluation

Hello <PARTICIPANT_NAME>,

Thank you for completing the eligibility review, consent acknowledgement, and qualification check. You have been accepted as a <ROLE: Primary Annotator | Independent Adjudicator> for the <LANGUAGE_COHORT> cohort.

Your pseudonymous reviewer ID is: <PSEUDONYMOUS_ID>
Portal URL (HTTPS only): <PORTAL_HTTPS_URL>
Personal Token: <SEND VIA SEPARATE ENCRYPTED CHANNEL — DO NOT REUSE OR SHARE>
Token Expiry (UTC): <EXPIRY_DATE_UTC>

Next steps:
1. Review 06_ANNOTATION_INSTRUCTIONS_AND_CALIBRATION.md.
2. Log in with your pseudonymous ID and personal token (never store it in shared browsers).
3. Accept your assigned blind tickets and complete ~100 tickets at your own pace using Save Draft.
4. Remember: external LLMs, translation tools, and peer coordination are strictly prohibited.

If you need help or wish to withdraw at any time, reply to <STUDY_LEAD_CONTACT>.
```

## 2. Rejection / Deferral Message

```text
Subject: Update — NEXUS-SLM GAP-02 Evaluator Application

Hello <PARTICIPANT_NAME>,

Thank you for your interest in the NEXUS-SLM multilingual human evaluation study. At this time we are unable to move forward with your application because <REASON_CODE: cohort_full | language_requirement | qualification_threshold | safety_item_recall | conflict_of_interest | incomplete_consent>.

We appreciate your time and will keep no unnecessary personal information from this process.
```

## 3. Onboarding Check-In Message (48 Hours After Token Delivery)

```text
Subject: Check-In — NEXUS-SLM Annotation Portal Access

Hello <PARTICIPANT_NAME>,

Confirming you were able to sign in at <PORTAL_HTTPS_URL> with <PSEUDONYMOUS_ID> and accept your first batch of blind tickets. Please flag any unexpected personal identifier or garbled ticket using "FLAG_QUESTIONABLE:" in the Notes field. Let us know if you need a token rotation or technical assistance.
```

## 4. Gentle Progress Reminder (Mid-Campaign)

```text
Subject: Reminder — NEXUS-SLM GAP-02 Annotation Progress

Hello <PARTICIPANT_NAME>,

This is a friendly reminder regarding your remaining assigned blind tickets in the <LANGUAGE_COHORT> cohort (target completion: <TARGET_DATE_UTC>). You can save drafts and resume anytime. If your availability has changed and you need to withdraw or request an extension, please let us know so we can adjust safely without pressure.
```

## 5. Independent Adjudicator Invitation

```text
Subject: Invitation — Independent Third-Party Adjudicator (NEXUS-SLM GAP-02)

Hello <PARTICIPANT_NAME>,

We are inviting you to serve as an independent third-party adjudicator for the NEXUS-SLM multilingual customer-support benchmark (English, Hindi, Hinglish).

Role & Independence:
- Review only disagreements between two blind primary annotators (still blind to NEXUS-SLM model predictions).
- Never adjudicate a sample you personally annotated (enforced programmatically).
- Provide a final label for all 5 fields plus a concise rubric-based rationale (>= 10 characters).
- Same confidentiality, no-AI, voluntary participation, and withdrawal protections apply.

Please reply confirming your language fluency, independence from NEXUS-SLM, and availability during <WINDOW_DATES>.
```
