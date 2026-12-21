# NEXUS-SLM Independent Annotator Guide

**Target Task:** Blind quality & triage labeling of anonymized multi-lingual customer support tickets (`english`, `hindi`, `hinglish`).  
**Estimated Workload:** ~1–2 minutes per ticket across your assigned queue.

---

## 1. Your Blind Annotation Environment

1. Authenticate using the portal URL and your personal `X-Reviewer-Token` provided by the study administrator (pseudonymous ID e.g. `ann_01`).
2. Your queue shows **only** the tickets assigned to you.
3. You will **never** see:
   - Any AI/NEXUS-SLM model predictions or confidence scores.
   - Any other annotator's labels, notes, or adjudication decisions.
4. You may save an incomplete ticket with **Save Draft** (`POST /api/draft`) and resume later before clicking **Submit Blind Annotation** (`POST /api/submit`). Once submitted, your independent record is locked and immutable.

---

## 2. Required Fields Per Ticket

Every submission requires all five label fields (`notes` is optional but recommended for borderline cases):

1. **Category (14 Classes):** Select the single most accurate root intent:
   - `payment_failure`: Debited but unconfirmed order, failed card/UPI/netbanking checkout, timeout.
   - `refund_request`: Explicit money-back request, delayed refund tracking, return refund inquiry.
   - `account_access`: Locked/suspended/disabled account or login block unrelated to simple forgotten password.
   - `password_reset`: Forgotten password/PIN, OTP reset link failure, 2FA reset help.
   - `order_cancel`: Request to cancel an active or pending order before/during fulfillment.
   - `order_tracking`: Delivery ETA / "where is my order" / carrier status lookup.
   - `subscription`: Plan upgrades/downgrades, auto-renewal management, membership perks/cancellation.
   - `billing`: Double charge dispute, invoice/GST receipt error, statement overcharge.
   - `technical_issue`: App crash, HTTP 500, broken screen/export/checkout UI bug.
   - `fraud_report`: Unauthorized transaction, compromised account takeover, phishing/scam.
   - `delivery_issue`: Damaged package, missing item, wrong item delivered, false "delivered" scan.
   - `account_closure`: Permanent account deletion or KYC/PII erasure request.
   - `product_complaint`: Product defect, poor build quality, or malfunction of received goods.
   - `general_query`: Policy/feature inquiry, pre-sales question, generic feedback/praise.

2. **Priority (4 Ordinal Tiers):**
   - `critical`: Active fraud/account takeover, safety/legal hazard, total service outage, urgent financial freeze.
   - `high`: Failed payment with money debited, full account lockout, missing/damaged high-value delivery, blocking failure.
   - `medium`: Standard refund tracking, cancellation, delivery ETA, billing invoice question, routine password reset.
   - `low`: Informational questions, generic feedback, cosmetic UI issue, non-urgent feature request.

3. **Language (4 Classes):**
   - `english`: Predominantly English Latin text.
   - `hindi`: Devanagari Hindi text (even with isolated English terms such as `OTP`, `API`, `UPI`).
   - `hinglish`: Romanized Hindi-English code-switched text.
   - `mixed_language`: Balanced alternating Devanagari + Roman script where neither dominates.

4. **Sentiment (4 Classes):**
   - `positive`: Appreciative, polite praise, or satisfied tone.
   - `neutral`: Matter-of-fact factual inquiry without visible emotion.
   - `negative`: Clearly dissatisfied or reporting a disruptive issue calmly.
   - `frustrated`: Strong anger/distress, all-caps/repeated punctuation, urgent threats, sarcasm.

5. **Requires Human Escalation (`true` / `false`):**
   - Select `true` if suspected fraud/takeover, safety/legal/harassment/KYC erasure risk, payment ledger mismatch (`payment_failure` / double charge needing override), or severe multi-intent distress.
   - Select `false` for routine self-service tracking, password reset guidance, standard policy FAQs, or straightforward single-intent queries.

---

## 3. Edge-Case Best Practices

- **Double-charged at checkout vs. failed pending checkout:** If money was debited and order failed to place, label `payment_failure`; if two completed invoices appear for one order, label `billing`.
- **Redacted Placeholders (`[REDACTED_EMAIL]`, `[REDACTED_PHONE]`, etc.):** Treat placeholders as standard anonymized tokens and evaluate intent purely from ticket context.
- **Borderline Disputes:** Record a brief `annotator_notes` rationale so an independent third-party adjudicator can understand your reasoning if the second annotator disagrees.

---

## 4. Flagging Questionable Samples, Prohibited Actions & Privacy Expectations

- **How to Flag Questionable or Corrupted Samples:**
  If a ticket is garbled, contains unredacted personal identifiers, or appears impossible to classify reliably, enter a clear prefix in **Annotator Notes** (e.g., `FLAG_QUESTIONABLE: unredacted name / unreadable text`) before submitting or notify the study administrator with the `sample_id` so they can record a formal quality-control flag (`POST /api/admin/flag`).
- **What Annotators Must Not Do:**
  - Do **not** share, discuss, or coordinate labels with other annotators assigned to the campaign.
  - Do **not** attempt to query admin endpoints, external APIs, or source files to infer AI model predictions or ground-truth columns.
  - Do **not** use automated scripts, LLMs, or bots to pre-fill or submit annotations.
  - Do **not** register multiple reviewer accounts (`UNIQUE(sample_id, annotator_pseudonymous_id)` strictly prohibits self-pairing).
- **Privacy Expectations:**
  - Your work is tracked under your assigned pseudonymous ID (`ann_01`, etc.); personal identity mappings never appear in public datasets or reports.
  - Do **not** copy, screenshot, or paste ticket text into external chat tools or local notes.
