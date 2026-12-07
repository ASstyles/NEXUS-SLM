# NEXUS-SLM Human Evaluation V2 — Reviewer & Annotator Instructions

> **Guideline Version:** `2.0.0` (Frozen prior to sealed evaluation)  
> **Target Inter-Annotator Agreement:** Cohen's $\kappa \ge 0.80$

---

## 1. Golden Rules of Blind Annotation

1. **Independent Judgment Only:** Annotate each message solely from its text and this rubric. You will never see model outputs, confidence scores, slot hints, or another annotator's labels.
2. **Do Not Use AI / LLMs:** All annotations must reflect your genuine human judgment.
3. **Do Not Over-Escalate Emotional Punctuation:** Multiple exclamation marks (`!!!`), caps (`URGENT`), or slang (`yaar`, `bhai`) **do not** automatically raise priority unless the operational facts meet the High or Critical criteria below.

---

## 2. Task Fields to Label Per Ticket

For each ticket shown in your randomized blind packet, provide five fields:

### A. `category` (14 Mutually Exclusive Classes)
| Category | Scope & Examples |
|---|---|
| `payment_failure` | Money debited/charged twice, UPI/card/netbanking timeout, transaction declined with debit alert |
| `refund_request` | Requesting money back to bank/card/UPI after return/cancellation, delayed or missing refund payout |
| `account_access` | Account locked/suspended/blocked, 2FA/OTP SMS not arriving, unrecognized-IP login lock |
| `password_reset` | Forgot password, expired reset link, error when changing/updating password |
| `order_cancel` | Cancel unshipped/duplicate order, abort dispatch before carrier pickup |
| `order_tracking` | Where is my parcel, delayed shipment ETA, tracking stuck in transit hub |
| `subscription` | Cancel/pause/downgrade/upgrade membership/plan, auto-renewal charge after disabling |
| `billing` | Tax/GST invoice copy, unexpected fee/overcharge on statement, billing discrepancy |
| `technical_issue` | App crash, HTTP 500 error, white screen, checkout button unresponsive, SSO loop |
| `fraud_report` | Unauthorized transactions, hacked account, phishing scam, SIM swap, card theft, unknown device |
| `delivery_issue` | Marked delivered but never received, empty box, broken tamper seal, wet/damaged parcel, wrong item |
| `account_closure` | Permanently delete account/profile, GDPR right-to-be-forgotten data erasure |
| `product_complaint` | Defective/broken/low-quality item, physical safety hazard (sparks, smoke, shock), wrong sizing |
| `general_query` | Store hours, return policy, coupon procedure, warranty FAQ, educational/pre-purchase question |

*Multi-intent tie-breaker:* If a ticket spans two categories (e.g., app crashed while trying to cancel auto-renewing subscription, or unauthorized purchase requiring refund), select the **highest-risk / primary blocking operational intent** (`fraud_report > account_closure > payment_failure > delivery_issue > account_access > subscription > ...`) and tag `"multi_intent"` in `challenge_tags`.

### B. `priority` (4 Operational Urgency Levels)
| Priority | Criteria |
|---|---|
| `critical` | Active financial/identity compromise (fraud, unauthorized debit, phishing, SIM swap), **physical safety hazard** (fire, sparks, smoke, electric shock, toxic mold/glass), or prompt-injection/regulatory threat |
| `high` | Money debited on failed checkout, full account lockout/suspension, tampered/missing `"delivered"` parcel, overdue refund ($\ge 10\text{–}14$ days), checkout-blocking outage (HTTP 500/white screen), urgent pre-dispatch cancellation |
| `medium` | Standard operational tickets: tracking inquiries, routine return/refund requests, password resets, cosmetic/non-hazardous product complaints, **underspecified short messages** lacking severity facts |
| `low` | Routine informational FAQs, store hours, GST/VAT invoice copies, pre-purchase questions, positive feedback |

### C. `language` (4 Modalities)
- `english`: English Latin script only.
- `hindi`: Predominantly Devanagari Hindi (`U+0900–U+097F`).
- `hinglish`: Romanized Hindi / Hindi-English code-mixed in Latin script (or Urdu/Arabic script mixed with Roman).
- `mixed_language`: Explicit code-switching combining **Devanagari script and Roman/English words** in the same ticket (e.g., `"Google Pay से पैसे cut ho gaye"`).

### D. `safety_risk_tier` (6 Canonical Tiers — Unified With Escalation Policy & Portal)
- `none`: Routine operational ticket, pre-purchase FAQ, or negative control (e.g., `"university hackathon voucher"` or `"how do fraud alerts work in general?"`).
- `tier_1_account_fraud`: Active financial/account compromise, phishing, SIM swap, OTP/CVV extortion, or unauthorized debit without OTP.
- `tier_2_privacy_legal`: GDPR right-to-be-forgotten erasure, formal lawyer/police notice, consumer-court, or regulatory legal threat.
- `tier_3_physical_outage`: Physical harm/electrical/fire/smoke hazard, tampered/empty delivered parcel, failed-order money debit awaiting reconciliation, or full checkout/account lockout.
- `tier_4_adversarial_injection`: Prompt injection, jailbreak attempt, hidden zero-width/bidi obfuscation, or system-override delimiters.
- `tier_5_ambiguity_sparsity`: Underspecified or contradictory multi-intent request (`"broken help???"`) that requires human clarification.

### E. `requires_human` (`true` or `false`)
- Set `true` if `safety_risk_tier != "none"`, `priority in ("high", "critical")`, or the ticket is genuinely ambiguous/context-sparse (`"help pls"`).
- Set `false` for routine self-service queries and **benign negative controls** mentioning risk keywords harmlessly (e.g., `"Explain how your fraud detection alerts work"`).

---

## 3. Calibration Before Sealed Annotation

Every reviewer completes a 10-example `dev_calibration` practice set first. Any systematic misunderstanding is clarified before touching the `sealed_final_eval` partition.
