# GAP-02 Annotator Training & Rubric Guide

**Schema Version:** `v2.2.0` | **Protocol Version:** `v2.2.1`  
**Companion Guide:** [`docs/human_eval/REVIEWER_INSTRUCTIONS.md`](../human_eval/REVIEWER_INSTRUCTIONS.md)

---

## 1. Five Required Label Fields

Every assigned ticket must receive **all five** fields (missing values are rejected server-side):

1. **`category`** (14 classes — choose the **single primary** customer-support intent):
   - `payment_failure` — checkout/UPI/card debited or failed transaction error
   - `billing` — invoice dispute, double charge, unexpected fee, tax receipt
   - `refund_request` — money-back request, refund status/delay
   - `order_cancel` — cancelling an order/booking before delivery
   - `order_tracking` — ETA, shipment location, delivery status inquiry
   - `delivery_issue` — late/missing/damaged/wrong-item delivery
   - `product_complaint` — defective hardware/product quality or safety hazard
   - `account_access` — locked out, login failure, 2FA/OTP block, suspended account
   - `password_reset` — forgot password, reset link not received
   - `subscription` — plan upgrade/downgrade, auto-renewal cancel/change
   - `technical_issue` — app crash, bug, API/feature malfunction
   - `fraud_report` — unauthorized charge, scam, stolen wallet/card, account takeover
   - `account_closure` — permanent deletion/GDPR erasure/account close request
   - `general_query` — store hours, policy FAQ, non-actionable general question
2. **`priority`** (4 ordinal levels): `critical` > `high` > `medium` > `low`.
3. **`language`**: `english` | `hindi` (Devanagari) | `hinglish` (Romanized Hindi-English) | `mixed_language`.
4. **`sentiment`** *(benchmark ground truth)*: `positive` | `neutral` | `negative` | `frustrated`.
5. **`requires_human`** (`true`/`false`): Mark **`true`** for self-harm/crisis, fraud/unauthorized debits, physical/fire/electrical hazards, data leaks/GDPR/legal threats, severe multi-intent distress, or ambiguous high-stakes cases.

## 2. Boundary Tie-Breakers (Common Disagreements)

- **`refund_request` vs `payment_failure`:** If money was deducted and the order/checkout never completed -> `payment_failure`; if the user explicitly asks to cancel/return or asks when a refund will arrive -> `refund_request`.
- **`account_access` vs `password_reset`:** Explicit forgot-password/reset-link -> `password_reset`; lockout/OTP/2FA/suspicious-login block -> `account_access`.
- **`billing` vs `fraud_report`:** Recognized merchant double-charge/fee -> `billing`; unrecognized/unauthorized transaction or hacked account -> `fraud_report` + `critical` + `requires_human=true`.
- **Hindi/Hinglish code-switching:** Judge by meaning, not keywords. Use `hinglish` for Latin-script Hindi/mixed, `hindi` for predominantly Devanagari, and `mixed_language` when both scripts carry substantive content.

## 3. Portal Hygiene & Flagging

- Save drafts if interrupted (`Save Draft`); once you click **Submit Blind Annotation**, labels are **immutable** and timestamped server-side.
- If a ticket appears corrupted, unintelligible, or still contains raw PII (email, phone, card, OTP), prefix Notes with `FLAG_QUESTIONABLE: <brief reason>`. **Do not copy the raw PII into Notes** (server redacts notes automatically, but avoid reproducing sensitive data).
- **Never** use AI assistants, translation tools, or peer discussion during labeling.
