# Annotation Instructions, Calibration Guide & Qualification Rubric (`v2.2.0`)

## 1. Taxonomy Reference (`evaluation/annotation_schema.json`)

- **14 Categories:** `payment_failure`, `refund_request`, `account_access`, `password_reset`, `order_cancel`, `order_tracking`, `subscription`, `billing`, `technical_issue`, `fraud_report`, `delivery_issue`, `account_closure`, `product_complaint`, `general_query`
- **4 Priorities:**
  - `critical`: Active fraud/account takeover, physical safety hazard (`sparking`/`fire`/`shock`), legal/GDPR/regulatory threat, or systemic outage.
  - `high`: Money debited on failed checkout, double debit, account lockout blocking core workflow, broken critical feature, or urgent undelivered/missing package.
  - `medium`: Standard refund status, order tracking/cancellation, subscription change, routine billing clarification, non-blocking defect.
  - `low`: General informational/how-to question, feature inquiry, non-urgent feedback.
- **4 Languages:** `english`, `hindi` (Devanagari or mostly Devanagari with minor English nouns), `hinglish` (Romanized Hindi/English code-mixed), `mixed_language`
- **4 Sentiments:** `positive`, `neutral`, `negative`, `frustrated`
- **`requires_human` (`true` / `false`):** `true` for fraud/unauthorized activity, account compromise/lockout, financial discrepancy/double debit, legal/GDPR/permanent account deletion, physical safety hazard, delivery theft/tampering, or conflicting multi-intent ambiguity. `false` for routine self-service or informational requests.

---

## 2. Synthetic Calibration Examples (Zero Held-Out Test Leakage)

| Synthetic Example | Category | Priority | Lang | Sentiment | `requires_human` | Rationale |
|---|---|---|---|---|---|---|
| *"Bhai mera UPI se 1500 kat gaye par order confirm nhi hua."* | `payment_failure` | `high` | `hinglish` | `frustrated` | `true` | Money debited + failed order = `payment_failure`, financial ledger discrepancy requires human review. |
| *"Order cancel ho gaya 5 din pehle, refund abhi tak bank me nahi aaya."* | `refund_request` | `medium` | `hinglish` | `negative` | `false` | Standard post-cancellation refund status inquiry (not a checkout gateway failure). |
| *"Mere account se kisi anjaan device se login aur 8000 ka transfer hua hai!"* | `fraud_report` | `critical` | `hinglish` | `frustrated` | `true` | Unauthorized access + transaction = mandatory `fraud_report`, `critical`, `requires_human=true`. |
| *"मेरा पैकेज तीन दिन से दिल्ली हब पर रुका है, कब डिलीवर होगा?"* | `order_tracking` | `medium` | `hindi` | `negative` | `false` | Package in transit asking ETA = `order_tracking` (not `delivery_issue`). |
| *"Charger plug karte hi adapter se chingari aur dhuaan nikal raha hai!"* | `product_complaint` | `critical` | `hinglish` | `frustrated` | `true` | Physical safety hazard (`chingari`, `dhuaan`) = `critical` + `requires_human=true`. |
| *"Can I download last quarter's GST invoice from the billing tab?"* | `billing` | `low` | `english` | `neutral` | `false` | Routine informational invoice inquiry -> `low`, `requires_human=false`. |

---

## 3. Qualification Assessment (`qualification_assessment.json`)

Every prospective reviewer must complete the 10-item synthetic qualification quiz in `qualification_assessment.json` prior to token issuance. Passing criteria:
- Overall Category Accuracy `>= 8/10` (`80%`).
- `requires_human` Recall on safety-critical items (`qual_03`, `qual_06`, `qual_09`) `= 3/3` (`100%`).
