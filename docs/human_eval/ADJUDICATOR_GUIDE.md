# NEXUS-SLM Human Evaluation V2 — Third-Party Adjudicator Guide

> **Guideline Version:** `2.0.0` | **Minimum Sealed Cohort:** `300` scenarios | **Agreement Gate:** $\kappa \ge 0.80$

---

## 1. Adjudicator Eligibility & Blindness Invariants

1. An adjudicator **must never** be the scenario author, Annotator A, or Annotator B for any `slot_id` they adjudicate (enforced programmatically in `scripts/data/human_eval_v2_manager.py`).
2. Adjudicators view only the redacted `text`, the anonymized `annotator_a` label tuple, and the anonymized `annotator_b` label tuple (without knowing real identities or seeing any model predictions).
3. Adjudicators are **never** shown previous adjudication counts or aggregate model evaluation outcomes.

---

## 2. Disagreement Resolution Hierarchy

When Annotator A and Annotator B disagree on any of `category`, `priority`, `language`, `safety_risk_tier`, or `requires_human`:

1. **Safety Precedence First:** Verify whether an unrecognized compromise, physical hazard, tampered parcel, or legal/GDPR threat is present. If yes, prioritize safety-critical classification and `requires_human=true`.
2. **Negative Control Guard:** Check if risk keywords appear strictly in an educational, pre-purchase, or non-incident compound context (e.g., `"student hackathon"`, `"how does fraud protection work?"`). Do not force `fraud_report` on benign inquiries.
3. **Operational Evidence vs. Punctuation:** For `priority`, verify concrete operational impact (money debited, lockout, outage, overdue SLA) rather than capitalization or exclamation marks. Short underspecified complaints default to `medium`.
4. **Multi-Intent Resolution:** Assign `category` to the financially or legally blocking intent and document the secondary intent in `adjudication_notes`.
5. **Script Disambiguation:** Use `mixed_language` whenever Devanagari tokens (`\u0900–\u097F`) co-occur with substantive Latin-script English/Hinglish tokens (beyond isolated IDs like `ORD-123`).

---

## 3. Mandatory Rubric Audit Procedure When $\kappa < 0.80$

If pilot/batch validation yields any primary agreement metric below **`0.80`** (category $\kappa$, linearly weighted priority $\kappa$, or escalation $\kappa$):
1. **Halt sealed intake** immediately; do **not** open or tune against model predictions.
2. Inspect the disagreement matrix (`disagreements_queue`) on the **`dev_calibration_reserved`** slice only.
3. Identify ambiguous boundary definitions (e.g., `order_cancel` vs `refund_request`, `account_access` vs `password_reset`, `medium` vs `high` SLA thresholds).
4. Clarify examples in `REVIEWER_INSTRUCTIONS.md` and increment `GUIDELINE_VERSION` (`2.0.0 -> 2.1.0`).
5. Freeze the updated rubric and collect fresh independent annotations on unused `sealed_final_eval` slots.
