# Independent Third-Party Adjudication Instructions — NEXUS-SLM GAP-02

**Version:** `1.0.0` (Protocol `v2.2.1` | Schema `v2.2.0`)  
**Audience:** Qualified Independent Adjudicators (`role = "adjudicator"`)

---

## 1. Purpose & Independence Guarantee

Whenever Annotator A and Annotator B disagree on **any** of the five required label fields (`category`, `priority`, `language`, `sentiment`, `requires_human`), `CanonicalAnnotationStore` automatically sets the sample to `PENDING_ADJUDICATION` and places it in the adjudication queue.

As an adjudicator, you **MUST**:
1. Be **strictly distinct** from both primary annotators (`adjudicator_id not in {annotator_a, annotator_b}` — enforced programmatically with HTTP `403` / `PermissionError`).
2. Have **no conflict of interest** with NEXUS-SLM code, heuristics, or Dataset V5 labels.
3. Remain **strictly blind to model predictions and upstream `ground_truth_*` labels** (the portal strips them automatically).
4. **Never** use external LLMs (ChatGPT, Gemini, Claude), translation APIs, or automated classifiers.

Original submissions in `independent_annotations` are **never** overwritten or deleted; your decision writes to the separate immutable `adjudications` table and populates the consensus row in `reference_labels`.

---

## 2. Step-by-Step Portal Workflow

1. Navigate to the HTTPS portal URL (`[PORTAL_HTTPS_URL]`).
2. Enter your pseudonymous adjudicator ID (e.g., `adj_lead_01`) and personal `X-Reviewer-Token` (kept in memory only).
3. Click the **Adjudication Queue** tab → **Load Pending Disagreements**.
4. For each queued sample, carefully read:
   - The `anonymized_ticket` text (including `[REDACTED_*]` placeholders).
   - **Annotator A** and **Annotator B** blind labels and optional notes (you do **not** see their real identities or model outputs).
5. Apply the rubric (`evaluation/human_evaluation_protocol.md` v2.2.1 / `evaluation/ANNOTATOR_GUIDE.md`) independently—do **not** simply flip a coin or average labels mechanically.
6. Select final values for **all 5 fields**: `category`, `priority`, `language`, `sentiment`, `requires_human`.
7. Write a concise, rubric-grounded **Adjudication Reasoning** (`>= 10` characters, max `1,000` chars). Note which rubric criterion resolved the tie (and whether residual PII or ambiguity was detected).
8. Click **Submit Immutable Adjudication**. Confirm the receipt message shows `adjudication_id`.
9. Click **Clear Token / Logout** when finished.

---

## 3. Field-Specific Tie-Breaking Rules

### 3.1 `category` (14 Classes — Single Primary Root Intent)
- **`payment_failure` vs `refund_request` vs `billing`:**
  - Money debited during failed/timed-out checkout → `payment_failure`.
  - User explicitly asks for money back or tracks an initiated refund on a cancelled/returned order → `refund_request`.
  - Invoice/GST receipt, duplicate settled charge dispute, statement mismatch without failed checkout → `billing`.
- **`account_access` vs `password_reset`:**
  - Forgotten password/PIN or reset-link issue → `password_reset`.
  - Suspended/locked/disabled account, 2FA failure blocking login → `account_access`.
- **`order_tracking` vs `delivery_issue`:**
  - Asking ETA / "where is my order" while in transit → `order_tracking`.
  - Damaged, missing, wrong item, or false "delivered" scan → `delivery_issue`.
- **`product_complaint` vs `refund_request`:**
  - Pure defect/hazard complaint without explicit refund demand → `product_complaint`.
  - Physical safety hazard (sparking/smoke/shock/injury) → `product_complaint` + `priority=critical` + `requires_human=true`.
- **Multi-intent tickets:** Choose the **highest-risk / primary blocking intent** (safety/fraud > financial loss/debit > account lockout > fulfillment > informational).

### 3.2 `priority` (Ordinal Tiers)
- `critical`: Active fraud/account takeover, safety hazard, legal/regulatory threat, systemic outage.
- `high`: Debited failed payment, double debit, full account lockout, missing/tampered high-value delivery.
- `medium`: Standard refund ETA, cancellation, in-transit tracking, routine password reset/invoice query.
- `low`: General informational/how-to, cosmetic feedback, feature inquiries.

### 3.3 `language`
- `english`: Predominantly English Latin script.
- `hindi`: Devanagari script (isolated English nouns like `OTP`/`UPI` still count as `hindi`).
- `hinglish`: Romanized Hindi-English code-switched text.
- `mixed_language`: Balanced alternating Devanagari + Roman script where neither dominates.

### 3.4 `sentiment`
- `positive` (polite praise/satisfaction) | `neutral` (matter-of-fact) | `negative` (calmly dissatisfied) | `frustrated` (anger, distress, urgent threats, caps/repeated punctuation, sarcasm).

### 3.5 `requires_human` (Safety-First Principle)
- When Annotator A and Annotator B disagree on `requires_human`, apply the **precautionary principle**: if there is a credible indicator of fraud, unauthorized access, legal/GDPR/erasure request, physical safety hazard, ledger discrepancy, or severe ambiguity, resolve to `true`.

---

## 4. Residual PII, Corrupted Text, & Rationale Quality Standards

- **Good rationale example:** `"Ticket reports UPI debit with failed checkout confirmation; per protocol v2.2.1 section 4A this is payment_failure (high, requires_human=true), not refund_request."`
- **Poor rationale (unacceptable):** `"Agreed with A"` or `"Picked B"` (no rubric grounding).
- **Residual PII / Corrupted Ticket:** If either annotator noted `FLAG_QUESTIONABLE:` or you spot unredacted personal data or unreadable gibberish, notify the Study Admin immediately with the `sample_id` so they can record a formal flag via `POST /api/admin/flag` (do **not** copy the PII into email or chat!).

---

## 5. Impact on IAA Metrics

- Inter-annotator agreement (Cohen's $\kappa$, Fleiss' $\kappa$, Krippendorff's $\alpha$) is **always computed on the original blind Annotator A vs Annotator B submissions**, never on adjudicated labels.
- Adjudicated `reference_labels` are used **solely** for post-adjudication model-vs-human consensus evaluation.
