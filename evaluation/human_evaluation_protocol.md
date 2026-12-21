# NEXUS-SLM Independent Human Evaluation Protocol (N = 300)

**Protocol Status:** `BLOCKED_EXTERNAL_ANNOTATORS — READY FOR COLLECTION (0 / 300)`  
**Methodology Status:** `FROZEN_FOR_COLLECTION (v2.2.1)`  
**Infrastructure Version:** `human_eval_v2.2` (`evaluation/annotation_schema.json`, `evaluation/canonical_store.py`)  
**Pre-Registered Primary Model:** `hing_roberta_cls` (`seed=42`, selected following GAP-01 20/20 5-seed validation; secondary comparisons archived offline)  
**Current Verified Paired Human Annotations:** `0 / 300` (`0 / 600` individual dual-blind annotations)

---

## 1. Purpose and Credibility Requirement

Automated held-out benchmarks (`V5`, `1,217` held-out samples across natural, unseen-organization, and future-time splits plus `190` multilingual stress samples and `225` safety challenge samples) verify generalization on deterministically mapped public support datasets, but do **not** establish independent human agreement under real annotator judgment.

This protocol defines a reproducible, strictly blind, dual-annotator human evaluation over **300 anonymized support tickets** (`100` English, `100` Hindi, `100` Hinglish) designed to measure:

1. Inter-annotator agreement (IAA) among independent human reviewers.
2. Agreement between consensus human labels and `NEXUS-SLM` predictions (post-adjudication unblinding only).
3. Ground-truth sentiment distribution alongside the four core triage heads (`category`, `priority`, `language`, `requires_human`).

> **Scope Disclosure on Sentiment:** The current `NEXUS-SLM` fine-tuned architecture (`DualStreamMultilingualClassifier` and causal LoRA baselines) trains four classification heads: `category`, `priority`, `language`, and `requires_human`. It does **not** have a trained `sentiment` prediction head (`nexus_slm_prediction.sentiment` is explicitly recorded as `NOT_SUPPORTED_IN_MODEL_V5`). Human evaluation captures `sentiment` (`positive`, `neutral`, `negative`, `frustrated`) both to establish a benchmark ground truth for future multi-task releases and to audit whether customer frustration affects `requires_human` escalation consistency.

---

## 2. Explicit Lifecycle Status Tracking

No script, dashboard, or report may automatically promote an incomplete evaluation to verified. Status must explicitly track all lifecycle stages and counters separately without substituting empty templates for real human annotations:

| Stage | Completion Condition | Current Status |
|---|---|---|
| 1. **Annotation infrastructure** | Versioned schema (`v2.2.0`), canonical SQLite+CSV store, 300-row anonymized cohort, blind portal, IAA & export suite pass automated tests | `IMPLEMENTED` / `TESTED` |
| 2. **Annotation assignments created** | Assignment slots (`annotator_a`, `annotator_b`) created in canonical store for distinct pseudonymous reviewers | `0` assignments (`0 / 300` samples assigned) |
| 3. **First independent annotations completed** | `>= 1` independent blind submission recorded | `0 / 300` |
| 4. **Paired annotations completed** | `300 / 300` unique samples have two independent blind annotations (`annotator_a != annotator_b`; 600 individual submissions) | `0 / 300` |
| 5. **Adjudications completed** | Every disagreement between Annotator A and Annotator B resolved non-destructively by an independent third-party adjudicator (`adjudicator_id not in {annotator_a, annotator_b}`) | `0` adjudicated (`0` unresolved / `0` paired) |
| 6. **Final evaluation verified** | Stages 1–5 complete, provenance validated, IAA (`category` & linear-weighted `priority` Cohen's $\kappa \ge 0.80$) verified on $\ge 300$ samples | `NOT_STARTED` (`IMPLEMENTED — AWAITING INDEPENDENT EXTERNAL ANNOTATORS`) |

## 2A. Canonical Subsystem Consolidation & Freeze Notice

Before Phase 3 consolidation, two disconnected annotation paths existed: the FastAPI `reviewer_portal` (`api/reviewer_portal.py`, `nexus/human_eval_portal.py` backed by `data/human_eval_v2/`) and the standalone CSV `annotation_dashboard` (`evaluation/annotation_dashboard.py` backed only by flat CSV). Under schema `v2.2.0`:

- `evaluation/canonical_store.py` (`CanonicalAnnotationStore`) is the single canonical backend for the 300-sample paired evaluation campaign, combining SQLite relational constraints (`UNIQUE` on `(sample_id, slot)` and `(sample_id, annotator_pseudonymous_id)`), immutable `independent_annotations`, non-destructive `adjudications` and `reference_labels` tables, hash-chained `audit_log`, save-and-resume drafts, and atomic synchronization back to `evaluation/annotation_dataset_template.csv`.
- `api/reviewer_portal.py` exposes `GET /human-eval/v2/canonical/status` so operators can inspect unified progress across both portals.
- **Methodology Freeze:** Label definitions, sampling cohort (`evaluation/annotation_dataset_template.csv`), schema (`v2.2.0`), and statistical formulas below are frozen prior to external annotator onboarding.

---

## 3. Sample Cohort & PII Anonymization

The evaluation set (`evaluation/annotation_dataset_template.csv`) is deterministically constructed (`seed=42`) from held-out V5 splits (`data/v5/natural/test.jsonl`, `data/v5/natural/test_unseen_org.jsonl`, `data/v5/natural/test_future_time.jsonl`, `data/v5/multilingual/test.jsonl`) and scrubbed through `PrivacyRedactor` (`src/pilot/privacy_redactor.py`):

- **English cohort:** `100` anonymized tickets (`hindi = 100`, `hinglish = 100`, total `300`).
- **PII Removal (Phase 4 PrivacyRedactor Verified):** Emails, payment cards, UPI VPAs, phone numbers, names, and street/account tokens are redacted (`[REDACTED_*]`) before entry into the template CSV or blind dashboard (`0 / 300` remaining `PrivacyRedactor` triggers after v2.2.1 pre-collection re-scrub; template SHA-256 recorded in `evidence/human_evaluation/gap02/sample_selection_manifest.json`).
- **No Train/Val Contamination:** Zero samples come from `train`, `val`, or `cal` splits (zero shared IDs, zero text overlap, and zero `train` `group_id` overlap across V5 splits; two upstream Flipkart `group_id` tags present in `natural/val` and `natural/cal` were audited and verified to belong to non-overlapping reviews).
- **Blind Isolation:** `nexus_slm_pred_*` (populated strictly for offline post-adjudication evaluation of pre-registered primary candidate `hing_roberta_cls` `seed=42`; secondary finalists `muril_cls`, `dual_stream_gated_muril`, `dual_stream_concat_muril` archived separately in `evidence/human_evaluation/gap02/frozen_model_predictions.json`) and `ground_truth_*` fields stored in the sealed CSV template are **strictly stripped** by `evaluation/annotation_dashboard.py` and `evaluation/canonical_store.py` when serving blind annotation packets.
- **Balanced Dual-Blind Cohort Assignment:** `CanonicalAnnotationStore.assign_balanced_cohort()` randomizes sample assignment order (seed `42`), pairs qualified reviewers matching the sample's `cohort` (`english`, `hindi`, `hinglish`), prevents self-pairing (`annotator_a != annotator_b`), balances workload across qualified annotators, and supports explicit acceptance (`POST /api/assignments/accept`).

---

## 4. Annotation Taxonomy & Guidelines

### A. Category (14 Mutually Exclusive Classes)
| Label | Inclusion Criteria & Boundary Guidance |
|---|---|
| `payment_failure` | Debited but unconfirmed order, failed card/UPI/netbanking transaction, payment timeout |
| `refund_request` | Explicit money-back request, delayed refund tracking, return refund inquiry |
| `account_access` | Locked/suspended/disabled account, login block unrelated to simple forgotten password |
| `password_reset` | Forgotten password/PIN, OTP reset link failure, 2FA reset assistance |
| `order_cancel` | Request to cancel an active or pending order before/during fulfillment |
| `order_tracking` | "Where is my order" (WISMO), shipment status, carrier ETA lookup |
| `subscription` | Plan upgrades/downgrades, auto-renewal management, membership perks/cancellation |
| `billing` | Double charge dispute, invoice/GST receipt errors, statement overcharge (distinct from payment failure at checkout) |
| `technical_issue` | App crash, white screen, API HTTP 500, broken export/checkout button |
| `fraud_report` | Unauthorized transaction, compromised account takeover, phishing/scam report |
| `delivery_issue` | Damaged package, missing items, marked delivered but not received, wrong item delivered |
| `account_closure` | Permanent account deletion, KYC/PII erasure request |
| `product_complaint` | Defect, poor build quality, performance failure of received goods (no refund explicitly demanded OR pure quality complaint) |
| `general_query` | Policy/feature questions, generic feedback/praise, pre-sales inquiries |

### B. Priority (4 Ordinal Tiers)
- **`critical`**: Active fraud/account takeover, safety hazard, complete production service outage, legal threat, or urgent financial freeze.
- **`high`**: Failed payment with money debited, locked out of account, missing/damaged high-value delivery, blocking defect.
- **`medium`**: Standard refund tracking, order cancellation, delivery ETA inquiry, billing invoice question, normal password reset.
- **`low`**: Informational questions, generic feedback, cosmetic UI bug, non-urgent feature requests.

### C. Language
- **`english`**: Predominantly English Latin text.
- **`hindi`**: Devanagari Hindi text (even with isolated technical English tokens like "API", "OTP", "500").
- **`hinglish`**: Romanized Hindi-English code-switched or South Asian colloquial English/Roman-Hindi text.
- **`mixed_language`**: Equal alternating Devanagari + Roman script code-switching when neither script dominates.

### D. Sentiment (Collected for Benchmark Grounding)
- **`positive`**: Praising, satisfied, appreciative, or polite informational tone without dissatisfaction.
- **`neutral`**: Matter-of-fact inquiry or request without strong positive/negative emotion.
- **`negative`**: Clearly dissatisfied, complaining, disappointed, or reporting a disruptive problem calmly.
- **`frustrated`**: High emotional distress, anger, caps/repeated exclamation, exclamation/crying/angry emojis, sarcasm, or urgency threats.

### E. `requires_human` (Boolean Escalation Flag)
Set `true` if **any** of the following hold:
1. Suspected fraud, unauthorized charge, phishing, or account takeover.
2. Safety, legal, harassment, regulatory/KYC erasure, or self-harm risk.
3. Payment money debited with system state out-of-sync (`payment_failure` / duplicate billing needing ledger override).
4. Conflicting multi-intent request or severe customer distress unlikely to resolve via self-service FAQ.

Set `false` for routine self-serviceable tracking, password reset guidance, standard policy questions, or straightforward cancellation/refund FAQ paths.

---

## 5. Blindness, Conflict-of-Interest, and Provenance Rules

1. **Zero Prediction Exposure:** Annotators never inspect `nexus_slm_pred_*` or `ground_truth_*` columns during labeling. The blind dashboard (`evaluation/annotation_dashboard.py`) physically omits those fields from blind queue API responses and CLI prompts.
2. **Dual Independent Annotators:** Every sample requires two distinct human annotators (`annotator_a` and `annotator_b`).
3. **Anti-Synthetic Guardrails:** Pseudonymous IDs containing model/automated identifiers (`qwen`, `smollm`, `gpt`, `llm`, `synthetic`, `heuristic`, `model_`) are programmatically rejected by `evaluation/inter_annotator_agreement.py` and `evaluation/annotation_schema.json`.
4. **Independent Third-Party Adjudication:** Whenever Annotator A and Annotator B disagree on any of `{category, priority, language, sentiment, requires_human}`, an adjudicator (`adjudicator_id not in {annotator_a, annotator_b}`) reviews both blind labels alongside the ticket text (still blind to NEXUS-SLM prediction) and records a documented consensus resolution.
5. **Re-opening/Rejection:** Illegible or corrupted tickets may be marked `REJECTED` with rationale, excluded from IAA numerator and tracked transparently.

---

## 6. Statistical Agreement & Model Evaluation (`evaluation/inter_annotator_agreement.py`)

When genuine annotations are collected, run:

```bash
python -m evaluation.inter_annotator_agreement --csv evaluation/annotation_dataset_template.csv --output-json evaluation/iaa_summary.json --output-md evaluation/human_evaluation_report.md
```

The script calculates:
- **Cohen's Kappa ($\kappa$):** Unweighted for nominal fields (`category`, `language`, `sentiment`, `requires_human`); **linear-weighted** and **quadratic-weighted** $\kappa$ for ordinal `priority`.
- **Fleiss' Kappa ($\kappa_F$):** General multi-rater agreement coefficient for $\ge 2$ raters per item.
- **Krippendorff's Alpha ($\alpha$):** Nominal & ordinal reliability coefficient tolerant of missing ratings / unbalanced rater assignments.
- **Observed Agreement & Disagreement Breakdown:** Observed percentage agreement ($P_o$) and `per_label_disagreement_counts` across all five annotated fields, computed **both overall (`N <= 300`) and per language cohort** (`english`, `hindi`, `hinglish`), reporting exact sample denominators (`n_items`), asymptotic 95% confidence intervals, and skipping incomplete records without imputation.
- **Post-Adjudication Model Evaluation:** Computed strictly over finalized `reference_labels` (`completed_final`), reporting overall and **per-cohort** accuracy, macro precision/recall/F1, weighted F1, per-class metrics, confusion matrix, per-category agreement, and human-model disagreement counts for both the pre-registered primary candidate (`hing_roberta_cls` `seed=42`) and the three frozen secondary candidates (`muril_cls`, `dual_stream_gated_muril`, `dual_stream_concat_muril`). Model predictions are never treated as a second human rater in IAA.

Target acceptance threshold for sealing a final 300-sample release: `N >= 300` complete dual-annotated & adjudicated items AND Category $\kappa \ge 0.80$ AND Ordinal Linear Priority $\kappa \ge 0.80$.

---

## 7. Quickstart for Onboarding & Collection

Start the local blind annotation dashboard with RBAC token enforcement enabled:

```bash
python -m evaluation.annotation_dashboard --csv evaluation/annotation_dataset_template.csv --port 8510 --require-auth
```

Or inspect live canonical store counts via CLI without starting the HTTP server:

```bash
python -m evaluation.annotation_dashboard --csv evaluation/annotation_dataset_template.csv --cli-status
```

---

## 8. Exclusion Criteria, Privacy & Consent, and Known Limitations

- **Exclusion Criteria:**
  - Tickets containing corrupted encoding, empty/unreadable payloads, or post-redaction ambiguous fragments where intent cannot be inferred (`REJECTED` status) are excluded from the numerator and reported transparently.
  - Submissions using prohibited synthetic/model-derived reviewer IDs (`qwen`, `smollm`, `gpt`, `llm`, `synthetic`, `heuristic`, `model_`), missing timestamps, or duplicate annotator IDs across Slot A and Slot B fail provenance validation automatically.
  - Incomplete single-annotator items are excluded from pairwise IAA statistics and post-adjudication `model_vs_human` evaluation.
- **Privacy & Annotator Consent:**
  - Every candidate ticket is scrubbed through `PrivacyRedactor` prior to CSV/SQLite ingestion, stripping emails, phones, cards, UPI handles, Aadhaar/PAN, IFSC, passwords/OTPs, URLs, and tokens.
  - Reviewers must acknowledge data-handling & confidentiality consent (`consent_acknowledged=true`) during onboarding and operate strictly under pseudonymous IDs (`ann_01`, `ann_02`, ...); zero annotator personal identities are exported or reported.
- **Known Limitations:**
  - Ground-truth benchmark evaluation covers 300 stratified test tickets (`100` English, `100` Hindi, `100` Hinglish) and does not represent every rare sub-dialect across India.
  - `PrivacyRedactor` uses pattern-based redaction and may miss free-text personal names or unconventional formats; annotators must still report residual PII via `annotator_notes`.
  - Automated status remains `IMPLEMENTED — AWAITING INDEPENDENT EXTERNAL ANNOTATORS` (`0 / 300`) until independent bilingual human annotators and an adjudicator complete collection externally.
