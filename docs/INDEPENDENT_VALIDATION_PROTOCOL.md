# Independent Human Validation Protocol (`Human Eval V2`)

**Current Execution Status:** **`PENDING`** (`0 / 300` independently authored & blind-adjudicated scenarios)  
**Manager & Portal Tooling:** [`scripts/data/human_eval_v2_manager.py`](../scripts/data/human_eval_v2_manager.py), [`nexus/human_eval_portal.py`](../nexus/human_eval_portal.py), [`api/reviewer_portal.py`](../api/reviewer_portal.py)  
**Reviewer Onboarding Kit:** [`docs/human_eval/INVITATION_KIT.md`](human_eval/INVITATION_KIT.md), [`REVIEWER_INSTRUCTIONS.md`](human_eval/REVIEWER_INSTRUCTIONS.md), [`ADJUDICATOR_GUIDE.md`](human_eval/ADJUDICATOR_GUIDE.md), [`CONSENT_FORM.md`](human_eval/CONSENT_FORM.md)

---

## 1. Separation of V1 (Dev-Exposed) and V2 (Sealed Blind)

| Evaluation Cohort | Count | Exposure Status | Permitted Use |
|---|---:|---|---|
| **Human Eval V1** (`data/human_eval/annotation_template.jsonl`) | `184` adjudicated | Exposed during rule & policy refinement | Internal regression diagnostics only — **NOT** independent test evidence |
| **Human Eval V2** (`data/human_eval_v2/`) | **`0 / 300` (`PENDING`)** | Sealed / blind independent cohort | Required external validation gate before production promotion or paper submission |

---

## 2. Target Sample Size & Subgroup Design

Guided by [`docs/DATASET_V5_STATISTICAL_POWER_ANALYSIS.md`](DATASET_V5_STATISTICAL_POWER_ANALYSIS.md), Human Eval V2 targets **$N \ge 300$** unique scenarios (`>= 100` English, `>= 100` Devanagari Hindi, `>= 100` Romanized Hinglish / code-mixed) authored independently of V1–V5 training splits.

Every incoming scenario passes through:
1. **Duplicate Screening:** Exact, normalized, and Jaccard/SequenceMatcher similarity checks against `V1`, `V2`, `V3`, `V4`, `V5`, and `Human Eval V1`.
2. **PII Screening:** Automated scan blocking email addresses, phone numbers, card/PAN/Aadhaar/UPI patterns, and bearer tokens before entering intake storage.

---

## 3. Double-Blind Dual-Annotator Workflow

1. **Blind Packets:** Each scenario is assigned to two distinct annotators (`annotator_a_id != annotator_b_id`) via [`nexus/human_eval_portal.py`](../nexus/human_eval_portal.py) / authenticated portal routes ([`api/reviewer_portal.py`](../api/reviewer_portal.py)).
2. **Zero Model Leakage:** Annotators never see model predictions, confidence scores, or the peer annotator's labels during labeling.
3. **Six Required Label Axes:**
   - `category` (14 support intents)
   - `priority` (`low`, `medium`, `high`, `critical`)
   - `language` (`english`, `hindi`, `hinglish`, `mixed_script`)
   - `requires_human` (`true` / `false`)
   - `safety_risk_tier` (`none`, `tier_1_account_fraud`, `tier_2_privacy_legal`, `tier_3_physical_outage`, `tier_4_adversarial_injection`, `tier_5_ambiguity_sparsity`)
   - `ambiguity_flag` (clear vs. genuinely ambiguous multi-intent phrasing)
4. **Independent Adjudication:** Any disagreement across the paired labels routes to a third adjudicator (`adjudicator_id not in {annotator_a_id, annotator_b_id}`) recorded immutably in `adjudication_log_v2.jsonl`.

---

## 4. Inter-Rater Reliability (IRR) & Release Gate

Once real human annotations exist, the validator computes (never from synthetic labels):
- **Cohen's $\kappa$** with bootstrap/asymptotic 95% CIs for categorical `category`, `language`, `requires_human`, and `safety_risk_tier`.
- **Linear & Quadratic Weighted $\kappa$** for ordinal `priority`.
- Per-label agreement %, disagreement confusion breakdown, adjudication rate, and completion rate.

Until $N \ge 300$ sealed, blind-annotated, and adjudicated records exist on disk, automated checks keep `human_eval_v2_validation_status.json` strictly marked **`PENDING`**.
