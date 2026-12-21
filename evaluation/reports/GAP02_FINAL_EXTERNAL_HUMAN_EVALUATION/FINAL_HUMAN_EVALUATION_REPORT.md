# NEXUS-SLM GAP-02 Final External Human Evaluation Report

**Generated (UTC):** `2026-12-21T15:43:15.987312+00:00`  
**Lifecycle Status:** `BLOCKED_EXTERNAL_DEPENDENCY`  
**GAP-02 Status:** `NOT_COMPLETED`  
**Individual Human Submissions:** `0 / 600`  
**Complete Paired Samples:** `0 / 300`  
**Final Human Reference Labels:** `0 / 300`  
**Manifest Checksum Match:** `True`  
**Audit Chain Valid:** `True` (`1` entries)

---

## Acceptance Gate Checklist

- [ ] `roster_6_primary_1_adjudicator`: `False`
- [ ] `paired_300`: `False`
- [ ] `individual_600`: `False`
- [x] `zero_pending_adjudications`: `True`
- [x] `zero_provenance_errors`: `True`
- [x] `audit_chain_valid`: `True`
- [ ] `kappa_ge_080`: `False`

---

# NEXUS-SLM Independent Human Evaluation Report

**Infrastructure & Collection Status:** `IMPLEMENTED — AWAITING INDEPENDENT EXTERNAL ANNOTATORS`  
**Evaluation Status:** `PENDING — INDEPENDENT HUMAN ANNOTATION REQUIRED`  
**Pre-Registered Primary Model:** `hing_roberta_cls` (`seed=42`)  
**Report Generated (UTC):** `2026-12-21T15:43:16.036439+00:00`  
**Dataset Template / Source:** `C:/Users/avira/Desktop/NEXUS-SLM/evaluation/annotation_dataset_template.csv`  
**Completed Independent Paired Annotations:** `0 / 300`

> **Strict Integrity Policy:** Synthetic or model-generated annotations are never substituted for human judgments. This report automatically stays in `PENDING — INDEPENDENT HUMAN ANNOTATION REQUIRED` until 300 genuine dual-blind human annotations pass provenance and adjudication verification.

---

## 1. Lifecycle Milestones & Collection Progress

| Stage / Counter | Status / Completed? | Count / Evidence State |
|---|---|---|
| 1. Annotation infrastructure implementation | `YES` | Canonical SQLite+CSV store (`v2.2.0`), 300-row anonymized V5 cohort, blind FastAPI portal, IAA suite |
| 2. Annotation assignments created | `NO` | `0` assignment slots (`0` distinct samples assigned, `0` accepted) |
| 3. First independent annotations completed | `NO` | `0 / 300` samples with >= 1 blind annotation (`0` started) |
| 4. Paired independent annotations completed | `NO` | `0 / 300` paired dual-blind annotations |
| 5. Adjudications completed | `NO` | `0` adjudicated, `0` unanimous, `0` pending |
| 6. Final human evaluation verified | `NO` | `0 / 300` finalized & Kappa-verified (`PENDING — INDEPENDENT HUMAN ANNOTATION REQUIRED`) |

---

## 2. Dataset Composition (300 Anonymized Evaluation Candidates)

- **Template slots prepared:** `300` (PII-redacted via `PrivacyRedactor` across held-out V5 splits)
- **Target stratification:** `100` English, `100` Hindi, `100` Hinglish
- **Prediction blindness:** Offline `hing_roberta_cls` (`seed=42`) predictions (`nexus_slm_pred_*`, pre-registered primary candidate; secondary finalists archived in `evidence/human_evaluation/gap02/frozen_model_predictions.json`) are stored strictly for post-adjudication comparison and stripped from blind annotator packets by `evaluation/annotation_dashboard.py` & `evaluation/canonical_store.py`.
- **Sentiment disclosure:** NEXUS-SLM models do not currently include a trained sentiment head; human sentiment labels establish benchmark ground truth alongside category, priority, language, and requires_human.

---

## 3. Inter-Annotator Agreement (IAA) Statistics

| Target Field | Observed Agreement | Cohen's Kappa | Fleiss' Kappa | Krippendorff's Alpha |
|---|---|---|---|---|
| `category` (nominal, 14 classes) | PENDING (0 / 300 paired) | PENDING (0 / 300 paired) | PENDING (0 / 300 paired) | PENDING (0 / 300 paired) |
| `priority` (ordinal linear weighted) | PENDING (0 / 300 paired) | PENDING (0 / 300 paired) | PENDING (0 / 300 paired) | PENDING (0 / 300 paired) |
| `priority` (ordinal quadratic weighted) | N/A | PENDING (0 / 300 paired) | N/A | N/A |
| `language` (nominal, 4 classes) | PENDING (0 / 300 paired) | PENDING (0 / 300 paired) | PENDING (0 / 300 paired) | PENDING (0 / 300 paired) |
| `sentiment` (4 classes, ground-truth benchmark) | PENDING (0 / 300 paired) | PENDING (0 / 300 paired) | PENDING (0 / 300 paired) | PENDING (0 / 300 paired) |
| `requires_human` (binary escalation) | PENDING (0 / 300 paired) | PENDING (0 / 300 paired) | PENDING (0 / 300 paired) | PENDING (0 / 300 paired) |

- **Pairwise Disagreement Count:** `0` (pending adjudication: `0`)
- **Provenance Validation Errors:** `0`

---

## 4. Model vs. Independent Human Consensus (Post-Adjudication Only)

### Per-Language / Per-Cohort IAA Breakdown

| Cohort | Paired Count | Category Kappa (unweighted) | Priority Kappa (linear) | Category Alpha |
|---|---|---|---|---|
| `english` | `0 / 100` | PENDING (0/100) | PENDING (0/100) | PENDING (0/100) |
| `hindi` | `0 / 100` | PENDING (0/100) | PENDING (0/100) | PENDING (0/100) |
| `hinglish` | `0 / 100` | PENDING (0/100) | PENDING (0/100) | PENDING (0/100) |

- **Status:** `PENDING` — zero finalized/adjudicated human annotations collected; model predictions remain unrevealed in blind collection.

---

## 5. External Handoff Steps to Finalize Human Evaluation

1. Launch blind portal (production auth mode): `python evaluation/annotation_dashboard.py --csv evaluation/annotation_dataset_template.csv --port 8510 --require-auth`
2. Assign 2+ independent bilingual annotators (`english`, `hindi`, `hinglish`) distinct pseudonymous IDs (`ann_01`, `ann_02`, ...) and label all 300 rows without revealing model outputs.
3. Route any flagged disagreements to an independent third-party adjudicator via the adjudication queue.
4. Re-run `python evaluation/inter_annotator_agreement.py --csv evaluation/annotation_dataset_template.csv --output-json evaluation/iaa_summary.json --output-md evaluation/human_evaluation_report.md` to verify Cohen's $\kappa \ge 0.80$ and update this report automatically.

