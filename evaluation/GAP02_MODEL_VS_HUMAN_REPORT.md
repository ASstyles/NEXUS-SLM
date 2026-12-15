# NEXUS-SLM GAP-02 Pre-Registered Model vs. Human Consensus Report

**Post-Adjudication Evaluation Status:** `PENDING` (`evaluated_count = 0 / 300`)  
**Frozen Prediction Archive:** [`evidence/human_evaluation/gap02/frozen_model_predictions.json`](file:///c:/Users/avira/Desktop/NEXUS-SLM/evidence/human_evaluation/gap02/frozen_model_predictions.json)

---

## 1. Pre-Registered Model Freeze (GAP-01 `20/20` Verified Basis)

Following GAP-01 (`20/20` 5-seed transformer experiments verified), **`hing_roberta_cls` (`seed=42`)** is frozen as the primary candidate for post-adjudication human comparison, alongside the remaining three transformer finalists retained as secondary comparators:

| Role | Model Key | Seed | Encoder Repo & Pinned HF Revision | Checkpoint SHA-256 | 300-Sample Predictions Archived |
|---|---|---|---|---|---|
| `PRIMARY_PRE_REGISTERED` | `hing_roberta_cls` | `42` | `l3cube-pune/hing-roberta` (`f714c4bdce6b008a2fbb84193eee99e651c59e15`) | `3b594a0a6935b482f74600876f77ac535cfd02914c6e70360e876c35b122f4c1` | `300 / 300` |
| `SECONDARY_COMPARISON` | `muril_cls` | `42` | `google/muril-base-cased` (`afd9f36c7923d54e97903922ff1b260d091d202f`) | `ba01a48305f08a7e2b8d10afe0dcc5d02f3a85599c840f1bb988850c8b0061f6` | `300 / 300` |
| `SECONDARY_COMPARISON` | `dual_stream_gated_muril` | `42` | `google/muril-base-cased` (`afd9f36c7923d54e97903922ff1b260d091d202f`) | `40b5888cca5952f5d1b38cb3dfcc03d7c2486d6c7483a272857f52da4e0663fc` | `300 / 300` |
| `SECONDARY_COMPARISON` | `dual_stream_concat_muril` | `42` | `google/muril-base-cased` (`afd9f36c7923d54e97903922ff1b260d091d202f`) | `d865638f049155e683ce589bee892dc0fa674085585a9419124fae4fea66b3ac` | `300 / 300` |

> **Isolation Note:** Because `hing_roberta_cls` was selected after GAP-01, the v2.2.1 CSV template (`evaluation/annotation_dataset_template.csv`) updated offline `nexus_slm_pred_*` from `dual_stream_gated_muril` (`seed=42`) to `hing_roberta_cls` (`seed=42`). All predictions remain strictly hidden from annotators until all 300 paired annotations and adjudications close.

---

## 2. Current Model vs. Human Metrics

| Model | Evaluated Consensus Samples | Category Accuracy | Category Macro F1 | Priority Agreement | Escalation Agreement |
|---|---|---|---|---|---|
| `hing_roberta_cls` (`primary`) | `0 / 300` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| `muril_cls` (`secondary`) | `0 / 300` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| `dual_stream_gated_muril` (`secondary`) | `0 / 300` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| `dual_stream_concat_muril` (`secondary`) | `0 / 300` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |

- **Sentiment Disclosure:** NEXUS-SLM models V5 do not output a sentiment prediction head; human sentiment annotations establish standalone ground truth.
- **Automated Verification:** Per-cohort and multi-model post-adjudication evaluation over `frozen_model_predictions.json` was verified on synthetic adjudicated records in [`tests/test_gap02_human_evaluation.py`](file:///c:/Users/avira/Desktop/NEXUS-SLM/tests/test_gap02_human_evaluation.py).
