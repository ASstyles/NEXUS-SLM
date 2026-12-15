# NEXUS-SLM GAP-02 Sample Selection & Provenance Audit Report

**Protocol Version:** `v2.2.1` (`FROZEN_FOR_COLLECTION`)  
**Frozen CSV Path:** [`evaluation/annotation_dataset_template.csv`](file:///c:/Users/avira/Desktop/NEXUS-SLM/evaluation/annotation_dataset_template.csv)  
**CSV SHA-256:** `7eecf260d4c758e6c359a5bed0c1d7ab4ed753307cfcf36257e42fb498bdd0bc`  
**Machine-Readable Manifest:** [`evidence/human_evaluation/gap02/sample_selection_manifest.json`](file:///c:/Users/avira/Desktop/NEXUS-SLM/evidence/human_evaluation/gap02/sample_selection_manifest.json)

---

## 1. Cohort Stratification & Uniqueness Verification

| Check | Result | Verification Evidence |
|---|---|---|
| Total candidate tickets | `300 / 300` | Verified across CSV & JSON manifest |
| Unique `sample_id` values | `300 / 300` | Zero duplicate IDs |
| Unique `anonymized_ticket` texts | `300 / 300` | Zero duplicate texts |
| Language / cohort balance | `100` English / `100` Hindi / `100` Hinglish | Zero cohort vs `ground_truth_language` mismatches |
| Category coverage | All `14` schema categories represented (`13`–`27` items/class) | Stratified round-robin sampling (`seed=42`) |

### Held-Out V5 Split Distribution

| V5 Source Split | Sample Count |
|---|---|
| `multilingual_test` (`data/v5/multilingual/test.jsonl`) | `125` |
| `challenge_v5` (`data/v5/challenge/enriched_safety_challenge_v5.jsonl`) | `77` |
| `natural_test` (`data/v5/natural/test.jsonl`) | `70` |
| `natural_unseen_org` (`data/v5/natural/test_unseen_org.jsonl`) | `23` |
| `natural_future_time` (`data/v5/natural/test_future_time.jsonl`) | `5` |

### Upstream Provenance Distribution (`300 / 300` Matched to V5)

- `curated_multilingual_stress_v5`: `83`
- `curated_enriched_challenge_v5`: `77`
- `real_public_support_tweets`: `37`
- `real_public_polyai_banking77`: `35`
- `real_public_support_tweets_indic`: `30`
- `real_public_cfpb_complaints`: `20`
- `real_public_ai4bharat_indicsentiment_hi`: `7`
- `real_public_flipkart_complaints`: `6`
- `real_public_flipkart_hinglish`: `5`

---

## 2. PII Redaction Audit & Pre-Collection Remediation

Re-running the Phase 4 upgraded `PrivacyRedactor.redact_sensitive_data()` across the earlier `v2.2.0` template detected `3` residual pattern matches that predated stricter `NAME_REGEX` and `ADDRESS_REGEX` rules:

1. `v5_nat_twcs_643347`: `name` match (`1` span redacted to `[REDACTED_NAME]`).
2. `v5_nat_twcs_226728`: `address` match (`1` span redacted to `[REDACTED_ADDRESS]`).
3. `v5_ml_twcs_842818`: `address` match (`1` span redacted to `[REDACTED_ADDRESS]`).

After re-scrubbing in `v2.2.1`, re-evaluating `PrivacyRedactor.redact_sensitive_data()` across all `300` frozen rows produces **`0` residual PII triggers** (`verified` in `tests/test_gap02_human_evaluation.py`).

---

## 3. Data Leakage & Cross-Split `group_id` Audit

| Non-Held-Out Split | Sample ID Overlap | Exact Text Overlap | `group_id` Overlap | Finding |
|---|---|---|---|---|
| `natural/train.jsonl` (`1,624` rows) | `0` | `0` | `0` | Clean |
| `multilingual/train.jsonl` (`277` rows) | `0` | `0` | `0` | Clean |
| `multilingual/val.jsonl` (`64` rows) | `0` | `0` | `0` | Clean |
| `multilingual/cal.jsonl` (`46` rows) | `0` | `0` | `0` | Clean |
| `natural/val.jsonl` (`290` rows) | `0` | `0` | `1` (`fk_a5ce95f7`) | Distinct Flipkart product review (`v5_nat_fk_07510` negative vs `v5_ml_fk_hg_10670` Hinglish positive); zero text leakage |
| `natural/cal.jsonl` (`232` rows) | `0` | `0` | `1` (`fk_a3a7c8a7`) | Distinct Flipkart product review (`v5_nat_fk_01029` negative vs `v5_ml_fk_hg_03720` Hinglish positive); zero text leakage |

---

## 4. Pre-Registered Model Freeze Alignment

The earlier `v2.2.0` CSV template held `dual_stream_gated_muril` predictions. Following GAP-01 (`20/20` 5-seed transformer completion), `v2.2.1` freezes **`hing_roberta_cls` (`seed=42`)** predictions in `nexus_slm_pred_*` as the pre-registered primary candidate and archives all four finalists' seed=42 held-out predictions (`hing_roberta_cls`, `muril_cls`, `dual_stream_gated_muril`, `dual_stream_concat_muril`) offline in [`evidence/human_evaluation/gap02/frozen_model_predictions.json`](file:///c:/Users/avira/Desktop/NEXUS-SLM/evidence/human_evaluation/gap02/frozen_model_predictions.json). All model prediction columns remain strictly stripped from blind annotator API responses and queues.
