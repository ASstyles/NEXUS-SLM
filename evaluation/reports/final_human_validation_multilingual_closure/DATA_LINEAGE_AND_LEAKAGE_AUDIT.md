# Data Lineage & Leakage Audit Report

**Date (UTC):** `2026-12-18`  
**Audit Script:** `scripts/analysis/audit_baseline_and_leakage.py`  
**Audit Output:** `experiments/artifacts/research_v5/closure_audit/lineage_and_error_audit.json`

---

## 1. Split Composition & Provenance Inventory

| Split | Rows | Languages (`EN / HI / HG`) | Word Len (P50 / P95 / Max) | Within-Split Duplicates |
|---|---:|---|---:|---:|
| `nat_train` (`data/v5/natural/train.jsonl`) | `1,624` | `1,624 / 0 / 0` | `11 / 25 / 80` | `0` |
| `nat_val` (`data/v5/natural/val.jsonl`) | `290` | `290 / 0 / 0` | `11 / 26 / 87` | `0` |
| `nat_cal` (`data/v5/natural/cal.jsonl`) | `232` | `232 / 0 / 0` | `11 / 24 / 58` | `0` |
| `nat_test` (`data/v5/natural/test.jsonl`) | `750` | `750 / 0 / 0` | `11 / 27 / 80` | `0` |
| `nat_unseen_org` (`data/v5/natural/test_unseen_org.jsonl`) | `270` | `270 / 0 / 0` | `14 / 30 / 81` | `0` |
| `nat_future_time` (`data/v5/natural/test_future_time.jsonl`) | `197` | `197 / 0 / 0` | `14 / 29 / 64` | `0` |
| `ml_train` (`data/v5/multilingual/train.jsonl`) | `277` | `27 / 132 / 118` | `— / 47 / 60` | `0` |
| `ml_val` (`data/v5/multilingual/val.jsonl`) | `64` | `3 / 30 / 31` | `— / 44 / 50` | `0` |
| `ml_cal` (`data/v5/multilingual/cal.jsonl`) | `46` | `—` | `—` | `0` |
| `ml_test` (`data/v5/multilingual/test.jsonl`) | `190` | `20 / 93 / 77` | `— / 46 / 58` | `0` |
| `v5_challenge` (`data/v5/challenge/enriched_safety_challenge_v5.jsonl`) | `204` | `—` | `—` | `0` |
| `hr70_challenge` (`data/evaluation/high_risk_challenge_set.jsonl`) | `70` | `—` | `—` | `0` |

### Multilingual Split Provenance Breakdown (`ml_train` vs `ml_val` vs `ml_test`)

| Provenance Source | `ml_train` (`277`) | `ml_val` (`64`) | `ml_test` (`190`) |
|---|---:|---:|---:|
| `curated_multilingual_stress_v5` (HI/HG/EN) | `145` (`75 HI / 48 HG / 22 EN`) | `33` (`17 HI / 14 HG / 2 EN`) | `117` (`52 HI / 47 HG / 18 EN`) |
| `real_public_support_tweets_indic` (HI/HG) | `80` (`34 HI / 46 HG`) | `22` (`11 HI / 11 HG`) | `42` (`20 HI / 22 HG`) |
| `real_public_flipkart_hinglish` (HG) | `24` (`24 HG`) | `6` (`6 HG`) | `8` (`8 HG`) |
| `real_public_ai4bharat_indicsentiment_hi` (HI) | `23` (`23 HI`) | `2` (`2 HI`) | `21` (`21 HI`) |
| `real_public_polyai_banking77` (EN) | `5` (`5 EN`) | `1` (`1 EN`) | `2` (`2 EN`) |

---

## 2. Leakage Audit Results (All `train`/`val`/`cal` vs All `test`/Challenge Splits)

1. **ID Overlap (`train`/`val`/`cal` vs `test`/`unseen_org`/`future_time`/`ml_test`/`v5_challenge`/`hr70_challenge`):** **`0`** across all 36 split pairs.
2. **Exact Text Overlap:** **`0`** across all 36 split pairs.
3. **Normalized Text Overlap (lowercased, punctuation-stripped, Unicode Devanagari preserved):** **`0`** across all 36 split pairs.
4. **Within-Split Normalized Duplicates:** **`0`** across all 12 splits.
5. **Near-Duplicate Check (4-gram Jaccard `>= 0.80` between `nat_train + ml_train` and `ml_test` / `hr70_challenge`):** **`0`** pairs detected.
6. **Hard-Example Mining & Challenge Isolation:** No locked test example (`v5_multilingual_test`, `v5_natural_test`, `v5_unseen_org`, `v5_future_time`) and no challenge sample (`hr70_challenge`, `v5_challenge`) was ever used in training, DAPT MLM, or validation-based augmentation.
7. **Tokenization & Truncation:** Maximum word length across `ml_train` (`60` words), `ml_val` (`50` words), and `ml_test` (`58` words) fits comfortably within `max_len=160` subword tokens for `hing_roberta` (`< 1%` truncation risk).
8. **AI Evaluation Dataset (`clean_full_v1`) Licence Compliance:** `clean_full_v1/pilot_dataset.csv` replaced `105` licence-restricted rows (`v5_ml_fk_hg_*`) prior to Kaggle AI-judge transmission (`98` `PolyAI/banking77` CC-BY-4.0 + `202` Apache-2.0 repository-authored samples), while keeping `evaluation/annotation_dataset_template.csv` untouched (`195` shared IDs).
