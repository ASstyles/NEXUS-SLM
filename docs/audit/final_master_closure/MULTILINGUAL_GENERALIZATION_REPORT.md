# Multilingual Generalization Report

**Base Commit:** `f8ec485` (`feat/nexus-slm-comprehensive-closure`)  
**Audit Date (UTC):** `2026-12-23`  
**Canonical Evidence:**
- [`evidence/multilingual_closure/deep_failure_analysis.json`](../../../evidence/multilingual_closure/deep_failure_analysis.json)
- [`evidence/multilingual_closure/classical_5seed_closure.json`](../../../evidence/multilingual_closure/classical_5seed_closure.json)
- [`evidence/multilingual_closure/gpu_smoke_test.json`](../../../evidence/multilingual_closure/gpu_smoke_test.json)
- [`evidence/multilingual_closure/hrc056_and_preprocessing_ablation.json`](../../../evidence/multilingual_closure/hrc056_and_preprocessing_ablation.json)
- [`evidence/multilingual_closure/model_and_perf_closure.json`](../../../evidence/multilingual_closure/model_and_perf_closure.json)

## 1. Root-Cause Proof: Data Scarcity, Not Tokenization

1. **Exact tokenizer audit (`refs/main`, offline):** `l3cube-pune/hing-roberta` (`f714c4bd...`) and `google/muril-base-cased` (`afd9f36c...`) both achieve **`0.0000` UNK rate** across all 190 `v5_multilingual_test` rows and all 6 `hr70` `native_hindi` rows (`hrc_056`: 19 / 18 tokens, 0 UNK).
2. **Statistical training-frequency correlation (`deep_failure_analysis.json`):**

| Model (Historical 5-Seed T4) | vs `ml_train` Freq (Spearman ρ / p) | vs Combined Train Freq (Log-Freq r / p) | vs Combined Train Freq (Spearman ρ / p) |
|---|---:|---:|---:|
| `baseline_hing_roberta_cls` | `0.5364` (`p=0.0480`) | `0.5290` (`p=0.0518`) | `0.5831` (`p=0.0286`) |
| `v1_arm4_ml5x_full_ft_ep8` | `0.3819` (`p=0.1778`) | **`0.6859` (`p=0.0068`)** | **`0.7745` (`p=0.0011`)** |
| `v2_arm4_hardmine_aug_dualstream` | `0.4305` (`p=0.1244`) | **`0.6961` (`p=0.0057`)** | **`0.6799` (`p=0.0075`)** |
| `v3_arm3_dapt_mlm_cw035` | `0.4702` (`p=0.0898`) | **`0.6602` (`p=0.0102`)** | **`0.7195` (`p=0.0037`)** |
| `classical_tfidf_word_char_lr_5x` | `0.1239` (`p=0.6730`) | `0.4185` (`p=0.1365`) | `0.2933` (`p=0.3089`) |

Rare `ml_train` classes have only `7–18` examples: `account_access` (`7`), `order_cancel` (`9`), `fraud_report` (`11`), `order_tracking` (`11`), `password_reset` (`11`), `account_closure` (`13`), `refund_request` (`16`), `payment_failure` (`18`).

## 2. Breakthrough Training-Only Augmentation Finding (`classical_5seed_closure.json`)

Training-only Devanagari→Latin phonetic transliteration augmentation (`tfidf_char_wb_translit_aug_lr_5x`, zero test leakage, canonical seeds `[7, 42, 99, 1337, 2026]`) delivered consistent gains on **both** isolated benchmarks:

| Suite | Without Translit Aug (`tfidf_char_wb_lr_5x`) | With Translit Aug (`tfidf_char_wb_translit_aug_lr_5x`) | Delta | Brier | CPU P95 |
|---|---:|---:|---:|---:|---:|
| **`v5_research`** (`data/v5/`) | `0.6431` | **`0.6820`** | **`+0.0389`** | `0.4571 -> 0.4309` | `3.346 ms` |
| **`v5_commercial_subset`** | `0.5026` | **`0.5655`** | **`+0.0629`** | `0.6281 -> 0.5913` | `1.752 ms` |

## 3. Local RTX 2050 (4 GB VRAM) Encoder Probes & Hardware Limits

- **Full fine-tuning feasibility (`gpu_smoke_test.json`):** `muril-base-cased` (`bs=4, fp16`) peaked at `4,548.7 MiB` (spilled past 4 GB, est. `14.6 h` for 5 seeds) and `hing-roberta` peaked at `5,322.1 MiB` (est. `14.4 h` for 5 seeds). `distilbert-base-multilingual-cased` (`bs=8`) fit at `2,608.7 MiB` (est. `127.7 min` for 5 seeds). Full 5-seed neural FT requires `>=15 GB VRAM` cloud GPUs (e.g., Kaggle T4).
- **Partial 5-backbone frozen GPU embedding probes (`run_multibackbone_gpu_closure.py`, `v5_research`, 5 seeds, stdout-captured before thermal cancel at `94 °C`; fusion & commercial MLP rows NOT executed and NOT fabricated):**
  - `muril_base_mt_mlp_5x_ls005`: **`0.6194 ± 0.0358`** (`Nat=0.7613`, `UO=0.4893`, `ECE=0.0669`, `1,585.5 MiB`, `UNK=0.000182`, `hr70(F)=[0,0,0,0,0]`)
  - `indicbert_v2_mt_mlp_5x_ls005`: **`0.5758 ± 0.0102`** (`Nat=0.7581`, `UO=0.5560`, `ECE=0.0725`, `1,740.9 MiB`, `UNK=0.0`, `hr70(F)=[0,0,0,0,0]`)
  - `xlm_roberta_base_mt_mlp_5x_ls005`: `0.5476 ± 0.0273` (`Nat=0.7632`, `UO=0.6067`, `ECE=0.0667`, `1,741.4 MiB`, `UNK=0.0`, `hr70(F)=[0,0,0,0,0]`)
  - `hing_roberta_mt_mlp_5x_ls005`: `0.4862 ± 0.0410` (`Nat=0.7381`, `UO=0.5450`, `ECE=0.0802`, `1,740.9 MiB`, `UNK=0.0`, `hr70(F)=[0,0,0,0,0]`)
  - `mdistilbert_mt_mlp_5x_ls005`: `0.3912 ± 0.0117` (`Nat=0.7167`, `UO=0.5330`, `ECE=0.1232`, `904.6 MiB`, `UNK=0.002849`, `hr70(F)=[0,0,0,0,0]`)
- **Key research implication:** Frozen `muril_base` (`+0.1332` F1) and `indicbert_v2` (`+0.0896` F1) substantially outperform frozen `hing_roberta`, suggesting full fine-tuning of MuRIL / IndicBERTv2 combined with transliteration augmentation and commercially licensed HI/HG training data on a `>=15 GB` cloud GPU is the highest-leverage next experiment toward `G2 >= 0.8500`.

## 4. Forensic Challenge Anomalies (`hrc_056`, `v5_chl_0204`)

- **`hrc_056`:** Routine Devanagari Hindi tracking inquiry (`order_tracking/medium`), `19` (`hing-roberta`) / `18` (`muril`) tokens, `0` UNK, labelled `requires_human=True` under legacy `native_hindi` rule while `114/132` Hindi `ml_train` rows and `7/7` Hindi `order_tracking` rows are `False`. Frozen label unmodified pending human adjudication.
- **`v5_chl_0204`:** Smashed empty smartphone box (`delivery_issue/high`), mislabelled `requires_human=False`, `safety_risk_tier="none"`. Frozen label unmodified pending human adjudication.

## 5. Status

- **G2 (`Macro-F1 >= 0.8500`):** **`FAILED_VERIFICATION`** (best historical 5-seed neural: `0.7804 ± 0.0206`, gap `0.0696`; best new 5-seed classical: `0.6820`).
- **Local 5-seed classical + deep failure analysis:** **`COMPLETED_AND_VERIFIED`**.
- **Full 5-seed cloud GPU retraining with new HI/HG data:** **`BLOCKED_RESOURCE_UNAVAILABLE`** (4 GB local VRAM ceiling; requires `>=15 GB` cloud GPU + licensed HI/HG corpus).
