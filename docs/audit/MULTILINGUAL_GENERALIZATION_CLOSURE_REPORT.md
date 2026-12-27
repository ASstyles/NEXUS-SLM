# Multilingual Generalization Closure Report (`Dataset V5`)

**Date (UTC):** `2026-12-27`  
**Target:** `v5_multilingual_test` Macro-F1 `≥ 0.8500` (all promotion gates `G1–G8` preserved unchanged)  
**Starting Best Baseline:** `hing_roberta_cls` `0.7347 ± 0.0160` ML / `0.8657 ± 0.0049` Nat (`G5 PASS`, `G6 PASS`)  
**Best Prior Single-Model Study:** `v1_arm4_ml5x_full_ft_ep8` `0.7804 ± 0.0206` ML (`G5 FAIL` on `hrc_056`)  
**New Best Verified 5-Seed Result:** **`equal_hing_muril` ensemble: `0.7938 ± 0.0093` ML (`+0.0591` vs baseline, `+0.0134` vs V1 `arm4`, `-0.0562` gap to `0.8500`)**  
**Promotion Decision:** **`0` neural models or ensembles promoted (`heuristic_fallback_v3` remains active safe default).**  
**Supporting Evidence:** [`docs/research/MULTILINGUAL_ERROR_ANALYSIS_V2.md`](../research/MULTILINGUAL_ERROR_ANALYSIS_V2.md), [`evidence/research/multilingual_forensic_v2.json`](../../evidence/research/multilingual_forensic_v2.json), [`evidence/research/multilingual_cpu_ablations_v2.json`](../../evidence/research/multilingual_cpu_ablations_v2.json), [`evidence/research/five_seed_ensemble_and_abstention_v2.json`](../../evidence/research/five_seed_ensemble_and_abstention_v2.json), [`evidence/research/local_gpu_v2/screen1_hing_roberta_lora_r32_raw_ml5_s42.json`](../../evidence/research/local_gpu_v2/screen1_hing_roberta_lora_r32_raw_ml5_s42.json), [`evidence/data_quality/multilingual_candidate_sources.json`](../../evidence/data_quality/multilingual_candidate_sources.json)

---

## 1. Forensic Findings & Exposure Disclosure

- **Checksums & Splits:** All `11/11` Dataset V5 SHA-256 checksums match `data/v5/dataset_v5_manifest.json`; `org_overlap = 0`; `future_time` spans `2023-07-01T00:00:00Z` to `2023-10-28T00:00:00Z`; exact/normalized train-vs-held-out collisions = `0`. Near-dup audit flags `18` char-ngram `≥ 0.85` pairs in `nat_test`, `1` in `ml_cal` (`max_sim=1.0`), and `0` in `ml_test` (`max_sim=0.8256`).
- **Exposure Status:** `v5_multilingual_test` (`N=190`) is honestly labeled **`EXPOSED_TO_MULTI_STUDY_REPORTING`** (never used for checkpoint selection, yet aggregate confusion tables were inspected across V1–V3 studies). True blind confirmation requires an independent external cohort (`GAP-02` / `V6`).
- **Why Multilingual Lags (`hing_roberta_cls`, 5-seed baseline):**
  - `real_public` (`n=73`): **`0.6462 ± 0.0253`** vs `curated_stress` (`n=117`): **`0.7517 ± 0.0211`** (`-0.1055` gap).
  - Source breakdown: `real_public_support_tweets_indic` (`n=42`) collapses to **`0.5168 ± 0.0599`**, vs `IndicSentiment` `0.9282`, `flipkart_hinglish` `0.8933`, `banking77` `1.0000`, `curated` `0.7517`.
  - Tokenizer fertility (`ml_test`, `0.0` UNK, `0` truncations `@128`): `indicbert_v2` best on Devanagari (`1.159`) & mixed-script (`1.124`); `muril` best on Hinglish (`1.320`, max len `79`); `hing_roberta`/`xlmr` higher (`1.417` Devanagari, `1.382` Hinglish, max len `87`).
  - Unseen transliteration variants in `ml_test` absent from `ml_train`: `khata`, `kat`, `wapas`, `rupay`, `inr`, `chl`, `pls`, `karna`.
  - Severe training scarcity: `ml_train = 277` rows (`account_access=7`, `order_cancel=9`, `fraud_report=11`, `order_tracking=11`, `password_reset=11` vs `technical_issue=45`, `nat_train=1,624`).

## 2. Five-Seed Cross-Backbone Ensemble & Classical Ablation Results

### A. Verified 5-Seed Ensembles (`[7, 42, 99, 1337, 2026]`, Fixed A-Priori Weights — Zero Test Peeking)
`HingRoBERTa` and `MuRIL` disagree on **`61 / 190` (`32.1%`)** of `ml_test` predictions (`seed=42`). Combining diverse backbones delivers our largest, lowest-variance multilingual gain:

| Model / Ensemble (5 seeds) | `ml_test` Mean ± Std | `real_public` (`n=73`) | `curated` (`n=117`) | EN / HI / HG | `nat_test` | `unseen_org` | `future_time` | `challenge` | CPU P95 Note (`G6 ≤ 150 ms`) |
|---|---:|---:|---:|---|---:|---:|---:|---:|---|
| `hing_roberta_solo` | `0.7347 ± 0.0160` | `0.6462` | `0.7517` | `0.729 / 0.737 / 0.693` | `0.8657` | `0.8055` | `0.4017` | `0.4306` | `122.78 ms` (PASS) |
| `muril_solo` | `0.7322 ± 0.0179` | `0.7093` | `0.7415` | `0.634 / 0.825 / 0.630` | `0.8431` | `0.7463` | `0.3843` | `0.4514` | `110.67 ms` (PASS) |
| **`equal_hing_muril` (0.5 / 0.5)** | **`0.7938 ± 0.0093`** | `0.7338` | **`0.8137`** | **`0.737 / 0.862 / 0.722`** | `0.8656` | `0.8193` | `0.3998` | `0.4711` | `~233 ms` seq. PyTorch (**FAIL** w/o ONNX) |
| `hing_muril_svm_balanced` (0.4/0.4/0.2) | `0.7885 ± 0.0153` | `0.7671` | `0.7965` | `0.723 / 0.834 / 0.731` | **`0.8706`** | **`0.8272`** | `0.3966` | **`0.4739`** | `~248 ms` seq. PyTorch (**FAIL** w/o ONNX) |
| `equal_4_neural_plus_svm` | `0.7884 ± 0.0136` | **`0.7857`** | `0.7954` | `0.678 / 0.877 / 0.697` | `0.8643` | `0.8199` | `0.3867` | `0.4653` | Async/GPU tier only |

Per-seed `equal_hing_muril` `ml_test` Macro-F1: `[0.7959, 0.7832, 0.7880, 0.7941, 0.8078]` (every single seed exceeds `0.783`). Both constituent solo backbones pass `G5` (`[0,0,0,0,0]` `hr70` FNs). Hindi reaches **`0.8624`** (above `0.85`).

### B. CPU Normalization, Transliteration & Upsampling Ablations (`seed=42`)
- `lr_raw_ml1x`: `ml = 0.5964` (`real = 0.5724`, `cur = 0.5577`), `P95 = 4.92 ms`, `hr70_fn = 0`.
- `lr_unicode_ml1x` (NFKC + Cf + nukta + elongation): `ml = 0.6038` (**`real = 0.6634`, `+0.0910`**).
- `lr_hinglish_norm_ml3x` (+ Hinglish canonicalization + 3× `ml_train`): **`ml = 0.6420` (`real = 0.7277`, `+0.1553`)**, `P95 = 4.40 ms`.
- `svm_cal_hinglish_ml3x`: `real = 0.7499`, `P95 = 3.34 ms`; `lr_rich_char26_hinglish_ml5x`: `real = 0.7493`, `P95 = 6.96 ms`.
- Strict val-only selection (`0.5*nat_val + 0.5*ml_val`) picked `svm_cal_raw_ml1x` (`bal_val = 0.6770`, `ml_test = 0.6324`, `P95 = 3.27 ms`) due to small-sample `ml_val` (`N=64`) variance.

### C. Local RTX 2050 Single-Seed Negative Finding (`screen1`)
- `screen1_hing_roberta_lora_r32_raw_ml5_s42` (`NVIDIA GeForce RTX 2050`, `torch 2.11.0+cu128`, FP16 AMP, `grad_accum=2`, `micro_bs=8`, `max_len=128`, `enc_lr=2e-4`, `epochs=6`):
  - Peak VRAM: **`1,301.1 MiB / 4,096 MiB`** | GPU thermal limit reached (`93°C`) | Train time: **`1,318.79 s`** (`eval: 68.16 s`) | Params: `5.37M / 283.42M` trainable.
  - Best epoch: **`3`** (`val_bal = 0.7569`, `loss` fell `2.18 -> 0.045` — rapid overfitting on 5× repeated `277` rows).
  - Results: `nat_test = 0.8403` (`ECE = 0.0382`, `AURC = 0.0453`), `unseen_org = 0.7348`, `future_time = 0.3526`, `ml_test = 0.6719` (`real = 0.6191`, `cur = 0.6717`, `ECE = 0.0948`, `AURC = 0.1017`), `challenge = 0.4041`, **`hr70_off = 0 FN` / `hr70_on = 0 FN`** (`FP = 9`).
  - **Compute Blocker Disclosure:** Further multi-seed full-FT backbones (`muril`, `indicbert_v2`, `xlmr` probability ensembles) were **deliberately deferred to cloud T4 GPUs** to avoid sustained `93°C` thermal throttling on the developer laptop.

### D. Selective Abstention (`hing_roberta_cls`, 5 Seeds Pooled, `conf ≥ 0.85`)
- **English (`ml_test`):** `97.87%` accuracy at `47.0%` coverage (`AURC = 0.0625`).
- **Hindi (`ml_test`):** `96.24%` accuracy at `45.81%` coverage (`AURC = 0.0643`).
- **Hinglish (`ml_test`):** `96.89%` accuracy at `50.13%` coverage (`AURC = 0.0866`).
- **Natural EN (`N=750`):** `94.69%` accuracy at `74.83%` coverage (`AURC = 0.0375`).

## 3. Data Acquisition Governance & Path to `≥ 0.8500`

12 candidate sources audited in [`evidence/data_quality/multilingual_candidate_sources.json`](../../evidence/data_quality/multilingual_candidate_sources.json). **`0` lawful, real, commercially permitted Hindi/Hinglish customer-support corpora** are currently ready for ingestion (`synthetic` datasets rejected as real public data; `MASSIVE hi-IN` domain mismatch; `HumynLabs` ~20 repeated rows; `IndicSentiment`/`flipkart` unverified licenses; `support_tweets` `CC-BY-NC-SA-4.0`). Closing the remaining `-0.0562` gap legitimately requires executing [`docs/data/FIRST_PARTY_COLLECTION_PROTOCOL.md`](../data/FIRST_PARTY_COLLECTION_PROTOCOL.md) plus cloud T4 5-seed probability-level ensembles with ONNX FP32 export.
