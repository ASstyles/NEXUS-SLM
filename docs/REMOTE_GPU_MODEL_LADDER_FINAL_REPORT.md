# Remote GPU Model Ladder & Ablation Report — NEXUS-SLM Dataset V5

**Dataset Suite:** `data/v5/` (`N=4,144` unique rows, `0` cross-split exact/near-dup collisions, `0` unseen-org overlap, post-`2023-07-01` temporal isolation)  
**Hardware Execution:** Kaggle `NvidiaTeslaT4` (`Tesla T4`, `cuda:0` FP16 AMP, PyTorch `2.11.0+cu130`, `transformers==4.57.6`)  
**Canonical Evidence:** [`tokenizer_study.json`](../experiments/artifacts/research_v5/tokenizer_study.json) (`v6`), [`classical_baselines.json`](../experiments/artifacts/research_v5/classical_baselines.json) (`v8`), [`model_ladder_neural.json`](../experiments/artifacts/research_v5/model_ladder_neural.json) (`v8`), [`ablations_and_curves.json`](../experiments/artifacts/research_v5/ablations_and_curves.json) (`v9`), [`statistical_validation_report.json`](../experiments/artifacts/research_v5/statistical_validation_report.json)  
**Checkpoints Saved:** `47` compact trainable `.pt` checkpoints across `versions/{v8,v9,v11}/checkpoints/`  
**Campaign Status:** **Stages 1–4 COMPLETE (`100%`)** | **Stage 5 Multi-Seed `3/5` COMPLETE (`[42, 1337, 2026]`)**, Seeds `[7, 99]` **`PENDING`** Kaggle GPU quota refresh (`2026-12-12T00:00:00Z`)

---

## 1. Stage 1: Tokenizer Fertility & Sequence-Length Study (`v6`, `7/7` Models)

Measured on multilingual + natural validation slices (`N=264`: `Latin=203`, `Hinglish=31`, `Devanagari=18`, `Mixed=12`):

| Encoder / Tokenizer | Vocab Size | Devanagari Fertility (Subwords/Word) | Mixed-Script Fertility | Hinglish Fertility | Latin P95 Tokens | Len-64 Trunc Rate (Latin / Mixed / Dev) |
|---|---:|---:|---:|---:|---:|---|
| `distil_mbert` | 119,547 | 2.014 | 2.154 | 1.502 | 75 | 9.36% / 8.33% / 0.00% |
| `mbert` | 119,547 | 2.014 | 2.154 | 1.502 | 75 | 9.36% / 8.33% / 0.00% |
| `xlmr` | 250,002 | 1.320 | 1.558 | 1.349 | 79 | 9.36% / 8.33% / 0.00% |
| `hing_roberta` | 250,002 | 1.320 | 1.558 | 1.349 | 79 | 9.36% / 8.33% / 0.00% |
| **`muril`** | **197,285** | **1.116** | **1.437** | **1.284** | 74 | 7.88% / 8.33% / 0.00% |
| **`indicbert_v2`** | **250,000** | **1.084** | **1.377** | **1.263** | **73** | 8.37% / 8.33% / 0.00% |
| `qwen25_05b` | 151,665 | **4.510** | **3.912** | 1.365 | 77 | 7.88% / 58.33% / **94.44%** |

**Key Observation:** Pinning `transformers==4.57.6` restored `google/muril-base-cased` from broken `vocab=5` (v5 Transformers `5.20.2`) to `vocab=197,285`, cutting Devanagari over-fragmentation by `4x` vs. `Qwen2.5-0.5B`. `max_len >= 128` drops Latin truncation below `1.0%` and mixed/Devanagari truncation to `0.0%`.

---

## 2. Stages 2 & 3: Complete Remote GPU Model Ladder (`v8`, `seed=42`, `18/18` Systems Verified)

| Model / Engine | Params (`Trainable`) | Nat Acc / F1 (95% CI) | Unseen Org F1 | Future Time Acc / F1 | ML Overall F1 (`Real Pub` / `Curated`) | Nat ECE / AURC | High-Risk / Crit Recall | Peak VRAM / Disk | CPU P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `production_heuristic_v3_1` | Rules | 34.53% / `0.4010` `[0.348, 0.437]` | 0.4646 | 22.84% / 0.2058 | 0.4554 (`0.212` / `0.504`) | 0.305 / 0.536 | 28.29% / 64.29% | CPU | **2.27** |
| `tfidf_word_lr` | Linear | 81.87% / `0.8126` `[0.778, 0.838]` | 0.8124 | 75.13% / 0.2847 | 0.5524 (`0.610` / `0.473`) | **0.028** / 0.049 | 83.88% / 80.36% | CPU | 3.63 |
| `tfidf_char_lr` | Linear | 82.80% / `0.8243` `[0.791, 0.848]` | 0.7052 | 74.11% / 0.4079 | 0.6423 (`0.763` / `0.564`) | 0.054 / 0.050 | 82.57% / 83.93% | CPU | 5.38 |
| **`tfidf_word_char_lr`** | Linear | 84.53% / **`0.8413`** `[0.809, 0.865]` | 0.7543 | 73.60% / 0.2833 | 0.6310 (`0.735` / `0.576`) | 0.038 / 0.041 | 83.55% / 80.36% | CPU | **9.13** |
| **`calibrated_linear_svm`** | Linear | 83.87% / `0.8332` `[0.799, 0.857]` | **0.7977** | 75.13% / 0.2943 | 0.6023 (`0.762` / `0.527`) | 0.033 / 0.042 | 81.91% / 73.21% | CPU | **14.68** |
| `qwen25_05b_hybrid_v2` | Legacy V2 | 43.47% / `0.4298` `[0.376, 0.466]` | 0.4070 | 20.30% / 0.1618 | 0.6024 (`0.293` / `0.740`) | 0.344 / 0.334 | 27.30% / 71.43% | — | 476.95 |
| `char_cnn_script_only` | 0.81M (`0.81M`) | 75.60% / `0.7412` `[0.701, 0.769]` | 0.6452 | 74.62% / 0.3420 | 0.4616 (`0.593` / `0.368`) | 0.040 / 0.086 | 78.95% / 73.21% | 197MB / 3.1MB | 58.84 |
| `distil_mbert_cls` | 136.3M (`1.54M`) | 80.53% / `0.7914` `[0.754, 0.818]` | 0.7883 | 78.17% / 0.3242 | 0.5060 (`0.552` / `0.463`) | **0.025** / 0.053 | 77.30% / 66.07% | 659MB / 518MB | 57.93 |
| `mbert_cls` | 181.5M (`3.62M`) | 84.00% / `0.8307` `[0.796, 0.854]` | 0.7401 | 76.65% / 0.3728 | 0.5316 (`0.541` / `0.493`) | 0.040 / 0.040 | 82.89% / 75.00% | 1461MB / 682MB | 112.45 |
| **`hing_roberta_cls`** | 281.7M (`3.62M`) | **87.07%** / **`0.8680`** `[0.841, 0.890]` | **0.8397** | 77.66% / 0.3580 | 0.7242 (`0.690` / `0.726`) | 0.035 / 0.036 | 85.20% / 76.79% | 1645MB / 1064MB | 117.84 |
| `muril_cls` *(selected val)* | 241.2M (`3.62M`) | 85.33% / `0.8443` `[0.811, 0.867]` | 0.7307 | 80.71% / 0.3899 | 0.7028 (`0.675` / `0.707`) | 0.030 / 0.041 | 82.89% / 75.00% | 1566MB / 910MB | 113.86 |
| `indicbert_v2_cls` | 281.7M (`3.62M`) | 86.80% / `0.8647` `[0.833, 0.886]` | 0.7364 | 79.70% / 0.4243 | 0.6889 (`0.681` / `0.685`) | 0.033 / **0.034** | 87.17% / 83.93% | 1643MB / 1064MB | 115.20 |
| `xlmr_cls` | 281.7M (`3.62M`) | 86.80% / `0.8642` `[0.835, 0.887]` | 0.8308 | 80.20% / **0.4388** | 0.6805 (`0.608` / `0.695`) | 0.037 / **0.034** | 85.20% / 80.36% | 1645MB / 1064MB | 116.72 |
| **`dual_stream_gated_indicbert_v2`** | 281.6M (`3.56M`) | 86.27% / `0.8627` `[0.834, 0.885]` | 0.8091 | 77.66% / 0.4119 | **`0.7386`** (`0.670` / **`0.748`**) | 0.031 / 0.038 | **87.50% / 87.50%** | 1647MB / 1064MB | 181.44 |
| `dual_stream_gated_xlmr` | 281.6M (`3.56M`) | 86.27% / `0.8561` `[0.827, 0.880]` | 0.8074 | **81.73%** / 0.4325 | 0.6543 (`0.590` / `0.685`) | 0.037 / 0.043 | 84.21% / 78.57% | 1648MB / 1064MB | 187.56 |
| `dual_stream_gated_muril` | 241.1M (`3.56M`) | 85.07% / `0.8438` `[0.812, 0.867]` | 0.7401 | 78.17% / 0.3704 | 0.7162 (**`0.742`** / `0.699`) | 0.036 / 0.040 | 84.54% / 78.57% | 1569MB / 910MB | 176.73 |
| `dual_stream_gated_hing_roberta` | 281.6M (`3.56M`) | 85.87% / `0.8547` `[0.822, 0.877]` | 0.8070 | 78.17% / 0.4298 | 0.6986 (`0.568` / `0.719`) | **0.025** / 0.041 | 85.20% / 73.21% | 1648MB / 1064MB | 198.90 |
| `dual_stream_concat_muril` | 241.2M (`3.62M`) | 84.93% / `0.8403` `[0.809, 0.865]` | 0.7411 | 75.63% / 0.3214 | 0.7059 (**`0.770`** / `0.680`) | 0.049 / 0.041 | 83.22% / 78.57% | 1570MB / 910MB | 178.69 |

---

## 3. Stage 4: Complete Controlled Ablation Matrix (`v9`, Backbone: `muril`, `seed=42`)

### 3.1 Fusion & Architectural Component Ablations (5 epochs, `lora_r16` unless no-encoder)

| Group | Variant | Nat F1 | ML F1 | Unseen-Org F1 | Future F1 | Nat ECE / AURC | ML ECE |
|---|---|---:|---:|---:|---:|---:|---:|
| **Fusion** | `concat` | 0.8483 | 0.7086 | 0.7695 | 0.3205 | 0.0462 / 0.0447 | 0.0564 |
| **Fusion** | `gated` | **0.8514** | 0.6804 | **0.8132** | 0.3526 | 0.0432 / **0.0427** | 0.0733 |
| **Fusion** | `attention` | 0.8069 | 0.7008 | 0.7169 | **0.3997** | 0.0385 / 0.0564 | **0.0449** |
| **Fusion** | `residual` | 0.8401 | **0.7146** | 0.7812 | 0.3528 | **0.0316** / 0.0430 | 0.0548 |
| **Component** | `full` (encoder + char + script) | **0.8514** | 0.6804 | **0.8132** | 0.3526 | 0.0432 / 0.0427 | 0.0733 |
| **Component** | `encoder_only` | 0.8329 | 0.7275 | 0.7840 | 0.3587 | 0.0422 / **0.0404** | 0.0836 |
| **Component** | `encoder_char` | 0.8256 | 0.7040 | 0.8064 | **0.3619** | 0.0438 / 0.0460 | 0.0888 |
| **Component** | `encoder_script` | 0.8103 | **0.7328** | 0.7627 | 0.3606 | 0.0401 / 0.0437 | 0.0602 |
| **Component** | `char_only` (12 ep, no enc) | 0.7480 | 0.4419 | 0.6959 | 0.3433 | **0.0347** / 0.0735 | 0.0806 |
| **Component** | `script_only` (12 ep, no enc) | 0.1923 | 0.1432 | 0.1600 | 0.1923 | 0.0716 / 0.4831 | **0.0536** |
| **Component** | `char_script_only` (`char_cnn`) | 0.7412 | 0.4616 | 0.6452 | 0.3420 | 0.0399 / 0.0864 | 0.0788 |

### 3.2 Adaptation Regime, Risk-Head, Max Sequence Length & Learning-Curve Ablations

| Group | Variant | Nat F1 | ML F1 | Unseen-Org F1 | Nat ECE / AURC | Notes / CPU P95 |
|---|---|---:|---:|---:|---:|---|
| **Adaptation** | `frozen` | 0.5310 | 0.4131 | 0.4668 | 0.0471 / 0.2127 | Underfits domain taxonomy (`692MB` VRAM) |
| **Adaptation** | `lora_r8` | 0.7735 | 0.6861 | 0.6979 | 0.0311 / 0.0697 | Attention-only rank 8 lags `r=16` all-proj |
| **Adaptation** | `lora_r16` | **0.8514** | 0.6804 | **0.8132** | 0.0432 / **0.0427** | Strongest natural & unseen-org regime |
| **Adaptation** | `class_balanced` | 0.8434 | 0.6641 | 0.7793 | 0.0470 / 0.0434 | Boosts `future_time` tail F1 (`0.4114`) |
| **Adaptation** | `hard_neg` | 0.8243 | **0.7016** | 0.6927 | **0.0290** / 0.0473 | Lowest ECE (`0.0290`), stronger ML F1 |
| **Adaptation** | `dapt_lora` | 0.8364 | 0.6873 | 0.7208 | 0.0326 / 0.0465 | Modest ML calibration gain (`+97s` MLM) |
| **Adaptation** | `distil_full_ft_fp32` | 0.8310 | 0.4863 | 0.7381 | 0.0451 / 0.0447 | Strong on English, drops sharply on Devanagari/ML |
| **Risk Head** | `with_risk_head` (`rw=0.20`) | **0.8514** | **0.6804** | **0.8132** | 0.0432 / **0.0427** | Improves both Natural (`+0.0018`) & ML (`+0.0171`) |
| **Risk Head** | `without_risk_head` (`rw=0.00`) | 0.8496 | 0.6633 | 0.8084 | **0.0293** / 0.0438 | — |
| **Seq Len** | `64` / `128` / `256` / `512` (4 ep) | `0.8116` / `0.8033` / `0.7999` / **`0.8343`** | `0.6738` / `0.6662` / `0.6872` / **`0.7417`** | — | `AURC 0.0461` at `512` | CPU P95: `156.6` / `172.4` / `170.9` / `155.5 ms` |
| **Learning Curve** | `10%` (`N=190`, `cv_folds_cat=2`) | SVM `0.4837` / Dual `0.1361` | SVM `0.3169` / Dual `0.1202` | — | Dynamic 2-fold CV | SVM leads strongly in low-data regime (`<= 950`) |
| **Learning Curve** | `25%` (`N=475`) / `50%` (`N=950`) | Dual `0.5306` / `0.7423` | Dual `0.4239` / `0.6641` | — | 3-fold CV | Dual passes SVM on ML at 50% (`0.664` vs `0.611`) |
| **Learning Curve** | `75%` (`N=1426`) / `100%` (`N=1901`) | Dual `0.7642` / **`0.8514`** | Dual `0.6633` / **`0.6804`** | — | Dual `100%` `>` SVM (`0.8466` / `0.6081`) | — |
