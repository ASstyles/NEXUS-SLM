# Model Comparison & Promotion Decision

**Base Commit:** `f8ec485` (`feat/nexus-slm-comprehensive-closure`)  
**Audit Date (UTC):** `2026-12-23`  
**Active Default Runtime:** `HumanEscalationPolicy V3.1` deterministic fallback (`confidence=null`, `confidence_status="unavailable"`)  
**Promotion Verdict:** **`NO_NEURAL_MODEL_PROMOTED`** (`G2 < 0.8500` and/or `G5` / licensing gates fail)

## 1. Historical Locked 5-Seed Neural Candidates (`data/v5/`, Kaggle Tesla T4, `[7, 42, 99, 1337, 2026]`)

| Model | G1 Nat F1 | G2 ML F1 (`>= 0.85`) | G3 (EN / HI / HG) | G4 Nat ECE / AURC | G5 `hr70` FNs (`enforce_dev=False`) | G6 CPU P95 | Status |
|---|---:|---:|---|---|---|---:|---|
| `baseline_hing_roberta_cls` | `0.8657` | `0.7347 ± 0.0160` (`FAIL`) | `0.7285 / 0.7370 / 0.6932` | `0.0307 / 0.0360` | `[0,0,0,0,0]` (`PASS`) | `122.78 ms` | `EXPERIMENTAL_NOT_PROMOTED` |
| `v1_arm4_ml5x_full_ft_ep8` | **`0.8809`** | **`0.7804 ± 0.0206`** (`FAIL`, gap `0.0696`) | `0.7680 / 0.7629 / 0.7625` | `0.0427 / 0.0352` | `[1,1,0,1,1]` (`FAIL`) | `125.79 ms` | `EXPERIMENTAL_NOT_PROMOTED` |
| `v2_arm4_hardmine_aug_dualstream` | `0.8760` | `0.7482 ± 0.0145` (`FAIL`, gap `0.1018`) | `0.7491 / 0.7149 / 0.7235` | `0.0447 / 0.0449` | `[1,0,0,1,1]` (`FAIL`) | `199.81 ms` (`FAIL`) | `EXPERIMENTAL_NOT_PROMOTED` |
| `v3_arm3_dapt_mlm_cw035` | `0.8761` | `0.7673 ± 0.0193` (`FAIL`, gap `0.0827`) | `0.7672 / 0.7533 / 0.7401` | `0.0388 / 0.0360` | `[1,1,1,1,0]` (`FAIL`) | `142.61 ms` | `EXPERIMENTAL_NOT_PROMOTED` |

## 2. New 5-Seed Classical Benchmark (`classical_5seed_closure.json`, Research vs Commercial Strictly Separated)

### A. Research Benchmark (`data/v5/`)

| Model | ML F1 (5-Seed) | Nat F1 | UO F1 | ML ECE | Brier | `hr70` FN (`dev=F`) | CPU P95 |
|---|---:|---:|---:|---:|---:|---|---:|
| `tfidf_word_char_lr_1x` | `0.6068 ± 0.0000` | `0.8383` | `0.7433` | `0.0904` | `0.4901` | `[0,0,0,0,0]` | `5.887 ms` |
| `tfidf_word_char_lr_5x` | `0.6055 ± 0.0000` | `0.8338` | `0.7431` | `0.0781` | `0.4775` | `[0,0,0,0,0]` | `4.804 ms` |
| `tfidf_char_wb_lr_5x` | `0.6431 ± 0.0000` | `0.8107` | `0.6765` | `0.0570` | `0.4571` | `[0,0,0,0,0]` | `2.972 ms` |
| `tfidf_devanagari_char_word_lr_5x` | `0.6255 ± 0.0000` | `0.8345` | `0.7352` | **`0.0543`** | `0.4694` | `[0,0,0,0,0]` | `8.616 ms` |
| `tfidf_translit_aug_lr_5x` | `0.6400 ± 0.0000` | `0.8329` | `0.7405` | `0.0571` | `0.4558` | `[0,0,0,0,0]` | `8.201 ms` |
| **`tfidf_char_wb_translit_aug_lr_5x`** | **`0.6820 ± 0.0000`** | `0.8098` | `0.6767` | `0.0754` | **`0.4309`** | `[0,0,0,0,0]` | **`3.346 ms`** |
| `tfidf_word_char_ridge_5x` | `0.6369 ± 0.0084` | **`0.8478`** | **`0.7769`** | `0.0872` | `0.4703` | `[0,0,0,0,0]` | `11.670 ms` |
| `calibrated_linear_svm_5x` | `0.6369 ± 0.0103` | `0.8432` | `0.7696` | `0.0690` | `0.4666` | `[0,0,0,0,0]` | `8.564 ms` |
| `tfidf_char_wb_svm_5x` | `0.6393 ± 0.0097` | `0.8286` | `0.6989` | `0.0714` | `0.4536` | `[0,0,0,0,0]` | `4.797 ms` |
| `sgd_log_loss_5x` | `0.6119 ± 0.0135` | `0.8350` | `0.7516` | `0.0857` | `0.4883` | `[0,0,0,0,0]` | `5.455 ms` |
| `soft_vote_ensemble_val_weighted` | `0.6544 ± 0.0062` | `0.8424` | `0.7523` | `0.0568` | `0.4576` | `[0,0,0,0,0]` | `n/a` |

### B. Commercial-Subset Benchmark (`data/v5_commercial_subset/` — `0` Real Public HI/HG Rows)

| Model | ML F1 (5-Seed) | Nat F1 | UO F1 | ML ECE | Brier | CPU P95 |
|---|---:|---:|---:|---:|---:|---:|
| `tfidf_word_char_lr_1x` | `0.4574 ± 0.0000` | `0.8020` | `0.2458` | `0.0758` | `0.6635` | `4.788 ms` |
| `tfidf_word_char_lr_5x` | `0.4749 ± 0.0000` | `0.8059` | `0.2386` | **`0.0566`** | `0.6389` | `4.326 ms` |
| `tfidf_char_wb_lr_5x` | `0.5026 ± 0.0000` | `0.8046` | `0.2477` | `0.1085` | `0.6281` | `2.081 ms` |
| `tfidf_devanagari_char_word_lr_5x` | `0.4916 ± 0.0000` | `0.8088` | `0.2487` | `0.0833` | `0.6348` | `5.841 ms` |
| `tfidf_translit_aug_lr_5x` | `0.5146 ± 0.0000` | `0.8027` | `0.2097` | `0.1147` | `0.6096` | `3.973 ms` |
| **`tfidf_char_wb_translit_aug_lr_5x`** | **`0.5655 ± 0.0000`** | `0.8018` | `0.2499` | `0.0625` | **`0.5913`** | **`1.752 ms`** |
| `tfidf_word_char_ridge_5x` | `0.4648 ± 0.0130` | `0.8110` | `0.2397` | `0.1107` | `0.6665` | `9.047 ms` |
| `calibrated_linear_svm_5x` | `0.4683 ± 0.0189` | `0.8085` | `0.2371` | `0.1007` | `0.6665` | `5.664 ms` |
| `tfidf_char_wb_svm_5x` | `0.4758 ± 0.0116` | **`0.8115`** | **`0.2521`** | `0.0956` | `0.6429` | `3.396 ms` |
| `sgd_log_loss_5x` | `0.4622 ± 0.0179` | `0.7935` | `0.2257` | `0.2007` | `0.7454` | `3.206 ms` |
| `soft_vote_ensemble_val_weighted` | `0.5028 ± 0.0123` | `0.8111` | `0.2458` | `0.1090` | `0.6368` | `n/a` |

## 3. Partial 5-Seed Frozen GPU Encoder Probes (RTX 2050 4 GB CUDA, `v5_research`)

*(Stopped during fusion due to laptop thermal ceiling `94 °C`; stdout-captured completed rows only, zero fabrication.)*

| Frozen Backbone + Multi-Task MLP (5 Seeds) | ML F1 | Nat F1 | UO F1 | ML ECE | Peak VRAM | UNK Rate | `hr70` FN (`dev=F`) |
|---|---:|---:|---:|---:|---:|---:|---|
| **`muril_base_mt_mlp_5x_ls005`** | **`0.6194 ± 0.0358`** | `0.7613` | `0.4893` | `0.0669` | `1,585.5 MiB` | `0.000182` | `[0,0,0,0,0]` |
| **`indicbert_v2_mt_mlp_5x_ls005`** | **`0.5758 ± 0.0102`** | `0.7581` | `0.5560` | `0.0725` | `1,740.9 MiB` | `0.0` | `[0,0,0,0,0]` |
| `xlm_roberta_base_mt_mlp_5x_ls005` | `0.5476 ± 0.0273` | **`0.7632`** | **`0.6067`** | **`0.0667`** | `1,741.4 MiB` | `0.0` | `[0,0,0,0,0]` |
| `hing_roberta_mt_mlp_5x_ls005` | `0.4862 ± 0.0410` | `0.7381` | `0.5450` | `0.0802` | `1,740.9 MiB` | `0.0` | `[0,0,0,0,0]` |
| `mdistilbert_mt_mlp_5x_ls005` | `0.3912 ± 0.0117` | `0.7167` | `0.5330` | `0.1232` | `904.6 MiB` | `0.002849` | `[0,0,0,0,0]` |

## 4. Promotion Justification

- **No neural model passes all mandatory gates (`G2 >= 0.8500`, `G5`, commercial rights).**
- **Retain `HumanEscalationPolicy V3.1` deterministic safe fallback** as default runtime until a commercially licensed HI/HG training dataset and `>=15 GB` cloud GPU full fine-tuning run pass `G1–G7` jointly.
