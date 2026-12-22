# Multilingual Model Comparison

**Canonical Sources:** [`evaluation/reports/final_human_validation_multilingual_closure/PROMOTION_GATE_ASSESSMENT.json`](../../../evaluation/reports/final_human_validation_multilingual_closure/PROMOTION_GATE_ASSESSMENT.json), [`evidence/multilingual_closure/model_and_perf_closure.json`](../../../evidence/multilingual_closure/model_and_perf_closure.json)

## 1. Locked 5-Seed Neural Candidates (`[7, 42, 99, 1337, 2026]`, Kaggle Tesla T4)

| Model | G1 Nat F1 | G2 ML F1 (`>= 0.85`) | G3 (EN / HI / HG) | G4 Nat ECE / AURC | G5 `hr70` FNs | G6 CPU P95 | Status |
|---|---:|---:|---|---|---|---:|---|
| `baseline_hing_roberta_cls` | `0.8657` | `0.7347 ± 0.0160` (`FAIL`) | `0.7285 / 0.7370 / 0.6932` | `0.0307 / 0.0360` | `[0,0,0,0,0]` (`PASS`) | `122.78 ms` | `EXPERIMENTAL_NOT_PROMOTED` |
| `v1_arm4_ml5x_full_ft_ep8` | **`0.8809`** | **`0.7804 ± 0.0206`** (`FAIL`, gap `0.0696`) | `0.7680 / 0.7629 / 0.7625` | `0.0427 / 0.0352` | `[1,1,0,1,1]` (`FAIL`) | `125.79 ms` | `EXPERIMENTAL_NOT_PROMOTED` |
| `v2_arm4_hardmine_aug_dualstream` | `0.8760` | `0.7482 ± 0.0145` (`FAIL`, gap `0.1018`) | `0.7491 / 0.7149 / 0.7235` | `0.0447 / 0.0449` | `[1,0,0,1,1]` (`FAIL`) | `199.81 ms` (`FAIL`) | `EXPERIMENTAL_NOT_PROMOTED` |
| `v3_arm3_dapt_mlm_cw035` | `0.8761` | `0.7673 ± 0.0193` (`FAIL`, gap `0.0827`) | `0.7672 / 0.7533 / 0.7401` | `0.0388 / 0.0360` | `[1,1,1,1,0]` (`FAIL`) | `142.61 ms` | `EXPERIMENTAL_NOT_PROMOTED` |

## 2. Zero-Leakage Classical, Ensemble & 5-Seed SGD CPU Benchmark (`data/v5/`)

5x weighting uses `sample_weight=5.0` on unique `ml_train` rows (preventing calibration-fold leakage). All 6 split SHA-256 hashes verified.

| Model | ML F1 | EN / HI / HG | DEV / ROM / MIX | Real / Curated | Nat F1 | UO F1 | FT F1 | ML ECE | P50 / P95 ms | RSSΔ MB |
|---|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|
| `tfidf_word_lr_1x` | `0.5406` | `0.5955 / 0.4520 / 0.5500` | `0.2989 / 0.5500 / 0.5111` | `0.5495 / 0.4919` | `0.7991` | `0.7912` | `0.2632` | `0.3185` | `2.48 / 4.23` | `+12.24` |
| `tfidf_char_wb_lr_1x` | `0.6131` | `0.4742 / 0.5293 / 0.6226` | `0.3015 / 0.6226 / 0.6779` | `0.7027 / 0.5532` | `0.8226` | `0.6795` | `0.4122` | `0.3298` | `2.66 / 4.15` | `+15.91` |
| **`tfidf_char_wb_lr_5x`** | **`0.6833`** | `0.4899 / 0.6112 / 0.6851` | **`0.4787` / `0.6851` / `0.6831`** | **`0.7988 / 0.6063`** | `0.8116` | `0.6763` | `0.3325` | `0.2940` | **`2.05 / 3.73`** | **`+6.73`** |
| `tfidf_word_char_lr_1x` | `0.6244` | `0.5323 / 0.5720 / 0.5960` | `0.3512 / 0.5960 / 0.6898` | `0.7330 / 0.5656` | `0.8389` | `0.7507` | `0.2890` | `0.2838` | `5.91 / 10.40` | `+12.65` |
| `tfidf_word_char_lr_5x` | `0.6246` | `0.5475 / 0.5380 / 0.6462` | `0.3434 / 0.6462 / 0.6341` | `0.6853 / 0.5554` | `0.8313` | `0.7457` | `0.2898` | `0.2130` | `5.40 / 9.67` | `+10.63` |
| `tfidf_word_char_lr_5x_rowdup_parity` | `0.6368` | `0.4414 / 0.5763 / 0.6651` | `0.3434 / 0.6651 / 0.6946` | `0.7697 / 0.5722` | `0.8335` | `0.7446` | `0.2876` | `0.2255` | `4.36 / 6.65` | `+11.40` |
| `calibrated_linear_svm_1x` | `0.6204` | `0.6384 / 0.5575 / 0.5979` | `0.3390 / 0.5979 / 0.6857` | `0.6979 / 0.5704` | **`0.8423`** | `0.7668` | `0.2943` | `0.1366` | `3.12 / 6.69` | `+25.17` |
| **`calibrated_linear_svm_5x`** | `0.6415` | `0.6384 / 0.5849 / 0.6124` | `0.3390 / 0.6124 / 0.7259` | `0.7128 / 0.5910` | `0.8366` | **`0.7871`** | `0.2951` | **`0.1037`** | `3.20 / 7.47` | `+24.87` |
| `soft_vote_lr_svm_ensemble_5x` | `0.6500` | **`0.7293`** / `0.5849 / 0.6181` | `0.3390 / 0.6181 / 0.7259` | `0.7415 / 0.5956` | `0.8371` | `0.7649` | `0.2973` | `0.1311` | `15.39 / 20.53` | `+46.18` |
| `script_aware_char_word_lr_5x` *(neg.)* | `0.6110` | `0.5475 / 0.5175 / 0.5887` | `0.3036 / 0.5887 / 0.6667` | `0.6875 / 0.5338` | `0.8310` | `0.7577` | `0.2803` | `0.1756` | `5.38 / 9.18` | `+10.69` |
| `sgd_log_loss_5seed` (`[7,42,99,1337,2026]`) | `0.6211 ± 0.0125` | `0.5475 / 0.5369 / 0.6354` | `0.3447 / 0.6354 / 0.6526` | `0.7066 / 0.5487` | `0.8310 ± 0.0016` | `0.7307 ± 0.0179` | `0.2869 ± 0.0015` | `0.1113 ± 0.0118` | `3.83 / 6.17` | `+9.84` |
