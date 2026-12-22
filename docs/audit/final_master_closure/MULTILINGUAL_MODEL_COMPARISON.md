# Multilingual Model Comparison

**Canonical Sources:** [`evaluation/reports/final_human_validation_multilingual_closure/PROMOTION_GATE_ASSESSMENT.json`](../../../evaluation/reports/final_human_validation_multilingual_closure/PROMOTION_GATE_ASSESSMENT.json), [`experiments/five_seed_results.json`](../../../experiments/five_seed_results.json), [`evidence/multilingual_closure/hrc056_and_preprocessing_ablation.json`](../../../evidence/multilingual_closure/hrc056_and_preprocessing_ablation.json)

## 1. Locked 5-Seed Neural Candidates (`[7, 42, 99, 1337, 2026]`, Kaggle Tesla T4)

| Model | G1 Nat F1 | G2 ML F1 (`>= 0.85`) | G3 (EN / HI / HG) | G4 Nat ECE / AURC | G5 `hr70` FNs | G6 CPU P95 | G7 5-Seed | Status |
|---|---:|---:|---|---|---|---:|---|---|
| `calibrated_linear_svm` (det.) | `0.8332` | `0.6023` (`FAIL`) | — | `0.033 / 0.042` | — | `14.68 ms` | Ref | Classical Ref |
| `baseline_hing_roberta_cls` | `0.8657` (`PASS`) | `0.7347 ± 0.0160` (`FAIL`) | `0.7285 / 0.7370 / 0.6932` (`PASS`) | `0.0307 / 0.0360` (`PASS`) | `[0,0,0,0,0]` (`PASS`) | `122.78 ms` (`PASS`) | `PASS` | `EXPERIMENTAL_NOT_PROMOTED` |
| `v1_arm4_ml5x_full_ft_ep8` | **`0.8809`** (`PASS`) | **`0.7804 ± 0.0206`** (`FAIL`, gap `0.0696`) | `0.7680 / 0.7629 / 0.7625` (`PASS`) | `0.0427 / 0.0352` (`PASS`) | `[1,1,0,1,1]` (`FAIL`) | `125.79 ms` (`PASS`) | `PASS` | `EXPERIMENTAL_NOT_PROMOTED` |
| `v2_arm4_hardmine_aug_dualstream` | `0.8760` (`PASS`) | `0.7482 ± 0.0145` (`FAIL`, gap `0.1018`) | `0.7491 / 0.7149 / 0.7235` (`PASS`) | `0.0447 / 0.0449` (`PASS`) | `[1,0,0,1,1]` (`FAIL`) | `199.81 ms` (`FAIL`) | `PASS` | `EXPERIMENTAL_NOT_PROMOTED` |
| `v3_arm3_dapt_mlm_cw035` | `0.8761` (`PASS`) | `0.7673 ± 0.0193` (`FAIL`, gap `0.0827`) | `0.7672 / 0.7533 / 0.7401` (`PASS`) | `0.0388 / 0.0360` (`PASS`) | `[1,1,1,1,0]` (`FAIL`) | `142.61 ms` (`PASS`) | `PASS` | `EXPERIMENTAL_NOT_PROMOTED` |

## 2. New Classical Preprocessing × Upsampling Ablation (`tfidf_word_char_lr`, `seed=42`, `v5_multilingual_test`, `N=190`)

| Transform | Sampling | Overall F1 | EN / HI / HG | Real Public / Curated Stress |
|---|---|---:|---|---|
| `raw` | `1x_ml` | `0.6244` | `0.5323 / 0.5720 / 0.5960` | `0.7330 / 0.5656` |
| `raw` | `5x_ml` | **`0.6368`** | `0.4414 / 0.5763 / 0.6651` | **`0.7697` / `0.5722`** |
| `nfc_ws` | `5x_ml` | `0.6368` | `0.4414 / 0.5763 / 0.6651` | `0.7697 / 0.5722` |
| `nfkc_ws_punct` | `5x_ml` | `0.6368` | `0.4414 / 0.5763 / 0.6651` | `0.7697 / 0.5722` |
| `romanized_hinglish_norm` | `5x_ml` | `0.6368` | `0.4414 / 0.5763 / 0.6507` | `0.7665 / 0.5687` |

**Takeaway:** `5x_ml` upsampling improves Hinglish (`+0.0691`) and `real_public_only` (`+0.0367`), while Unicode/Hinglish normalization adds **zero** gain over `raw 5x_ml`. Real multilingual training data expansion — not heuristic text rewriting — is needed to close the `0.0696` gap to `0.85`.
