# Multilingual Generalization Diagnosis

- **Generated (UTC):** `2026-12-27T06:23:24.035105+00:00`
- **Source Branch / Commit:** `feat/nexus-slm-final-completion` @ `b4ead4061b9f6c9e5197c00e3b3c9ab4828453a8` (base `origin/main` @ `b4ead4061b9f6c9e5197c00e3b3c9ab4828453a8`)
- **Execution Environment:** `Windows-10-10.0.26300-SP0` | Python `3.10.11`
- **Verification Command:** `python scripts/benchmark/run_ultimate_cpu_onnx_benchmark.py`
- **Primary Evidence:** `evaluation/reports/final_human_validation_multilingual_closure/PER_CLASS_RESULTS.csv`, `evidence/ultimate_completion/inference_benchmark_n200.json`

---

## Recomputed Spearman Class-Frequency vs Per-Class F1 Correlations (`v5_multilingual_test`)

| Candidate | vs `ml_train` (N=277) | vs `nat_train+ml_train` (N=1,901) | vs `ml_test` support |
|---|---:|---:|---:|
| `baseline_hing_roberta_cls` | `0.5364` | `0.5831` | `0.5183` |
| `v1_arm4_ml5x_full_ft_ep8` | `0.3819` | **`0.7745`** | `0.4142` |
| `v2_arm4_hardmine_aug_dualstream` | `0.4305` | `0.6799` | `0.4075` |
| `v3_arm3_dapt_mlm_cw035` | `0.4702` | `0.7195` | `0.5006` |

Exact match to the historically reported `rho = 0.7745` occurs on `v1_arm4` vs total training count (`nat_train + ml_train`), demonstrating that severe rare-class English+Indic underrepresentation (`account_access=7`, `order_cancel=9`, `order_tracking=11`, `fraud_report=11`, `password_reset=11` in `ml_train`) combined with scarce `real_public_only` Hindi/Hinglish rows drives the plateau.

New train-only MT resource generated on Kaggle Tesla T4: `experiments/artifacts/research_v5/final_promotion_study_v4/mt_train_only_hi.jsonl` (`1,621` Devanagari Hindi translations from `data/v5/natural/train.jsonl` via pinned `facebook/nllb-200-distilled-600M`, `0` near-dup leaks `>=0.85` against held-out splits, strictly tagged `RESEARCH_ONLY_MT_AUGMENTED_CC_BY_NC_4_0`).
