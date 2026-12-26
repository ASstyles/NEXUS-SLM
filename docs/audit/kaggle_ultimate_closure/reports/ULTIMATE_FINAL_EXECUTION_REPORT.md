# NEXUS-SLM — Ultimate Final Execution Report
**Generated (UTC):** `2026-12-26T14:17:51.745069+00:00`  
**Execution Environment:** `LOCAL_WORKSTATION` (is_kaggle=False)  
**Commit SHA:** `07406a2de3d7341a9ce9e0ee600526abce3c91ab`  
**Branch:** `feat/nexus-slm-ultimate-closure`

## Executive Verdict

- **Environment Honesty:** Executed on `LOCAL_WORKSTATION` (NOT claimed as Kaggle cloud T4 unless `is_kaggle_runtime=True`).
- **G2 Multilingual (`>= 0.8500`):** `FAILED_ACCEPTANCE_GATE` — best verified 5-seed `v5_multilingual_test` remains below `0.8500`; `HumanEscalationPolicy V3.1` remains the active default.
- **Commercial Readiness:** `RESEARCH_ONLY` (`0` real public HI/HG records).
- **GAP-02 Human Evaluation:** `BLOCKED_EXTERNAL_DEPENDENCY` (`0/600` individual submissions).
- **G8 Shadow Deployment:** `BLOCKED_EXTERNAL_DEPENDENCY` (`4/12` preflight, `0/5,000` real tickets).
- **Safety Probes:** `9/9` live probes passed.
- **QA Suite Executed in This Run:** `True`.

## Verified Baselines

```json
{
  "g2_target_macro_f1": 0.85,
  "transformer_5seed_matrix_verified": "FIVE_SEED_TRANSFORMER_MATRIX_COMPLETE (20/20 VERIFIED)",
  "hing_roberta_cls_natural_f1_5seed": {
    "n": 5,
    "mean": 0.8657,
    "std": 0.0049,
    "min": 0.8594,
    "max": 0.8722,
    "ci95_low": 0.8596,
    "ci95_high": 0.8717
  },
  "hing_roberta_cls_multilingual_f1_5seed": {
    "n": 5,
    "mean": 0.7347,
    "std": 0.016,
    "min": 0.7187,
    "max": 0.7521,
    "ci95_low": 0.7149,
    "ci95_high": 0.7545
  },
  "best_promotion_study_ml_candidate": "v1_arm4_ml5x_full_ft_ep8",
  "best_promotion_study_ml_f1": 0.7804,
  "freq_vs_f1_spearman_v1_arm4": {
    "pearson_r": 0.5879,
    "pearson_p": 0.027,
    "log_freq_pearson_r": 0.6859,
    "log_freq_pearson_p": 0.0068,
    "spearman_rho": 0.7745,
    "spearman_p": 0.0011
  },
  "human_eval_frozen_samples": 300,
  "human_eval_individual_submissions": 0,
  "human_eval_paired_target": 300,
  "human_eval_individual_target": 600,
  "commercial_subset_total_rows": 2383,
  "commercial_real_public_hi_hg_rows": 0,
  "commercial_readiness_verdict": "RESEARCH_ONLY",
  "g8_preflight_passed": 4,
  "g8_preflight_total": 12,
  "g8_authorized_real_tickets": 0,
  "g8_target_real_tickets": 5000,
  "research_char_wb_near_dup_pairs": 87,
  "commercial_char_wb_near_dup_pairs": 70,
  "py310_pip_audit_packages": {
    "diskcache": {
      "version": "5.6.3",
      "count": 2
    },
    "filelock": {
      "version": "4.1.0",
      "count": 44
    },
    "pillow": {
      "version": "12.3.0",
      "count": 43
    },
    "transformers": {
      "version": "4.57.6",
      "count": 10
    }
  },
  "py310_pip_audit_entries": 99,
  "py310_pip_audit_unique_ids": 95,
  "default_runtime_policy": "HumanEscalationPolicy V3.1"
}
```