# Model Comparison Report
**Generated (UTC):** `2026-12-26T14:17:51.745069+00:00`  
**Execution Environment:** `LOCAL_WORKSTATION` (is_kaggle=False)  
**Commit SHA:** `07406a2de3d7341a9ce9e0ee600526abce3c91ab`  
**Branch:** `feat/nexus-slm-ultimate-closure`

```json
{
  "gpu_preflight": {
    "schema_version": "gpu_preflight_v1",
    "generated_at_utc": "2026-12-26T14:10:20.104822+00:00",
    "cuda_available": true,
    "device": "cuda:0",
    "gpu_name": "NVIDIA GeForce RTX 2050",
    "total_vram_gb": 4.0,
    "free_vram_gb": 3.228,
    "precision_policy": "bf16",
    "probe_loss": 2.311054,
    "probe_loss_finite": true,
    "probe_step_ms": 1152.723,
    "peak_vram_mb": 18.61,
    "atomic_checkpoint_sha256": "227952e6c397046783904b521133c592a18c87f8166c91a147dd6c72ab226ad6",
    "checkpoint_recovery_verified": true,
    "model_strategies": {
      "muril_cls": {
        "mode": "frozen_encoder_or_linear_head_only",
        "batch_size": 8,
        "grad_accum_steps": 4,
        "gradient_checkpointing": true,
        "compromise_note": "GPU VRAM (3.23 GB) insufficient for full fine-tuning of muril_cls (requires ~10.0 GB). Do NOT relabel frozen-encoder probes as full fine-tuning."
      },
      "indicbert_v2_cls": {
        "mode": "frozen_encoder_or_linear_head_only",
        "batch_size": 8,
        "grad_accum_steps": 4,
        "gradient_checkpointing": true,
        "compromise_note": "GPU VRAM (3.23 GB) insufficient for full fine-tuning of indicbert_v2_cls (requires ~12.0 GB). Do NOT relabel frozen-encoder probes as full fine-tuning."
      },
      "hing_roberta_cls": {
        "mode": "frozen_encoder_or_linear_head_only",
        "batch_size": 8,
        "grad_accum_steps": 4,
        "gradient_checkpointing": true,
        "compromise_note": "GPU VRAM (3.23 GB) insufficient for full fine-tuning of hing_roberta_cls (requires ~8.0 GB). Do NOT relabel frozen-encoder probes as full fine-tuning."
      },
      "xlmr_cls": {
        "mode": "frozen_encoder_or_linear_head_only",
        "batch_size": 8,
        "grad_accum_steps": 4,
        "gradient_checkpointing": true,
        "compromise_note": "GPU VRAM (3.23 GB) insufficient for full fine-tuning of xlmr_cls (requires ~12.0 GB). Do NOT relabel frozen-encoder probes as full fine-tuning."
      },
      "distil_mbert_cls": {
        "mode": "frozen_encoder_or_linear_head_only",
        "batch_size": 8,
        "grad_accum_steps": 4,
        "gradient_checkpointing": true,
        "compromise_note": "GPU VRAM (3.23 GB) insufficient for full fine-tuning of distil_mbert_cls (requires ~6.0 GB). Do NOT relabel frozen-encoder probes as full fine-tuning."
      }
    }
  },
  "models_5seed": {
    "calibrated_linear_svm": {
      "is_deterministic_baseline": true,
      "v5_natural_test_macro_f1": {
        "n": 4,
        "mean": 0.8332,
        "std": 0.0,
        "min": 0.8332,
        "max": 0.8332,
        "ci95_low": 0.8332,
        "ci95_high": 0.8332
      },
      "v5_unseen_org_macro_f1": {
        "n": 4,
        "mean": 0.7977,
        "std": 0.0,
        "min": 0.7977,
        "max": 0.7977,
        "ci95_low": 0.7977,
        "ci95_high": 0.7977
      },
      "v5_future_time_macro_f1": {
        "n": 4,
        "mean": 0.2943,
        "std": 0.0,
        "min": 0.2943,
        "max": 0.2943,
        "ci95_low": 0.2943,
        "ci95_high": 0.2943
      },
      "v5_multilingual_test_macro_f1": {
        "n": 4,
        "mean": 0.6023,
        "std": 0.0,
        "min": 0.6023,
        "max": 0.6023,
        "ci95_low": 0.6023,
        "ci95_high": 0.6023
      },
      "v5_challenge_macro_f1": {
        "n": 4,
        "mean": 0.3304,
        "std": 0.0,
        "min": 0.3304,
        "max": 0.3304,
        "ci95_low": 0.3304,
        "ci95_high": 0.3304
      }
    },
    "char_cnn_script_only": {
      "is_deterministic_baseline": false,
      "v5_natural_test_macro_f1": {
        "n": 4,
        "mean": 0.7395,
        "std": 0.0131,
        "min": 0.7225,
        "max": 0.7543,
        "ci95_low": 0.7187,
        "ci95_high": 0.7602
      },
      "v5_unseen_org_macro_f1": {
        "n": 4,
        "mean": 0.7012,
        "std": 0.0393,
        "min": 0.6452,
        "max": 0.7373,
        "ci95_low": 0.6386,
        "ci95_high": 0.7637
      },
      "v5_future_time_macro_f1": {
        "n": 4,
        "mean": 0.3453,
        "std": 0.0069,
        "min": 0.3376,
        "max": 0.3532,
        "ci95_low": 0.3343,
        "ci95_high": 0.3563
      },
      "v5_multilingual_test_macro_f1": {
        "n": 4,
        "mean": 0.48,
        "std": 0.0387,
        "min": 0.4474,
        "max": 0.5354,
        "ci95_low": 0.4184,
        "ci95_high": 0.5415
      },
      "v5_challenge_macro_f1": {
        "n": 4,
        "mean": 0.2046,
        "std": 0.0138,
        "min": 0.1874,
        "max": 0.221,
        "ci95_low": 0.1827,
        "ci95_high": 0.2266
      }
    },
    "muril_cls": {
      "is_deterministic_baseline": false,
      "v5_natural_test_macro_f1": {
        "n": 5,
        "mean": 0.8431,
        "std": 0.008,
        "min": 0.8309,
        "max": 0.8525,
        "ci95_low": 0.8331,
        "ci95_high": 0.8531
      },
      "v5_unseen_org_macro_f1": {
        "n": 5,
        "mean": 0.7463,
        "std": 0.0345,
        "min": 0.702,
        "max": 0.7839,
        "ci95_low": 0.7034,
        "ci95_high": 0.7891
      },
      "v5_future_time_macro_f1": {
        "n": 5,
        "mean": 0.3843,
        "std": 0.0416,
        "min": 0.3214,
        "max": 0.4377,
        "ci95_low": 0.3327,
        "ci95_high": 0.4359
      },
      "v5_multilingual_test_macro_f1": {
        "n": 5,
        "mean": 0.7322,
        "std": 0.0179,
        "min": 0.7028,
        "max": 0.7459,
        "ci95_low": 0.71,
        "ci95_high": 0.7545
      },
      "v5_challenge_macro_f1": {
        "n": 5,
        "mean": 0.4514,
        "std": 0.017,
        "min": 0.4349,
        "max": 0.4748,
        "ci95_low": 0.4303,
        "ci95_high": 0.4725
      }
    },
    "hing_roberta_cls": {
      "is_deterministic_baseline": false,
      "v5_natural_test_macro_f1": {
        "n": 5,
        "mean": 0.8657,
        "std": 0.0049,
        "min": 0.8594,
        "max": 0.8722,
        "ci9
```