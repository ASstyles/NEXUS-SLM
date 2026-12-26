# Five-Seed Reproducibility Report
**Generated (UTC):** `2026-12-26T14:17:51.745069+00:00`  
**Execution Environment:** `LOCAL_WORKSTATION` (is_kaggle=False)  
**Commit SHA:** `07406a2de3d7341a9ce9e0ee600526abce3c91ab`  
**Branch:** `feat/nexus-slm-ultimate-closure`

```json
{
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
      "ci95_low": 0.8596,
      "ci95_high": 0.8717
    },
    "v5_unseen_org_macro_f1": {
      "n": 5,
      "mean": 0.8054,
      "std": 0.0404,
      "min": 0.7565,
      "max": 0.8505,
      "ci95_low": 0.7553,
      "ci95_high": 0.8556
    },
    "v5_future_time_macro_f1": {
      "n": 5,
      "mean": 0.4017,
      "std": 0.0299,
      "min": 0.358,
      "max": 0.4368,
      "ci95_low": 0.3646,
      "ci95_high": 0.4387
    },
    "v5_multilingual_test_macro_f1": {
      "n": 5,
      "mean": 0.7347,
      "std": 0.016,
      "min": 0.7187,
      "max": 0.7521,
      "ci95_low": 0.7149,
      "ci95_high": 0.7545
    },
    "v5_challenge_macro_f1": {
      "n": 5,
      "mean": 0.4306,
      "std": 0.0236,
      "min": 0.3978,
      "max": 0.454,
      "ci95_low": 0.4012,
      "ci95_high": 0.4599
    }
  },
  "dual_stream_gated_muril": {
    "is_deterministic_baseline": false,
    "v5_natural_test_macro_f1": {
      "n": 5,
      "mean": 0.8348,
      "std": 0.0102,
      "min": 0.8214,
      "max": 0.8438,
      "ci95_low": 0.8221,
      "ci95_high": 0.8475
    },
    "v5_unseen_org_macro_f1": {
      "n": 5,
      "mean": 0.7395,
      "std": 0.0201,
      "min": 0.7193,
      "max": 0.7614,
      "ci95_low": 0.7146,
      "ci95_high": 0.7645
    },
    "v5_future_time_macro_f1": {
      "n": 5,
      "mean": 0.406,
      "std": 0.0537,
      "min": 0.3466,
      "max": 0.4872,
      "ci95_low": 0.3394,
      "ci95_high": 0.4726
    },
    "v5_multilingual_test_macro_f1": {
      "n": 5,
      "mean": 0.716,
      "std": 0.0205,
      "min": 0.6916,
      "max": 0.7482,
      "ci95_low": 0.6906,
      "ci95_high": 0.7414
    },
    "v5_challenge_macro_f1": {
      "n": 5,
      "mean": 0.429,
      "std": 0.0106,
      "min": 0.4202,
      "max": 0.4462,
      "ci95_low": 0.4158,
      "ci95_high": 0.4422
    }
  },
  "dual_stream_concat_muril": {
    "is_deterministic_baseline": false,
    "v5_natural_test_macro_f1": {
      "n": 5,
      "mean": 0.8385,
      "std": 0.0091,
      "min": 0.8246,
      "max": 0.849,
      "ci95_low": 0.8272,
      "ci95_high": 0.8497
    },
    "v5_unseen_org_macro_f1": {
      "n": 5,
      "mean": 0.782,
      "std": 0.0311,
      "min": 0.7411,
      "max": 0.8185,
      "ci95_low": 0.7433,
      "ci95_high": 0.8206
    },
    "v5_future_time_macro_f1": {
      "n": 5,
      "mean": 0.3432,
      "std": 0.0345,
      "min": 0.3189,
      "max": 0.4006,
      "ci95_low": 0.3003,
      "ci95_high": 0.386
    },
    "v5_multilingual_test_macro_f1": {
      "n": 5,
      "mean": 0.7177,
      "std": 0.0362,
      "min": 0.664,
      "max": 0.7529,
      "ci95_low": 0.6727,
      "ci95_high": 0.7627
    },
    "v5_challenge_macro_f1": {
      "n": 5,
 
```