# CPU Inference Latency & Footprint Report (`G6`)

**Gate G6 Requirement:** Single-ticket warm CPU P95 latency `<= 150 ms`.
**Measurement Hardware:** Kaggle Xeon CPU environment (`seed=42`, `30` warm single-ticket forward passes + tokenization/feature extraction).

| Candidate | Architecture | `max_len` | Cold (ms) | Warm Mean (ms) | Warm P50 (ms) | Warm P95 (ms) | Warm P99 (ms) | G6 Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `baseline_hing_roberta_cls` | `concat` (`encoder_only`) | `128` | `—` | `—` | `67.20` (3-seed mean) | **`122.78`** (3-seed mean) | `—` | **PASS** |
| `v1_arm4_ml5x_full_ft_ep8` | `concat` (`encoder_only`) | `160` | `138.78` | `78.39` | `69.21` | **`125.79`** | `149.22` | **PASS** |
| `v2_arm4_hardmine_aug_dualstream` | `gated` (`full` Byte/Char-CNN) | `160` | `—` | `—` | `140.50` | **`199.81`** | `—` | **FAIL** (`+49.81 ms` over SLA) |
| `v3_arm3_dapt_mlm_cw035` | `concat` (`encoder_only`) | `160` | `225.40` | `88.82` | `82.22` | **`142.61`** | `146.10` | **PASS** |

**Key Profiling Finding:** Adding the dual-stream UTF-8 Byte-CNN + Unicode Char-CNN + gated fusion in V2 added `+71.29 ms` to warm P50 (`69.21 -> 140.50 ms`) and pushed P95 to `199.81 ms`, violating G6. Reverting to `encoder_only` (`concat`) in V3 restored compliance (`142.61 ms <= 150 ms`).
