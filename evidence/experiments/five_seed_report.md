# NEXUS-SLM Five-Seed Experimental Validation Report

**Validation Status:** `COMPLETE (20 / 20 TARGET TRANSFORMER EXPERIMENTS VERIFIED)`  
**Target Transformer Finalists (4 × 5 = 20):** `['muril_cls', 'hing_roberta_cls', 'dual_stream_gated_muril', 'dual_stream_concat_muril']`  
**Canonical Seeds:** `[7, 42, 99, 1337, 2026]`  
**Generated (UTC):** `2026-12-15T19:53:02.762986+00:00`

> **Statistical Note:** Mean, sample standard deviation (`ddof=1`), Min, Max, and 95% Student's $t$ confidence intervals (`df = n_seeds - 1`) characterize variability across **training random seeds** on fixed held-out V5 evaluation splits, not independent test datasets. `calibrated_linear_svm` uses deterministic convex optimization (`std = 0.0`) and is reported strictly as a non-stochastic reference.

## 1. Aggregated V5 Natural Test Summary (Mean +/- Std, [Min, Max], 95% t-CI)

| Model | Seeds | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | P50 / P95 / P99 Latency (ms) | Peak VRAM (MB) |
|---|---:|---|---|---|---|---|---|---|---|
| `calibrated_linear_svm` | 4 | 0.8387 +/- 0.0000 [0.8387, 0.8387] | 0.8410 +/- 0.0000 [0.8410, 0.8410] | 0.8321 +/- 0.0000 [0.8321, 0.8321] | 0.8332 +/- 0.0000 [0.8332, 0.8332] | 0.8369 +/- 0.0000 [0.8369, 0.8369] | 10.97 / 16.72 / 18.48 | 0.0 |
| `char_cnn_script_only` | 4 | 0.7563 +/- 0.0120 [0.7372, 0.7755] | 0.7523 +/- 0.0119 [0.7333, 0.7712] | 0.7426 +/- 0.0125 [0.7227, 0.7625] | 0.7395 +/- 0.0131 [0.7187, 0.7602] | 0.7528 +/- 0.0126 [0.7328, 0.7728] | 95.15 / 165.63 / 198.59 | 233.3 |
| `muril_cls` | 5 | 0.8483 +/- 0.0085 [0.8377, 0.8589] | 0.8487 +/- 0.0075 [0.8393, 0.8580] | 0.8427 +/- 0.0069 [0.8341, 0.8513] | 0.8431 +/- 0.0080 [0.8331, 0.8531] | 0.8477 +/- 0.0085 [0.8371, 0.8582] | 66.65 / 110.67 / 144.51 | 1590.3 |
| `hing_roberta_cls` | 5 | 0.8691 +/- 0.0048 [0.8631, 0.8751] | 0.8724 +/- 0.0044 [0.8670, 0.8779] | 0.8623 +/- 0.0058 [0.8551, 0.8696] | 0.8657 +/- 0.0049 [0.8596, 0.8717] | 0.8683 +/- 0.0048 [0.8624, 0.8743] | 67.20 / 122.78 / 142.23 | 1670.5 |
| `dual_stream_gated_muril` | 5 | 0.8403 +/- 0.0106 [0.8271, 0.8534] | 0.8429 +/- 0.0090 [0.8317, 0.8542] | 0.8340 +/- 0.0072 [0.8251, 0.8428] | 0.8348 +/- 0.0102 [0.8221, 0.8475] | 0.8394 +/- 0.0103 [0.8266, 0.8522] | 126.90 / 172.51 / 203.50 | 1594.7 |
| `dual_stream_concat_muril` | 5 | 0.8466 +/- 0.0062 [0.8390, 0.8543] | 0.8452 +/- 0.0067 [0.8369, 0.8535] | 0.8367 +/- 0.0102 [0.8240, 0.8494] | 0.8385 +/- 0.0091 [0.8272, 0.8497] | 0.8455 +/- 0.0072 [0.8365, 0.8545] | 123.71 / 167.35 / 206.76 | 1595.5 |

## 2. Generalization Across Held-Out Splits (Macro F1 Mean +/- Std)

| Model | `v5_natural_test` | `v5_unseen_org` | `v5_future_time` | `v5_multilingual_test` | `v5_challenge` |
|---|---|---|---|---|---|
| `calibrated_linear_svm` | 0.8332 +/- 0.0000 | 0.7977 +/- 0.0000 | 0.2943 +/- 0.0000 | 0.6023 +/- 0.0000 | 0.3304 +/- 0.0000 |
| `char_cnn_script_only` | 0.7395 +/- 0.0131 | 0.7012 +/- 0.0393 | 0.3453 +/- 0.0069 | 0.4800 +/- 0.0387 | 0.2046 +/- 0.0138 |
| `muril_cls` | 0.8431 +/- 0.0080 | 0.7463 +/- 0.0345 | 0.3843 +/- 0.0416 | 0.7322 +/- 0.0179 | 0.4514 +/- 0.0170 |
| `hing_roberta_cls` | 0.8657 +/- 0.0049 | 0.8054 +/- 0.0404 | 0.4017 +/- 0.0299 | 0.7347 +/- 0.0160 | 0.4306 +/- 0.0236 |
| `dual_stream_gated_muril` | 0.8348 +/- 0.0102 | 0.7395 +/- 0.0201 | 0.4060 +/- 0.0537 | 0.7160 +/- 0.0205 | 0.4290 +/- 0.0106 |
| `dual_stream_concat_muril` | 0.8385 +/- 0.0091 | 0.7820 +/- 0.0311 | 0.3432 +/- 0.0345 | 0.7177 +/- 0.0362 | 0.4195 +/- 0.0308 |

## 3. Per-Seed Breakdown (`v5_natural_test`)

| Model | Seed | Hardware / Precision | Accuracy | Macro F1 | Weighted F1 | JSON Validity | Exact Match | P50 / P95 Latency (ms) | VRAM (MB) |
|---|---:|---|---|---|---|---|---|---|---|
| `calibrated_linear_svm` | 7 | cpu (fp32) | 0.8387 | 0.8332 | 0.8369 | 1.0000 | 0.5187 | 10.97 / 16.72 | None |
| `calibrated_linear_svm` | 42 | cpu (fp32) | 0.8387 | 0.8332 | 0.8369 | 1.0000 | 0.5187 | N/A | None |
| `calibrated_linear_svm` | 1337 | cpu (fp32) | 0.8387 | 0.8332 | 0.8369 | 1.0000 | 0.5187 | N/A | None |
| `calibrated_linear_svm` | 2026 | cpu (fp32) | 0.8387 | 0.8332 | 0.8369 | 1.0000 | 0.5187 | N/A | None |
| `char_cnn_script_only` | 7 | NVIDIA GeForce RTX 2050 (fp16_gradscaler) | 0.7707 | 0.7543 | 0.7670 | 1.0000 | 0.3613 | 133.39 / 272.43 | 341.1 |
| `char_cnn_script_only` | 42 | cuda:0 (fp16_gradscaler) | 0.7560 | 0.7412 | 0.7545 | 1.0000 | 0.3707 | 56.91 / 58.84 | 197.4 |
| `char_cnn_script_only` | 1337 | cuda:0 (fp16_gradscaler) | 0.7413 | 0.7225 | 0.7364 | 1.0000 | 0.3587 | N/A | 197.4 |
| `char_cnn_script_only` | 2026 | cuda:0 (fp16_gradscaler) | 0.7573 | 0.7399 | 0.7533 | 1.0000 | 0.3707 | N/A | 197.4 |
| `muril_cls` | 7 | Tesla T4 (fp16_gradscaler) | 0.8560 | 0.8525 | 0.8554 | 1.0000 | 0.5733 | 64.99 / 109.32 | 1622.0 |
| `muril_cls` | 42 | cuda:0 (fp16_gradscaler) | 0.8533 | 0.8443 | 0.8524 | 1.0000 | 0.5853 | 68.97 / 113.86 | 1566.0 |
| `muril_cls` | 99 | Tesla T4 (fp16_gradscaler) | 0.8453 | 0.8408 | 0.8447 | 1.0000 | 0.5667 | 65.99 / 108.84 | 1616.5 |
| `muril_cls` | 1337 | cuda:0 (fp16_gradscaler) | 0.8520 | 0.8470 | 0.8517 | 1.0000 | 0.5853 | N/A | 1577.0 |
| `muril_cls` | 2026 | cuda:0 (fp16_gradscaler) | 0.8347 | 0.8309 | 0.8342 | 1.0000 | 0.5667 | N/A | 1570.0 |
| `hing_roberta_cls` | 7 | Tesla T4 (fp16_gradscaler) | 0.8760 | 0.8722 | 0.8751 | 1.0000 | 0.5920 | 67.66 / 133.13 | 1702.5 |
| `hing_roberta_cls` | 42 | cuda:0 (fp16_gradscaler) | 0.8707 | 0.8680 | 0.8702 | 1.0000 | 0.5840 | 67.12 / 117.84 | 1644.5 |
| `hing_roberta_cls` | 99 | Tesla T4 (fp16_gradscaler) | 0.8680 | 0.8657 | 0.8674 | 1.0000 | 0.5773 | 66.83 / 117.38 | 1698.5 |
| `hing_roberta_cls` | 1337 | cuda:0 (fp16_gradscaler) | 0.8680 | 0.8630 | 0.8668 | 1.0000 | 0.6053 | N/A | 1654.5 |
| `hing_roberta_cls` | 2026 | cuda:0 (fp16_gradscaler) | 0.8627 | 0.8594 | 0.8621 | 1.0000 | 0.5947 | N/A | 1652.5 |
| `dual_stream_gated_muril` | 7 | Tesla T4 (fp16_gradscaler) | 0.8333 | 0.8268 | 0.8314 | 1.0000 | 0.5373 | 122.77 / 166.90 | 1626.9 |
| `dual_stream_gated_muril` | 42 | cuda:0 (fp16_gradscaler) | 0.8507 | 0.8438 | 0.8497 | 1.0000 | 0.5680 | 132.84 / 176.73 | 1568.9 |
| `dual_stream_gated_muril` | 99 | Tesla T4 (fp16_gradscaler) | 0.8467 | 0.8438 | 0.8458 | 1.0000 | 0.5680 | 125.10 / 173.91 | 1620.9 |
| `dual_stream_gated_muril` | 1337 | cuda:0 (fp16_gradscaler) | 0.8453 | 0.8384 | 0.8445 | 1.0000 | 0.6000 | N/A | 1581.9 |
| `dual_stream_gated_muril` | 2026 | cuda:0 (fp16_gradscaler) | 0.8253 | 0.8214 | 0.8256 | 1.0000 | 0.5413 | N/A | 1574.9 |
| `dual_stream_concat_muril` | 7 | Tesla T4 (fp16_gradscaler) | 0.8533 | 0.8490 | 0.8540 | 1.0000 | 0.5640 | 117.97 / 157.61 | 1627.7 |
| `dual_stream_concat_muril` | 42 | cuda:0 (fp16_gradscaler) | 0.8493 | 0.8403 | 0.8476 | 1.0000 | 0.5427 | 130.51 / 178.69 | 1569.7 |
| `dual_stream_concat_muril` | 99 | Tesla T4 (fp16_gradscaler) | 0.8373 | 0.8246 | 0.8347 | 1.0000 | 0.5627 | 122.66 / 165.75 | 1621.7 |
| `dual_stream_concat_muril` | 1337 | cuda:0 (fp16_gradscaler) | 0.8493 | 0.8425 | 0.8483 | 1.0000 | 0.5827 | N/A | 1582.7 |
| `dual_stream_concat_muril` | 2026 | cuda:0 (fp16_gradscaler) | 0.8440 | 0.8359 | 0.8429 | 1.0000 | 0.5680 | N/A | 1575.7 |

## 4. Target 4 × 5 Transformer Experiment Matrix Status

| Model | Seed 7 | Seed 42 | Seed 99 | Seed 1337 | Seed 2026 |
|---|---|---|---|---|---|
| `muril_cls` | VERIFIED | VERIFIED | VERIFIED | VERIFIED | VERIFIED |
| `hing_roberta_cls` | VERIFIED | VERIFIED | VERIFIED | VERIFIED | VERIFIED |
| `dual_stream_gated_muril` | VERIFIED | VERIFIED | VERIFIED | VERIFIED | VERIFIED |
| `dual_stream_concat_muril` | VERIFIED | VERIFIED | VERIFIED | VERIFIED | VERIFIED |

## 5. Promotion Gate Assessment (`docs/MODEL_PROMOTION_POLICY.md`)

- **Best Overall Performer (`v5_natural_test` & `v5_unseen_org`):** `hing_roberta_cls` leads on Natural (`0.8657 +/- 0.0049` across `[7, 42, 99, 1337, 2026]`) and Unseen-Org (`0.8054 +/- 0.0404`).
- **Five-Seed Reproducibility Gate (`G7`):** `20 / 20` target transformer experiments VERIFIED (`PASS`).
- **`dual_stream_gated_muril` Status (`EXPERIMENTAL_NOT_PROMOTED`):** `v5_unseen_org` mean `0.7395` (`v5_multilingual_test` mean `0.7160` < `0.85` `G2` threshold); `G6` CPU latency (`<= 150 ms`) is satisfied via `GAP-03` ONNX Runtime FP32 (`P95 = 92.794 ms` on local `n = 1,000` CPU cohort) while `G5` external human evaluation (`0 / 300`) and `GAP-04` authorized staging/production pilot remain pending.

## 6. Machine-Readable Artifacts & Checksums

- `experiments/five_seed_results.json` — Complete per-seed metrics, per-class F1, confusion matrices, JSON validity, structured extraction, latency percentiles, and aggregated 95% confidence intervals.
- `experiments/five_seed_comparison.csv` — Tabular seed-by-seed comparison across evaluation splits.
- `experiments/seed_manifest.json` — Dataset/config SHA-256 locks, seed configuration snapshots, checkpoint SHA-256 checksums, and per-run log paths.
- `experiments/experiment_matrix.json` — Canonical 4 × 5 transformer verification ledger.
