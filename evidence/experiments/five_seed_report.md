# NEXUS-SLM Five-Seed Experimental Validation Report

**Validation Status:** `PRELIMINARY — PARTIAL (12 / 20 TARGET TRANSFORMER RUNS VERIFIED; Completed=[42, 1337, 2026], Pending Cloud GPU=[7, 99])`  
**Target Transformer Finalists (4 × 5 = 20):** `['muril_cls', 'hing_roberta_cls', 'dual_stream_gated_muril', 'dual_stream_concat_muril']`  
**Canonical Seeds:** `[7, 42, 99, 1337, 2026]`  
**Generated (UTC):** `2026-12-14T09:50:34.840901+00:00`

> **Statistical Note:** Mean, sample standard deviation (`ddof=1`), Min, Max, and 95% Student's $t$ confidence intervals (`df = n_seeds - 1`) characterize variability across **training random seeds** on fixed held-out V5 evaluation splits, not independent test datasets. `calibrated_linear_svm` uses deterministic convex optimization (`std = 0.0`) and is reported strictly as a non-stochastic reference.

## 1. Aggregated V5 Natural Test Summary (Mean +/- Std, [Min, Max], 95% t-CI)

| Model | Seeds | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | P50 / P95 / P99 Latency (ms) | Peak VRAM (MB) |
|---|---:|---|---|---|---|---|---|---|---|
| `calibrated_linear_svm` | 4 | 0.8387 +/- 0.0000 [0.8387, 0.8387] | 0.8410 +/- 0.0000 [0.8410, 0.8410] | 0.8321 +/- 0.0000 [0.8321, 0.8321] | 0.8332 +/- 0.0000 [0.8332, 0.8332] | 0.8369 +/- 0.0000 [0.8369, 0.8369] | 10.97 / 16.72 / 18.48 | 0.0 |
| `char_cnn_script_only` | 4 | 0.7563 +/- 0.0120 [0.7372, 0.7755] | 0.7523 +/- 0.0119 [0.7333, 0.7712] | 0.7426 +/- 0.0125 [0.7227, 0.7625] | 0.7395 +/- 0.0131 [0.7187, 0.7602] | 0.7528 +/- 0.0126 [0.7328, 0.7728] | 95.15 / 165.63 / 198.59 | 233.3 |
| `muril_cls` | 3 | 0.8467 +/- 0.0104 [0.8209, 0.8725] | 0.8470 +/- 0.0085 [0.8259, 0.8682] | 0.8400 +/- 0.0063 [0.8243, 0.8556] | 0.8407 +/- 0.0086 [0.8193, 0.8622] | 0.8461 +/- 0.0103 [0.8205, 0.8717] | 68.97 / 113.86 / 146.89 | 1571.0 |
| `hing_roberta_cls` | 3 | 0.8671 +/- 0.0041 [0.8570, 0.8772] | 0.8696 +/- 0.0026 [0.8631, 0.8761] | 0.8603 +/- 0.0058 [0.8458, 0.8748] | 0.8635 +/- 0.0043 [0.8527, 0.8742] | 0.8664 +/- 0.0041 [0.8563, 0.8765] | 67.12 / 117.84 / 142.25 | 1650.5 |
| `dual_stream_gated_muril` | 3 | 0.8404 +/- 0.0134 [0.8072, 0.8737] | 0.8431 +/- 0.0097 [0.8190, 0.8672] | 0.8335 +/- 0.0081 [0.8134, 0.8537] | 0.8345 +/- 0.0117 [0.8055, 0.8636] | 0.8399 +/- 0.0127 [0.8084, 0.8714] | 132.84 / 176.73 / 209.59 | 1575.2 |
| `dual_stream_concat_muril` | 3 | 0.8475 +/- 0.0031 [0.8399, 0.8551] | 0.8455 +/- 0.0031 [0.8377, 0.8533] | 0.8371 +/- 0.0035 [0.8285, 0.8457] | 0.8396 +/- 0.0034 [0.8312, 0.8479] | 0.8463 +/- 0.0029 [0.8390, 0.8536] | 130.51 / 178.69 / 224.40 | 1576.0 |

## 2. Generalization Across Held-Out Splits (Macro F1 Mean +/- Std)

| Model | `v5_natural_test` | `v5_unseen_org` | `v5_future_time` | `v5_multilingual_test` | `v5_challenge` |
|---|---|---|---|---|---|
| `calibrated_linear_svm` | 0.8332 +/- 0.0000 | 0.7977 +/- 0.0000 | 0.2943 +/- 0.0000 | 0.6023 +/- 0.0000 | 0.3304 +/- 0.0000 |
| `char_cnn_script_only` | 0.7395 +/- 0.0131 | 0.7012 +/- 0.0393 | 0.3453 +/- 0.0069 | 0.4800 +/- 0.0387 | 0.2046 +/- 0.0138 |
| `muril_cls` | 0.8407 +/- 0.0086 | 0.7389 +/- 0.0416 | 0.3640 +/- 0.0372 | 0.7256 +/- 0.0217 | 0.4544 +/- 0.0200 |
| `hing_roberta_cls` | 0.8635 +/- 0.0043 | 0.8067 +/- 0.0324 | 0.3851 +/- 0.0255 | 0.7232 +/- 0.0041 | 0.4348 +/- 0.0188 |
| `dual_stream_gated_muril` | 0.8345 +/- 0.0117 | 0.7390 +/- 0.0191 | 0.3781 +/- 0.0360 | 0.7187 +/- 0.0284 | 0.4262 +/- 0.0052 |
| `dual_stream_concat_muril` | 0.8396 +/- 0.0034 | 0.7715 +/- 0.0331 | 0.3216 +/- 0.0029 | 0.7239 +/- 0.0226 | 0.4395 +/- 0.0166 |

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
| `muril_cls` | 42 | cuda:0 (fp16_gradscaler) | 0.8533 | 0.8443 | 0.8524 | 1.0000 | 0.5853 | 68.97 / 113.86 | 1566.0 |
| `muril_cls` | 1337 | cuda:0 (fp16_gradscaler) | 0.8520 | 0.8470 | 0.8517 | 1.0000 | 0.5853 | N/A | 1577.0 |
| `muril_cls` | 2026 | cuda:0 (fp16_gradscaler) | 0.8347 | 0.8309 | 0.8342 | 1.0000 | 0.5667 | N/A | 1570.0 |
| `hing_roberta_cls` | 42 | cuda:0 (fp16_gradscaler) | 0.8707 | 0.8680 | 0.8702 | 1.0000 | 0.5840 | 67.12 / 117.84 | 1644.5 |
| `hing_roberta_cls` | 1337 | cuda:0 (fp16_gradscaler) | 0.8680 | 0.8630 | 0.8668 | 1.0000 | 0.6053 | N/A | 1654.5 |
| `hing_roberta_cls` | 2026 | cuda:0 (fp16_gradscaler) | 0.8627 | 0.8594 | 0.8621 | 1.0000 | 0.5947 | N/A | 1652.5 |
| `dual_stream_gated_muril` | 42 | cuda:0 (fp16_gradscaler) | 0.8507 | 0.8438 | 0.8497 | 1.0000 | 0.5680 | 132.84 / 176.73 | 1568.9 |
| `dual_stream_gated_muril` | 1337 | cuda:0 (fp16_gradscaler) | 0.8453 | 0.8384 | 0.8445 | 1.0000 | 0.6000 | N/A | 1581.9 |
| `dual_stream_gated_muril` | 2026 | cuda:0 (fp16_gradscaler) | 0.8253 | 0.8214 | 0.8256 | 1.0000 | 0.5413 | N/A | 1574.9 |
| `dual_stream_concat_muril` | 42 | cuda:0 (fp16_gradscaler) | 0.8493 | 0.8403 | 0.8476 | 1.0000 | 0.5427 | 130.51 / 178.69 | 1569.7 |
| `dual_stream_concat_muril` | 1337 | cuda:0 (fp16_gradscaler) | 0.8493 | 0.8425 | 0.8483 | 1.0000 | 0.5827 | N/A | 1582.7 |
| `dual_stream_concat_muril` | 2026 | cuda:0 (fp16_gradscaler) | 0.8440 | 0.8359 | 0.8429 | 1.0000 | 0.5680 | N/A | 1575.7 |

## 4. Target 4 × 5 Transformer Experiment Matrix Status

| Model | Seed 7 | Seed 42 | Seed 99 | Seed 1337 | Seed 2026 |
|---|---|---|---|---|---|
| `muril_cls` | BLOCKED_EXTERNAL_COMPUTE | VERIFIED | BLOCKED_EXTERNAL_COMPUTE | VERIFIED | VERIFIED |
| `hing_roberta_cls` | BLOCKED_EXTERNAL_COMPUTE | VERIFIED | BLOCKED_EXTERNAL_COMPUTE | VERIFIED | VERIFIED |
| `dual_stream_gated_muril` | BLOCKED_EXTERNAL_COMPUTE | VERIFIED | BLOCKED_EXTERNAL_COMPUTE | VERIFIED | VERIFIED |
| `dual_stream_concat_muril` | BLOCKED_EXTERNAL_COMPUTE | VERIFIED | BLOCKED_EXTERNAL_COMPUTE | VERIFIED | VERIFIED |

## 5. Promotion Gate Assessment (`docs/MODEL_PROMOTION_POLICY.md`)

- **Best Overall Performer (`v5_natural_test` & `v5_unseen_org`):** `hing_roberta_cls` leads on Natural (`0.8635 +/- 0.0043` across `[42, 1337, 2026]`) and Unseen-Org (`0.8067 +/- 0.0324`).
- **`dual_stream_gated_muril` Status (`EXPERIMENTAL_NOT_PROMOTED`):** Currently clears neither `G2` (`v5_unseen_org` mean `0.7390` vs `calibrated_linear_svm` `0.7977`), `G6` (`CPU P95 = 176.73 ms > 150 ms` on seed=42), `G7` (`3/5` seeds), nor `>= 0.80` uncoupled `escalation_recall` on all seeds (`seed=1337` = `0.7987`).

## 6. Machine-Readable Artifacts & Checksums

- `experiments/five_seed_results.json` — Complete per-seed metrics, per-class F1, confusion matrices, JSON validity, structured extraction, latency percentiles, and aggregated 95% confidence intervals.
- `experiments/five_seed_comparison.csv` — Tabular seed-by-seed comparison across evaluation splits.
- `experiments/seed_manifest.json` — Dataset/config SHA-256 locks, seed configuration snapshots, checkpoint SHA-256 checksums, and per-run log paths.
- `experiments/experiment_matrix.json` — Canonical 4 × 5 transformer verification ledger.
