# GAP-03 Candidate Model Accuracy-vs-Latency Comparison (`n = 1,000`)

All live benchmarks ran sequentially on the identical `1,000` held-out V5 ticket corpus (`750` `v5_natural_test` + `190` `v5_multilingual_test` + `60` `v5_unseen_org`, `batch_size = 1`, `threads = 4`, `torch.inference_mode()` unless noted).

---

## 1. Unified Accuracy–Latency–Size Frontier

| Model Candidate & Runtime | Params | Load (s) | Mean (ms) | P50 (ms) | **P95 (ms)** | P95 95% CI | Nat F1 | Multi F1 | Overall F1 | ECE | G6 (`<=150 ms`) |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| **`dual_stream_gated_muril` (ORT FP32)** | `238.4M` | `1.964` | **`43.596`** | `35.833` | **`92.794`** | `[85.935, 101.590]` | `0.8438` | **`0.7162`** | `0.8180` | `0.0344` | **`PASS`** |
| `dual_stream_gated_muril` (PyTorch FP32, `t=4`) | `238.4M` | `14.402` | `119.033` | `105.606` | `209.155` | `[196.899, 225.802]` | `0.8438` | `0.7162` | `0.8180` | `0.0344` | `FAILED` |
| `dual_stream_concat_muril` (PyTorch FP32) | `238.5M` | `18.527` | `122.456` | `109.949` | `200.898` | `[191.968, 208.876]` | `0.8403` | `0.7059` | `0.8092` | `0.0435` | `FAILED` |
| `dual_stream_concat_muril` (PyTorch INT8 Linear) | `238.5M` | `—` | `105.598` | `98.407` | `159.708` | `[154.584, 165.649]` | `0.1236` | `0.0709` | `0.1113` | `0.2553` | `FAILED` + Broken |
| **`muril_cls` (PyTorch FP32, encoder-only)** | `238.5M` | `11.586` | `65.992` | `55.111` | **`136.887`** | `[130.223, 144.447]` | `0.8443` | `0.7028` | `0.8167` | **`0.0244`** | **`PASS`** *(pure PyTorch)* |
| `muril_cls` (PyTorch INT8 Linear) | `238.5M` | `—` | `48.963` | `43.654` | `90.333` | `[85.801, 95.066]` | `0.0705` | `0.0371` | `0.0642` | `0.2519` | `PASS` lat / Broken |
| `hing_roberta_cls` (PyTorch FP32, encoder-only) | `279.0M` | `11.675` | `73.988` | `60.937` | `150.378` | `[143.010, 161.852]` | **`0.8680`** | **`0.7242`** | **`0.8394`** | `0.0288` | Borderline (`+0.38 ms`) |
| `hing_roberta_cls` (PyTorch INT8 Linear) | `279.0M` | `—` | `49.933` | `43.947` | `95.375` | `[86.256, 105.099]` | `0.8115` | `0.6215` | `0.7836` | `0.0930` | `PASS` (`-0.0565` Nat F1) |
| `distil_mbert_cls` (PyTorch FP32, 6-layer) | `135.7M` | `9.288` | `35.572` | `28.548` | `77.389` | `[70.892, 81.489]` | `0.7914` | `0.5060` | `0.7414` | `0.0291` | `PASS` *(low Multi F1)* |
| `distil_mbert_cls` (PyTorch INT8 Linear) | `135.7M` | `—` | `23.139` | `20.347` | `41.807` | `[39.946, 43.547]` | `0.7806` | `0.4871` | `0.7298` | `0.0360` | `PASS` *(low Multi F1)* |
| `char_cnn_script_only` (PyTorch FP32, no BERT) | `0.81M` | `0.036` | `49.832` | `47.282` | `67.047` | `[65.550, 70.136]` | `0.7412` | `0.4616` | `0.6903` | `0.0344` | `PASS` *(low quality)* |
| `ProductionHeuristicFallback` (`v3.1`, Python rules) | `0` | `<0.01` | `0.538` | `0.393` | **`1.365`** | `[1.229, 1.464]` | `0.4010` | `0.4554` | `0.4277` | — | **`PASS`** *(fast-tier emergency)* |
| `calibrated_linear_svm` *(historical `v8` record)* | Classical | — | — | — | `NOT_MEASURED` | — | `0.8332` | `0.6023` | — | `0.0330` *(Nat)* | No serialized `.joblib` in repo |

---

## 2. Engineering Architecture Takeaways

1. **Best Overall Neural CPU Deployment (`dual_stream_gated_muril` on ONNX Runtime FP32):**
   - `P95 = 92.794 ms` (`4.82x` faster mean latency than baseline, `100.0%` exact FP32 parity), preserves best dual-stream multilingual coverage (`0.7162`), and passes `G6 <= 150 ms` by `57.2 ms`.
2. **Best Pure-PyTorch Neural Fallback Without ONNX (`muril_cls` or `hing_roberta_cls`):**
   - Removing the `512 + 256` PyTorch BiGRUs lets **`muril_cls`** achieve **`P95 = 136.887 ms <= 150 ms`** in plain PyTorch FP32 (`nat_f1 = 0.8443`, `ece = 0.0244`).
   - **`hing_roberta_cls`** achieves the highest quality of all Seed-42 checkpoints (`nat_f1 = 0.8680`, `multi_f1 = 0.7242`, `ece = 0.0288`), sitting right on the pure-PyTorch `G6` boundary (`150.378 ms`, CI lower bound `143.010 ms`), and unlike MuRIL retains `0.8115` natural F1 even under PyTorch INT8 (`95.375 ms`), though still losing `0.1027` multilingual F1 if dynamically quantized.
3. **Why Lightweight / Non-BERT Alternatives Do Not Replace Primary Neural Tier:**
   - `distil_mbert_cls` (`77.389 ms` FP32 / `41.807 ms` INT8) loses `-0.210` multilingual F1 (`0.5060` vs `0.7162`).
   - `char_cnn_script_only` (`67.047 ms` FP32) loses `-0.255` multilingual F1 (`0.4616`) and STILL spends ~67 ms because `CharMorphologyEncoder` retains PyTorch's BiGRU streams.
   - `calibrated_linear_svm` remains historically documented (`0.8332` natural / `0.6023` multilingual), trails neural models by `0.114`–`0.122` multilingual F1, and has no persisted `.joblib` artifact on disk in this repository.

**Raw Evidence:** [`evidence/performance/gap03/model_comparison_n1000.json`](../evidence/performance/gap03/model_comparison_n1000.json), [`evidence/performance/gap03/fallback_n1000.json`](../evidence/performance/gap03/fallback_n1000.json), [`evidence/performance/gap03/exp_onnx.json`](../evidence/performance/gap03/exp_onnx.json)
