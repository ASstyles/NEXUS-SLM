# GAP-03 Optimization Results (`dual_stream_gated_muril`, `n = 1,000`)

All single-variable experiments ran sequentially on the identical `1,000` held-out V5 ticket corpus (`750` Natural + `190` Multilingual + `60` Unseen Org, `batch_size = 1`) after warmup, preserving `G6 <= 150.0 ms`.

---

## 1. Thread-Count Sweep (`n = 200` Balanced V5 Subset, PyTorch FP32)

| Intra-Op Threads (`torch.set_num_threads`) | Mean (ms) | P50 (ms) | P95 (ms) | P95 95% CI (ms) | P99 (ms) | Hardware Fit Note |
|---:|---:|---:|---:|---|---:|---|
| `1` | `171.907` | `157.662` | `296.299` | `[268.946, 364.652]` | `426.392` | Under-utilizes SIMD/cores |
| `2` | `142.273` | `133.714` | `227.994` | `[201.696, 250.303]` | `267.000` | Good scaling |
| **`4` (Optimal)** | **`140.328`** | **`130.032`** | **`216.285`** | `[200.204, 255.845]` | `269.139` | Matches `4` Intel i5-12450H P-cores; minimal cache contention |
| `6` | `159.104` | `144.820` | `260.879` | `[236.598, 286.252]` | `333.710` | Spills onto slower E-cores |
| `8` *(PyTorch default)* | `157.708` | `150.140` | `227.625` | `[221.500, 255.124]` | `326.671` | Hybrid P/E core scheduling jitter |
| `12` *(Logical max)* | `199.028` | `191.650` | `319.807` | `[279.330, 339.096]` | `378.591` | Severe Hyper-Threading/E-core thrashing |

---

## 2. Full `n = 1,000` Optimization Ablation Table (`dual_stream_gated_muril`)

| Configuration | Threads | Mean (ms) | P50 (ms) | P95 (ms) | P95 95% CI (ms) | P99 (ms) | Nat F1 | Multi F1 | Parity vs FP32 | G6 (`<=150 ms`) |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|---|
| 0. Baseline PyTorch FP32 (`torch.no_grad()`) | `8` | `210.339` | `194.624` | `336.340` | `[320.338, 357.252]` | `445.395` | `0.8438` | `0.7162` | `100.0%` (ref) | `FAILED` |
| 1. `torch.inference_mode()` + P-core cap | `4` | `119.033` | `105.606` | `209.155` | `[196.899, 225.802]` | `251.101` | `0.8438` | `0.7162` | `100.0%` (`Δ≤1e-5`) | `FAILED` |
| 2. PyTorch Dynamic INT8 (`{nn.Linear}`) | `4` | `96.698` | `89.183` | `154.321` | `[146.377, 160.569]` | `192.186` | **`0.1476`** | **`0.0871`** | `26.9%` *(catastrophic)* | `FAILED` + **UNSAFE** |
| 3. PyTorch Dynamic INT8 (`{nn.Linear, nn.GRU}`) | `4` | `167.120` | `149.081` | `289.007` | `[272.093, 307.472]` | `405.789` | **`0.1478`** | **`0.0871`** | `26.8%` *(catastrophic)* | `FAILED` + **UNSAFE** |
| **4. ONNX Runtime FP32 (`ORT_ENABLE_ALL`)** | **`4`** | **`43.596`** | **`35.833`** | **`92.794`** | **`[85.935, 101.590]`** | **`134.679`** | **`0.8438`** | **`0.7162`** | **`100.0%` (`Δ=1e-5`)** | **`PASS` (`-57.2 ms`)** |
| 5. ONNX Runtime Dynamic INT8 (all ops) | `4` | — | — | — | — | — | — | — | Error: `ConvInteger(10) NOT_IMPLEMENTED` | `FAILED_RUNTIME` |
| 6. ONNX Runtime Dynamic INT8 (`MatMul`/`Gemm`) | `4` | `19.537` | `16.646` | `39.356` | `[37.463, 41.127]` | `54.629` | **`0.2236`** | **`0.1204`** | `29.8%` *(catastrophic)* | `PASS` latency / **UNSAFE** |

---

## 3. Critical Scientific & Engineering Discoveries

1. **Quantization Code Defect Uncovered & Fixed ([multilingual_dual_stream.py](../src/models/multilingual_dual_stream.py)):** Applying `torch.ao.quantization.quantize_dynamic(model, {nn.Linear})` previously crashed with `AttributeError: 'function' object has no attribute 'dtype'` because quantized `DynamicLinear.weight` becomes a bound method. Added `_work_dtype()` helper so quantized forward passes execute cleanly.
2. **MuRIL Dynamic INT8 Sensitivity (Reproduced Across Both PyTorch & ORT):** Post-training Dynamic INT8 quantization of `google/muril-base-cased` Linear/`MatMul` weights collapses `v5_natural_test` Macro-F1 (`0.8438 -> 0.1476` PyTorch, `0.2236` ORT) because MuRIL activation outliers saturate symmetric dynamic INT8 ranges. Dynamic INT8 MUST NOT be deployed on MuRIL without QAT or outlier-aware calibration.
3. **GRU Quantization Hurts Latency:** Adding `nn.GRU` to PyTorch dynamic quantization increased P95 from `154.321 ms` to `289.007 ms` due to per-timestep quant/dequant overhead across `512 + 256` steps.
4. **ONNX Runtime FP32 Solves Both Bottlenecks With Exact Parity:** Exporting `dual_stream_gated_muril` (`13.68 s` export, `907.66 MB` FP32 graph, `1.964 s` ORT load time vs `43.57 s` / `14.402 s` PyTorch load, `+918.33 MB` RSS delta) and running via `onnxruntime 1.23.2` (`ORT_ENABLE_ALL`, `intra_op_num_threads=4`, `inter_op_num_threads=1`) drops **P95 latency by `-72.4%` (`336.340 ms -> 92.794 ms`)**, passes `G6 <= 150 ms` across all 4 sequential rounds (`[80.737, 108.620, 99.204, 87.632] ms`) and upper 95% CI (`101.590 ms`), and achieves **`100.0%` category, priority, and escalation agreement** (`max_confidence_diff = 1e-05`, sample logit diff `7e-06`).

**Raw Evidence:** [`evidence/performance/gap03/thread_sweep.json`](../evidence/performance/gap03/thread_sweep.json), [`evidence/performance/gap03/exp_inference_opt.json`](../evidence/performance/gap03/exp_inference_opt.json), [`evidence/performance/gap03/exp_quantize_int8.json`](../evidence/performance/gap03/exp_quantize_int8.json), [`evidence/performance/gap03/exp_onnx.json`](../evidence/performance/gap03/exp_onnx.json)
