# GAP-03 Final Remediation Report: Neural CPU Inference & Runtime Integration

**Gap ID:** `GAP-03`  
**Status:** **`COMPLETED` (`G6` CPU Latency Gate REMEDIATED via ONNX Runtime FP32 + P-Core Thread Tuning)**  
**Target Model:** `dual_stream_gated_muril`  
**Hardware:** `12th Gen Intel(R) Core(TM) i5-12450H` (`8` physical cores: 4 P-cores + 4 E-cores, `12` logical CPUs), `15.65 GB` RAM, `Windows 10`, `Python 3.10.11`, `torch 2.14.1+cpu`, `onnxruntime 1.23.2`

---

## 1. Executive Summary

| Dimension | Pre-GAP-03 Baseline | Post-GAP-03 Remediated Result | Delta / Status |
|---|---|---|---|
| Evaluation Corpus | `n = 18` prompts | `n = 1,000` real held-out V5 tickets | `55.6x` larger evaluation cohort |
| Baseline PyTorch FP32 (`t = 8`, `no_grad`) | `P95 = 155.644 ms` (`n = 18`) | `P95 = 336.340 ms` (`n = 1,000`, CI `[320.338, 357.252]`) | True CPU bottleneck exposed |
| Best Pure-PyTorch FP32 (`t = 4`, `inference_mode`) | `—` | `P95 = 209.155 ms` (CI `[196.899, 225.802]`) | `-37.8%` vs baseline, still `FAILED G6` |
| **ONNX Runtime FP32 (`t = 4`, `ORT_ENABLE_ALL`)** | `—` | **`P95 = 92.794 ms`** (`CI [85.935, 101.590]`, `mean = 43.596 ms`) | **`-72.4%` (`3.62x` P95 speedup), `PASSES G6 <= 150 ms`** |
| Quality Preservation (`n = 1,000`) | Ref `Nat F1 = 0.8438`, `Multi F1 = 0.7162` | `Nat F1 = 0.8438`, `Multi F1 = 0.7162`, **`100.0%` agreement** | `0.0000` F1 loss (`max_conf_diff = 1e-05`) |
| Cold Load Latency (`s`) | `43.570 s` (PyTorch HF + LoRA merge) | `1.964 s` (ONNX Runtime FP32) | **`22.2x` faster startup** |
| Fallback Fast-Tier Engine (`v3.1`) | `P95 = 1.628 ms` (`n = 150`) | `P95 = 1.365 ms` (`n = 1,000`, CI `[1.229, 1.464]`) | Meets fast-tier `<= 15 ms` |

---

## 2. Production Code Changes Implemented

1. **Quantization `dtype` Bug Fix ([`src/models/multilingual_dual_stream.py`](../src/models/multilingual_dual_stream.py)):**
   - Added `_work_dtype()` helper replacing direct `self.cat_head.weight.dtype` reads in `_pool_contextual()` and `forward()`, fixing an `AttributeError: 'function' object has no attribute 'dtype'` crash whenever PyTorch Dynamic INT8 replaces `nn.Linear` with `DynamicLinear`.
2. **Production Inference Engine Upgrade ([`src/inference/engine.py`](../src/inference/engine.py)):**
   - Added `configure_cpu_threads()` defaulting to physical P-core cap (`min(4, os.cpu_count())` or `NEXUS_CPU_THREADS`) to prevent hybrid Intel E-core/HT thrashing.
   - Upgraded `InferenceEngine.predict()` and `ClassifierInferenceEngine.predict()` from `torch.no_grad()` to `torch.inference_mode()`.
   - Extended `ClassifierInferenceEngine.from_checkpoint()` to auto-detect `model_fp32.onnx` / `model.onnx` in a checkpoint directory (`NEXUS_PREFER_ONNX_RUNTIME=true`), instantiate a graph-optimized `onnxruntime.InferenceSession` (`ORT_ENABLE_ALL`, `intra_op_num_threads=4`, `inter_op_num_threads=1`), apply calibrated `temperature_cat`/`temperature_prio` softmax + `np.isfinite` safety guards, and fall back gracefully to PyTorch if ONNX loading fails.
   - Added `ClassifierInferenceEngine.export_onnx()` so operators can materialize `model_fp32.onnx` deterministically without storing `~908 MB` binary graphs in Git.
3. **Configuration Support ([`src/utils/config.py`](../src/utils/config.py)):**
   - Added validated `AppConfig.cpu_num_threads` (`NEXUS_CPU_THREADS`, bounds `[1, 256]`) and `AppConfig.prefer_onnx_runtime` (`NEXUS_PREFER_ONNX_RUNTIME`).
4. **Reproducible Benchmark Harness & Regression Tests:**
   - Added [`scripts/evaluation/run_gap03_cpu_benchmark.py`](../scripts/evaluation/run_gap03_cpu_benchmark.py) and [`tests/test_gap03_cpu_optimization.py`](../tests/test_gap03_cpu_optimization.py).

---

## 3. Honest Operational Constraints & Non-Goals

- **Do Not Enable Dynamic INT8 on MuRIL:** Independently verified across both PyTorch (`nat_f1: 0.8438 -> 0.1476`) and ONNX Runtime (`nat_f1: 0.8438 -> 0.2236`); INT8 destroys MuRIL quality and must never be enabled without QAT.
- **FP32 ONNX Size & RAM Footprint:** ONNX FP32 weights occupy `907.66 MB` on disk and `+918.33 MB` process RSS on load; deployments below `1.5 GB` available RAM should run `muril_cls` or fallback tier or provision adequate container memory.
- **No Binary Model Artifacts Committed to Git:** Temporary `.onnx` exports live outside Git (cleaned after benchmarking) and `export_onnx()` regenerates them deterministically during deployment packaging.
- **Model Promotion Status Unchanged:** Resolving `G6` CPU latency (`92.794 ms <= 150.0 ms`) removes the GAP-03 latency blocker, while overall promotion remains `EXPERIMENTAL_NOT_PROMOTED` due to `GAP-01` (8 missing cloud seeds), `GAP-02` (`0/300` human annotations), `G2` (`v5_multilingual_test = 0.7162 < 0.85`), `GAP-04` (authorized shadow pilot), and `GAP-05` (remote CI run).
