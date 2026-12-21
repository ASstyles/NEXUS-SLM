# Gate G6 Final Remediation Verification Report

**Gate:** `G6` — CPU Synchronous Latency (`P95 <= 150.0 ms` neural tier; `P95 <= 15.0 ms` heuristic fallback fast tier)  
**Policy Reference:** [`docs/MODEL_PROMOTION_POLICY.md`](../docs/MODEL_PROMOTION_POLICY.md) *(threshold strictly unchanged at `150.0 ms`)*  
**Consolidated Machine-Readable Artifact:** [`performance/CPU_OPTIMIZATION_BENCHMARK.json`](CPU_OPTIMIZATION_BENCHMARK.json)  
**Verification Verdict:** **`G6_REMEDIATED_FOR_ONNX_FP32_AND_FALLBACK`**

---

## Gate G6 Acceptance Evidence Matrix (`n = 1,000` Real V5 Tickets, `batch_size = 1`)

| Runtime Tier | Measured P95 (ms) | 95% Bootstrap CI (ms) | G6 Threshold (ms) | V5 Natural Macro-F1 | V5 Multilingual Macro-F1 | Gate Decision |
|---|---:|---|---:|---:|---:|---|
| Primary Target Before Optimization (`dual_stream_gated_muril`, PyTorch FP32, `t=8`) | `336.340` | `[320.338, 357.252]` | `<= 150.0` | `0.8438` | `0.7162` | **`FAIL`** |
| **Primary Target Remediated (`dual_stream_gated_muril`, ONNX Runtime FP32, `t=4`)** | **`92.794`** | **`[85.935, 101.590]`** | **`<= 150.0`** | **`0.8438`** | **`0.7162`** | **`PASS`** (`57.2 ms` margin; `100.0%` parity) |
| Alternative Pure-PyTorch Neural (`muril_cls`, PyTorch FP32, `t=4`) | `136.887` | `[130.223, 144.447]` | `<= 150.0` | `0.8443` | `0.7028` | **`PASS`** (`13.1 ms` margin; no BiGRU overhead) |
| Heuristic Fast-Tier Fallback (`ProductionHeuristicFallback v3.1`) | `1.365` | `[1.229, 1.464]` | `<= 15.0` | `0.4010` | `0.4554` | **`PASS`** (`13.6 ms` margin) |

All four sequential `250`-ticket rounds of the remediated **ONNX Runtime FP32 (`t = 4`)** run passed independently (`[80.737, 108.620, 99.204, 87.632] ms`), with `0 / 1,000` failures and exact prediction agreement (`100.0%` category/priority/escalation, `max_confidence_diff = 1e-05`). Dynamic INT8 quantization is explicitly rejected for `dual_stream_gated_muril` due to verified F1 collapse (`0.8438 -> 0.1476` PyTorch / `0.2236` ORT).
