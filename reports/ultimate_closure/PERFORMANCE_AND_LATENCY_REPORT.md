# Performance & Latency Optimization Report — Ultimate Final Mission (Phase Four)

**Generated (UTC):** `2026-12-28T05:05:00Z`  
**Target Ensemble (Exact 3-Component Candidate):** `ens_v3_40_muril_40_tfidf_20` (`v3_arm3_dapt 0.40 + muril_cls 0.40 + tfidf_norm_ml3x_lr 0.20`), **including** Unicode+Hinglish normalization, TF-IDF vectorization, tokenization, ONNX Runtime execution, calibrated softmax blend, Layer A + Layer B `HumanEscalationPolicy V3.1`, and `json.dumps` serialization.  
**Authoritative Evidence:** [`evidence/performance/onnx_3way_optimization_v5.json`](../../evidence/performance/onnx_3way_optimization_v5.json) *(baseline preserved in [`onnx_3way_ensemble_latency_v4.json`](../../evidence/performance/onnx_3way_ensemble_latency_v4.json))*  
**Verdict:** **`PASS` (local CPU `n=1000` mixed-precision parallel-2t: `P95 = 112.22–114.40 ms <= 150.0 ms`, `F1 = 0.8018` vs FP32 `0.8023`, `HR70 FN = 0`)** — *target server CPU confirmation still required before production promotion.*

---

## 1. Environment & Hardware

- **OS:** Windows 10 (`10.0.26300-SP0`)
- **CPU:** `Intel64 Family 6 Model 154 Stepping 3, GenuineIntel` (`12` logical cores)
- **RAM:** `15.65 GB` total
- **Runtime:** `onnxruntime 1.23.2`, `torch 2.14.1+cpu`
- **Artifacts:** Temporary directory export (`0` binary weights committed to Git)

## 2. Optimizations Implemented (`scripts/benchmark/optimize_onnx_3way_latency_v5.py`)

1. **Eliminated duplicate ORT sessions:** Baseline `v4` kept 4 ~1 GB ONNX sessions in RAM simultaneously (`RSS = 4,358 MB`). `v5` holds exactly 1 session pair at a time (`RSS = 2,157 MB`, **`-50.5%` memory**).
2. **ORT SessionOptions tuning:** `ORT_ENABLE_ALL`, `ORT_SEQUENTIAL`, `inter_op_num_threads=1`, `session.intra_op.allow_spinning=0` / `session.inter_op.allow_spinning=0` (prevents spin-wait contention on hybrid P+E core Intel CPUs), thread sweep (`t=4, 6, 8`).
3. **Fast split-block CSR TF-IDF inference:** Replaced per-ticket sklearn `Pipeline.predict_proba` + `scipy.sparse.hstack` dispatch with direct word/char CSR matrix-vector dot products (`1.64 ms` mean / `3.16 ms` P95).
4. **Selective per-channel INT8 quantization (`MatMul`/`Gemm` only):**
   - Naive `quantize_dynamic` previously collapsed `muril_cls` from `0.7028 → 0.0852`.
   - Restricting `per_channel=True` `QInt8` to `MatMul`/`Gemm` recovered `both_int8pc` to `0.7605` (still `-0.0418` F1 — **rejected**!).
   - **Mixed precision (`v3_arm3` per-channel INT8 + `muril` FP32)** delivered **`2.32×` speedup on `v3_arm3` (`50.75 → 21.90 ms`)** with **`-0.0005` F1 delta (`0.8023 → 0.8018`)** and **`0` HR70 FN**!

## 3. Quality, Safety, Footprint & Calibration Parity (`s42`)

| Configuration | Combined Disk (MB) | `ml_test` F1 (`s42`) | Delta vs FP32 | `ECE` (raw blend) | `ECE` (`ml_cal`) | `ECE` (pooled cal) | `HR70` FN | Accepted? |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `fp32_fp32` (baseline) | `1,964.34` | `0.8023` | `0.0000` | `0.1682` | `0.0843` | `0.0988` | `0` | Reference |
| **`v3_int8pc_mu_fp32`** | **`1,721.35`** | **`0.8018`** | **`-0.0005`** | `0.1848` | `0.0885` | `0.1148` | **`0`** | **YES (Champion)** |
| `both_int8pc_matmul` | `1,478.35` | `0.7605` | `-0.0418` | `0.1712` | `0.0988` | `0.0772` | `0` | **NO** (F1 drop too large) |

## 4. End-to-End Latency Comparison (Exact 3-Component Ensemble + Policy + JSON)

| Run | `n` | Mode / Threads | P50 (ms) | P95 (ms) | P99 (ms) | Mean (ms) | Req/s | RSS (MB) | `G6 <= 150ms` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| `v4` baseline FP32 | `120` | `seq / t4` | `79.91` | `161.63` | `208.41` | `90.79` | `11.01` | `4,358` | **FAIL** |
| `v4` baseline FP32 | `120` | `par2t / t2+2` | `125.97` | `415.64` | `622.02` | `173.24` | `5.77` | `4,372` | **FAIL** |
| `v5` tuned FP32 | `120` | `seq / t4` | `97.31` | `204.29` | `270.09` | `111.11` | `9.00` | `2,403` | **FAIL** |
| `v5` tuned FP32 | `120` | `seq / t6` | `90.53` | `189.34` | `214.07` | `96.43` | `10.37` | `2,395` | **FAIL** |
| `v5` tuned FP32 | `120` | `par2t / t4+4` | `79.08` | `170.77` | `228.04` | `87.04` | `11.49` | `2,365` | **FAIL** |
| `v5` mixed INT8pc+FP32 | `120` | `seq / t4` | `66.03` | **`135.57`** | `182.02` | `72.92` | `13.71` | `2,136` | **PASS** |
| `v5` mixed INT8pc+FP32 | `120` | `seq / t6` | `65.67` | **`130.31`** | `178.30` | `71.78` | `13.93` | `2,129` | **PASS** |
| **`v5` mixed INT8pc+FP32** | `120` | **`par2t / t4+4`** | **`51.09`** | **`100.12`** | **`139.80`** | **`56.19`** | **`17.80`** | **`2,139`** | **PASS** |
| `v5` both INT8pc *(rejected)* | `120` | `seq / t4` | `48.48` | `94.88` | `122.26` | `53.60` | `18.66` | `1,903` | PASS (rejected F1) |
| **`v5` mixed `rep1` (`profile=True` -> ran sequential)** | **`1,000`** | `seq (profiled) / t8` | `59.17` | `154.90` | `207.30` | `71.67` | `13.95` | `2,162` | FAIL (+4.9 ms) |
| **`v5` mixed `rep2`** | **`1,000`** | **`par2t / t4+4`** | **`44.38`** | **`114.40`** | `156.30` | **`53.28`** | **`18.77`** | **`2,159`** | **PASS (-35.6 ms)** |
| **`v5` mixed `rep3`** | **`1,000`** | **`par2t / t4+4`** | **`43.16`** | **`112.22`** | `159.50` | **`52.55`** | **`19.03`** | **`2,157`** | **PASS (-37.8 ms)** |

*Methodological disclosure:* In `optimize_onnx_3way_latency_v5.py`, setting `profile=True` on `rep1` executes the stage-instrumented sequential branch instead of `parallel_2t`, which honestly explains why `rep1` measured `154.90 ms` (matching sequential execution) while true `parallel_2t` `rep2` and `rep3` measured **`114.40 ms`** and **`112.22 ms`**, respectively.

## 5. Stage-by-Stage Latency Breakdown (`n=1,000`, `v3_int8pc_mu_fp32`, Sequential)

| Stage | Mean (ms) | P95 (ms) | Share of Mean |
|---|---:|---:|---:|
| `ort_mu` (`muril` FP32) | `42.749` | `96.083` | `59.7%` |
| `ort_v3` (`v3_arm3` per-channel INT8) | `21.904` | `46.929` | `30.6%` |
| `policy_ab` (Layer A + Layer B) | `4.007` | `6.736` | `5.6%` |
| `tfidf` (split-block CSR dot product) | `1.639` | `3.164` | `2.3%` |
| `tok_v3` + `tok_mu` | `0.955` | `1.841` | `1.3%` |
| `blend_cal` + `json_ser` + `norm` | `0.363` | `0.652` | `0.5%` |
| **Total (sequential)** | **`71.617`** | **`154.900`** | `100.0%` |

## 6. Concurrency Stress Test (`n=120`, Single Shared Session Pair)

| Concurrent Workers | P50 (ms) | P95 (ms) | P99 (ms) | Aggregate Req/s | Wall (s) |
|---:|---:|---:|---:|---:|---:|
| `4` | `143.91` | `340.95` | `489.03` | `23.79` | `5.045` |
| `8` | `215.13` | `441.53` | `672.33` | `31.57` | `3.801` |

**Deployment guidance:** Under `workers=4–8` sharing one CPU session pair, aggregate throughput scales (`19.0 → 31.6 req/s`) while per-request P95 exceeds `150 ms` due to CPU queueing. For production real-time SLA (`P95 <= 150 ms`), enforce bounded per-worker concurrency (`1–2` in-flight) behind horizontal scaling or asynchronous batching, and re-benchmark on the exact pinned target server CPU.

## 7. Next Bottleneck If Further Speedup Is Needed

`muril` FP32 accounts for **59.7%** of sequential compute. Static **QDQ INT8 calibration** (using `nat_cal + ml_cal`) or **knowledge distillation** of the `v3_arm3 + muril` ensemble into a single 6-layer `distil_mbert` / `MiniLM` student could cut P95 under `50 ms` while halving RAM — pending authentic expanded HI/HG training data.
