# GAP-03 Neural Model CPU Profiling Report

**Target Model:** `dual_stream_gated_muril` (`238,438,838` parameters)  
**Profiling Harness:** [`scripts/evaluation/run_gap03_cpu_benchmark.py`](../scripts/evaluation/run_gap03_cpu_benchmark.py) (`--mode profile --threads 8`)  
**Sample Sizes:** `n = 100` real V5 tickets for stage-level wall-clock timing + `10` traced inferences under `torch.profiler`  
**Raw Artifact:** [`evidence/performance/gap03/profile_muril.json`](../evidence/performance/gap03/profile_muril.json)

---

## 1. Stage-Level Latency Breakdown (`n = 100`, `threads = 8`, PyTorch FP32)

| Pipeline Stage | Mean (ms) | P50 (ms) | P95 (ms) | Share of E2E Latency |
|---|---:|---:|---:|---:|
| 1. WordPiece Tokenizer | `1.024` | `0.737` | `2.124` | `0.31%` |
| 2. UTF-8 Byte + Unicode Char + Script Python Encoding | `0.846` | `0.751` | `1.656` | `0.26%` |
| 3. **MuRIL BERT Contextual Encoder (12 layers)** | **`170.528`** | `152.343` | `326.586` | **`52.33%`** |
| 4. **UTF-8 Byte BiGRU + Conv1d (`max_bytes = 512`)** | **`97.474`** | `99.306` | `151.271` | **`29.91%`** |
| 5. **Unicode Char BiGRU + Conv1d (`max_chars = 256`)** | **`52.485`** | `49.964` | `87.493` | **`16.11%`** |
| 6. Script MLP Projection | `1.362` | `0.863` | `4.323` | `0.42%` |
| 7. Context/Morph Gating & Residual Fusion | `1.522` | `0.933` | `5.129` | `0.47%` |
| 8. Classification Heads & Temperature Calibration | `0.642` | `0.479` | `1.529` | `0.20%` |
| **Total Neural Forward Pass (3–8)** | **`324.012`** | `319.920` | `482.163` | **`99.43%`** |

---

## 2. `torch.profiler` Operator Hotspots (`10` Sequential Inferences)

| ATen / PyTorch Operator | Call Count (10 runs) | Self CPU Time (ms) | Total CPU Time (ms) | Architectural Cause |
|---|---:|---:|---:|---|
| `aten::gru` | `20` | `517.147` | **`2,761.657`** | Unrolled `512`-step byte BiGRU + `256`-step char BiGRU (`2` directions x `2` streams per request) |
| `aten::linear` | `16,230` | `109.637` | `1,605.842` | Transformer Q/K/V/O & FFN + GRU gate projections |
| `aten::addmm` | `16,230` | `1,090.028` | `1,332.820` | Dense GEMMs across 12 MuRIL Transformer blocks & unrolled GRU cells |
| `aten::unsafe_chunk` / `unsafe_split` | `30,720` each | `82.513` / `206.981` | `886.788` / `804.275` | Per-timestep BiGRU gate splitting (`(512 + 256) * 2 directions * 2 gates`) |
| `aten::narrow` / `aten::slice` | `92,200` / `92,270` | `259.004` / `254.740` | `597.607` / `341.475` | Fixed-length `(1, 512)` and `(1, 256)` recurrent sequence slicing in PyTorch eager CPU kernels |
| `aten::gelu` | `240` | `83.627` | `83.627` | 12 BERT FFN activations x 20 profiled passes (incl. warmup/dual) |

---

## 3. Root-Cause Diagnosis

1. **Primary Structural Bottleneck (`46.02%` of E2E latency):** `CharMorphologyEncoder` executes fixed-length `512`-byte and `256`-char **BiGRUs** unconditionally on `batch_size = 1` requests regardless of ticket length (`p50 = 20` tokens). In eager PyTorch CPU (`aten::gru`), each request triggers `9,220` narrow/slice ops and `3,072` split ops, costing `149.96 ms` mean (`97.474 ms + 52.485 ms`) even before touching BERT!
2. **Secondary Transformer Compute Bottleneck (`52.33%` of E2E latency):** 12-layer MuRIL BERT (`768` hidden) accounts for `170.528 ms` mean due to un-fused `aten::addmm` kernels plus Intel hybrid-CPU thread contention across E-cores when PyTorch defaults to `8`–`12` intra-op threads.
3. **Tokenization & Python Feature Prep Are Negligible (`0.57%` combined):** Tokenizer (`1.024 ms`) + UTF-8/Unicode/script preprocessing (`0.846 ms`) total `1.87 ms` combined — optimizing Python string code cannot pass `G6`; optimizing graph execution of BERT + BiGRU and CPU thread pinning is required.
