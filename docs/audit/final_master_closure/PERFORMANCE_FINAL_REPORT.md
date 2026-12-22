# Performance Final Report

**Canonical Benchmark Artifact:** [`evidence/performance/phase6_benchmark_results.json`](../../../evidence/performance/phase6_benchmark_results.json), [`performance/PERFORMANCE_REPORT.md`](../../../performance/PERFORMANCE_REPORT.md)  
**Hardware:** Windows 10 x64 CPU (`12` logical cores / `8` Torch threads, `16.8 GB` RAM), local cached artifacts — **not a cloud GPU or production load SLA**.

| Engine / Endpoint | `n` | P50 (ms) | P95 (ms) | P99 (ms) | G6 (`<= 150 ms` CPU P95) |
|---|---:|---:|---:|---:|---|
| Fallback `HumanEscalationPolicy V3.1` | `150` | `0.818` | **`1.628`** | `2.434` | **PASS** (`1053.49 req/s`, `+0.81 MB` RSS) |
| `v1_arm4_ml5x_full_ft_ep8` (`hing_roberta_cls`) | — | `69.21` | **`125.79`** | — | **PASS** |
| `v3_arm3_dapt_mlm_cw035` (`hing_roberta_cls`) | — | `82.22` | **`142.61`** | — | **PASS** |
| `v2_arm4_hardmine_aug_dualstream` | — | `140.50` | **`199.81`** | — | **FAIL** |
| `dual_stream_gated_muril` (cached `s42` merged LoRA) | `18` | `129.378` | **`155.644`** | `167.026` | **FAIL** (`98.99%` forward pass, `+734.52 MB` RSS) |
| `POST /predict` (in-process ASGI fallback) | `60` | `6.756` | `9.988` | `22.903` | Excludes TLS/Redis hops |
| `POST /shadow/ingest` (ASGI + SQLite WAL) | `40` | `19.196` | `23.304` | `24.648` | PII redaction + SHA-256 hash chain |

**Conclusion:** Forward pass accounts for `98.99%` of neural CPU latency; tokenization (`0.51%`) and morphology (`0.50%`) are not bottlenecks. Removing dual-stream overhead restores `<= 150 ms` CPU compliance.
