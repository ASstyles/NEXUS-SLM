# NEXUS-SLM Phase 6 Performance Report

**Generated (UTC):** `2026-12-14T14:47:33Z`  
**Raw Measurement Artifact:** [`evidence/performance/phase6_benchmark_results.json`](../evidence/performance/phase6_benchmark_results.json)  
**Benchmark Script:** [`scripts/evaluation/run_phase6_benchmarks.py`](../scripts/evaluation/run_phase6_benchmarks.py)  
**Promotion Gate Policy:** [`docs/MODEL_PROMOTION_POLICY.md`](../docs/MODEL_PROMOTION_POLICY.md) (`G6`)

---

## 1. Benchmark Environment & Reproducibility Metadata

> **Important Scope Qualification:** All measurements below were collected on a local development laptop CPU inside an isolated Windows environment (`measurement_scope = "local_laptop_cpu_measured_not_production_sla"`). These numbers diagnose local CPU behavior and bottlenecks and must **not** be presented as cloud GPU or production load-test SLA guarantees.

| Property | Measured Value |
|---|---|
| **OS / Platform** | `Windows-10-10.0.26300-SP0` (`AMD64`) |
| **Python / PyTorch** | `3.10.11` / `2.14.1+cpu` |
| **Hardware** | `12` logical CPU cores (`8` PyTorch intra-op threads), `15.65 GB` total RAM (`2.72 GB` available at run start), `CUDA = false` (`0` GPUs) |
| **Corpus Source** | Synthetic multi-length EN/HI/HG ticket fixture generated deterministically in `run_phase6_benchmarks.py` |

---

## 2. Executive Performance Summary

| Path / Engine | Sample Count | P50 (ms) | P95 (ms) | P99 (ms) | Throughput / Footprint | G6 Gate Status (`<= 150 ms` CPU P95) |
|---|---:|---:|---:|---:|---|---|
| **Fallback Rule Engine (`HumanEscalationPolicy`)** | `150` | `0.818` | **`1.628`** | `2.434` | `1053.49 req/s`, `+0.81 MB` RSS delta (`450.17 KB` traced peak) | **PASSES** (well within `<= 15 ms` fast tier) |
| **API `POST /predict` (Fallback, in-process ASGI)** | `60` | `6.756` | `9.988` | `22.903` | `0` errors (`675 B` mean response) | **PASSES** |
| **API `POST /predict` (`concurrency=4`)** | `24` | `23.877` | `37.038` | `39.291` | ThreadPool ASGI burst, `0` errors | **PASSES** |
| **Cached `dual_stream_gated_muril` (CPU, LoRA merged)** | `18` | `129.378` | **`155.644`** | `167.026` | `2.168 s` load, **`+734.52 MB` RSS delta** | **FAILS G6 (`155.644 ms > 150.0 ms`)** |

---

## 3. G6 CPU Latency Gate Analysis & Engineering Findings

1. **Confirmed Bottleneck Location (`MODEL_INFERENCE_BENCHMARK.md`):**
   - Across `18` balanced CPU passes (`max_len=128`, `8` threads), the MuRIL tokenizer averaged **`0.658 ms`** (`P95=1.221 ms`) and dual-stream UTF-8 byte / Unicode char / script extraction averaged **`0.644 ms`** (`P95=1.053 ms`).
   - Combined preprocessing accounts for only **`1.01%`** of wall-clock latency; the Transformer encoder + classification forward pass consumes **`128.284 ms` mean (`P95=154.143 ms`, `98.99%` share)**.
2. **Governance Decision Preserved:**
   - Because synchronous single-ticket CPU MuRIL fails the strict `<= 150 ms` `G6` latency gate (`155.644 ms` measured) and adds `+734.52 MB` RSS per worker process, NEXUS-SLM retains the deterministic heuristic engine (`1.628 ms` P95) as the CPU synchronous default while reserving `dual_stream_gated_muril` for asynchronous shadow queues or GPU/INT8-quantized inference tiers.
3. **Reliability Fix Uncovered by Benchmark (`REL-04`):**
   - Initial execution against `dual_stream_gated_muril_gated_full_lora_r16_len128_rw20_s42.pt` caught a real serving defect in `ClassifierInferenceEngine.from_checkpoint()` (`src/inference/engine.py`), which failed when loading research `.pt` checkpoints storing `"trainable_state_dict"` + LoRA weights + scalar temperatures. Fixed and regression-tested cleanly.
