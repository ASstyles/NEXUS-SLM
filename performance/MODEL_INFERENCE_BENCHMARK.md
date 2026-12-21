# NEXUS-SLM Model Inference Benchmark Report

**Artifact:** [`evidence/performance/phase6_benchmark_results.json`](../evidence/performance/phase6_benchmark_results.json)  
**Hardware:** Windows 10 x64, `12` logical CPUs (`8` Torch threads), `torch 2.14.1+cpu`, `15.65 GB` RAM, CPU-only (`cuda_available=false`).  
**Download Policy Honored:** Zero models downloaded; neural benchmark ran strictly against pre-cached local HF snapshot `afd9f36c7923d54e97903922ff1b260d091d202f` (`google/muril-base-cased`) + Phase 2 V5 checkpoint `dual_stream_gated_muril_gated_full_lora_r16_len128_rw20_s42.pt`.

---

## 1. Deterministic Heuristic Fallback Engine (`n = 150`)

- **Cold-start first call:** `56.298 ms`
- **Warm aggregate (`n=150`):** `P50=0.818 ms`, `P95=1.628 ms`, `P99=2.434 ms`, `mean=0.947 ms`, `min=0.421 ms`, `max=2.651 ms`, `throughput=1053.49 req/s`, `failures=0`.
- **Memory stability:** `RSS 187.82 MB -> 188.63 MB` (`+0.81 MB`), `tracemalloc` peak `450.17 KB`.

### Breakdown by Input Length & Language

| Slice | Sample Count | P50 (ms) | P95 (ms) | P99 (ms) | Mean (ms) |
|---|---:|---:|---:|---:|---:|
| **Short tickets (`n=75`)** | `75` | `0.590` | `1.181` | `2.409` | `0.685` |
| **Long tickets (`n=75`)** | `75` | `1.167` | `1.823` | `2.337` | `1.209` |
| **English (`n=50`)** | `50` | `0.761` | `1.273` | `1.842` | `0.786` |
| **Hindi Devanagari (`n=50`)** | `50` | `1.155` | `1.705` | `2.568` | `1.103` |
| **Hinglish Romanized (`n=50`)** | `50` | `0.942` | `1.802` | `2.307` | `0.953` |

*Interpretation:* Long tickets roughly double regex evaluation latency (`0.685 ms -> 1.209 ms` mean), and Devanagari/Hinglish inputs sit slightly higher than English, yet all slices remain under `2.6 ms` `P99`.

---

## 2. Cached `dual_stream_gated_muril` Neural Benchmark (CPU, `n = 18`)

- **Checkpoint:** `experiments/artifacts/research_v5/checkpoints/dual_stream_gated_muril_gated_full_lora_r16_len128_rw20_s42.pt` (LoRA merged via `merge_and_unload()`, calibrated temperature buffers applied)
- **Model Load Time:** `2.168 s`
- **Memory Footprint:** `RSS 361.03 MB -> 1095.55 MB` (**`+734.52 MB`**)

| Stage | P50 (ms) | P95 (ms) | P99 (ms) | Mean (ms) | Share of Mean |
|---|---:|---:|---:|---:|---:|
| **WordPiece Tokenizer (`max_len=128`)** | `0.537` | `1.221` | `1.915` | `0.658` | `0.51%` |
| **Dual-Stream Morph (`byte`/`char`/`script`)** | `0.500` | `1.053` | `2.461` | `0.644` | `0.50%` |
| **Model Forward Pass (`torch.inference_mode`)** | `128.222` | `154.143` | `164.473` | `128.284` | **`98.99%`** |
| **Total End-to-End Inference** | **`129.378`** | **`155.644`** | **`167.026`** | **`129.588`** | `100.0%` |

### Key Conclusions
1. **Morphological dual-stream feature extraction is negligible (`~0.64 ms`, `0.50%`):** Attempting to optimize byte/char Python loops would save `< 1 ms` per ticket and would **not** bring CPU MuRIL below the `150 ms` `G6` threshold.
2. **Real bottleneck is 12-layer BERT CPU GEMM (`98.99%`):** Meaningful CPU speedup without altering outputs requires ONNX Runtime (`INT8` dynamic quantization or smaller distilled encoder) OR moving neural inference to GPU / async shadow queue tiers.
3. **Hardware caveat:** `n = 18` CPU samples provide diagnostic component timing on local laptop hardware (`2.72 GB` free RAM); full-cohort GPU throughput benchmarks remain cloud-dependent (`Phase 2`).
