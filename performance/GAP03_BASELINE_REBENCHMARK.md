# GAP-03 Baseline CPU Re-Benchmark (`n = 1,000`)

**Execution Date (UTC):** `2026-12-15`  
**Target Model:** `dual_stream_gated_muril` (`experiments/artifacts/research_v5/checkpoints/dual_stream_gated_muril_gated_full_lora_r16_len128_rw20_s42.pt`)  
**Base Encoder:** `google/muril-base-cased` (pinned HF revision `afd9f36c7923d54e97903922ff1b260d091d202f`)  
**G6 Acceptance Gate ([MODEL_PROMOTION_POLICY.md](../docs/MODEL_PROMOTION_POLICY.md)):** CPU synchronous inference `P95 <= 150.0 ms` (**unchanged**)

---

## 1. Phase 6 Benchmark Limitations vs. GAP-03 Methodology

| Dimension | Phase 6 Baseline (`evidence/performance/phase6_benchmark_results.json`) | GAP-03 Standardized Re-Benchmark (`evidence/performance/gap03/rebaseline_n1000.json`) |
|---|---|---|
| Reported CPU Hardware Note | Recorded `"AMD CPU"` label | Verified Intel `12th Gen Intel(R) Core(TM) i5-12450H` (`8` physical cores: 4 P-cores + 4 E-cores, `12` logical CPUs, `15.65 GB` RAM, `Windows-10-10.0.26300-SP0`) |
| Measured Sample Size (`n`) | `18` synthetic/sample prompts | `1,000` real held-out V5 tickets (`750` `v5_natural_test` + `190` `v5_multilingual_test` + `60` `v5_unseen_org`) + `20` warmup calls |
| Token Sequence Lengths | Unreported | `p50 = 20` tokens, `p95 = 81` tokens, `max = 128` tokens (`max_bytes = 512`, `max_chars = 256`) |
| Runtime Configuration | `batch_size = 1`, `torch 2.14.1+cpu`, `fp32`, `torch.no_grad()` | `batch_size = 1`, `torch 2.14.1+cpu`, `fp32_no_grad`, PyTorch default `threads = 8` |
| Statistical Rigor | Single point `P95` | `4` sequential batches, `mean`, `std`, `min`, `P50`, `P90`, `P95` + bootstrap `95% CI`, `P99`, `max`, plus full V5 F1 & ECE verification |

---

## 2. Verified Baseline CPU Measurements (`n = 1,000`)

| Metric | Phase 6 (`n = 18`) | GAP-03 Baseline (`n = 1,000`, `threads = 8`) | Status vs. `G6 <= 150 ms` |
|---|---:|---:|---|
| Model Load Time (s) | `2.168` | `43.570` *(cold disk + HF LoRA merge)* | — |
| RSS Delta After Warmup Load (MB) | `+734.52` | `+28.69` *(post-warmup incremental; process total `1119.30 MB`)* | — |
| Mean Latency (ms) | — | `210.339` (`std = 78.125`) | — |
| Min / P50 Latency (ms) | `P50 = 129.378` | `min = 90.753` / `P50 = 194.624` | — |
| P90 / P95 Latency (ms) | `P95 = 155.644` | `P90 = 295.496` / **`P95 = 336.340`** | **`FAILED`** (`+186.34 ms` over gate) |
| P95 95% Bootstrap CI (ms) | — | `[320.338, 357.252]` | **`FAILED`** (lower CI > `150 ms`) |
| Per-Round P95 (4 rounds x 250) | — | `[398.885, 332.412, 288.377, 275.487]` | All 4 rounds failed `G6` |
| P99 / Max Latency (ms) | `P99 = 167.026` | `P99 = 445.395` / `max = 1136.525` | Tail spikes under E-core/thread contention |
| Request Failure Rate | `0` | `0 / 1,000` (`0.0%`) | `PASS` |

---

## 3. Baseline Reference Quality on Same `1,000`-Ticket Cohort

| Split / Cohort | `n` | Category Accuracy | Category Macro-F1 | Weighted F1 | Priority Macro-F1 | Escalation Recall | ECE (15-bin) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `overall` (`750 + 190 + 60`) | `1,000` | `0.8260` | `0.8180` | `0.8254` | `0.8175` | `0.7682` | `0.0344` |
| `v5_natural_test` | `750` | `0.8507` | `0.8438` | `0.8497` | `0.8320` | `0.7662` | `0.0363` |
| `v5_multilingual_test` | `190` | `0.7263` | `0.7162` | `0.7194` | `0.7484` | `0.6842` | `0.0516` |

## 4. Key Conclusion

With a statistically defensible `n = 1,000` real V5 benchmark under PyTorch default `threads = 8`, `dual_stream_gated_muril` is substantially slower than the small `n = 18` Phase 6 estimate (`P95 = 336.340 ms`, 95% CI `[320.338, 357.252] ms`), caused by longer real tail inputs (`p95 = 81` tokens vs short Phase 6 prompts) and thread contention across Intel hybrid P-cores/E-cores.

**Raw Evidence:** [`evidence/performance/gap03/rebaseline_n1000.json`](../evidence/performance/gap03/rebaseline_n1000.json), [`evidence/performance/gap03/baseline_fp32_predictions.json`](../evidence/performance/gap03/baseline_fp32_predictions.json)
