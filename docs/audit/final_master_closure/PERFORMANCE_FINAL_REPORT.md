# Performance Final Report

**Canonical Evidence:** [`evidence/performance/live_closure_benchmark.json`](../../../evidence/performance/live_closure_benchmark.json), [`evidence/multilingual_closure/model_and_perf_closure.json`](../../../evidence/multilingual_closure/model_and_perf_closure.json)  
**Hardware:** Windows 10 x64 (`12` logical / `8` physical CPUs, `15.65 GB` RAM, Python `3.10.11`, `torch 2.14.1+cpu`, `scikit-learn 1.7.2`, `httpx 0.28.1`). Local ASGI in-process benchmark — not a networked production SLA.

## 1. Live In-Process ASGI + SQLite WAL Benchmark

| Scenario | Concurrency | Warmup / Timed | Throughput (rps) | P50 ms | P95 ms | P99 ms | Errors | RSSΔ MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `GET /health` | `1` | `10 / 60` | `157.88` | `6.01` | `8.13` | `10.77` | `0 (0.0%)` | `0.0` |
| `GET /health` | `4` | `10 / 60` | `197.59` | `17.38` | `22.00` | `25.08` | `0 (0.0%)` | `0.0` |
| `POST /predict` (fallback EN/HI/HG) | `1` | `9 / 60` | `139.56` | `6.91` | **`9.33`** | `11.13` | `0 (0.0%)` | `0.0` |
| `POST /predict` (fallback EN/HI/HG) | `4` | `9 / 60` | **`217.66`** | `16.14` | **`18.57`** | `19.44` | `0 (0.0%)` | `0.0` |
| `POST /shadow/ingest` (SQLite WAL) | `1` | `6 / 40` | `54.96` | `17.57` | `21.20` | `32.42` | `0 (0.0%)` | `+0.01` |
| `POST /shadow/ingest` (SQLite WAL) | `4` | `6 / 40` | `39.79` | `81.23` | **`181.00`** | `186.22` | `0 (0.0%)` | `0.0` |

- **SQLite WAL single-writer finding:** Under `c=4` concurrent writes, `POST /shadow/ingest` drops `54.96 -> 39.79 rps` (`P95 = 181.00 ms`), confirming our ADR-002 single-writer boundary (`NEXUS_REPLICA_COUNT > 1` requires PostgreSQL). Hash chain remained `valid=true` across all `92` persisted rows.

## 2. `PrivacyRedactor` Worst-Case Linear Timing (`0.0 MB` RSSΔ)

- Normal multi-PII EN/Hinglish (`302` chars, `12` redactions): P50 `0.154 ms`, P95 `0.238 ms` (`5,972 calls/s`)
- Worst-case `99,800`-char repeated OTP (no digits): P50 `70.88 ms`, P95 `84.60 ms`, P99 `100.21 ms`
- Worst-case `99,900`-char repeated emails/URLs (`6,445` redactions): P50 `47.54 ms`, P95 `71.32 ms`, P99 `96.49 ms`
- Over-limit `100,001`-char input: **fails closed (`ValueError`) in `0.0068 ms`**

## 3. Classical & Neural CPU Latency (`G6 <= 150 ms` P95)

- `tfidf_char_wb_lr_5x`: P50 `2.05 ms`, P95 **`3.73 ms`**, RSSΔ `+6.73 MB` (`PASS`)
- `sgd_log_loss_5seed`: P50 `3.83 ms`, P95 **`6.17 ± 0.90 ms`**, RSSΔ `+9.84 MB` (`PASS`)
- `v1_arm4_ml5x_full_ft_ep8` (`hing_roberta_cls`): P95 **`125.79 ms`** (`PASS`)
- `dual_stream_gated_muril` (cached `s42`): P95 **`155.644 ms`** (`FAIL`, `98.99%` forward pass)
