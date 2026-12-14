# NEXUS-SLM API & Shadow Endpoint Benchmark Report

**Artifact:** [`evidence/performance/phase6_benchmark_results.json`](../evidence/performance/phase6_benchmark_results.json)  
**Measurement Method:** In-process FastAPI ASGI via `fastapi.testclient.TestClient(app)` (`NEXUS_ENV=test`, `DISABLE_RATE_LIMIT=1`, fallback heuristic predictor, SQLite WAL shadow storage in isolated `tmp_dir`).

> **Scope Caveat:** In-process `TestClient` benchmarks exclude TCP socket serialization, TLS termination handshake, and external Redis network round-trips. Concurrent multi-process throughput under live Uvicorn + Redis must be measured in staging prior to production traffic cutover.

---

## 1. Endpoint Latency & Payload Measurements

| Method & Path | Sample Count | P50 (ms) | P95 (ms) | P99 (ms) | Mean (ms) | Mean Payload (bytes) | Error Count |
|---|---:|---:|---:|---:|---:|---:|---:|
| `GET /health` | `60` | `5.012` | `6.476` | `7.636` | `5.189` | `531.0` | `0` |
| `GET /ready` | `40` | `4.035` | `6.581` | `7.415` | `4.425` | `609.0` | `0` |
| `GET /shadow/health` | `60` | `5.437` | `7.832` | `76.759` | `8.223` | `94.0` | `0` |
| `POST /predict` (seq) | `60` | `6.756` | `9.988` | `22.903` | `7.635` | `675.0` | `0` |
| `POST /predict` (`concurrency=4`) | `24` | `23.877` | `37.038` | `39.291` | `26.219` | `n/a` | `0` |
| `POST /shadow/ingest` | `40` | `19.196` | `23.304` | `24.648` | `19.421` | `886.6` | `0` |
| `GET /shadow/metrics` | `40` | `7.969` | `10.588` | `26.545` | `9.004` | `1783.0` | `0` |
| `POST /shadow/review` | `20` | `12.846` | `18.074` | `20.547` | `14.166` | `390.0` | `0` |

---

## 2. Overhead Decomposition Insights

1. **API Wrapper Overhead (`POST /predict`):**
   - Pure heuristic prediction takes `0.818 ms` `P50` (`0.947 ms` mean), whereas `POST /predict` through FastAPI ASGI middleware (`SecurityHeadersMiddleware`, `MaxRequestBodySizeMiddleware`, `RateLimitingMiddleware`, Pydantic validation, `TelemetryLogger` append, JSON serialization) averages `7.635 ms` (`~6.7 ms` HTTP/middleware/telemetry overhead on local single-process Windows).
2. **Shadow Write Path Overhead (`POST /shadow/ingest`):**
   - `POST /shadow/ingest` averages `19.421 ms` (`P95=23.304 ms`) because ingress validates webhook auth/signature, redacts PII, computes SHA-256 idempotency, enqueues async work, and commits SQLite WAL rows + `shadow_events` hash-chain entries synchronously during queue processing.
3. **Bounded Memory Stability (`POST /predict` 60-call loop):**
   - Verified via `tests/test_phase6_security_perf_reliability.py::test_predict_fallback_memory_stability_bounded` (`tracemalloc` peak `< 32 MB`, `0` failed requests).
