# NEXUS-SLM — Neural Serving, Concurrency Load & Failure-Injection Report

> **Verification Status:** `VERIFIED_BY_TEST` & `VERIFIED_BY_ARTIFACT` (`scripts/evaluation/run_load_and_failure_suite.py`, `experiments/artifacts/load_and_failure_report.json`, `tests/test_neural_inference_and_lifecycle.py`, `tests/test_load_and_failure_suite.py`)  
> **Measurement Scope Disclosure:** All throughput and tail-latency numbers below were measured **locally on CPU** using in-process ASGI execution (`FastAPI TestClient` + `ThreadPoolExecutor`, Python `3.10.11`, Windows `10`, `12` logical CPUs, `cuda_available: false`, `tracemalloc_peak_mb: 7.48` MB). These are reproducible engineering integration measurements and **must not** be presented as distributed production SLA numbers.

---

## 1. Real Neural Serving Architecture & Lifecycle Invariants

Unlike fallback-only container smoke tests (`NEXUS_FALLBACK_ONLY=true`), `api/main.py` and `src/inference/engine.py` enforce full neural lifecycle guarantees verified via real PyTorch checkpoints (`ClassifierInferenceEngine`) and real cached HuggingFace transformers:

1. **Compact PyTorch Dual-Stream & Transformer Integration (`test_real_neural_classifier_serving_and_safety_policy`):**
   - Saves and loads a genuine `ScriptAwareDualStreamClassifier` + compact `BertModel` + WordPiece `PreTrainedTokenizerFast` checkpoint (`classifier_checkpoint.pt`, `classifier_config.json`, `manifest_sha256.json`) from disk.
   - Verifies `/ready` (`200`), `POST /predict` (`X-Nexus-Inference-Mode: neural`, `confidence_status: calibrated_temperature`), deterministic repeat outputs, deterministic safety escalation over high-confidence neural predictions, and resource cleanup on shutdown (`inference_engine is None`).
2. **Opt-In Pretrained HuggingFace Integration (`@pytest.mark.neural`, `test_opt_in_pinned_pretrained_hf_dual_stream_integration`):**
   - Loads cached pinned `l3cube-pune/hing-roberta` snapshot (`local_files_only=True`, `trust_remote_code=False`) inside `ScriptAwareDualStreamClassifier`, runs English, Devanagari Hindi, and Romanized Hinglish inference end-to-end via `/predict`.
   - Explicitly disclosed as **head-unfinetuned integration verification** (verifies tokenizer/encoder/dual-stream serving path; benchmark accuracy metrics come strictly from canonical Kaggle T4 runs).
3. **Concurrency-Safe Atomic Model Replacement & Rollback:**
   - `_get_runtime_snapshot()` captures `(ACTIVE_VERSION, inference_engine)` atomically under `_MODEL_STATE_LOCK` (`threading.RLock`) so active worker threads never mix old model predictions with newly committed version metadata.
   - `POST /model/rollback` serializes swaps behind `_get_swap_lock()` (`asyncio.Lock`), loads weights off the event loop (`asyncio.to_thread`), refuses corrupted/missing-hash/oversized checkpoints (`503`, `model_load_failures_total += 1`) while keeping the prior healthy engine intact, and never nulls an in-flight engine's `.model` reference mid-request.

---

## 2. Executable Concurrency & Load Sweep Results

Generated directly by [`scripts/evaluation/run_load_and_failure_suite.py`](../scripts/evaluation/run_load_and_failure_suite.py) and persisted in [`experiments/artifacts/load_and_failure_report.json`](../experiments/artifacts/load_and_failure_report.json) (`36` requests per sweep):

| Scenario | Concurrency | Requests | Throughput (req/s) | P50 (ms) | P95 (ms) | P99 (ms) | Mean (ms) | Error / Timeout Rate | Process RSS After (MB) | CPU Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`fallback_c1`** | 1 | 36 | 82.82 | 7.732 | 11.293 | 101.282 | 12.024 | 0.0% / 0.0% | 216.60 | 0.4375 |
| **`fallback_c4`** | 4 | 36 | 134.98 | 28.824 | 33.369 | 35.736 | 28.912 | 0.0% / 0.0% | 217.78 | 0.2656 |
| **`fallback_c16`** | 16 | 36 | 130.07 | 113.090 | 126.260 | 129.191 | 106.323 | 0.0% / 0.0% | 222.12 | 0.2812 |
| **`fallback_c32`** | 32 | 36 | 122.94 | 226.320 | 237.350 | 239.765 | 209.796 | 0.0% / 0.0% | 225.99 | 0.2812 |
| **`neural_dual_stream_c1`** | 1 | 36 | 39.77 | 24.777 | 28.950 | 32.030 | 25.074 | 0.0% / 0.0% | 233.82 | 7.1406 |
| **`neural_dual_stream_c4`** | 4 | 36 | 46.80 | 83.821 | 96.710 | 105.236 | 82.648 | 0.0% / 0.0% | 242.82 | 6.1094 |

*(Note: Multi-threaded PyTorch intra-op CPU kernels saturate all local cores during `neural_dual_stream_c4`, limiting concurrency scaling on CPU relative to deterministic rules and accounting for higher CPU seconds.)*

---

## 3. Failure-Injection & Bounded-Memory Verification (`12/12 PASS`)

Every failure scenario below executed against live FastAPI / middleware / `ShadowPipeline` code in `run_load_and_failure_suite.py`:

| Injected Failure Scenario | Observed Behavior & HTTP Status | Pass |
|---|---|---|
| **Corrupted `.pt` / SHA Mismatch Rollback** | `POST /model/rollback` returned `503`; `model_load_failures_total` incremented; prior healthy `load-dual-v1` kept active | `PASS` |
| **Invalid Model Outputs (`NaN` confidence + bogus label)** | `POST /predict` returned `200` with `requires_human: true`, `confidence: null`, `escalation_reason: parse_or_schema_validation_failure`, `inference_invalid_outputs_total++` | `PASS` |
| **Model Unavailable under `strict_neural_mode`** | `GET /ready` returned `503`; `POST /predict` returned `503` (silent fallback blocked) | `PASS` |
| **Slow Model Inference Timeout (`> 0.05s`)** | `POST /predict` returned `504` (`REQUEST_TIMEOUT`); `inference_timeouts_total` incremented | `PASS` |
| **Burst Traffic & Bounded Rate Limiter (`max_clients`)** | `15/30` allowed (`200`), `15/30` rejected (`429`); `SlidingWindowRateLimiter` evicted keys to cap (`<= 50`) across `200` unique client IPs | `PASS` |
| **Queue Overflow & Backpressure** | `ShadowPipeline(max_queue_size=2)` returned `ENQUEUED` x2 then `BACKPRESSURE_DROPPED` x2; `ConcurrencyAndTimeoutMiddleware` tested in `tests/test_load_and_failure_suite.py` (`503 CONCURRENCY_LIMIT_EXCEEDED`) | `PASS` |
| **Audit/Telemetry Write Failure & Rotation** | Unwritable telemetry directory incremented `write_failures` (`+1`) without crashing `/predict` (`200`); `TelemetryLogger(max_log_bytes=1200, max_records_read=5)` performed `6` rotations & capped reads | `PASS` |
| **Client Disconnect / Task Cancellation** | Cancelled in-flight task released semaphore cleanly; subsequent `/predict` returned `200` | `PASS` |
| **Redis Outage (`degraded_local`)** | Fell back to local sliding window (`ok=True`, `degraded=True`) without blocking service | `PASS` |
| **Redis Outage (`strict_reject`)** | Raised `RateLimiterUnavailableError` / `503` fail-closed (`healthy=False`) | `PASS` |
| **Redis Recovery After Cooldown** | Transitioned cleanly `healthy: False -> True` after cooldown probe | `PASS` |
| **Dashboard / API Comm Failure Contract** | Backend `503` includes structured JSON (`detail` / `error_code`); `dashboard/tests/dashboard.test.tsx` verifies UI `503` & `ECONNREFUSED` handling with zero React errors | `PASS` |

---

## 4. Fail-Closed vs. Deterministic Fallback Policy Matrix

| Condition / Failure Mode | Policy Classification | Action Taken | Rationale |
|---|---|---|---|
| `strict_neural_mode=true` + missing weights | **Fail Closed (`503`)** | Refuse `/ready` and `/predict` | Explicit deployment SLA prohibits silent heuristic downgrade |
| `NEXUS_FALLBACK_ONLY=true` or non-strict missing weights | **Explicit Deterministic Fallback (`200`)** | Run `get_fallback_prediction` + `X-Nexus-Inference-Mode: heuristic_fallback` + `Policy` | Safe, transparent degraded operation with all safety rules active |
| Corrupt `.pt` / SHA mismatch / OOM size guard on swap | **Fail Closed (`503`) + Keep Prior Model** | Reject swap, increment `model_load_failures_total`, keep healthy active version | Prevents broken artifact from taking down live neural serving |
| Missing `models/artifact_manifest.json` or SHA tampering | **Fail Closed (`/ready` -> `503`)** | Mark service unready (`manifest_verified: false`) | Stops orchestrator routing traffic to unverified weights |
| Non-finite neural confidence (`NaN`/`Inf`), OOB confidence, or invalid enum label | **Fail Closed Escalation (`200`)** | Override `confidence=None`, force `requires_human=True`, increment counter | Never issue automated confident decision from corrupted logits |
| Inference / middleware timeout | **Fail Closed (`504`)** | Cancel & return `REQUEST_TIMEOUT`, increment `inference_timeouts_total` | Protects worker threads from starvation |
| Redis unavailable (`strict_reject` vs `degraded_local`) | **Configurable: Fail Closed (`503`) or Local Window** | Configured via `NEXUS_RATE_LIMIT_FAILURE_MODE` | Matches single-node vs multi-replica security requirements |
| Telemetry disk write failure | **Degrade Observably (`write_failures++`)** | Increment counter and continue triage with deterministic policy | Transient telemetry disk error should not drop safety escalation |
