# Observability, Telemetry & Live UI Acceptance Report

**Verification Date:** 2026-11-25  
**Core Modules:** [`src/utils/logger.py`](../src/utils/logger.py), [`api/main.py`](../api/main.py), [`api/middleware.py`](../api/middleware.py), [`dashboard/next.config.js`](../dashboard/next.config.js)

---

## 1. Structured JSON Logging (`src/utils/logger.py`)

Configured `JsonLogFormatter` as default production log formatter (toggleable to human-readable text via `NEXUS_LOG_FORMAT=text`), emitting UTF-8 single-line JSON events with `timestamp` (UTC ISO-8601), `level`, `logger`, `message`, optional trace fields, and exception tracebacks without leaking ticket free text or secrets.

Live `uvicorn` startup log capture verified:
```json
{"timestamp": "2026-11-25T18:26:15.064450+00:00", "level": "INFO", "logger": "api.main", "message": "Initializing NEXUS-SLM inference service..."}
{"timestamp": "2026-11-25T18:26:15.072450+00:00", "level": "INFO", "logger": "api.main", "message": "Service running with verified deterministic heuristic fallback for nexus-qlora-v1."}
```

---

## 2. Extended Prometheus Endpoint (`GET /metrics?format=prometheus`)

Exported all 10 operational metrics from live service telemetry and runtime rate-limiter state:

- `nexus_requests_total` (counter)
- `nexus_error_rate` (gauge)
- `nexus_latency_p50_ms` (gauge)
- `nexus_latency_p95_ms` (gauge)
- `nexus_escalation_rate` (gauge)
- `nexus_fallback_activations_total` (counter — incremented on every `heuristic_fallback` inference)
- `nexus_model_load_failures_total` (counter — incremented on GGUF/ONNX/PEFT load failure)
- `nexus_rate_limit_rejections_total` (counter — sum of HTTP `429` + strict fail-closed `503` rejections)
- `nexus_redis_available` (gauge — `1` when Redis rate limiter healthy, `0` when memory/degraded)
- `nexus_active_model_info{version="...",inference_mode="..."}` (gauge — `1`)

---

## 3. Live API & Next.js Dashboard Smoke Verification

Executed against real `uvicorn api.main:app` process (`PORT=18088`) + production `npm run build` in `dashboard/`:

| Check | Outcome | Observed Result |
|---|---|---|
| `GET /health` | **PASS** | `status="healthy"`, `inference_mode="heuristic_fallback"` |
| `GET /ready` | **PASS** | `ready=true` |
| `GET /live` | **PASS** | `status="alive"`, PID reported |
| `POST /api/v1/predict` | **PASS** | `payment_failure` / `high` / `hinglish`, `X-Nexus-Inference-Mode: heuristic_fallback`, `confidence_status="unavailable"` |
| `GET /metrics?format=prometheus` | **PASS** | Exposed all 10 metrics (`nexus_fallback_activations_total 1`, `nexus_redis_available 0`) |
| `GET /evaluation/summary` | **PASS** | Served canonical V3 + V2 historical + baseline ladder JSON keys (`17` keys) |
| `dashboard/` (`next build`) | **PASS** | Compiled cleanly with env-configurable `API_BACKEND_URL` rewrite (`next.config.js`) |
