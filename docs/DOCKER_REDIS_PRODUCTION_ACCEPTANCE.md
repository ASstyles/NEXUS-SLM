# Docker & Redis Production Acceptance Report (Workstream 11)

> **Status:** Code, Config, Multi-Worker Redis Tests (`5/5`), and Live Uvicorn HTTP Benchmarks Verified; Local Linux Docker Daemon Unavailable on Host (CI-Executed)  
> **Key Artifacts:** [`Dockerfile`](file:///C:/Users/avira/Desktop/NEXUS-SLM/Dockerfile), [`docker-compose.yml`](file:///C:/Users/avira/Desktop/NEXUS-SLM/docker-compose.yml), [`src/utils/config.py`](file:///C:/Users/avira/Desktop/NEXUS-SLM/src/utils/config.py), [`api/middleware.py`](file:///C:/Users/avira/Desktop/NEXUS-SLM/api/middleware.py), [`tests/test_redis_production_acceptance.py`](file:///C:/Users/avira/Desktop/NEXUS-SLM/tests/test_redis_production_acceptance.py)

---

## 1. Configuration Parity & No-Silent-Downgrade Guarantee

1. **Docker Compose / CI Alias Mapping (`src/utils/config.py`):** Mapped standard deployment env vars cleanly (`ENVIRONMENT` -> `NEXUS_ENV`, `ADMIN_API_KEY` -> `NEXUS_ADMIN_API_KEY`, `RATE_LIMIT_FAIL_CLOSED`, `RATE_LIMIT_MAX_REQUESTS`, `TRUSTED_PROXIES`).
2. **Automatic Redis Backend Activation:** When `REDIS_URL` or `NEXUS_REDIS_URL` is configured, runtime defaults to `"redis"` rate limiting unless explicitly overridden — preventing accidental per-worker in-memory fragmentation. Both API services in [`docker-compose.yml`](file:///C:/Users/avira/Desktop/NEXUS-SLM/docker-compose.yml) explicitly set `NEXUS_RATE_LIMITING_BACKEND=redis`.
3. **Fail-Closed Outage Discipline (`api/middleware.py`):** In `production` / `staging` with `rate_limit_fail_closed=true` (and `strict_reject` mode), Redis connectivity loss returns HTTP `503` instead of silently downgrading to unconstrained local buckets.

---

## 2. Lean Multi-Stage Non-Root `Dockerfile`

- Uses `requirements-runtime.txt` (**14** runtime packages) rather than installing training/notebook dependencies.
- Removed all `|| true` failure swallowing (`ARG INSTALL_GGUF=false` opt-in rather than ignoring build failures).
- Runs under dedicated non-root `nexus` user (`chown`), enforces `MaxRequestBodySizeMiddleware` (HTTP `413 Payload Too Large`), and exposes `/health` and `/ready` Docker healthcheck probes.

---

## 3. Verified Redis & Live HTTP Concurrency Acceptance Results

### 3.1 Redis Production Acceptance Suite (`tests/test_redis_production_acceptance.py`)
All **5** tests passed (`5 passed in 7.80s` prior to final doc edits; re-verified in final pytest suite), validating:
1. Compose alias environment mapping and automatic Redis selection.
2. Atomic global limit (`15` requests across `2` simulated API workers under `25`-request burst).
3. Simulated TCP connection drop, degraded local fallback (`x-ratelimit-mode`), and automatic recovery once Redis reconnects.
4. `strict_reject` HTTP `503` behavior during Redis outage.
5. `MaxRequestBodySizeMiddleware` HTTP `413` enforcement.

### 3.2 Live Uvicorn Multi-Client Load & Failover Audit ([`experiments/artifacts/distributed_reliability_live_audit.json`](file:///C:/Users/avira/Desktop/NEXUS-SLM/experiments/artifacts/distributed_reliability_live_audit.json))

- **Security & Contract Probes:** `/health` `200`, `/ready` `200`, `/model/rollback` returns `401` without API key and `403` with bad key, oversize request rejected `422`/`413`, `X-Request-ID` & `X-RateLimit-Mode` headers present, `/metrics` Prometheus exposition `200` (`453` tracked requests, `0` model load failures).
- **Live Burst 429 Enforcement (`limit=10`, `15` requests):** `10` allowed (`200`), `5` throttled (`429`) with `retry-after`, `x-ratelimit-limit: 10`, `x-ratelimit-remaining: 0`.
- **Concurrency Scaling (150 requests/tier against live Uvicorn):**

| Concurrency | Duration | Throughput | Status 200 | P50 Latency | P95 Latency | P99 Latency |
|---:|---:|---:|---:|---:|---:|---:|
| c = 1 | 1.373 s | 109.26 req/s | 150 / 150 | 8.73 ms | 9.86 ms | 10.73 ms |
| c = 10 | 1.285 s | 116.75 req/s | 150 / 150 | 84.86 ms | 101.21 ms | 104.16 ms |
| c = 25 | 1.353 s | 110.84 req/s | 150 / 150 | 215.14 ms | 262.77 ms | 287.32 ms |

---

## 4. Honest Host Environment Disclosure

On this Windows workstation, neither `docker` CLI nor a standalone `redis-server` daemon is installed natively (`live_redis_daemon_local: false`). Therefore:
- Local Redis tests exercised our faithful in-process shared store TCP drop/recovery harness and `RedisSlidingWindowRateLimiter`.
- Live Linux `docker build`, container `/health` smoke test, live `redis:7-alpine` service integration tests, and Trivy container vulnerability scanning are wired cleanly into [`.github/workflows/ci.yml`](file:///C:/Users/avira/Desktop/NEXUS-SLM/.github/workflows/ci.yml) for execution on Ubuntu runners upon push.
