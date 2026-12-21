# GAP-05 Remote Redis CI Audit & Verification Report

**Audit Date (UTC):** `2026-12-14`  
**Local Verification Status:** `IMPLEMENTED_AND_LOCALLY_TESTED`  
**Remote Execution Status:** **`PENDING_REMOTE_VERIFICATION`** *(Remote branch `origin/feat/nexus-slm-final-evidence-closure` remains at `df7265e2acbca36933a606f48c47ee98bbf6e9f3`; GitHub push awaits user authorization)*

---

## 1. Rate Limiter & Acceptance Test Audit

### 1.1 Production Implementation ([`api/middleware.py`](../api/middleware.py))
- **`RedisSlidingWindowRateLimiter`** uses `SLIDING_WINDOW_LUA_SCRIPT` via single atomic `eval(script, 1, key, now, window, limit, member_id)` sorted-set (`ZSET`) transaction.
- **Expiry & Cleanup:** Lua sets `EXPIRE key math.ceil(window) + 5` on accepted entries and evicts expired window entries (`ZREMRANGEBYSCORE`) atomically.
- **Key Isolation & Event-Loop Safety:** `_ensure_redis_for_current_loop()` isolates connection pools across event loops (`TestClient`), and `reset_state()` rotates key namespace prefixes (`_r<hex>:`).
- **Failure Modes:** `degraded_local` activates cooldown-bounded local in-memory fallback with automatic recovery probing; `strict_reject` increments `strict_rejections` and raises `RateLimiterUnavailableError` fail-closed.

### 1.2 Integration Test Hardening ([`tests/test_security_remediation.py`](../tests/test_security_remediation.py))
- Audited `test_redis_rate_limiter_atomic_concurrency_cannot_exceed_limit`:
  - Previously, unavailable Redis ALWAYS invoked `pytest.skip(...)`, relying only on a secondary CI stdout check.
  - **Hardened in GAP-05:**
    - Checks explicit `NEXUS_REDIS_TEST_REQUIRED=true` flag (`("1", "true", "yes")`).
    - Configures explicit `socket_connect_timeout=3.0` and `socket_timeout=3.0` on `aioredis.from_url(...)`.
    - When `NEXUS_REDIS_TEST_REQUIRED=true`, unreachable Redis closes client cleanly and raises `pytest.fail(...)` — skipping is strictly forbidden.
    - When `NEXUS_REDIS_TEST_REQUIRED` is unset/false locally without Redis daemon, skips gracefully.
    - Asserts exact concurrency invariants (`allowed_count == 10`, `denied_count == 15` across `25` concurrent `asyncio.gather` calls), verifies `mode == "redis_distributed"` and finite Redis key TTL (`ttl > 0`), and cleans keys in `try ... finally:`.

---

## 2. GitHub Actions Workflow Configuration ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml))

Added dedicated **`redis-integration`** job alongside mandatory **`lint-and-tests`** check:
- **Service Image:** `redis:7.4-alpine` (`ports: 6379:6379`) with container health check `--health-cmd "redis-cli ping" --health-interval 5s --health-timeout 3s --health-retries 5`.
- **Host/Port:** Runner executes steps on `ubuntu-latest` host network mapped to `REDIS_URL=redis://localhost:6379/0`.
- **Readiness & Mandatory Gate:**
  - Dedicated `Verify Live Redis 7.4 Readiness & Health` step retries `redis.from_url('redis://localhost:6379/0').ping()` before invoking tests.
  - Passes `NEXUS_REDIS_TEST_REQUIRED: "true"`.
  - Executes `pytest --strict-markers -m redis -v --tb=short --junitxml=redis-integration-junit.xml`.
  - Parses `redis-integration-junit.xml` enforcing `tests >= 1`, `skipped == 0`, `failures == 0`, `errors == 0`, and uploads `redis-integration-evidence`.

---

## 3. Verification Status Breakdown

| Check | Status | Notes |
|---|---|---|
| Local in-process/mocked Redis suite (`tests/test_redis_production_acceptance.py` `5/5`, failover, worker burst, strict_reject) | `PASSED` | Mocked/simulated ZSET behavior |
| `NEXUS_REDIS_TEST_REQUIRED=true` fail-on-unreachable enforcement (`tests/test_gap05_redis_and_trivy.py`) | `PASSED` | Verified `pytest.fail` vs `pytest.skip` paths |
| Real local Redis concurrency (`test_redis_rate_limiter_atomic_concurrency_cannot_exceed_limit`) | `SKIPPED` | No local Redis daemon running on Windows laptop (`NEXUS_REDIS_TEST_REQUIRED` unset) |
| Remote GitHub Actions `redis-integration` execution | **`PENDING_REMOTE_VERIFICATION`** | Recorded remote state in [`evidence/ci/gap05/remote_github_state.json`](../evidence/ci/gap05/remote_github_state.json); awaiting authorized push |
