# NEXUS-SLM Phase 6 Reliability Report

**Generated (UTC):** `2026-12-14`  
**Reliability Evidence JSON:** [`evidence/reliability/phase6_reliability_results.json`](../evidence/reliability/phase6_reliability_results.json)  
**Test Log:** [`evidence/security/phase6_test_results.txt`](../evidence/security/phase6_test_results.txt)

---

## 1. Executive Reliability Assessment

NEXUS-SLM's inference API and shadow pilot subsystem demonstrate strong local fault isolation, idempotency, bounded memory usage, and recoverable persistence across all tested local failure scenarios, with two key Phase 6 reliability defects remediated:

1. **`REL-03` — SQLite WAL Online Backup & Verification Implemented:** Added `ShadowPipeline.backup_database()` (`sqlite3.Connection.backup`) and `ShadowPipeline.verify_backup()` (row counts + full `shadow_events` SHA-256 hash chain verification) in [`src/pilot/shadow_pipeline.py`](../src/pilot/shadow_pipeline.py).
2. **`REL-04` — Research Checkpoint Loading Defect Fixed:** Fixed `ClassifierInferenceEngine.from_checkpoint()` in [`src/inference/engine.py`](../src/inference/engine.py) so V5 checkpoints containing `"trainable_state_dict"` + LoRA keys + float `"temperature_cat"` / `"temperature_prio"` load cleanly instead of failing with `RuntimeError` inside `load_state_dict()`.
3. **`REL-05` — Test Configuration Synchronization Fixed:** Added `_sync_app_config_around_tests()` in [`tests/conftest.py`](../tests/conftest.py) eliminating cross-test `AppConfig` cache drift (`test_failure_injection_rollback_and_strict_mode` now passes consistently alongside all shadow/security suites).

---

## 2. Verified Reliability Mechanisms

- **Non-Invasive Shadow Failure Isolation:** Timeouts, raised exceptions, invalid `NaN`/`inf` confidences, and unknown categories from `predictor_fn` are caught, recorded as `TIMEOUT`/`ERROR`/`requires_human=true` in SQLite/audit JSONL, and never propagate upstream (`test_failure_injection_rollback_and_strict_mode`, `test_failure_isolation_retries_malformed_outputs_and_db_restart_recovery` — **PASSED**).
- **Disk Sink Write Isolation:** Verified via `test_shadow_disk_write_failure_isolation` (**PASSED**): when JSONL sinks fail (`OSError` / unwritable sink), `ShadowPipeline` increments `prediction_write_failures` without raising and preserves SQLite persistence (`db_persisted=True`).
- **Telemetry File Rotation & Memory Boundedness:** [`monitoring/telemetry.py`](../monitoring/telemetry.py) rotates `telemetry.jsonl` at `10 MB`, uses a bounded `deque(maxlen=5000)` window for reads, and limits errors cleanly via `write_failures`.
- **Rate-Limiter Graceful Fallback:** `RedisSlidingWindowRateLimiter` falls back to in-memory sliding-window throttling on Redis connection error (`test_redis_rate_limiter_falls_back_gracefully_on_connection_error` — **PASSED**).

---

## 3. External & Architectural Boundaries Still Open

- **Live Redis Multi-Worker Atomic Rate Limiting:** Local sandbox has no Redis daemon at `localhost:6379`; `test_redis_rate_limiter_atomic_concurrency_cannot_exceed_limit` skipped locally (`BLOCKED_EXTERNAL_INFRASTRUCTURE` until CI `redis:7.4-alpine` job runs).
- **Single-Host SQLite Topology:** SQLite WAL handles single-instance durability reliably (`647.32 ms` for `40` transactional inserts + hash chain), but multi-replica horizontal scaling requires migrating shadow state to PostgreSQL or single-writer isolation.
