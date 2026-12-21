# NEXUS-SLM Failure Mode and Effects Analysis (FMEA)

**Version:** `1.0` (`2026-12-14`)  
**Scope:** API Gateway, Model Loading & Inference, Telemetry Logging, Shadow Persistence, and Disaster Recovery.

---

## Failure Mode Matrix

| Failure Mode | Trigger / Cause | Local Effect | Upstream Impact | Implemented Safeguard | Verification Evidence |
|---|---|---|---|---|---|
| **Inference Timeout** | Slow neural call exceeds `ShadowPipeline.timeout_seconds` | Marks record `STATUS=TIMEOUT`, `error_code=INFERENCE_TIMEOUT`, forces `requires_human=true` | None (isolated) | `asyncio.wait_for` around worker thread + audit persistence | `test_failure_isolation_retries_malformed_outputs_and_db_restart_recovery` (**PASSED**) |
| **Inference Exception / Crash** | Runtime exception inside `predictor_fn` | Bounded retry, then `STATUS=ERROR` with sanitized `error_msg` (`sanitize_pii`/`PrivacyRedactor`) | None (isolated) | Retries + fallback/escalation flag preserved | `test_failure_isolation_retries_malformed_outputs_and_db_restart_recovery` (**PASSED**) |
| **Malformed Model Outputs** | Invalid label, `NaN`/`Inf` confidence, out-of-range score | Forced `output_validity=false`, `requires_human=true`, `unsupported_inputs` incremented | Safe human escalation | Strict `CATEGORIES`/`PRIORITIES`/`LANGUAGES` + `math.isfinite` bounds | `test_failure_isolation_retries_malformed_outputs_and_db_restart_recovery` (**PASSED**) |
| **V5 `trainable_state_dict` Load Error (`REL-04`)** | Loading research `.pt` checkpoint missing `"model_state_dict"` key | Previously raised `RuntimeError` on float `"temperature_cat"` | Model fallback only / strict 503 | **Fixed Phase 6:** unwraps `"trainable_state_dict"`, attaches & merges LoRA, fills temperature buffers | `test_classifier_engine_loads_research_trainable_state_dict_format` (**PASSED**) |
| **Missing Binary Weights in Strict Mode** | `NEXUS_STRICT_NEURAL_MODE=true` without weights on disk | `/ready` & `/predict` return `503 Service Unavailable` | Fails closed (no silent heuristic masquerading) | `strict_neural_mode` readiness & route gates | `test_failure_injection_rollback_and_strict_mode` (**PASSED**) |
| **Missing Production Secrets** | Unset or weak `NEXUS_ADMIN_KEY` / `NEXUS_PILOT_HMAC_SALT` in `production` / `AUTHORIZED_STAGING` | Application startup / pipeline constructor raises `ValueError`/`RuntimeError` | Refuses insecure boot | Startup secret policy + fail-closed HMAC check | `TestAdminKeySecurity` (`18` cases) + `test_hmac_fail_closed...` (**PASSED**) |
| **JSONL Log Disk Write Failure** | Unwritable path / permission error / disk full on `.jsonl` sink | Increments `prediction_write_failures` / `audit_write_failures` / `write_failures` | Core prediction / SQLite row still succeeds | Exception isolation in `_write_prediction`, `_write_escalation_audit`, `TelemetryLogger.log_request` | `test_shadow_disk_write_failure_isolation` (**PASSED**) |
| **Primary SQLite Corruption / Loss (`REL-03`)** | Corrupt DB header bytes / truncated WAL / disk fault | `sqlite3.DatabaseError` when opening primary DB | Shadow history lost unless backup exists | Online `sqlite3.Connection.backup()` + `verify_backup()` restore path | `test_shadow_backup_verify_restore_and_tamper_detection` + `phase6_reliability_results.json` (**PASSED**) |
| **Audit Chain Tampering** | Direct `UPDATE`/`DELETE` on `shadow_events` table | Hash verification detects mismatch (`broken_at_index`) | Detected at audit check / backup verification | SHA-256 `prev_hash -> entry_hash` chain check | `test_shadow_backup_verify_restore_and_tamper_detection` (**PASSED**) |
| **Redis Outage During Rate Limiting** | Redis unreachable on configured `REDIS_URL` | Logs warning and falls back to per-process in-memory sliding window | Zero API blackout (degrades to per-worker window) | `RedisSlidingWindowRateLimiter` fallback catch | `test_redis_rate_limiter_falls_back_gracefully_on_connection_error` (**PASSED**) |
| **Out-of-Order / Cross-Host Replay** | Duplicate webhook ticket or API retry after restart | Duplicate request dropped cleanly (`DUPLICATE_DROPPED`) | Zero duplicate DB rows or distorted metrics | SQLite `UNIQUE(environment_mode, idempotency_key)` constraint surviving restarts | `test_shadow_backup_verify_restore_and_tamper_detection` (**PASSED**) |
