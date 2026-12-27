# G8 Shadow Deployment Status

- **Generated (UTC):** `2026-12-27T06:23:24.035105+00:00`
- **Source Branch / Commit:** `feat/nexus-slm-final-completion` @ `b4ead4061b9f6c9e5197c00e3b3c9ab4828453a8` (base `origin/main` @ `b4ead4061b9f6c9e5197c00e3b3c9ab4828453a8`)
- **Execution Environment:** `Windows-10-10.0.26300-SP0` | Python `3.10.11`
- **Verification Command:** `cat evidence/shadow/g8_preflight_12_matrix.json`
- **Primary Evidence:** `evidence/shadow/g8_preflight_12_matrix.json`, `docker-compose.staging.yml`

---

- **Local preflight:** `4 / 12` passed (`AUTHORIZATION_PENDING`).
- **Real authorized tickets:** **`0 / 5,000`** over `>= 14` days.
- **Hardening completed in this pass:** `shadow_pipeline.py` uses `BEGIN IMMEDIATE` for `shadow_events` hash chain, `busy_timeout=15000`, `idx_shadow_preds_ticket_env` index, `_log_lock` around log rotation/purge, rotates `reviews_log_path` & `audit_log_path`, purges `shadow_reviews.jsonl` + `.jsonl.1`, fixes `QueueFull` dedup-cache poisoning; `api/auth.py` emits non-mutation headers on `/shadow/*` 401/403; `preflight.py` Check 7 rejects empty `/run/secrets` dirs and Check 12 performs temp write probe; `docker-compose.staging.yml` exposes `TRUSTED_PROXIES` and ingress healthcheck.
