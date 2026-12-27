# G8 Shadow Deployment Security Requirements

All 12 checks in `src/pilot/preflight.py` must return `PASS` (`12/12`) prior to `AUTHORIZED_PRODUCTION_SHADOW`:

| Control | Requirement | Enforcement Artifact |
|---|---|---|
| Ingress Transport | Strict TLS 1.3 only, HSTS, `nosniff`, `DENY`, `no-referrer`, `1 MiB` body cap, `server_tokens off` | `deploy/nginx/staging_tls13.conf` |
| Redis Transport & Fail-Closed | `redis:7.4-alpine` TLS (`--tls-port 6379 --port 0`), `rediss://` URL, AUTH password, `RATE_LIMIT_FAIL_CLOSED=true` (`strict_reject` HTTP 503 on outage) | `docker-compose.staging.yml`, `api/middleware.py` |
| Secrets Management | Vault/Docker secrets mounted at `/run/secrets` (`vault_*` source verified); zero plaintext repo secrets | `src/pilot/secret_manager.py` |
| Encryption at Rest | Cloud KMS / Vault Transit key (`NEXUS_KMS_KEY_ID`) with rotation enabled, encrypted PVC/EBS & encrypted backup bucket | `src/pilot/secret_manager.py`, Check 6 |
| Auth & Webhooks | `NEXUS_ADMIN_KEY` (≥ 32 chars, constant-time Bearer), persistent `NEXUS_PILOT_HMAC_SALT` (≥ 32 chars, versioned rotation), mandatory `X-Nexus-Signature` | `api/auth.py`, `api/shadow.py` |
| Reviewer Auth | Per-reviewer PBKDF2-HMAC `X-Nexus-QA-Token` matching supplied `reviewer_id` & scope | `src/pilot/qa_roster.py`, `api/shadow.py` |
| Persistence & Scaling | SQLite WAL strictly single-writer (`NEXUS_REPLICA_COUNT=1`); multi-replica requires HA PostgreSQL | `src/pilot/preflight.py` Check 9 |
| Container Hardening | Non-root user, `cap_drop: [ALL]`, `no-new-privileges:true`, isolated `internal: true` bridge network | `docker-compose.staging.yml` |
| Audit Integrity & Privacy | SHA-256 hash-chained `shadow_events` (`BEGIN IMMEDIATE`), 17-class `PrivacyRedactor`, 30-day rolling purge incl. `shadow_reviews` & `.jsonl.1` | `src/pilot/shadow_pipeline.py`, `GET /shadow/audit/verify` |
| CORS & Rate Limiting | Explicit origin allowlist (no wildcard `*` token in CSV), trusted-proxy IP resolution | `src/pilot/preflight.py` Check 3, `api/middleware.py` |
