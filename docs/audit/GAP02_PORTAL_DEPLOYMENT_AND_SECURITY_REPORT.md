# NEXUS-SLM GAP-02 Portal Deployment & Security Verification Report

**Audit Date (UTC):** `2026-12-21`  
**Portal Version:** `2.2.1` (`evaluation/annotation_dashboard.py` + `evaluation/canonical_store.py`)  
**Deployment Readiness:** `READY_FOR_TLS_PROVISIONED_HOST_DEPLOYMENT` (no public host/domain/TLS cert provisioned in local workspace)

---

## 1. Security & Operational Controls Verified

| Control | Implementation | Verification Status |
|---|---|---|
| Pseudonymous reviewer IDs | Regex + disallowed LLM/synthetic token check (`qwen`, `smollm`, `gpt`, `llm`, `synthetic`, `heuristic`, `model_`, `claude`, `gemini`) | `VERIFIED` |
| Unique scoped authentication tokens | `secrets.token_urlsafe(24)` stored only as PBKDF2-HMAC-SHA256 (`120,000` iter) + random 16-byte salt; constant-time `hmac.compare_digest` | `VERIFIED` |
| Token expiration, revocation & rotation | `expires_at` TTL, `revoke_reviewer_token()` (`REVOKED` + hash wipe), `rotate_reviewer_token()`, `withdraw_reviewer()` (`WITHDRAWN`) | `VERIFIED` |
| No plaintext tokens in logs/rate limits | Rate-limiter buckets key on truncated SHA-256 hash of `X-Reviewer-Token`; Caddy config strips `X-Reviewer-Token`, `Authorization`, `Cookie` from access logs | `VERIFIED` |
| Production fail-closed auth guard | `build_fastapi_app()` raises `RuntimeError` if `NEXUS_ENV=production` or `ENVIRONMENT=production` with `require_auth=False` | `VERIFIED` |
| Blind serialization (API + DB) | `_redact_blind_sample()` and `get_adjudication_queue()` strip `ground_truth_*`, `nexus_slm_pred_*`, confidence, and peer annotations | `VERIFIED` |
| Submission immutability | SQLite `UNIQUE` constraints + `BEFORE UPDATE` / `BEFORE DELETE` triggers on `independent_annotations` (label/meta cols), `adjudications`, and `audit_log` | `VERIFIED` |
| Server-generated UTC timestamps | HTTP `/api/submit` omits client `submitted_at` and enforces `server_generated_timestamp_only=True` | `VERIFIED` |
| Strict 5-label & reasoning validation | HTTP `/api/submit` requires all 5 labels non-empty; HTTP `/api/adjudication/submit` requires all 5 labels + `notes` >= 10 chars | `VERIFIED` |
| HTTP Security headers & HSTS | `Strict-Transport-Security`, `Content-Security-Policy`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Permissions-Policy`, `Cache-Control: no-store` on `/api/*` | `VERIFIED` |
| Strict CORS | Disabled (same-origin only) unless explicit non-wildcard `NEXUS_CORS_ORIGINS` allowlist configured | `VERIFIED` |
| Rate limiting | `SlidingWindowRateLimiter` (`NEXUS_PORTAL_RATE_LIMIT_PER_MIN`, default `60` req/min) returning HTTP `429` + `Retry-After` | `VERIFIED` |
| Concurrency & persistence | SQLite `WAL` mode + `busy_timeout = 15000` + `foreign_keys = ON`; read-only `get_progress_summary()` avoids CSV rewrite races | `VERIFIED` |
| Online backup & restore integrity | `backup_store()` + `restore_store()` with SHA-256 verification and audit-chain check; `POST /api/admin/backup` | `VERIFIED` |
| No XSS via status panel / no localStorage token | Web UI renders all dynamic strings via `textContent`; token held in DOM password input memory only with Clear/Logout button | `VERIFIED` |
| Reviewer self-isolation | `GET /api/me/progress` exposes only the caller's own counts (zero peer progress visible) | `VERIFIED` |

---

## 2. Production HTTPS Deployment Artifacts Added

- [`deploy/annotation_portal/Dockerfile.annotation_portal`](file:///c:/Users/avira/Desktop/NEXUS-SLM/deploy/annotation_portal/Dockerfile.annotation_portal) — non-root (`nexususer`, UID `10001`), `--require-auth` hardcoded, `NEXUS_ENV=production`, `NEXUS_ENFORCE_ADMIN_AUTH=true`.
- [`deploy/annotation_portal/docker-compose.annotation.yml`](file:///c:/Users/avira/Desktop/NEXUS-SLM/deploy/annotation_portal/docker-compose.annotation.yml) — internal-only portal behind Caddy 2.9 TLS 1.3 reverse proxy, `cap_drop: ALL`, `no-new-privileges:true`, persistent host volumes.
- [`deploy/annotation_portal/Caddyfile`](file:///c:/Users/avira/Desktop/NEXUS-SLM/deploy/annotation_portal/Caddyfile) — TLS 1.3, HSTS preload, security headers, header-redacted JSON access logs.

---

## 3. Exact Production Deployment Steps (Owner Action Required)

1. Provision a Linux VM (e.g., 1 vCPU / 1–2 GB RAM) with **encrypted block storage** (LUKS / cloud volume encryption) and point a domain (`PORTAL_DOMAIN`) DNS `A`/`AAAA` record to it (open ports `80` and `443` only; block `8510` externally).
2. Create an off-repo directory (e.g., `/srv/gap02/eval` and `/srv/gap02/backups`), copy frozen `evaluation/annotation_dataset_template.csv`, and restrict permissions (`chmod 700 /srv/gap02`, `chmod 600 /srv/gap02/eval/*`).
3. Generate a high-entropy admin secret (`>= 32` chars):
   ```bash
   python3 -c "import secrets; print(secrets.token_urlsafe(32))"
   ```
4. Create `deploy/annotation_portal/.env` (never commit):
   ```env
   PORTAL_DOMAIN=eval.yourdomain.org
   NEXUS_ADMIN_KEY=<generated-secret>
   EVAL_DATA_DIR=/srv/gap02/eval
   EVAL_BACKUP_DIR=/srv/gap02/backups
   NEXUS_PORTAL_RATE_LIMIT_PER_MIN=60
   ```
5. Launch the HTTPS stack:
   ```bash
   cd deploy/annotation_portal && docker compose -f docker-compose.annotation.yml up -d --build
   ```
6. Probe health over HTTPS (`curl -fsS https://$PORTAL_DOMAIN/health`) and schedule daily online backups via cron calling `POST /api/admin/backup` (plus copy backups off-host to encrypted storage).
7. Verify backup restore regularly using `CanonicalAnnotationStore.restore_store(..., expected_sha256=...)`.

---

## 4. Remaining Infrastructure Dependencies

- Public domain + TLS-reachable Linux VM with encrypted persistent storage.
- Never expose `uvicorn` directly without TLS proxy and never use ephemeral Kaggle notebooks for annotation storage.
