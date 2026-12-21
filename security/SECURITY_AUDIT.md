# NEXUS-SLM Phase 6 Security Audit Report

**Audit Date (UTC):** `2026-12-14`  
**Audit Environment:** Local Windows 10 x64 workstation (offline sandbox, synthetic test fixtures only)  
**Machine-Readable Risk Register:** [`evidence/security/security_findings.json`](../evidence/security/security_findings.json)  
**Test Execution Log:** [`evidence/security/phase6_test_results.txt`](../evidence/security/phase6_test_results.txt)  

---

## 1. Executive Summary & Audit Honesty Statement

Phase 6 conducted an independent security, supply-chain, privacy, performance, and reliability audit across [`api/`](../api/main.py), [`src/`](../src/), [`nexus/`](../nexus/), [`monitoring/`](../monitoring/telemetry.py), [`evaluation/`](../evaluation/), and container/CI configurations.

- **Confirmed remediations implemented & verified:** `SEC-01` (runtime HF commit-SHA pinning), `SEC-02` (`SecurityHeadersMiddleware`), `SEC-03` (validation & telemetry PII scrubbing), `REL-03` (SQLite WAL backup/verification), `REL-04` (`trainable_state_dict` + LoRA checkpoint loading bug), and `REL-05` (test-runner config cache synchronization).
- **Static analysis (`bandit`):** Zero (`0`) `HIGH`-severity issues across `src/`, `api/`, `nexus/`, and `evaluation/`; `MEDIUM` findings reduced from `25` to `19` (`17` offline script `B615` unpinned downloads + `2` `B104` bind `0.0.0.0`).
- **Verification suite:** `57 passed`, `0 failed`, `1 skipped` (`test_redis_rate_limiter_atomic_concurrency_cannot_exceed_limit` skipped locally due to absent Redis daemon).
- **Important non-claim:** This local audit does **not** substitute for external cloud penetration testing, live PyPI vulnerability scanning (blocked inside offline sandbox — `pip-audit` exited `1` with HTTP `403 Forbidden`), or authorized production staging validation.

---

## 2. Application Security Controls Audit

| Control Domain | Implementation Inspected | Verification Result | Status |
|---|---|---|---|
| **Admin Authentication & RBAC** | `api/auth.py::verify_admin_access` using `HTTPBearer` + `hmac.compare_digest` (constant-time). Protected endpoints include `/model/rollback`, `/evaluation/summary`, `/human-eval*`, `/shadow/status`, `/shadow/metrics`, `/shadow/ingest`, `/shadow/review`, `/shadow/audit/verify`. | Verified `401` on missing Bearer header, `403` on bad token, `200` on valid Bearer key, zero `PYTEST_CURRENT_TEST` bypass. | `VERIFIED` |
| **HTTP Security Headers (`SEC-02`)** | Added `SecurityHeadersMiddleware` in [`api/middleware.py`](../api/middleware.py) wired into [`api/main.py`](../api/main.py): `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Permissions-Policy: geolocation=(), microphone=(), camera=()`, `Cache-Control: no-store`, `Pragma: no-cache`, plus `Strict-Transport-Security: max-age=31536000; includeSubDomains` when `AppConfig.is_production()`. | `test_security_headers_middleware_enforced_and_hsts_prod_only` **PASSED**. | `RESOLVED` |
| **CORS & Static File Surface** | Production CORS origins default empty unless configured (`NEXUS_ALLOWED_ORIGINS`); `/artifacts` static file mount removed prior to Phase 6. | `test_production_cors_defaults_empty_when_unset` and `test_artifacts_static_mount_removed` **PASSED**. | `VERIFIED` |
| **Input Validation & Bounds** | Pydantic request schemas reject wrong types / empty strings / out-of-range inputs (`422`); `MaxRequestBodySizeMiddleware` enforces bounded payloads; trusted proxy handling validates `X-Forwarded-For` strictly against `NEXUS_TRUSTED_PROXIES`. | `test_untrusted_proxy_header_is_ignored`, `test_trusted_proxy_header_is_honored`, and size bounds tests **PASSED**. | `VERIFIED` |
| **Rate Limiting & DoS Guard** | `SlidingWindowRateLimiter` (in-memory dev/single-node fallback) and `RedisSlidingWindowRateLimiter` (Lua atomic backend when configured). Fail-open graceful degradation verified when Redis connection drops. | In-memory & Redis-fallback tests **PASSED**; atomic multi-worker Redis test **SKIPPED locally** (CI enforces non-skip `redis:7.4-alpine` job). | `LOCAL_VERIFIED / CI_PENDING` |

---

## 3. Secret Management & Cryptography Audit

1. **Production Startup Fail-Closed (`NEXUS_ADMIN_KEY`, `NEXUS_PILOT_HMAC_SALT`):**
   - `AppConfig` and `ShadowPipeline.validate_hmac_secret` enforce minimum length (`>= 32` chars for production secrets) and block known insecure placeholders (`default`, `admin123`, `unit-test-salt`, `.env.example` placeholder strings).
   - Verified via `TestAdminKeySecurity` (`18` parametrized cases) and `test_hmac_fail_closed_in_staging_prod_and_stable_with_rotation` — all **PASSED**.
2. **HMAC Pseudonymization & Key Rotation:**
   - Ticket identifiers are pseudonymized with persistent `NEXUS_PILOT_HMAC_SALT`, supporting key versioning (`NEXUS_PILOT_HMAC_KEY_VERSION`) and rotation verification (`NEXUS_PILOT_HMAC_SALT_PREVIOUS`) using constant-time `hmac.compare_digest`.
   - Historical caveat preserved: any synthetic records created prior to Phase 4 under ephemeral fallback salts cannot be cryptographically re-verified once the ephemeral salt leaves memory.
3. **Audit Log Integrity:**
   - SQLite `shadow_events` maintains a SHA-256 hash chain across `prev_hash -> entry_hash`; tampering with even a single column invalidates verification (`broken_at_index=0`), confirmed during Phase 6 backup/restore drill.

---

## 4. Data Privacy & PII Leakage Audit (`SEC-03`)

- **Ingress & Shadow Pipeline:** `PrivacyRedactor` + `src/utils/security.py::sanitize_pii` scrub card numbers (`[CARD_REDACTED]`), email addresses (`[EMAIL_REDACTED]`), UPI handles (`[UPI_REDACTED]`), phone numbers (`[PHONE_REDACTED]`), and token patterns (`ghp_`, `hf_`, `sk-`, `AKIA`, `xox*` -> `[SECRET_REDACTED]`), plus extended street address, account ID, and customer name heuristics in `PrivacyRedactor`.
- **Phase 6 Fix (`SEC-03`):**
  - Updated [`api/main.py`](../api/main.py) `validation_exception_handler` to run `sanitize_pii()` on exception strings before logging or HTTP JSON error formatting.
  - Updated [`monitoring/telemetry.py`](../monitoring/telemetry.py) `log_request()` to apply `sanitize_pii()` to `error_msg` unconditionally before appending to `telemetry.jsonl`.
  - Verified by `test_validation_error_and_telemetry_sanitize_pii` (**PASSED**).
- **Documented Residual Risk:** Regex redaction provides practical defense-in-depth for structured identifiers, not semantic NLP completeness; unusual names, transposed digits, or multilingual transliterated addresses can bypass regex filters. Raw ticket text must therefore remain off monitoring logs (`log_ticket_text=False`).

---

## 5. Remediation & Remaining Open Risks Summary

- **Fixed in Phase 6:**
  - `SEC-01`: Pinned runtime Hugging Face model IDs via `KNOWN_PINNED_HF_REVISIONS` & `resolve_hf_revision()` (`src/models/loader.py`, `api/main.py`).
  - `SEC-02`: Added `SecurityHeadersMiddleware` (`api/middleware.py`, `api/main.py`).
  - `SEC-03`: Added `sanitize_pii()` scrubbing on 422 validation errors and `TelemetryLogger.log_request(..., error_msg=...)`.
- **Open / External Items:**
  - `17` Bandit `B615` findings remain in offline training/research/CLI scripts (`nexus/models_fetch.py`, `nexus/v5_builder.py`, `nexus/evaluate.py`, `src/inference/engine.py`, `src/training/trainer.py`).
  - `2` Bandit `B104` (`0.0.0.0` bind) findings remain intentional for Docker HTTP runtime behind an external TLS reverse proxy (`SEC-04`).
  - `pip-audit` online CVE resolution failed in offline sandbox (`403 Forbidden`) and awaits connected CI execution (`SEC-05`).
