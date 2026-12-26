# Security Policy

## Supported Versions & Runtimes

| Component / Runtime | Status | Policy |
|---|---|---|
| `main` / `feat/nexus-slm-ultimate-closure` (`v2.2+`) | Supported | Active security fixes & CI enforcement |
| Production Python runtime (`>= 3.11`, container `python:3.15-slim-trixie`) | Supported (Production) | Fail-closed `pip-audit` gate enforced in CI |
| Legacy Python `3.10` (`.venv` local dev/research) | Deprecated / Non-Production | Not approved for production deployment; upstream fixes for `transformers>=5.25.0`, `filelock>=4.3.0`, `pillow>=13.0.0`, and `opentelemetry-api>=1.45.2` require Python `>=3.11` |
| Historical `nexus-v1.0` | End-of-life (archived) | Unsupported |

## Built-In Runtime Controls

- **Fail-Closed Admin Authentication:** Administrative endpoints (`/model/rollback`, `/shadow/*`, `/api/admin/*`) require a configured high-entropy `NEXUS_ADMIN_KEY` (`>= 32` chars, checked via constant-time `hmac.compare_digest`; legacy `ADMIN_API_KEY` alias checked only when configured outside strict mode). Missing or weak keys fail closed.
- **Fail-Closed Shadow Authorization & QA Token Enforcement:** `AUTHORIZED_STAGING` and `AUTHORIZED_PRODUCTION_SHADOW` reject unauthenticated/unauthorized ingestion (`HTTP 403`) and require per-reviewer `X-Nexus-QA-Token` verification on `POST /shadow/review`.
- **Fail-Closed Distributed Rate Limiting:** Production deployments with `RATE_LIMIT_FAIL_CLOSED=true` require healthy Redis connectivity (TLS `rediss://` in staging/prod) for `/predict` and `/api/v1/predict`, using atomic Lua sliding-window scripts (`api/middleware.py`).
- **Prompt Injection Defense & Escalation Separation:** System-prompt overrides, JSON-quoted/invisible-char bypasses, and social-engineering payloads are detected via `src/utils/security.py` and escalated deterministically by `HumanEscalationPolicy V3.1`.
- **No Raw Ticket PII in Default Telemetry:** `TelemetryLogger` persists structural metadata and hashed identifiers without storing raw customer free text or API tokens in logs.
- **Immutable Audit Chains & Revision Pinning:** SQLite WAL audit chains use append-only triggers; Hugging Face downloads must pin immutable commit SHAs and disallow `trust_remote_code=True`.

## Reporting a Vulnerability

Please open a private security advisory on GitHub or contact the repository maintainers directly with reproduction steps, expected impact, and affected endpoints/modules. Do not post active credentials or exploit payloads in public issues.
