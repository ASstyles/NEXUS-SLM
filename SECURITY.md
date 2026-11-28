# Security Policy

## Supported Versions

| Branch / Release | Supported |
|---|---|
| `sprint/data-integrity-recovery` / `v2.1` | Yes |
| Historical `nexus-v1.0` | End-of-life (archived) |

## Built-In Runtime Controls

- **Fail-Closed Admin Authentication:** Administrative endpoints (`/model/rollback`) require a configured strong `ADMIN_API_KEY` (`>= 24` chars, checked via constant-time `hmac.compare_digest`). If unset or weak, endpoints return `503 Service Unavailable`.
- **Fail-Closed Distributed Rate Limiting:** Production deployments with `RATE_LIMIT_FAIL_CLOSED=true` require healthy Redis connectivity for `/predict` and `/api/v1/predict`, using atomic Lua sliding-window scripts (`api/middleware.py`).
- **Prompt Injection Defense & Escalation Separation:** System-prompt overrides and social-engineering payloads are detected via `src/utils/security.py` and escalated deterministically by `HumanEscalationPolicy`, without blocking legitimate educational or cybersecurity coursework queries that lack attack/theft intent.
- **No Raw Ticket PII in Default Telemetry:** `TelemetryLogger` persists structural metadata and hashed identifiers without storing raw customer free text or API tokens in logs.

## Reporting a Vulnerability

Please open a private security advisory on GitHub or contact the repository maintainers directly with reproduction steps, expected impact, and affected endpoints/modules. Do not post active credentials or exploit payloads in public issues.
