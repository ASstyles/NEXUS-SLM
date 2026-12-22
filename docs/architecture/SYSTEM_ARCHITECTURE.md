# NEXUS-SLM System Architecture

**Verified Against Repository Commit Base:** `76c1fd0` (`feat/nexus-slm-comprehensive-closure`)  
**Scope:** Actual implemented runtime architecture — no aspirational or generic claims.

---

## 1. High-Level Runtime Architecture

```mermaid
flowchart LR
    U["Support Ticket\n(EN / Devanagari HI / Hinglish)"] --> MW["FastAPI Middleware\n(api/middleware.py)\nSecurityHeaders, Body Limit,\nRate Limiter, Request ID"]
    MW --> API["FastAPI App\n(api/main.py)"]
    API --> AUTH["Admin Bearer Auth\n(api/auth.py)\nhmac.compare_digest"]
    API --> INF{"Inference Runtime"}
    INF -->|"Default (NEXUS_FALLBACK_ONLY=true)"| FB["Deterministic Rule Engine\n(src/inference/rules.py)\nconfidence=null"]
    INF -->|"Opt-In Neural"| NE["ClassifierInferenceEngine\n(src/inference/engine.py)\nLoRA/DualStream, weights_only=True"]
    FB --> POL["HumanEscalationPolicy V3.1\n(src/inference/policy.py)\nPrompt-injection, Homoglyph,\nFraud/Hazard/Legal/Devanagari Guards"]
    NE --> POL
    POL --> RES["Structured Triage Response\n+ PII-Scrubbed Telemetry JSONL"]
    API --> SHW["Shadow Router (api/shadow.py)\nFail-closed Auth, Non-mutating,\nPrivacyRedactor, SQLite WAL + Hash Chain"]
    API --> GAP["Annotation Portal\n(evaluation/annotation_dashboard.py)\nPBKDF2-HMAC-SHA256 Tokens,\nSQLite WAL + Immutability Triggers"]
```

---

## 2. Verified Implementation Stack (Facts Only)

| Layer | Actual Implementation | Explicitly NOT Used |
|---|---|---|
| Backend API | FastAPI + Pydantic v2 + Uvicorn (`api/main.py`, `api/shadow.py`, `api/reviewer_portal.py`) | Django, Flask, GraphQL |
| Admin Auth | Constant-time Bearer `NEXUS_ADMIN_KEY` (`api/auth.py`, `hmac.compare_digest`) | JWT, OAuth2, SAML |
| Reviewer Auth | Salted PBKDF2-HMAC-SHA256 (`120,000` iter) scoped tokens with TTL/revocation (`evaluation/canonical_store.py`) | Argon2id, bcrypt |
| Persistence | `sqlite3` in WAL mode with inline DDL, SHA-256 hash-chained audit logs, and immutability triggers (`shadow_store.sqlite3`, `annotation_dataset_template.sqlite3`) | SQLAlchemy, Alembic, PostgreSQL (single-writer WAL guard enforced in preflight) |
| Rate Limiting | Redis atomic Lua sliding-window (`redis>=5`, `RedisSlidingWindowRateLimiter`) with explicit in-memory fallback (`SlidingWindowRateLimiter`) | External API gateway limiter |
| ML Inference | `HumanEscalationPolicy V3.1` + `rules.py` (default), `ClassifierInferenceEngine` (`torch`, optional `transformers`/`peft`/`onnxruntime`) | Autonomous ticket mutation or sentiment head |
| Frontend | Next.js `16.5.1` (Pages Router) + React `19.3.1` + TypeScript (`dashboard/`) | App Router, Redux |
| Privacy & Redaction | Linear-time regex `PrivacyRedactor` (`src/pilot/privacy_redactor.py`) + `sanitize_pii()` | Third-party DLP SaaS |
| Deployment | Multi-stage Docker (`Dockerfile`, `docker-compose.yml`, `deploy/annotation_portal/` with Caddy TLS 1.3) | Kubernetes Helm charts |
| CI/CD | GitHub Actions (`.github/workflows/ci.yml`, `codeql.yml`) | Jenkins, CircleCI |

---

## 3. Data & Experiment Architecture

- **Frozen Datasets:** `data/v5/` (`4,144` rows across `natural`, `multilingual`, `challenge`), plus isolated `data/v5_commercial_subset/` (`2,383` commercially usable / repo-authored rows; `1,476` `CC-BY-NC-SA-4.0` + `285` `LICENSE_UNVERIFIED` excluded).
- **Model Registry:** `models/registry.json` (12 entries; `0` neural models in `APPROVED` production state).
- **Experiment Tracking:** Centralized JSON ledger (`experiments/experiment_index.json`, `experiments/five_seed_results.json`) managed via `python -m nexus.mlops`.
- **Canonical Governance:** `docs/MODEL_PROMOTION_POLICY.md` (`G1`–`G8`), enforced without threshold tampering.
