# NEXUS-SLM System Architecture

**Verified Against Repository HEAD:** `f8ec485` (`feat/nexus-slm-comprehensive-closure`)  
**Audit Evidence:** [`evidence/qa/architecture_debt_audit.json`](../../evidence/qa/architecture_debt_audit.json)  
**Scope:** Actual implemented runtime architecture — zero aspirational or unverified claims.

---

## 1. High-Level Runtime Architecture

```mermaid
flowchart LR
    U["Support Ticket\n(EN / Devanagari HI / Hinglish)"] --> MW["FastAPI Middleware (api/middleware.py)\nSecurityHeaders, Body Limit,\nRedis/Memory Rate Limiter, Request ID"]
    MW --> API["FastAPI App (api/main.py)\n45 Registered Routes"]
    API --> AUTH["Admin Bearer Auth (api/auth.py)\nhmac.compare_digest"]
    API --> INF{"Inference Runtime"}
    INF -->|"Default (NEXUS_FALLBACK_ONLY=true)"| FB["Deterministic Rule Engine\n(src/inference/rules.py)\nconfidence=null"]
    INF -->|"Opt-In Neural"| NE["ClassifierInferenceEngine\n(src/inference/engine.py)\nLoRA/DualStream, weights_only=True"]
    FB --> POL["HumanEscalationPolicy V3.1\n(src/inference/policy.py)\nSafety Risk, Homoglyph,\nPrompt-Injection, Devanagari Guards"]
    NE --> POL
    POL --> RES["Structured Triage Response\n+ PII-Scrubbed Telemetry JSONL"]
    API --> SHW["Shadow Router (api/shadow.py)\nFail-Closed Auth, Non-Mutating,\nPrivacyRedactor, SQLite WAL + Hash Chain"]
    API --> REV["Legacy V2 JSONL Portal\n(api/reviewer_portal.py -> nexus/human_eval_portal.py)\n+ /canonical/status Bridge"]
    DASH["Next.js 16 Dashboard (dashboard/)\nPages Router + /api/backend Proxy\n12/12 Routes Verified"] --> API
    GAP["Standalone GAP-02 Portal\n(evaluation/annotation_dashboard.py)\nPBKDF2-HMAC-SHA256, SQLite WAL + Triggers\n(deploy/annotation_portal/)"]
```

---

## 2. Verified Implementation Stack (Facts Only)

| Layer | Actual Implementation (AST-Verified) | Explicitly NOT Used (`0` AST Imports) |
|---|---|---|
| Backend API | FastAPI + Pydantic v2 + Uvicorn (`api/main.py`, `api/shadow.py`, `api/reviewer_portal.py`, `45` routes) | Django, Flask, GraphQL |
| Admin Auth | Constant-time Bearer `NEXUS_ADMIN_KEY` / `ADMIN_API_KEY` (`api/auth.py`, `hmac.compare_digest`) | JWT, OAuth2, SAML |
| Reviewer Auth | Salted PBKDF2-HMAC-SHA256 (`120,000` iter) scoped tokens with TTL/revocation (`evaluation/canonical_store.py`, `nexus/human_eval_portal.py`) | Argon2id, bcrypt |
| Persistence | `sqlite3` in WAL mode (`busy_timeout=15000`, `PRAGMA foreign_keys = ON`) with inline DDL, SHA-256 hash-chained audit logs, and immutability triggers | SQLAlchemy, Alembic, PostgreSQL (`psycopg`/`psycopg2`) |
| Rate Limiting | Redis atomic Lua sliding-window (`redis>=5`, `RedisSlidingWindowRateLimiter`) with explicit `degraded_local` in-memory fallback or `strict_reject` fail-closed mode | External API gateway limiter |
| ML Inference | `HumanEscalationPolicy V3.1` + `rules.py` (default); opt-in `ClassifierInferenceEngine` (`torch`, optional `transformers`/`peft`/`onnxruntime`/`optimum`/`llama_cpp`) | Autonomous ticket mutation, sentiment head |
| Frontend | Next.js `16.5.1` (Pages Router) + React `19.3.1` + TypeScript (`dashboard/`, `lucide-react` icons, runtime proxy `/api/backend/[[...path]].ts`) | App Router, Redux |
| Privacy & Redaction | Linear-time regex + deterministic scanners `PrivacyRedactor` (`src/pilot/privacy_redactor.py`) + `sanitize_pii()` | Third-party DLP SaaS |
| Deployment | Multi-stage Docker (`Dockerfile`, digest-pinned `python:3.15-slim-trixie`), `docker-compose.yml` (`redis`, `nexus-api`, opt-in `ha` replica & `mlops` MLflow profiles), `docker-compose.staging.yml` (nginx TLS 1.3), `deploy/annotation_portal/` (Caddy TLS 1.3, `python:3.12-slim`) | Kubernetes Helm charts, Celery, Prometheus client |
| CI/CD | GitHub Actions (`.github/workflows/ci.yml`, `codeql.yml`) | Jenkins, CircleCI |

---

## 3. Known Architectural Layer Boundary Notes

- **Two Human Evaluation Portal Stacks Coexist:** `api/main.py` mounts `api/reviewer_portal.py` (`/human-eval/v2/*`, JSONL `rubric_version = "2.0.0"`, with one bridge route `GET /human-eval/v2/canonical/status`). The canonical GAP-02 study uses the standalone `evaluation/annotation_dashboard.py` + `evaluation/canonical_store.py` (SQLite WAL + immutability triggers, `v2.2.0`) packaged in `deploy/annotation_portal/`.
- **Two Runtime-to-Research Import Inversions:**
  1. `api/main.py:591` imports `detect_underspecified_context` from dataset builder `nexus.v4_builder`.
  2. `src/inference/engine.py:407` imports private `_attach_fp32_lora` from `nexus.research_runner`, transitively pulling `src.utils.seeding` into `api.main`.
- Both are documented as clean low-risk refactor items in [`ARCHITECTURE_VALUE_AND_SIMPLIFICATION.md`](../audit/final_master_closure/ARCHITECTURE_VALUE_AND_SIMPLIFICATION.md).

---

## 4. Data & Experiment Architecture

- **Frozen Datasets:** `data/v5/` (`4,144` rows across `natural`, `multilingual`, `challenge`), plus isolated `data/v5_commercial_subset/` (`2,383` commercially usable / repo-authored rows; `1,476` `CC-BY-NC-SA-4.0` + `285` `LICENSE_UNVERIFIED` excluded).
- **Model Registry:** `models/registry.json` (`12` entries; `0` neural models in `APPROVED` production state).
- **Experiment Tracking:** Centralized JSON ledger (`experiments/experiment_index.json`, `experiments/five_seed_results.json`) managed via `python -m nexus.mlops`; `mlflow-server` is optional under `docker compose --profile mlops`.
- **Canonical Governance:** `docs/MODEL_PROMOTION_POLICY.md` (`G1`–`G8`), enforced without threshold tampering.
