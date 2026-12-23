# Architecture Value, Simplification & Full-Stack Audit

**Audit Date:** `2026-12-23`  
**Repository HEAD:** `f8ec485` (`feat/nexus-slm-comprehensive-closure`)  
**Machine-Readable Evidence:** [`evidence/qa/architecture_debt_audit.json`](../../../evidence/qa/architecture_debt_audit.json)  
**Scope:** AST-verified reachability across `src/`, `api/`, `nexus/`, `evaluation/`, `monitoring/`, `scripts/`, `tests/`, and `dashboard/`, plus live frontend validation and documentation claim checks. Zero source files modified; zero safety controls or historical experiments removed.

---

## 1. Executive Summary

- **Total `src/` modules (excluding `__init__.py`):** **`46`** (`0` syntax/parse errors)
  - Reachable transitively from `api/main.py`: **`22`**
  - Reachable transitively across `api/` + `nexus/` + `evaluation/`: **`25`** (`22` + `3` via `nexus/` only: `src.evaluation.metrics`, `src.models.multitask_v2`, `src.pilot.evaluation_protocol`)
  - Scripts / monitoring / tooling only (transitively): **`19`** (`13` directly imported by `scripts/`, `3` tested & imported by `src.data.pipeline`/`src.pilot.preflight`, `3` internal to `src.data.pipeline`/`src.training.*`)
  - Completely unimported & zero code mentions: **`2`** (`src/evaluation/temperature_scaling.py`, `src/quantization/quantizer.py`) — **both confirmed safe to archive** after correcting false-positive string matches in the prior audit.
  - Independently tested (`imported_by_tests` > 0): **`35 / 46`** (`11` without direct test imports).
- **Other package counts:** `api/` = **`6`** (`45` routes), `nexus/` = **`23`**, `evaluation/` = **`17`**, `monitoring/` = **`1`**, `tests/` = **`72`** test modules.
- **Dashboard (`dashboard/`):** `tsc --noEmit` **PASS**, `eslint .` **PASS**, `node --test` **`6 / 6` PASS**, **`12 / 12`** frontend API fetch endpoints match real FastAPI routes and HTTP methods, **`0`** unimported runtime dependencies (`lucide-react`, `next`, `react`, `react-dom`).
- **Unsupported stack claims in code (`0` AST imports):** `sqlalchemy`, `alembic`, `jwt`, `argon2`, `bcrypt`, `psycopg`, `psycopg2`, `celery`, `prometheus_client`.
- **Stale docs identified outside Agent 7 write scope:** **`7`** files with exact line references for the Integration Coordinator (Section 7).

---

## 2. Primary Execution Path Diagram

```mermaid
flowchart TD
    Client["Client / Next.js Dashboard\n(/api/backend/[[...path]].ts)"] --> MW["FastAPI Middleware Stack\n(SecurityHeaders, MaxBodySize,\nRedis/Memory Rate Limiter, Concurrency)"]
    MW --> Route["FastAPI Router (api/main.py)\nPOST /predict | GET /health | POST /model/rollback"]
    Route --> Mode{"NEXUS_FALLBACK_ONLY\nor Neural Mode?"}
    Mode -->|"Default (true)"| Rules["Deterministic Rules\n(src/inference/rules.py)\nconfidence = null"]
    Mode -->|"Opt-In (false)"| Engine["ClassifierInferenceEngine\n(src/inference/engine.py)\nweights_only=True, LoRA/DualStream/ONNX/GGUF"]
    Rules --> Policy["HumanEscalationPolicy V3.1\n(src/inference/policy.py)\nFraud, Hazard, PII-Leak, Injection, Devanagari"]
    Engine --> Policy
    Policy --> Telemetry["Privacy-Safe Telemetry\n(monitoring/telemetry.jsonl)\nNo raw ticket text by default"]
    Policy --> Resp["Structured JSON Triage Response"]

    Admin["Admin Bearer Token\n(api/auth.py)"] --> Shadow["Shadow Router (api/shadow.py)\nFail-Closed Auth Gate (403 if unauthorized)"]
    Shadow --> Redact["PrivacyRedactor\n(src/pilot/privacy_redactor.py)"]
    Redact --> SQLite["SQLite WAL + SHA-256 Hash Chain\n(src/pilot/shadow_pipeline.py)"]
```

---

## 3. Classification of System Components

| Bucket | Modules / Subsystems | Status & Purpose |
|---|---|---|
| **Approved Default Runtime** | `api/main.py`, `api/auth.py`, `api/middleware.py`, `api/schemas.py`, `api/shadow.py`, `monitoring/telemetry.py`, `src/inference/{policy,rules}.py`, `src/pilot/{privacy_redactor,qa_roster,shadow_pipeline}.py`, `src/models/registry.py`, `src/utils/{config,constants,hardware,hashing,logger,security}.py`, `dashboard/` | Active, tested, zero unapproved neural promotion; serves `HumanEscalationPolicy V3.1` (`1.628 ms` CPU P95 local benchmark). |
| **Optional Runtime (Opt-In / Profile-Gated)** | `src/inference/{engine,parser}.py`, `src/models/{loader,multilingual_dual_stream,prompt_formatter}.py`, `src/benchmarking/{comparison_table,cost_analysis}.py`, `redis` limiter, `mlflow-server` (`--profile mlops`), `nexus-api-replica` (`--profile ha`), `onnxruntime`/`optimum`/`llama_cpp` | Loaded only when flags, profiles, or optional extras (`[neural]`, `[onnx]`, `[llamacpp]`) are enabled. |
| **Research / Evaluation / CLI** | `nexus/*` (`23` modules), `evaluation/ai_judge/*`, `src/models/multitask_v2.py`, `src/evaluation/{metrics,adversarial,calibration,error_analysis,evaluator,robustness}.py`, `src/benchmarking/large_llm_adapter.py`, `src/training/{experiments,tracker,trainer}.py`, `src/pilot/evaluation_protocol.py` | Reproducible benchmarking, V5 five-seed training, AI Judge V4 (`GAP-02A`), and negative-result preservation. Never promoted autonomously. |
| **Dev-Only / Offline Tooling** | `src/data/{curated_test_set,deduplication,leakage_detector,pipeline,splitter,synthetic_generator,validator}.py`, `src/pilot/{preflight,secret_manager}.py`, `scripts/*`, `tools/llama.cpp` | Data curation, leakage audits, preflight checks, CI helpers, and quantization conversion scripts. |
| **Simulations & External-Blocked Portals** | `LOCAL_SIMULATION` shadow logs (`7` unlabelled rows), `api/reviewer_portal.py` + `nexus/human_eval_portal.py` (JSONL V2.0 portal), `evaluation/annotation_dashboard.py` + `evaluation/canonical_store.py` (SQLite WAL v2.2.0 GAP-02 portal) | Infrastructure verified; `0 / 5,000` authorized production shadow tickets and `0 / 600` (`0 / 300` paired) external human submissions collected. |
| **Obsolete / Safe to Archive** | `src/evaluation/temperature_scaling.py`, `src/quantization/quantizer.py` | `0` AST imports, `0` test imports, `0` exact code mentions (prior string hits verified false positive). Recommend archival, not active maintenance. |
| **Explicitly Unsupported / Not Implemented** | SQLAlchemy, Alembic, PostgreSQL (`psycopg`/`psycopg2`), JWT, Argon2/Argon2id, bcrypt, Celery, Prometheus client, Kubernetes Helm charts, sentiment head, autonomous customer actions | `0` AST imports anywhere in repository; must never be claimed as implemented. |

---

## 4. Component Justification Table

| Component | Problem Solved | Runtime Usage | Tests / Evidence | Failure Mode | Simpler Alternative | Verdict |
|---|---|---|---|---|---|---|
| FastAPI (`api/main.py`) | Typed HTTP serving, Pydantic v2 validation, OpenAPI | `45` routes | `test_api.py`, `test_api_concurrency_and_failure.py` | Sanitized JSON errors; startup fails closed on missing prod secrets | Flask (loses typed validation/OpenAPI) | **Keep** |
| Next.js Dashboard (`dashboard/`) | Interactive triage demo, benchmarks, monitoring | `12/12` API route parity | `tsc`, `eslint`, `6/6` tests | Offline banner without crashing | Static HTML (poorer interactive UX) | **Keep** |
| Admin Bearer Auth (`api/auth.py`) | Single-control-plane admin gating | `/model/rollback`, `/shadow/*`, `/human-eval*` | `test_security_remediation.py` | `401`/`403` fail-closed | JWT/OAuth2 (overkill; revocation needs denylist/IdP) | **Keep** |
| PBKDF2-HMAC-SHA256 Reviewer Tokens | Revocable blind cohort-scoped auth | `canonical_store.py`, `human_eval_portal.py` | `test_gap02_portal_hardening.py` | Rejects expired/revoked/COI tokens | External IdP (unnecessary dependency) | **Keep** |
| SQLite WAL + SHA-256 Hash Chain | Zero-service ACID audit persistence | `shadow_pipeline.py`, `canonical_store.py` | `test_recovery_verification.py` | Preflight blocks `replica_count > 1` on `sqlite_wal` | PostgreSQL (defer until multi-writer scaling) | **Keep (single-writer)** |
| Redis Lua Rate Limiter (`api/middleware.py`) | Shared atomic rate limit across workers | Active when `REDIS_URL` set | `test_redis_production_acceptance.py` (`-m redis`) | `degraded_local` memory fallback or `strict_reject` | In-memory only (unsafe multi-worker) | **Keep** |
| `PrivacyRedactor` (`src/pilot/privacy_redactor.py`) | Pre-storage PII/secret scrubbing | Shadow, portal, validation logs | `test_codeql_security_remediation.py` | Linear-time regex prevents ReDoS; heuristic limits disclosed | External DLP SaaS (egresses raw PII) | **Keep** |
| `HumanEscalationPolicy V3.1` | Deterministic safety/adversarial guardrail | Default API + neural wrapper | `test_safety_adversarial_comprehensive.py` | Fails safe (`requires_human=true`, `confidence=null`) | Pure neural routing (fails `G5` on `hrc_056`) | **Keep (Critical)** |
| `ClassifierInferenceEngine` | Parity-checked opt-in neural/ONNX/GGUF runner | `NEXUS_FALLBACK_ONLY=false` | `test_neural_inference_and_lifecycle.py` | Fails closed on NaN/Inf; `503` in strict mode | Remove (breaks research serving parity) | **Keep (Opt-in)** |
| `ModelQuantizer` (`src/quantization/quantizer.py`) | Stub dict emitter + JSON trade-off math | **None (`0` imports)** | **None** | Dead code drift | Optimum / `llama.cpp` directly | **Archive** |
| `MulticlassTemperatureScaler` (`src/evaluation/temperature_scaling.py`) | Duplicate L-BFGS-B temperature scaler | **None (`0` imports)** | **None** | Dead code drift | `src/models/calibration.py` | **Archive** |

---

## 5. Deep Inspection: Unimported Modules, Overlaps & Layer Inversions

### 5.1 Correction of Prior Audit False Positives (Both Flagged Modules Are Truly Dead)
1. **`src/evaluation/temperature_scaling.py` (`MulticlassTemperatureScaler`):**
   - Prior audit claimed string mention in `tests/test_backend_and_intelligence.py`.
   - **Verified actual code:** Line `175` defines `def test_temperature_scaling_calibrator():`, which instantiates `TemperatureScalingCalibrator` from **`src/models/calibration.py`**, NOT `src/evaluation/temperature_scaling.py`.
   - **AST imports:** `0`. **Test imports:** `0`. **Exact code mentions:** `0`. **Recommendation:** Safe to archive.
2. **`src/quantization/quantizer.py` (`ModelQuantizer`):**
   - Prior audit claimed string mention in `scripts/optimization/quantize_qwen_onnx.py`.
   - **Verified actual code:** Line `106` assigns local variable `quantizer = ORTQuantizer.from_pretrained(...)` from `optimum.onnxruntime`. Module only returns static `BitsAndBytesConfig` dicts and computes percentage deltas into `quantization_benchmark.json`.
   - **AST imports:** `0`. **Test imports:** `0`. **Exact code mentions:** `0`. **Recommendation:** Safe to archive.

### 5.2 Overlapping Abstractions
- **Calibration Trio (`OVERLAP-01`):** `src/models/calibration.py` (3 tests, 2 scripts — **keep canonical**), `src/evaluation/calibration.py` (2 scripts, 0 tests — keep as optional matplotlib reliability plotting helper, add unit test if retained), `src/evaluation/temperature_scaling.py` (0 imports, 0 tests — **archive**).
- **Dual Human Evaluation Portal Stack (`OVERLAP-02`):** `api/main.py` mounts `api/reviewer_portal.py` (`/human-eval/v2/*`, JSONL `HumanEvalPortalStore`, rubric `v2.0.0`, with one bridge route `GET /human-eval/v2/canonical/status`), while `deploy/annotation_portal/` deploys the standalone `evaluation/annotation_dashboard.py` + `evaluation/canonical_store.py` (SQLite WAL + immutability triggers, `v2.2.0`). **Recommendation:** Document `evaluation/annotation_dashboard.py` as canonical for GAP-02 and deprecate JSONL write endpoints once external human evaluation closes.

### 5.3 Runtime-to-Research Layer Inversions (`LAYER-01`)
1. `api/main.py:591` calls `from nexus.v4_builder import detect_underspecified_context` inside request handling, coupling the live API to a dataset builder.
2. `src/inference/engine.py:407` calls `from nexus.research_runner import _attach_fp32_lora`, coupling inference serving to the research runner and transitively pulling `src.utils.seeding` into `api.main`.
- **Safe future refactor (for Integration Coordinator):** Move `detect_underspecified_context()` to `src/inference/policy.py` (or `rules.py`) and `_attach_fp32_lora()` to `src/models/loader.py`.

---

## 6. Frontend Validation Results (`dashboard/`)

| Check | Command | Result |
|---|---|---|
| TypeScript | `npm run typecheck` (`tsc --noEmit`) | **PASS (exit 0)** |
| ESLint | `npm run lint` (`eslint .`) | **PASS (exit 0)** |
| Unit / SSR / Proxy Tests | `npm test` (`tests/dashboard.test.tsx`) | **PASS (`6 / 6`, exit 0)** |
| API Route Parity | AST FastAPI route map vs `dashboard/pages/index.tsx` `fetch()` | **`12 / 12` MATCHED** (`GET`: `/benchmark/latency`, `/benchmark/quantization`, `/error-analysis`, `/evaluation/summary`, `/experiments`, `/health`, `/metrics`, `/model`, `/registry`, `/scorecard`; `POST`: `/model/rollback`, `/predict`) |
| Runtime Dependencies | `dashboard/package.json` | **`4 / 4` imported** (`lucide-react`, `next`, `react`, `react-dom`) |

*(Note: `npm run build` was not executed to avoid dirtying `.next/` build output outside owned paths.)*

---

## 7. Stale / Inaccurate Doc Claims Outside Agent 7 Write Scope

Exact fixes recommended for the **Integration Coordinator**:

| File | Lines | Stale / Inaccurate Claim | Recommended Fix |
|---|---|---|---|
| `docs/README.md` | `12` | States seeds `[7, 99]` are `pending quota reset 2026-12-12T00:00:00.000Z` | Update to reflect completed `20 / 20` five-seed matrix (`[7, 42, 99, 1337, 2026]`). |
| `docs/architecture.md` | `19, 41, 73` | Describes legacy V1 `SmolLM-135M-Instruct` + `LoRA` (`torch.set_num_threads(12)`) and `baseline-smollm-135m` as active architecture | Add `[HISTORICAL / SUPERSEDED]` banner redirecting to `docs/architecture/SYSTEM_ARCHITECTURE.md`. |
| `docs/deployment.md` | `25, 85, 113, 122, 144, 171` | Implies plain `docker compose up -d` starts MLflow `:5000` (actually behind `profiles: ["mlops"]`), cites obsolete `LOG_SENSITIVE_TEXT`, shows `inference_mode: "neural"` default `/health`, references `baseline-smollm-135m` | Specify `--profile mlops`, align env vars with `src/utils/config.py` (`NEXUS_PII_REDACTION`), update `/health` example to deterministic fallback. |
| `docs/inference.md` | `32, 96, 117, 137` | Shows `"confidence": 0.7498` / `0.95` and `inference_mode: "neural"` as default response examples | Update default example to `HumanEscalationPolicy V3.1` (`confidence: null`, `confidence_status: "unavailable"`). |
| `docs/monitoring.md` | `6, 23` | Cites `LOG_SENSITIVE_TEXT=false` and `"confidence": 0.7498` | Update to `log_ticket_text=False` / `NEXUS_PII_REDACTION` and fallback `confidence: null` note. |
| `docs/security.md` | `1–47` | Outdated V1 SmolLM-135M audit (`8 injection vectors`, `75%` escalation) | Add `[HISTORICAL / SUPERSEDED]` banner linking to `security/SECURITY_AUDIT.md` and `FINAL_SECURITY_ASSESSMENT.md`. |
| `docs/model_card.md` | `1–89` | Legacy `qwen25_05b_clean_v2_lora` card without pointer to V5 studies | Add historical scope banner linking to V5 `ScriptAwareDualStreamClassifier` / `hing_roberta_cls` reports. |

**Verified Clean:** `README.md` and `docs/README.md` contain **`0`** unsupported mentions of `JWT`, `Argon2`, `SQLAlchemy`, `Alembic`, or `15 pre-existing Mypy`. `Dockerfile` genuinely pins `python:3.15-slim-trixie@sha256:08a4c22c...`, and `src/utils/config.py` genuinely accepts both `NEXUS_ADMIN_KEY` and `ADMIN_API_KEY`.
