# Docker & Docker Compose Production Hardening Report

**Verification Date:** 2026-11-25  
**Files:** [`Dockerfile`](../Dockerfile), [`.dockerignore`](../.dockerignore), [`docker-compose.yml`](../docker-compose.yml), [`dashboard/Dockerfile`](../dashboard/Dockerfile), [`dashboard/next.config.js`](../dashboard/next.config.js)

---

## 1. Defects Remediated in Original Container Config

1. **Shell Redirection Typo Fixed in `Dockerfile`:** Original unquoted `pip install ... llama-cpp-python>=0.2.80` allowed shell `>` redirection behavior; fixed to quoted `"llama-cpp-python>=0.2.80"`.
2. **Eliminated Compiler Toolchain in Runtime Layer:** Converted `Dockerfile` to a 2-stage build (`builder` with `build-essential` -> `runtime` minimal `python:3.11.11-slim-bookworm` containing only `/opt/venv` and runtime application code).
3. **Eliminated Root Execution:** Added non-root `nexususer` (`UID 10001`) in `Dockerfile` and non-root `nextjs` (`UID 10001`) in `dashboard/Dockerfile`.
4. **Tightened `.dockerignore`:** Excluded `data/`, `docs/`, `notebooks/`, `tests/`, `scratch/`, `mlruns/`, `dashboard/`, `experiments/artifacts/`, `monitoring/telemetry*.jsonl`, and heavy raw model checkpoints (`*.gguf`, `*.onnx`, `*.safetensors`, `*.bin`, `*.pt`) from API image context while retaining `models/registry.json`, `models/artifact_manifest.json`, and `experiments/results/`.
5. **Added Missing Redis Service to `docker-compose.yml`:** Added `redis:7.4-alpine` with AOF persistence (`--appendonly yes`), `redis-cli ping` healthcheck, `256M` memory limit, and `depends_on: redis: condition: service_healthy` on `nexus-api`, plus `RATE_LIMIT_FAIL_CLOSED=true` and an optional `ha` profile replica (`nexus-api-replica` on port `8001` sharing `redis://redis:6379/0`).
6. **Env-Configurable Dashboard Proxy (`dashboard/next.config.js`):** Replaced hardcoded `http://localhost:8000` rewrite with `process.env.API_BACKEND_URL || 'http://localhost:8000'`, wired in Compose to `http://nexus-api:8000`.

---

## 2. Verification Status & Honest Environment Boundary

- **CI Verification Configured ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml)):** `docker compose config -q`, `docker build -t nexus-slm-api:ci .`, live `redis:7.4-alpine` + `nexus-slm-api:ci` networked startup, non-root `id -u != 0` assertion, `/ready` + `/metrics?format=prometheus` + `/predict` + fail-closed `401/403/200` auth checks.
- **Local Workstation Boundary:** `docker` CLI is not installed on this Windows host, so `docker build` and live multi-container `docker compose up` were **NOT executed locally** (`docker-production-smoke` runs in Linux GitHub Actions CI). Shared multi-worker Redis sliding-window correctness was verified directly in unit tests ([`tests/test_recovery_verification.py`](../tests/test_recovery_verification.py)).
