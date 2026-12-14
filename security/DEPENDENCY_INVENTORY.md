# NEXUS-SLM Complete Dependency Inventory

**Generated (UTC):** `2026-12-14`  
**Machine-Readable Inventory:** [`evidence/security/dependency_inventory.json`](../evidence/security/dependency_inventory.json)  
**CycloneDX SBOM:** [`evidence/security/sbom.cdx.json`](../evidence/security/sbom.cdx.json) (`CycloneDX 1.4`, `117` components)

---

## 1. Environment & Ecosystem Summary

| Ecosystem / Environment | Source Manifest(s) | Direct Specs / Packages | Total Resolved Scope | Deployment Context |
|---|---|---:|---:|---|
| **Python Core Runtime (`>=3.11` / Docker)** | `pyproject.toml`, `requirements-runtime.txt`, `requirements-lock.txt` | `19` core specs | `43` hashed packages | Production Shadow API, `Dockerfile` (`python:3.15-slim-trixie`), CI `lockfile-verification` |
| **Python Local Mixed Dev `.venv` (`3.10.11`)** | `pyproject.toml` + extras (`[dev,neural,onnx,llamacpp,training]`) | `39` unique declared Python packages | `119` scanned (`118` third-party + `nexus-slm`) | Local developer laptop `.venv` |
| **Optional Python Stacks** | `pyproject.toml` `[optional-dependencies]` | `test` (`3`), `dev` (`8`), `neural` (`6`), `onnx` (`3`), `llamacpp` (`5`), `training` (`10`) | Isolated per CI job / cloud GPU trainer | Isolated `neural`, `onnx`, `llamacpp`, and cloud GPU training runners |
| **Node.js Dashboard** | `dashboard/package.json`, `dashboard/package-lock.json` | `16` direct (`4` prod + `12` dev) | `467` resolved npm packages | Next.js dashboard UI container |
| **Containers & CI Scanners** | `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml` | `3` images (`python:3.15-slim-trixie@sha256:...`, `redis:7.4-alpine`, `ghcr.io/aquasecurity/trivy:0.77.0`) | OS + Redis + Trivy layers | Staging/production Docker stack & CI runner |

---

## 2. Core Runtime Manifest (`pyproject.toml` `[project.dependencies]` & `requirements-runtime.txt`)

| Package | Constraint | Role | Where Used |
|---|---|---|---|
| `torch` | `>=2.2.0,<2.16.0` (`<3.13`), `>=2.5.0,<2.16.0` (`>=3.13`) | Tensor runtime / classifier head inference | Core API & training |
| `scikit-learn` | `>=1.4.0` | TF-IDF + Calibrated Linear SVM classical baseline | Core evaluation & runtime |
| `scipy` | `>=1.12.0` | Statistical tests & sparse features | Evaluation & runtime |
| `numpy` | `>=1.26.0,<2.4.0` | Numerical arrays | Core runtime & evaluation |
| `joblib` | `>=1.3.0` | Serialized baseline classifier loading | Evaluation & inference |
| `fastapi` | `>=0.112.0` | Inference & shadow API server | Production API |
| `uvicorn[standard]` | `>=0.30.0` | ASGI server | Production API |
| `pydantic` | `>=2.8.0` | Request/response schema validation | API & shadow pipeline |
| `pyyaml` | `>=6.0.1` | YAML model/experiment config parsing | Core config & CI |
| `python-dotenv` | `>=1.0.1` | Local `.env` loading | Local dev |
| `httpx` | `>=0.27.0,<0.29.0` | Async HTTP client / FastAPI `TestClient` | Tests & API |
| `requests` | `>=2.32.0` | Synchronous HTTP client (CI/script scheme-validated calls) | Scripts & utils |
| `psutil` | `>=5.9.0` | Process memory telemetry | Benchmarking & monitoring |
| `redis` | `>=5.0.0` | Distributed atomic sliding-window rate limiter | Production API & CI |
| `certifi` | `>=2026.10.18` | Updated root CA bundle | TLS verification |
| `filelock` | `>=4.1.0` (`<3.11`), `>=4.3.0` (`>=3.11`) | File locking (zero-CVE floor on Python `>=3.11`) | Core runtime |
| `opentelemetry-api` | `>=1.45.2` (`>=3.11`) | Patched OpenTelemetry API floor | Observability |

---

## 3. Optional Dependency Groups & Transitive Separation

- **`[dev]` (`requirements-ci.txt`):** `pytest`, `pytest-asyncio`, `pytest-cov`, `ruff`, `mypy`, `bandit`, `pip-audit`, `pip-tools`. Excluded from `Dockerfile` runtime image.
- **`[neural]`:** `transformers` (`<5.0` on `3.10`; `>=5.20.2,<6.0.0` on `>=3.11`), `huggingface-hub` (`<1.0` on `3.10`; `>=2.4.0,<3.0` on `>=3.11`), `peft`, `accelerate`.
- **`[onnx]`:** `optimum[onnxruntime]>=1.20.0`, `transformers>=4.44.0,<4.58.0`, `huggingface-hub>=0.34.0,<1.0` (isolated because `optimum-onnx` caps `transformers<4.58.0`).
- **`[llamacpp]`:** `llama-cpp-python>=0.2.80` (pulls transitive `diskcache 5.6.3`), `transformers`, `huggingface-hub`.
- **`[training]` (`requirements-training.txt`):** `datasets`, `trl`, `mlflow`, `pandas`, `matplotlib` (pulls transitive `pillow`), `seaborn`, `pillow>=13.0.0; python_version >= '3.11'`, `transformers>=5.20.2,<6.0.0; python_version >= '3.11'`, `bitsandbytes`, `huggingface-hub`. Excluded from API runtime.
