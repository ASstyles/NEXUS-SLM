# NEXUS-SLM CI/CD & Dependency Environment Guide

**Workflow File:** `.github/workflows/ci.yml`  
**Dependency Authority:** `pyproject.toml` (`scripts/ci/check_dependency_sync.py`)

---

## 1. Environment Matrix

| Environment | Install Manifest | Purpose | GPU Required? |
|---|---|---|---|
| **CPU CI & Core Dev** | `requirements-ci.txt` (`-e .[dev]`) + CPU `torch` wheel | Ruff, Mypy, Bandit, pip-audit, core/MLOps/security pytest | **No** |
| **Core Production Runtime** | `requirements-runtime.txt` / `requirements-lock.txt` | FastAPI API, deterministic fallback, shadow pilot | **No** |
| **Cloud GPU Training** | `requirements-training.txt` (`-e .[neural,training]`) | Kaggle/Colab remote multi-seed MuRIL / HingRoBERTa LoRA runs | **Yes (>= 15 GB VRAM)** |
| **ONNX / llama.cpp Optional** | Separate venv `.[test,onnx]` or `.[test,llamacpp]` | Quantized candidate validation | **No** |

Verify manifest synchronization at any time via:
```bash
python scripts/ci/check_dependency_sync.py
```

---

## 2. CI Pipeline Jobs (`.github/workflows/ci.yml`)

1. **`lint-and-tests` (Python `3.10`–`3.13` + `redis:7.4-alpine` service):**
   - Caches pip wheels cleanly (`pyproject.toml` + `requirements-runtime.txt`).
   - Runs `ruff check`, `mypy`, `bandit`, secret regex scan, and `pip-audit`.
   - Runs lightweight CPU pytest with `--strict-markers -m "not neural and not onnx and not llamacpp and not redis and not gpu"`.
   - Runs dedicated Redis concurrency integration (`pytest --strict-markers -m redis -v`) against the ephemeral `redis:7.4-alpine` container and **explicitly fails if Redis tests skip**.
   - Runs `python -m nexus.mlops verify-all --generate-evidence`, `python -m nexus validate-results`, and `python scripts/deployment/run_shadow_local_simulation.py`.
2. **`neural-compatibility` (Python `3.10`, `3.11`):** Verifies CPU `torch` + `transformers`/`peft` contract tests (`pytest -m neural`) without downloading multi-hundred-MB checkpoints unnecessarily.
3. **`optional-inference-compatibility`:** Isolated ONNX & `llama.cpp` smoke environments.
4. **`lockfile-verification`:** Generates & audits hashed `requirements-lock.generated.txt` with `pip-compile` + `pip-audit`.
5. **`docker-production-smoke` & `build-dashboard`:** Non-root container Trivy scan, Next.js build/lint/test, and compose proxy check.

---

## 3. Failure Investigation Quick Reference

- **Skipped `redis` test locally:** Expected when no local Redis server runs on `127.0.0.1:6379`. Never report skipped tests as passed; verify full pass in CI with `redis:7.4-alpine` or start local Docker Redis:
  ```bash
  docker run --rm -p 6379:6379 redis:7.4-alpine
  REDIS_URL=redis://localhost:6379/0 pytest --strict-markers -m redis -v
  ```
- **Dataset SHA mismatch (`verify-data` exit 1):** Inspect reported file path against `data/v5/dataset_v5_manifest.json`; never edit held-out splits.
