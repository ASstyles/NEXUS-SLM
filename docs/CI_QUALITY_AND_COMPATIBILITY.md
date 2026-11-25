# CI Quality Gates, Security Scans & Python Compatibility

**Verification Date:** 2026-11-25  
**Workflows:** [`.github/workflows/ci.yml`](../.github/workflows/ci.yml), [`.github/workflows/codeql.yml`](../.github/workflows/codeql.yml), [`.github/dependabot.yml`](../.github/dependabot.yml)  
**Lockfile:** [`requirements-lock.txt`](../requirements-lock.txt) (`116` pinned environment distributions)

---

## 1. Local Quality, Type Checking, Coverage & Security Results

| Check | Exact Command | Outcome | Notes / Honest Boundaries |
|---|---|---|---|
| **Ruff Linter** | `ruff check src api nexus tests` | **PASS (0 errors)** | Cleaned 139 lint issues including `F821` (`Any` missing in `nexus/reports.py`), `F811` (duplicate `test_ready_endpoint`), `E402`, `F841`, `E741`, `F401`. |
| **Mypy Static Types** | `mypy nexus src/utils/hashing.py src/inference/policy.py src/inference/rules.py --ignore-missing-imports --follow-imports=silent` | **PASS (13 files, 0 errors)** | Checked canonical CLI, hashing, rules, and policy modules. |
| **Full Test Suite + Cov** | `pytest -v --cov=src --cov=api --cov=nexus --cov-report=term-missing` | **251 passed, 1 skipped** (`61%` total cov) | Single skipped test: live Redis `test_redis_rate_limiter_atomic_concurrency_cannot_exceed_limit` (no local Redis daemon running on Windows host; multi-worker shared Redis logic passed in `test_shared_redis_sliding_window_across_two_workers`). |
| **Canonical Doc Sync** | `python -m nexus validate-results` | **PASS** | Verifies canonical 25-field schemas, LF/logical SHA-256 locks, zero V3 leakage, archive manifest, model SHA-256s, and zero doc drift. |
| **Bandit SAST** | `bandit -r src api nexus -ll -q` | **0 High**, 18 Medium | Medium items are HF `from_pretrained` unpinned revision warnings (`B615`) on local snapshot paths and configurable default `0.0.0.0` bind (`B104`). |
| **`pip-audit --local`** | `pip_audit --local` | **73 CVEs in 7 packages** *(reported)* | Found CVEs in `certifi 2026.7.22`, `diskcache 5.6.3`, `filelock 3.32.3`, `opentelemetry-api 1.45.1`, `pillow 12.3.0`, `setuptools 78.1.0`, `transformers 4.57.6`; local `torch 2.14.1+cpu` and `nexus-slm` skipped as non-PyPI builds. Run in CI informational step pending safe `transformers`/wheel upgrades. |
| **Security Governance** | `python scripts/deployment/run_security_audit.py` | **PASS** | `0` leaked secrets, `.gitignore` intact, `401/403` admin auth enforced, XFF spoof blocked, PII scrubbed. |
| **Multilingual & Safety** | `python scripts/evaluation/run_multilingual_and_safety_audit.py` | **PASS** | `high_risk_recall=1.0 (0 FN)` across 9 safety domains (`N=23`), `0.0` negative-control FPR, `100%` critical recall. |
| **Dashboard Build** | `cd dashboard && npm run build` | **PASS** | Next.js `14.2.35` compiled cleanly with zero type/lint errors. |

---

## 2. Python Version Compatibility

| Python Version | Verification Scope | Result |
|---|---|---|
| **Python 3.10.11** (`.venv`) | Full 252-item suite, `nexus` CLI, `Qwen2.5-0.5B` PEFT/GGUF/ONNX/Hybrid neural inference | **PASS (`251 passed, 1 skipped`)** |
| **Python 3.11** (`Dockerfile` + CI matrix) | Configured in CI matrix and multi-stage `Dockerfile` (`python:3.11.11-slim-bookworm`) | Executed in GitHub Actions CI |
| **Python 3.12** (CI matrix) | Configured in GitHub Actions matrix (`["3.10", "3.11", "3.12"]`) | Executed in GitHub Actions CI |
| **Python 3.14.3** (`C:\Python314`) | Core safety/multilingual regression tests (`tests/test_multilingual_and_safety_regression.py`) + Ruff `0.17.4` | **PASS (`3 passed in 0.25s`)** |

---

## 3. GitHub Actions, CodeQL & Dependabot Upgrades

- **CI Pipeline (`.github/workflows/ci.yml`):** Upgraded from single Python 3.10 run to a 3-version matrix (`3.10`, `3.11`, `3.12`) backed by `redis:7.4-alpine`, running `ruff`, `mypy`, `bandit`, secret regex check, `pip-audit`, `pytest --cov`, `python -m nexus validate-results && python -m nexus generate-reports && git diff --exit-code` doc-sync gate, non-root Docker build/health/Redis/auth test, and Next.js build.
- **CodeQL (`.github/workflows/codeql.yml`):** Added automated weekly/push SAST scanning for `python` and `javascript-typescript`.
- **Dependabot (`.github/workflows/dependabot.yml` -> `.github/dependabot.yml`):** Added weekly dependency updates for `pip`, `npm` (`/dashboard`), and `github-actions`.
