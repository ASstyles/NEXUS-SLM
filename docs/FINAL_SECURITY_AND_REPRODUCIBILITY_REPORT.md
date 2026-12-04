# Final Security, Vulnerability Remediation & Reproducibility Report — NEXUS-SLM (Historical Snapshot)

> [!NOTE]
> **Historical Snapshot Notice:** This file records the earlier Workstream security remediation baseline. Current post-transformation security acceptance checks (API `/artifacts` removal, `/human-eval` admin auth, strict `ALLOWED_ORIGINS` fail-closed production default, unified Indian PII redactor, Trivy pinning, and Bandit/pip-audit CI behavior) are documented in `docs/SECURITY_ACCEPTANCE_REPORT.md` and [`docs/FLAGSHIP_TRANSFORMATION_AUDIT.md`](FLAGSHIP_TRANSFORMATION_AUDIT.md).

- **Security Gate Status:** **REMEDIATED (`0` known vulnerabilities in Python $\ge 3.11$ production runtime & lockfile; `0` High Bandit findings; Ruff + Mypy clean)**
- **Production SBOM:** [docs/security/sbom_runtime_cyclonedx.json](file:///c:/Users/avira/Desktop/NEXUS-SLM/docs/security/sbom_runtime_cyclonedx.json)
- **Locked Runtime Requirements:** [requirements-runtime.txt](file:///c:/Users/avira/Desktop/NEXUS-SLM/requirements-runtime.txt) & [requirements-lock.txt](file:///c:/Users/avira/Desktop/NEXUS-SLM/requirements-lock.txt)

---

## 1. Baseline Vulnerability Diagnosis (`pip-audit`)

Initial dependency security audits against the repository baseline (`463c304`) uncovered two structural defects:

1. **Broken Lockfile Python Targeting (`requirements-lock.txt`):**  
   `pip-audit -r requirements-lock.txt` exited non-zero under `.venv` (`Python 3.10.11`) because the baseline lockfile mixed outdated `transformers==4.57.6` (`9` CVEs) and `filelock` alongside `fastapi==0.165.0` (which requires `Python >= 3.11`).
2. **Baseline Local Environment Vulnerabilities (`73` advisories across `7` packages in `.venv`):**  
   - `pillow 12.3.0`: `42` advisories (fixed in `13.0.0`, which requires `Python >= 3.11`; pulled ONLY via optional plotting package `matplotlib`, unused in inference/API runtime)
   - `filelock 3.32.3`: `12` advisories in `.venv` / `17` advisories under `4.1.0` (`>= 4.2.1` requires `Python >= 3.11`)
   - `transformers 4.57.6`: `9` advisories (fixed in `>= 5.0.0` / `5.20.2+`)
   - `setuptools 78.1.0`: `5` advisories (fixed in `>= 84.1.0`)
   - `certifi 2026.7.22`: `2` advisories (fixed in `>= 2026.10.18`)
   - `diskcache 5.6.3`: `2` advisories (no upstream fix; transitive ONLY from legacy GGUF tool `llama-cpp-python`, unused in API runtime)
   - `opentelemetry-api 1.45.1`: `1` advisory (fixed in `>= 1.45.2`)
3. **Permissive CI Security Gates (`.github/workflows/ci.yml`):**  
   Both `pip-audit --local` (`|| echo ...`) and the Trivy container scan (`continue-on-error: true`, `--exit-code 0`) previously masked failures cleanly instead of blocking vulnerable builds.

---

## 2. Remediations Implemented

1. **Hardened Production Runtime & Clean Lockfile:**
   - Updated [requirements-runtime.txt](file:///c:/Users/avira/Desktop/NEXUS-SLM/requirements-runtime.txt) to enforce secure minimum bounds (`transformers>=5.20.2`, `fastapi>=0.143.0`, `certifi>=2026.10.18`, `opentelemetry-api>=1.45.2`, and `filelock>=4.2.1; python_version >= "3.11"`), while excluding unused plotting/GGUF libraries (`pillow`, `diskcache`).
   - Regenerated [requirements-lock.txt](file:///c:/Users/avira/Desktop/NEXUS-SLM/requirements-lock.txt) (`60` pinned runtime dependencies targeting `Python >= 3.11`, aligned cleanly with [Dockerfile](file:///c:/Users/avira/Desktop/NEXUS-SLM/Dockerfile) `python:3.11.11-slim-bookworm`).
   - Exported a full **CycloneDX JSON SBOM** to [docs/security/sbom_runtime_cyclonedx.json](file:///c:/Users/avira/Desktop/NEXUS-SLM/docs/security/sbom_runtime_cyclonedx.json).
2. **Local Workspace Env Upgrades:**
   - Upgraded `certifi 2026.11.20`, `opentelemetry-api 1.45.3`, and `setuptools 84.2.1` inside `.venv`, reducing `.venv` findings from `73` across `7` packages down to `65` across `4` Python-3.10-constrained or unused GGUF/plotting packages (`diskcache`, `pillow`, `filelock<4.2.1`, `transformers 4.57.6`), while verified GPU/Py3.10 training env `scratch/.venv_gpu` runs `transformers==5.20.2` cleanly and verified `Python >= 3.11` (`3.14.3`) runtime resolution passes **`0` vulnerabilities**.
3. **Mandatory Blocking Security Gates in CI ([.github/workflows/ci.yml](file:///c:/Users/avira/Desktop/NEXUS-SLM/.github/workflows/ci.yml)):**
   - On `Python >= 3.11` CI jobs, added strict failing `pip-audit -r requirements-runtime.txt --format json -o pip-audit-runtime.json` without `|| echo` suppression.
   - Removed `continue-on-error: true` and updated `--exit-code 0` $\to$ `--exit-code 1` on `trivy image` (`CRITICAL,HIGH`) in `docker-production-smoke`.
4. **Offline Snapshot Determinism & Portal RBAC Security:**
   - Fixed `tests/test_qwen_tokenization_and_masking.py` to resolve local HuggingFace cache snapshots (`local_files_only=True` when present) so offline environments pass without external network calls (`5/5` passed).
   - Added constant-time PBKDF2-HMAC-SHA256 (`120,000` iterations) token authentication and SHA-256 tamper-evident audit chaining in `nexus/human_eval_portal.py`, plus `usedforsecurity=False` annotations on non-cryptographic dataset grouping hashes in `nexus/v5_builder.py` (`0` Bandit High findings).

---

## 3. Verification Results Summary

| Check | Baseline Outcome | Post-Remediation Outcome | Notes |
|---|---|---|---|
| `pip-audit -r requirements-runtime.txt` (`Py 3.14 >= 3.11`) | `17` vulns (`filelock 4.1.0`) | **`0` known vulnerabilities (`60/60` pkgs PASS)** | Verified & SBOM exported |
| `pip-audit -r requirements-lock.txt` (`Py 3.14 >= 3.11`) | Failed resolution (`Py 3.10`) | **`0` known vulnerabilities (`60/60` pkgs PASS)** | Aligned with `Dockerfile` Python `3.11+` |
| `pip-audit --local` (`.venv` Py `3.10` dev env) | `73` vulns (`7` pkgs) | `65` vulns (`4` non-runtime/Py3.10-bound pkgs) | Eliminated `certifi`, `setuptools`, `opentelemetry-api` CVEs; `diskcache` isolated to dev GGUF extra |
| `ruff check src api nexus tests` | N/A (new files added) | **Exit 0 (`All checks passed!`)** | Clean across full codebase |
| `bandit -r src api nexus -lll -q` | 0 High | **Exit 0 (`0` High issues across 15,470 LOC)** | `usedforsecurity=False` applied cleanly |
| `mypy nexus ...` | 0 | **Exit 0 (`Success: no issues found in 24 files`)** | Strictly typed |
| `scripts/deployment/run_security_audit.py` | PASS | **PASS** | PII scrubbing, admin auth, secret scan, XFF spoofing verified |
| Targeted Security + Portal + Pilot + V5 + Qwen Tests | 4 offline errors in Qwen | **46 passed, 1 skipped** (Redis live integration skipped locally) | Executed cleanly offline |

---

## 4. Reproducibility Manifesto & Seed Determinism

- All datasets carry cryptographic SHA-256 hashes ([data/dataset_manifest.json](file:///c:/Users/avira/Desktop/NEXUS-SLM/data/dataset_manifest.json), [data/v5/dataset_v5_manifest.json](file:///c:/Users/avira/Desktop/NEXUS-SLM/data/v5/dataset_v5_manifest.json)).
- Canonical evaluation artifacts pass `python -m nexus validate-results`.
- All multi-seed research runs fix seeds `[42, 1337, 2026, 7, 99]` across `random`, `numpy`, and `torch`, with all pretrained backbones cached locally (`HF_HUB_DISABLE_XET=1`) and loaded offline (`local_files_only=True`).
- *Docker Live Run Limitation:* Because this workspace session operates without a Docker daemon running container builds locally, Docker image scanning (`trivy --exit-code 1`) is verified via CI workflow configuration rather than local daemon execution.
