# NEXUS-SLM Dependency, Container & Model Supply Chain Security Report

**Audit Date (UTC):** `2026-12-14`  
**Bandit Artifact:** [`evidence/security/bandit_report.json`](../evidence/security/bandit_report.json)  
**Pip-Audit Local Status:** Offline sandbox blocked PyPI egress (`403 Client Error: Forbidden`, no JSON output written)

---

## 1. Static Security Scan (`bandit -r src api nexus evaluation -ll`)

| Metric | Baseline (Start of Phase 6) | Post-Phase-6 Remediation | Delta |
|---|---|---|---|
| **HIGH Severity Findings** | `0` | **`0`** | `0` |
| **MEDIUM Severity Findings** | `25` | **`19`** | **`-6`** |
| `B615` (`from_pretrained` / `hf_hub_download` without `revision=`) | `23` | `17` | **`-6`** |
| `B104` (hardcoded bind `0.0.0.0`) | `2` | `2` | `0` |

### Remaining `19` MEDIUM Findings Breakdown
1. **Runtime paths (`0` remaining `B615`):** `src/models/loader.py` and `api/main.py` now resolve verified commit SHAs through `KNOWN_PINNED_HF_REVISIONS` and `resolve_hf_revision()`.
2. **Offline / Research / Fetch Scripts (`17` `B615`):**
   - `nexus/models_fetch.py`: `5`
   - `nexus/v5_builder.py`: `5`
   - `src/inference/engine.py`: `3` (all guarded by `local_files_only=local_only` and `trust_remote_code=False`, yet static Bandit `B615` flags calls lacking explicit `revision=` parameter)
   - `nexus/evaluate.py`: `2`
   - `src/training/trainer.py`: `2`
   - **Action note:** `SEC-01` is recorded as `MITIGATED_RUNTIME`; extending explicit SHA propagation into `src/inference/engine.py` (using `cfg.get("hf_resolved_revision")`) and research trainers should be completed in maintenance cleanup.
3. **Network Bind (`2` `B104`):** `api/main.py:1144` and `src/utils/config.py:110` default host to `0.0.0.0` for Uvicorn inside Docker containers (`HOST=0.0.0.0`). Documented as accepted containerized ingress behavior requiring upstream firewall / TLS reverse proxy.

---

## 2. Deserialization & Remote Code Hygiene

- Audited every `torch.load` call across `src/`, `api/`, and `nexus/`:
  - [`src/inference/engine.py`](../src/inference/engine.py): `torch.load(weights_path, map_location="cpu", weights_only=True)`
  - [`nexus/evaluate.py`](../nexus/evaluate.py): `torch.load(weights_p, map_location="cpu", weights_only=True)`
  - [`nexus/models_fetch.py`](../nexus/models_fetch.py): `weights_only=True`
- All Hugging Face loader calls enforce `trust_remote_code=False`.
- [`api/main.py`](../api/main.py) verifies `manifest_sha256.json` checksums before initializing `ClassifierInferenceEngine` when present in adapter directory.

---

## 3. Python Package Dependencies & `pip-audit` Scope

- **Core Runtime Surface ([`requirements-runtime.txt`](../requirements-runtime.txt)):** Pinned lower/upper bounds for `torch`, `numpy`, `httpx`, and minimum patched bounds (`fastapi>=0.112.0`, `pydantic>=2.8.0`, `requests>=2.32.0`, `certifi>=2026.10.18`, `filelock>=4.2.1`, `opentelemetry-api>=1.45.2` on Python `>=3.11`).
- **Single-Source Sync:** `scripts/ci/check_dependency_sync.py` verifies `pyproject.toml` `[project.dependencies]` matches `requirements-runtime.txt` in CI.
- **Local `pip-audit` Blocker (`SEC-05`):**
  - Executed: `.\.venv\Scripts\pip-audit.exe --local --format json -o evidence\security\pip_audit_local.json`
  - Actual Outcome: **Blocked (`exit 1`)** due to offline sandbox network egress policy returning `403 Client Error: Forbidden for url: https://pypi.org/pypi/accelerate/1.15.0/json`.
  - Consequently, live PyPI CVE advisories for installed local `.venv` packages were **not verified locally**. In production CI (`.github/workflows/ci.yml`), `pip-audit --local` and `pip-audit -r requirements-runtime.txt` execute against connected PyPI on `ubuntu-latest` (Python `3.11+` enforces hard failure on runtime vulnerabilities).

---

## 4. Docker Container Hardening ([`Dockerfile`](../Dockerfile))

- **Base Image Digest Pinning:** Both `builder` and `runtime` stages pin `python:3.15-slim-trixie@sha256:08a4c22c92b79ec821a7ad49768480039ee5b7accac3955228e75366e30abc8e` (Debian 13 slim).
- **Minimal Attack Surface:**
  - Multi-stage build isolates `build-essential` and `git` to `builder`.
  - `runtime` stage runs `apt-get upgrade -y`, strips base-image `ensurepip`, `pip`, `setuptools`, and `wheel`, and creates unprivileged non-root `nexususer` (`UID/GID 10001`, `/usr/sbin/nologin`).
  - Copies application code, `configs/`, and lightweight manifests only — excludes `data/`, `tests/`, and large local `.pt` weights by default; defaults `NEXUS_FALLBACK_ONLY=true`.
- **Gap Note:** Live `docker build` / Trivy container image scanning was not run locally inside the sandbox and must run in CI / container registry pipeline prior to deployment.
