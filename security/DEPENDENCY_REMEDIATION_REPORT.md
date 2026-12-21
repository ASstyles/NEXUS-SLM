# NEXUS-SLM Dependency Remediation Report

**Date (UTC):** `2026-12-14`  
**Base Commit:** `3078800a9199f864490bf7c9c475bb7a0f102c39` (`GAP-07`)

---

## 1. Remediations Applied

### A. Declared Bounds Hardened ([`pyproject.toml`](../pyproject.toml) & [`requirements-runtime.txt`](../requirements-runtime.txt))
- Replaced `"filelock>=4.2.1; python_version >= '3.11'"` with:
  - `"filelock>=4.1.0; python_version < '3.11'"` (patched `CVE-2026-112936` maximum Python 3.10 release)
  - `"filelock>=4.3.0; python_version >= '3.11'"` (fixes all `filelock` `4.2.x`/`4.3.0` CVEs on Python `>=3.11`!)
- Added `[training]` Python `>=3.11` safe floors:
  - `"pillow>=13.0.0; python_version >= '3.11'"` (fixes all `42` PyPI / `62` OSV `pillow` CVEs on Python `>=3.11`)
  - `"transformers>=5.20.2,<6.0.0; python_version >= '3.11'"` (matches `[neural]` safe floor -> `0` OSV CVEs at `5.20.2`–`5.27.1`)
- Verified `python scripts/ci/check_dependency_sync.py` -> `PASS` (`19` runtime specs synchronized).

### B. Reproducible Zero-CVE Hashed Lockfile ([`requirements-lock.txt`](../requirements-lock.txt) & [`generate_lockfile.py`](../scripts/ci/generate_lockfile.py))
- Added `--allow-unsafe` in `scripts/ci/generate_lockfile.py` so `setuptools` required by `torch` is pinned with `--hash=sha256:...` (`pip install --require-hashes` compliant).
- Regenerated `requirements-lock.txt` (`1269` lines, `43` hashed packages including `torch==2.15.0+cpu`, `filelock==4.6.0`, `httpx==0.28.1`, `requests==2.34.2`, `certifi==2026.11.20`, `opentelemetry-api==1.46.1`, `setuptools==84.2.1`).
- Audited generated `requirements-lock.txt` via `pip-audit --disable-pip --require-hashes`: **`No known vulnerabilities found`** (`0` CVEs across `43` packages).

### C. Local Python 3.10 `.venv` Update
- Upgraded `filelock` from `3.32.3` -> `4.1.0` (`pip check` -> `No broken requirements found.`).
- Retained Python `3.10` caps honestly for `pillow 12.3.0`, `transformers 4.57.6` (shared with `optimum-onnx`), and `diskcache 5.6.3` (`[llamacpp]` upstream unpatched), isolating them strictly outside production Python `>=3.11` core runtime.

### D. Automated Policy Gate, SBOM & CI Workflow Hardening
- Created [`scripts/ci/evaluate_dependency_audit.py`](../scripts/ci/evaluate_dependency_audit.py) with explicit `SCAN_PASSED_NO_FINDINGS`, `SCAN_COMPLETED_FINDINGS_PRESENT`, `SCAN_BLOCKED_NETWORK`, and `SCAN_FAILED_EXECUTION` states, CVSS v3.1/v4.0 severity scoring, CycloneDX SBOM checks, and lockfile validation.
- Updated [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) and [`.github/workflows/codeql.yml`](../.github/workflows/codeql.yml):
  - Pinned all `uses:` references to exact 40-char commit SHAs.
  - Added weekly `schedule: - cron: "0 6 * * 1"` + `workflow_dispatch` + `permissions: contents: read` on `ci.yml`.
  - Removed silent `|| echo` suppression on `pip-audit` and enforced `evaluate_dependency_audit.py` + CycloneDX SBOM generation (`sbom-ci.cdx.json`).
- Created [`security/DEPENDENCY_SECURITY_POLICY.md`](DEPENDENCY_SECURITY_POLICY.md) and [`security/dependency_exceptions.json`](dependency_exceptions.json) (`exceptions: []`, zero runtime waivers).
