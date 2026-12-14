# GAP-06 Execution Report — Dependency Vulnerability Scanning & Supply Chain Hardening

**Repository:** `ASstyles/NEXUS-SLM`  
**Branch:** `feat/nexus-slm-final-evidence-closure`  
**Baseline Commit:** `3078800a9199f864490bf7c9c475bb7a0f102c39` (`GAP-07`)  
**Completion Timestamp (UTC):** `2026-12-14`  
**Status:** `VERIFIED` *(Core `Python 3.14` Hashed Runtime Lockfile & Next.js Dashboard `npm audit`: `SCAN_PASSED_NO_FINDINGS`; Legacy `Python 3.10` mixed `.venv` & `[llamacpp]` `diskcache`: `SCAN_COMPLETED_FINDINGS_PRESENT` documented)*

---

## 1. Summary of Executed Scans & Results

| Target | Scan Tool / Mode | Scanned Scope | Exit / Status | Result Summary |
|---|---|---:|---|---|
| **Hashed Core Runtime Lockfile (`requirements-lock.txt`, `Python 3.14`)** | `pip-audit --disable-pip --require-hashes` | `43` packages | `0` / `SCAN_PASSED_NO_FINDINGS` | **`0` vulnerabilities** (`filelock==4.6.0`, `httpx==0.28.1`, `requests==2.34.2`, `certifi==2026.11.20`, `torch==2.15.0+cpu`, `setuptools==84.2.1`) |
| **Next.js Dashboard (`dashboard/`)** | `npm --prefix dashboard audit --json` | `467` packages | `0` / `SCAN_PASSED_NO_FINDINGS` | **`0` vulnerabilities** (`0` critical/high/moderate/low/info) |
| **Local Mixed `.venv` (`Python 3.10.11`, Pre-Fix)** | `pip-audit --local --skip-editable` (`pypi` / `osv`) | `119` packages | `1` / `SCAN_COMPLETED_FINDINGS_PRESENT` | `92` PyPI entries (`114` OSV) across `4` packages (`diskcache 5.6.3`, `filelock 3.32.3`, `pillow 12.3.0`, `transformers 4.57.6`) |
| **Local Mixed `.venv` (`Python 3.10.11`, Post-`filelock==4.1.0`)** | `pip-audit --local --skip-editable` (`pypi`) + `evaluate_dependency_audit.py` | `119` packages | `1` / `SCAN_COMPLETED_FINDINGS_PRESENT` | `97` PyPI entries across `4` packages (`8` CRITICAL, `34` HIGH, `28` MEDIUM, `27` LOW): blocked upstream by `Requires-Python: >=3.11` for `filelock>=4.3.0`, `pillow>=13.0.0`, `transformers>=5.10.0`, and unfixed `diskcache 5.6.3` (`[llamacpp]` only) |

---

## 2. Modified & Created Files

- **Dependency Declarations & Lockfile:** `pyproject.toml`, `requirements-runtime.txt`, `requirements-lock.txt`, `scripts/ci/generate_lockfile.py`
- **CI & Automated Policy Enforcement:** `scripts/ci/evaluate_dependency_audit.py`, `.github/workflows/ci.yml`, `.github/workflows/codeql.yml`, `security/dependency_exceptions.json`
- **Tests:** `tests/test_gap06_dependency_security.py`
- **Reports & Evidence Artifacts:**
  - `security/DEPENDENCY_INVENTORY.md`, `security/FINAL_DEPENDENCY_AUDIT.md`, `security/DEPENDENCY_REMEDIATION_REPORT.md`, `security/DEPENDENCY_SECURITY_POLICY.md`, `security/GAP06_EXECUTION_REPORT.md`
  - `evidence/security/dependency_inventory.json`, `evidence/security/dependency_scan.json`, `evidence/security/dependency_scan_report.md`, `evidence/security/sbom.cdx.json`
  - `evidence/security/gap06/{venv_pip_list,pip_audit_local_pypi,pip_audit_local_osv,pip_audit_runtime_resolved,pip_audit_lockfile_baseline,pip_audit_local_pypi_post,pip_audit_lockfile_post,lockfile_policy_summary,npm_audit_dashboard,osv_all_unique_vulns}.json` and `evidence/security/gap06/gap06_pytest_results.txt`

---

## 3. Post-Final-Edit Verification

- `python scripts/ci/check_dependency_sync.py`: `PASS` (`19` specs synchronized)
- `python scripts/ci/evaluate_dependency_audit.py --report evidence/security/gap06/pip_audit_lockfile_post.json`: `SCAN_PASSED_NO_FINDINGS`, `policy_passed: true` (`43` packages)
- `ruff check src api nexus tests evaluation monitoring scripts/ci scripts/training/run_remote_research_v5.py scripts/deployment/run_shadow_local_simulation.py`: `All checks passed!`
- `mypy src api nexus evaluation monitoring scripts/ci/evaluate_dependency_audit.py scripts/ci/generate_lockfile.py scripts/ci/check_dependency_sync.py scripts/ci/run_security_and_typing_checks.py tests/test_gap06_dependency_security.py`: `Success: no issues found in 85 source files`
- `pytest --strict-markers tests/test_gap06_dependency_security.py tests/test_gap07_security_and_typing.py tests/test_phase6_security_perf_reliability.py tests/test_security_remediation.py tests/test_phase5_mlops.py -v`: **`60 passed, 1 skipped`** (Redis concurrency test skipped locally; tracked in `GAP-05`)
- `python -m nexus.validate_documentation`: `"valid": true` (`24` files, `234` links, `46` artifacts)
