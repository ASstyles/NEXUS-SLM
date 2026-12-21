# NEXUS-SLM Dependency & Software Supply Chain Security Policy

**Effective Date (UTC):** `2026-12-14`  
**Owner:** NEXUS-SLM Security & MLOps Engineering  
**Enforcement Tooling:** [`scripts/ci/evaluate_dependency_audit.py`](../scripts/ci/evaluate_dependency_audit.py), [`scripts/ci/check_dependency_sync.py`](../scripts/ci/check_dependency_sync.py), [`.github/workflows/ci.yml`](../.github/workflows/ci.yml)

---

## 1. Policy Scope

This policy governs all Python (`pyproject.toml`, `requirements*.txt`, `requirements-lock.txt`), Node.js (`dashboard/package.json`, `dashboard/package-lock.json`), container (`Dockerfile`, `docker-compose.yml`), CI action (`.github/workflows/*.yml`), and Hugging Face model/dataset supply chain artifacts.

---

## 2. Explicit Scan Result States

CI and automated validation pipelines MUST emit and enforce distinct states—unavailable vulnerability databases MUST NEVER pass as clean:

| Status Code | Exit Code | Meaning & Required Action |
|---|---:|---|
| `SCAN_PASSED_NO_FINDINGS` | `0` | Live vulnerability DB scan succeeded (`0` findings). |
| `SCAN_COMPLETED_FINDINGS_PRESENT` | `0` *(if all blocking severities waived)* or `1` *(blocking CVEs present)* | Live scan completed with confirmed advisories; blocking unwaived `CRITICAL`/`HIGH` fail CI. |
| `SCAN_BLOCKED_NETWORK` | `3` | PyPI/OSV vulnerability DB unreachable (`403`, TLS/proxy/DNS/timeout); CI MUST FAIL closed (`never` mark clean). |
| `SCAN_FAILED_EXECUTION` | `2` | Missing report, empty file, invalid JSON, or malformed schema; CI MUST FAIL closed. |

---

## 3. Severity Thresholds & Remediation SLAs

1. **Blocking Threshold (`CRITICAL` and `HIGH`):**
   - Any unwaived `CRITICAL` or `HIGH` vulnerability in production core runtime dependencies (`requirements-runtime.txt` / `requirements-lock.txt` / Docker container) or CI environments MUST fail the build immediately (`exit 1`).
2. **Visibility for `MEDIUM` and `LOW`:**
   - All `MEDIUM` and `LOW` advisories remain recorded in machine-readable JSON artifacts (`evidence/security/` / CI artifacts) and triaged during scheduled weekly scans.
3. **Waiver & Exception Rules (`security/dependency_exceptions.json`):**
   - No vulnerability may be silently suppressed (`|| true` or `--exit-zero` prohibited).
   - Waivers require: `package`, `vuln_id`, `owner`, `reason`, concrete `compensating_control`, and an explicit UTC `expires_utc` date. Expired waivers automatically fail enforcement.

---

## 4. Environment & Stack Separation Rules

- **Core Production Runtime (`Python >=3.11` / `Dockerfile` `python:3.15-slim-trixie`):** Must satisfy zero-CVE hashed lockfile verification (`pip-audit --disable-pip --require-hashes`) using `filelock>=4.3.0`, `certifi>=2026.10.18`, `opentelemetry-api>=1.45.2`, `httpx>=0.27.0,<0.29.0`, and `requests>=2.32.0`.
- **Optional Inference Stacks (`[neural]`, `[onnx]`, `[llamacpp]`) and `[training]`:** Must be installed in isolated environments so `optimum-onnx`'s `transformers<4.58.0` cap never downgrades core neural inference (`transformers>=5.20.2,<6.0.0` on `Python >=3.11`) and `[training]` plotting dependencies (`pillow>=13.0.0`) remain excluded from runtime inference containers.
- **OS & Container Layers:** `pip-audit` covers Python distributions only; container OS packages (`apt` / Debian 13 `trixie`) and Node.js bundles (`dashboard/package-lock.json`) are audited separately via Trivy (`evaluate_trivy_report.py`) and `npm audit`.

---

## 5. Automated Execution Cadence

- **Pull Requests & Pushes (`main`, `feat/**`, `fix/**`, `sprint/**`):** Enforce sync, lockfile verification, `pip-audit`, `npm audit`, and Trivy gates.
- **Weekly Scheduled Scan (`0 6 * * 1` UTC):** Re-evaluates all declared Python, Node.js, and container dependencies against freshly published PyPI/OSV/npm/Trivy advisories.
