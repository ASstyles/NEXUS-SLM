# NEXUS-SLM Final Dependency Vulnerability Audit

**Audit Timestamp (UTC):** `2026-12-14`  
**Audit Tooling:** `pip-audit 2.10.1` (`pypi` + `osv`), `npm audit`, `pip-tools 7.7.0`, `evaluate_dependency_audit.py`  
**Raw Evidence Artifacts:** [`evidence/security/dependency_scan.json`](../evidence/security/dependency_scan.json), [`evidence/security/gap06/`](../evidence/security/gap06/), [`evidence/security/sbom.cdx.json`](../evidence/security/sbom.cdx.json)

---

## 1. Scan Execution Matrix Across Environments

Notice: Initial sandboxed `pip-audit` failed with `403 Client Error: Forbidden` due to sandbox egress restriction; all GAP-06 audits reported below executed live outside the sandbox against PyPI (`https://pypi.org`), OSV (`https://api.osv.dev/v1/query`), and npm registry (`https://registry.npmjs.org`).

| Environment Scanned | Command / Source | Packages Scanned | Outcome Status | Vulnerability Summary |
|---|---|---:|---|---|
| **Python 3.14 Hashed Core Runtime (`requirements-lock.txt`, Post-Fix)** | `pip-audit --disable-pip --require-hashes -r requirements-lock.txt` | `43` | **`SCAN_PASSED_NO_FINDINGS`** (`exit 0`) | **`0` CRITICAL, `0` HIGH, `0` MEDIUM, `0` LOW** |
| **Next.js Dashboard (`dashboard/package-lock.json`)** | `npm --prefix dashboard audit --json` | `467` | **`SCAN_PASSED_NO_FINDINGS`** (`exit 0`) | **`0` critical, `0` high, `0` moderate, `0` low, `0` info** |
| **Python 3.10 Local Mixed `.venv` (Baseline Pre-Fix)** | `pip-audit --local --skip-editable` (`pypi`) | `119` | `SCAN_COMPLETED_FINDINGS_PRESENT` (`exit 1`) | `92` entries across `4` packages (`diskcache 5.6.3`, `filelock 3.32.3`, `pillow 12.3.0`, `transformers 4.57.6`); `OSV` reported `114` entries across the same `4` packages |
| **Python 3.10 `requirements-runtime.txt` (Baseline)** | `pip-audit -r requirements-runtime.txt` | `43` | `SCAN_COMPLETED_FINDINGS_PRESENT` (`exit 1`) | `44` entries in `filelock 4.1.0` (Python 3.10 max supported release) |
| **Python 3.10 Local Mixed `.venv` (Post-`filelock==4.1.0`)** | `pip-audit --local --skip-editable` (`pypi`) + OSV matrix | `119` | `SCAN_COMPLETED_FINDINGS_PRESENT` (`exit 1`) | `97` entries across `4` packages (`8` CRITICAL, `34` HIGH, `28` MEDIUM, `27` LOW) — blocked upstream by `Requires-Python: >=3.11` for `filelock>=4.3.0`, `pillow>=13.0.0`, `transformers>=5.10.0`, and unfixed `diskcache 5.6.3` |

---

## 2. Detailed Vulnerability Analysis (`Python 3.10` Local Mixed `.venv`)

| Package | Version | Relationship | Advisory Scope | CVSS Severities | Upstream Fix & Python Constraint | Applicability & Controls |
|---|---|---|---|---|---|---|
| **`filelock`** | `3.32.3` -> **`4.1.0`** | Direct (`[project.dependencies]`) & transitive (`torch`, `huggingface_hub`, `transformers`) | `39` baseline -> `44` post (`CVE-2026-112907`..`112940`, `CVE-2026-144333`..`144405`, plus `6` `4.0.x`-range CVEs; `CVE-2026-112936` resolved) | `1` HIGH, `14` MEDIUM, `29` LOW *(across 44 entries)* | `4.2.1` / `4.3.0` (`Requires-Python: >=3.11`) | Local multi-user filesystem lock symlink/race risks. **Remediated completely (`0` CVEs at `4.6.0`) on Python `>=3.11` (`requirements-lock.txt`, CI `3.11–3.13`, `Dockerfile`).** Python 3.10 cannot install `filelock>=4.2.0`. |
| **`pillow`** | `12.3.0` | Transitive via `matplotlib` (`[training]` ONLY) | `42` PyPI (`62` OSV), e.g., `CVE-2026-112390`, `CVE-2026-112392`, `CVE-2026-96639` | `6` CRITICAL, `24` HIGH, `12` MEDIUM | `13.0.0` (`Requires-Python: >=3.11`) | **Not present in API runtime (`requirements-runtime.txt` / `requirements-lock.txt` / `Dockerfile`).** Image parser/TIFF/PDF vulnerabilities are unexploitable by text-only support ticket API; constrained to `>=13.0.0` on Python `>=3.11` `[training]`. |
| **`transformers`** | `4.57.6` | Direct (`[neural]`, `[onnx]`, `[llamacpp]`, `[training]`) | `9` entries: `CVE-2025-14929`, `CVE-2026-1839`, `CVE-2026-4372`, `CVE-2026-5241`, `CVE-2026-9856`, `CVE-2026-80047` (`PYSEC-2026-4174`) | `2` CRITICAL, `7` HIGH | `5.0.0`/`5.3.0`/`5.5.0`/`5.10.0`/`5.20.2` (`>=3.11.0` for `>=5.10.0`; confirmed `0` OSV CVEs at `5.20.2`–`5.27.1`) | Production API runs `NEXUS_FALLBACK_ONLY=true` without `transformers` unless `[neural]` enabled on Python `>=3.11` (`transformers>=5.20.2`). Local `.venv` stays on `4.57.6` due to Python `3.10` + `optimum-onnx <4.58.0`. Compensating controls: `trust_remote_code=False`, 40-char SHA pinning (GAP-07), `weights_only=True`. |
| **`diskcache`** | `5.6.3` | Transitive via `llama_cpp_python` (`[llamacpp]` ONLY) | `2` entries (`PYSEC-2026-2447` / `CVE-2025-69872` / `GHSA-w8v5-vhqr-4h9v`) | `2` HIGH (`CVSS 4.0` unsafe pickle deserialization) | **No upstream fix (`5.6.3` is latest on PyPI)** | **Not in runtime container, CI runtime, or `[neural]` stack.** Risk applies only if untrusted local user alters `llama_cpp_python` SQLite cache files on disk; `[llamacpp]` must run isolated with strict cache-dir filesystem permissions. |

---

## 3. Supply Chain Findings Beyond PyPI

1. **Broken Legacy `requirements-lock.txt`:** Baseline committed lockfile lacked hashes, declared conflicting `httpx==0.29.0` (violating `pyproject.toml`'s `<0.29.0`), omitted direct dependency `requests`, and mixed `[neural]` extras into the runtime lockfile. **Fixed** by regenerating a clean `43`-package SHA-256 hashed lockfile (`requirements-lock.txt`) on Python `3.14` (`0` CVEs).
2. **GitHub Actions Tag Mutability:** `.github/workflows/ci.yml` and `.github/workflows/codeql.yml` previously referenced mutable major tags (`@v7`, `@v4`) and lacked CI `permissions` scoping and weekly scheduled dependency scans (`ci.yml`). **Fixed** by pinning every external Action to verified 40-char commit SHAs, adding `schedule: - cron: "0 6 * * 1"` + `permissions: contents: read`.
3. **Container Base Images:** `Dockerfile` pins `python:3.15-slim-trixie@sha256:08a4c22c92b79ec821a7ad49768480039ee5b7accac3955228e75366e30abc8e`, runs `apt-get upgrade -y`, drops packaging tooling, and runs as `UID 10001`. Note: `pip-audit` does not audit Debian OS layers or `redis:7.4-alpine`; Trivy (`evaluate_trivy_report.py`) in CI handles container OS scanning.
