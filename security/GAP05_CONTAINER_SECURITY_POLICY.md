# NEXUS-SLM Container Security Policy (GAP-05)

**Effective Date (UTC):** `2026-12-14`  
**Enforcement Tooling:** `ghcr.io/aquasecurity/trivy:0.77.0`, [`scripts/ci/evaluate_trivy_report.py`](../scripts/ci/evaluate_trivy_report.py), [`scripts/ci/verify_docker_image.py`](../scripts/ci/verify_docker_image.py), [`security/trivy_exceptions.json`](trivy_exceptions.json)

---

## 1. Scan Scope & Non-Equivalence to `pip-audit`

Python `pip-audit` checks PyPI distributions only. Container security requires **three distinct scan layers**:
1. **Image Vulnerability Scan (`trivy image`):** Audits Debian `trixie` OS packages (`libsqlite3-0`, `zlib1g`, `openssl`, etc.), Alpine OS packages (`dashboard/Dockerfile`), and Python/Node distributions inside built container filesystems (`nexus-slm-api:ci`, `nexus-slm-dashboard:ci`).
2. **Infrastructure & Container Configuration Scan (`trivy config`):** Audits `Dockerfile`, `dashboard/Dockerfile`, and `docker-compose.yml` for root user execution, excess capabilities, missing healthchecks, privilege escalation, and resource bounds.
3. **Repository Secret Scan (`trivy fs --scanners secret`):** Detects accidentally committed keys or tokens outside excluded test/data fixtures.

---

## 2. Explicit Policy States & Blocking Thresholds

| Status Code | Exit Code | Meaning |
|---|---:|---|
| `SCAN_PASSED_NO_FINDINGS` | `0` | Scan executed cleanly against live Trivy DB with zero findings. |
| `SCAN_COMPLETED_FINDINGS_PRESENT` | `0` or `1` | Scan completed; fails (`1`) on any unwaived blocking finding. |
| `SCAN_BLOCKED_NETWORK` | `3` | Trivy DB download/update or registry access failed; **fails closed (`never` treated as clean)**. |
| `SCAN_FAILED_EXECUTION` | `2` | Missing report, empty file, invalid JSON, missing `Results` schema, or missing image digest metadata (`--require-digest`). |

### Blocking Criteria
- **CRITICAL Vulnerabilities:** All unwaived `CRITICAL` vulnerabilities (fixable and unfixed) FAIL CI unless explicitly matched by an active, reviewed waiver.
- **HIGH Vulnerabilities:** All fixable `HIGH` vulnerabilities (and all new `HIGH` vulnerabilities relative to `--baseline`) FAIL CI. `--fail-unfixed-high` escalates unfixed `HIGH` vulnerabilities when enabled.
- **MEDIUM & LOW Findings:** Must remain visible in structured JSON summaries and uploaded CI artifacts.
- **Misconfigurations (`trivy config`):** Any unwaived `CRITICAL` or `HIGH` misconfiguration FAILS CI.
- **Secrets (`trivy fs --scanners secret`):** Any detected secret FAILS CI.

---

## 3. Scoped Exception Rules (`security/trivy_exceptions.json`)

Exceptions MUST NOT suppress categories broadly. Every exception entry requires:
- `cve_id`: Exact CVE or Trivy misconfiguration rule ID (`CVE-...` or `AVD-...`)
- `package`: Exact OS/Python/Node package or config file target
- `justification`: Technical rationale explaining non-exploitability or upstream wait
- `evidence_urls`: HTTPS vendor advisory/tracker links (`https://...`)
- `owner`: Accountable team/engineer
- `expires_on`: ISO date (`YYYY-MM-DD`); expired waivers automatically raise `ValueError` and fail CI!

---

## 4. Container SBOM Separation

Container SBOMs (`sbom-runtime.cdx.json`, `sbom-dashboard-container.cdx.json`) capture built OS + runtime image layers alongside source image digests and timestamps and are stored separately from the Python runtime SBOM (`evidence/security/sbom.cdx.json`).
