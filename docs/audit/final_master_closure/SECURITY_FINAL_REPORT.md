# Security Final Report

See full findings table and remediation details in [`docs/security/FINAL_SECURITY_ASSESSMENT.md`](../../security/FINAL_SECURITY_ASSESSMENT.md).

- **Local automated gates (`.venv`, Python `3.10.11`):**
  - `ruff check src api nexus evaluation scripts/deployment/run_security_audit.py` -> **`PASS` (`0` errors)**
  - `mypy src api nexus evaluation` -> **`PASS` (`0` errors across `96` files)**
  - `bandit -r src api nexus evaluation -ll` -> **`PASS` (`0` HIGH, `0` MEDIUM)**
  - `bandit -r scripts -ll` -> **`WARN` (`56` MEDIUM `B615` offline HF downloads, `0` HIGH)**
  - `scripts/deployment/run_security_audit.py` -> **`PASS` (`findings=0`, `allowlisted_fixtures=4`)**
  - `scripts/ci/check_dependency_sync.py` -> **`PASS` (`19` core specs synced)**
- **Security bug remediated:** `ShadowPipeline.ingest_ticket()` + `api/shadow.py` fail-closed authorization (`SEC-NEW-01`, verified `3/3`).
- **SBOM:** `docs/audit/final_master_closure/sbom_venv_cyclonedx.json` (CycloneDX 1.5, `122` components).
- **Offline-blocked remote checks:** `pip-audit` PyPI CVE scan, Trivy image/IaC/secret scan, live Redis `7.4` `-m redis`, and GitHub CodeQL alert closure.
