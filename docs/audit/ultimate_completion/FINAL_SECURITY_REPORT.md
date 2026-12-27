# Final Security Report

- **Generated (UTC):** `2026-12-27T06:23:24.035105+00:00`
- **Source Branch / Commit:** `feat/nexus-slm-final-completion` @ `b4ead4061b9f6c9e5197c00e3b3c9ab4828453a8` (base `origin/main` @ `b4ead4061b9f6c9e5197c00e3b3c9ab4828453a8`)
- **Execution Environment:** `Windows-10-10.0.26300-SP0` | Python `3.10.11`
- **Verification Command:** `python scripts/security/build_final_vulnerability_register.py`
- **Primary Evidence:** `evidence/security/final_vulnerability_register.json`

---

- **CodeQL baseline (`b4ead40`):** `0` open alerts.
- **Bandit core (`src api nexus evaluation`):** `0` HIGH/MEDIUM findings.
- **Bandit scripts B615:** `63` MEDIUM findings individually triaged (`{"FALSE_POSITIVE_LOCAL_ONLY": 16, "OFFLINE_SCRIPT_REQUIRES_PIN_IF_RUN_ONLINE": 47}`).
- **Dashboard `npm audit`:** `{"info": 0, "low": 0, "moderate": 0, "high": 0, "critical": 0, "total": 0}` (0 vulnerabilities).
- **Legacy Python 3.10 `.venv` live `pip-audit`:** `99` entries (`95` unique IDs) across `{'diskcache': 2, 'filelock': 44, 'pillow': 43, 'transformers': 10}`.
- **Code & config remediations completed:** `SEC-NEW-001` (Dockerfile stale digest label fixed; >=3.11 bounds enforced), `SEC-NEW-002..008`, `SAFETY-POLICY-01`, `PII-SANITIZE-01`, `API-MW-ORDER-01`.
