# Final CI/CD Verification

- **Generated (UTC):** `2026-12-27T06:23:24.035105+00:00`
- **Source Branch / Commit:** `feat/nexus-slm-final-completion` @ `b4ead4061b9f6c9e5197c00e3b3c9ab4828453a8` (base `origin/main` @ `b4ead4061b9f6c9e5197c00e3b3c9ab4828453a8`)
- **Execution Environment:** `Windows-10-10.0.26300-SP0` | Python `3.10.11`
- **Verification Command:** `gh/GitHub Actions API check`
- **Primary Evidence:** `evidence/ultimate_completion/verification_summary.json`, `evidence/ultimate_completion/ci_status.json`

---

- **Baseline `origin/main` (`b4ead40`):** CI/CD `51984315881` (`success`), CodeQL `51984315875` (`success`).
- **Local verification summary:** `{"schema_version": "verification_summary_v1", "generated_at_utc": "2026-12-27T06:23:00Z", "python_venv": "Python 3.10.11 (.venv)", "pytest_full_non_gpu_non_redis": {"command": ".venv/Scripts/python.exe -m pytest -m \"not gpu and not redis\" -q --tb=short", "passed": 659, "failed": 0, "skipped": 0, "deselected": 1, "duration_seconds": 208.94, "exit_code": 0}, "pytest_new_hardening_suite": {"command": ".venv/Scripts/python.exe -m pytest tests/test_ultimate_completion_hardening.py -q", "passed": 14, "failed": 0, "exit_code": 0}, "safety_red_team_v5": {"command": ".venv/Scripts/python.exe scripts/evaluation/run_adversarial_red_team_v5.py", "overall_status": "PASS", "adversarial_passed": "32/32", "negative_controls_passed": "6/6", "fail_closed_checks": "12/12", "exit_code": 0}, "security_audit_script": {"command": ".venv/Scripts/python.exe scripts/deployment/run_security_audit.py", "overall_status": "PASS", "findings": 0, "allowlisted_fixtures": 4, "exit_code": 0}, "dependency_sync": {"command": ".venv/Scripts/python.exe scripts/ci/check_dependency_sync.py", "status": "PASS", "specs_synced": 19, "exit_code": 0}, "ruff": {"exit_code": 0, "status": "PASS"}, "mypy": {"exit_code": 0, "status": "PASS", "source_files": 96}, "bandit_core": {"exit_code": 0, "status": "PASS", "high": 0, "medium": 0}, "dashboard": {"typecheck_exit": 0, "lint_exit": 0, "test_passed": 6, "test_failed": 0, "build_exit": 0, "npm_audit_total_vulns": 0}, "sbom_cyclonedx_1_5": {"path": "docs/audit/final_master_closure/sbom_venv_cyclonedx.json", "components": 122}, "live_pip_audit_py310_venv": {"scanned": 122, "vulnerable_packages": 4, "entries": 99, "unique_ids": 95}}`
- **Feature-branch CI/CD runs:** `{}`
