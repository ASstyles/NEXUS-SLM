# Independent Reproduction Guide

Run from repository root using `.venv` (Python `3.10.11`).

```powershell
# 1. Full deterministic local validation suite (incl. full CPU pytest)
.venv\Scripts\python.exe scripts/ci/run_master_validation.py --output docs/audit/final_master_closure/master_validation_local.json

# 2. Targeted new safety, Unicode, GAP-02/shadow negative-path, & licensing suites
.venv\Scripts\python.exe -m pytest tests/test_safety_tier4_adversarial.py tests/test_multilingual_unicode_edge_cases.py tests/test_gap02_and_shadow_negative_paths.py tests/test_shadow_fail_closed_auth.py tests/test_dataset_licensing_isolation.py -v

# 3. Reproduce Workstream B/I ML, tokenizer, 5-seed SGD & live ASGI/WAL/PrivacyRedactor benchmark
.venv\Scripts\python.exe scripts/analysis/multilingual_classical_and_ensemble_bench.py

# 4. Reproduce Workstream C v5_challenge & hr70 safety audit
.venv\Scripts\python.exe scripts/analysis/investigate_v5_challenge_safety.py

# 5. Reproduce Workstream G Bandit B615 triage & container/CI audit
.venv\Scripts\python.exe scripts/security/triage_bandit_scripts.py --check

# 6. Reproduce Workstream H/J static test-quality & architecture debt audit
.venv\Scripts\python.exe scripts/audit/audit_tests_and_dead_code.py

# 7. Reproduce Dataset V5 commercial isolation & classical benchmark
.venv\Scripts\python.exe scripts/data/audit_dataset_licensing.py

# 8. Reproduce offline CycloneDX SBOM & dashboard checks
.venv\Scripts\python.exe scripts/ci/generate_offline_sbom.py
npm --prefix dashboard run typecheck
npm --prefix dashboard run lint
npm --prefix dashboard test

# 9. Check live GitHub Actions CI & CodeQL alerts (read-only)
.venv\Scripts\python.exe scripts/deployment/check_github_status.py
```
