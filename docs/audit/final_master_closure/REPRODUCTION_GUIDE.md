# Independent Reproduction Guide

Run all commands from repository root using `.venv` (Python `3.10.11`).

```powershell
# 1. Run deterministic local validation suite (8 gates, strict exit codes)
.venv\Scripts\python.exe scripts/ci/run_master_validation.py --skip-pytest --output docs/audit/final_master_closure/master_validation_local.json

# 2. Run full CPU pytest matrix (455 tests, strict markers)
.venv\Scripts\python.exe -m pytest --strict-markers -m "not neural and not onnx and not llamacpp and not redis and not gpu" -q

# 3. Run new regression tests (shadow fail-closed auth + dataset licensing isolation)
.venv\Scripts\python.exe -m pytest tests/test_shadow_fail_closed_auth.py tests/test_dataset_licensing_isolation.py -v

# 4. Reproduce dataset licensing audit, commercial isolation, and benchmark
.venv\Scripts\python.exe scripts/data/audit_dataset_licensing.py

# 5. Reproduce hrc_056 diagnosis and multilingual preprocessing ablation
.venv\Scripts\python.exe scripts/analysis/investigate_hrc056_and_preprocessing.py

# 6. Reproduce offline CycloneDX SBOM from .venv
.venv\Scripts\python.exe scripts/ci/generate_offline_sbom.py

# 7. Verify frontend dashboard (typecheck, lint, unit tests)
npm --prefix dashboard run typecheck
npm --prefix dashboard run lint
npm --prefix dashboard test
```

## Notes
- Commands 1–7 require **zero** network access, **zero** production credentials, and **zero** costly GPU training.
- Live Redis `7.4` (`-m redis`), `pip-audit`, Trivy, and GitHub CodeQL run inside `.github/workflows/ci.yml` and `.github/workflows/codeql.yml` after pushing to GitHub.
