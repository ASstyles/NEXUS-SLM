# NEXUS-SLM Phase 1: Targeted Verification & Test Report

**Report Date (UTC):** `2026-12-14`  
**Execution Scope:** Targeted lightweight ML, architecture, dataset, calibration, and neural serving tests only (zero model training, zero large weight downloads, zero full-suite pytest execution).

---

## 1. Post-Final-Edit Test & Lint Results

| Check / Suite | Command | Outcome | Notes |
|---|---|---|---|
| **Ruff Static Lint** | `.venv\Scripts\ruff.exe check src/inference/engine.py src/models/calibration.py src/models/loader.py src/training/trainer.py nexus/research_runner.py scripts/evaluation/run_phase5_model_audit.py tests/test_mlops_and_regression.py tests/test_phase1_ml_fixes.py` | **PASSED (`0` errors)** | Verified after final edit. |
| **Phase 5 Model & Data Audit** | `$env:PYTHONPATH="."; .venv\Scripts\python.exe scripts/evaluation/run_phase5_model_audit.py` | **PASSED (`ModelsCompared=17`, `V5CrossLeakage=0`)** | Regenerated `evidence/experiments/phase5_model_audit.json` & `docs/PHASE5_MODEL_AND_DATA_AUDIT.md` with dynamically computed metrics. |
| **Core Phase 1 ML & Regression Suite** | `.venv\Scripts\pytest.exe tests/test_phase1_ml_fixes.py tests/test_mlops_and_regression.py tests/test_dual_stream_architecture_comprehensive.py tests/test_metrics_math.py tests/test_statistical_validation.py tests/test_neural_inference_and_lifecycle.py -m "not neural" -v --tb=short` | **30 PASSED, 1 deselected (`-m "not neural"`) in 20.70s** | Covers new Phase 1 unit fixes, regression floors + formal promotion gate disclosure, dual-stream gradient/ablation isolation, metrics math, statistical validation, and local PyTorch serving lifecycle. |
| **Dataset V5 Schema & Isolation** | `.venv\Scripts\pytest.exe tests/test_dataset_v5.py -k "not test_v5_forensic_audit_and_governance" -v --tb=short` | **4 PASSED, 1 deselected in 2.42s** | Verifies V5 manifest, schema, provenance disaggregation (`73` real vs `117` curated), zero text leakage, and stratified splitting. |
| **Streaming Dataset V5 Audit** | `python .../scratch/audit_v5_stream.py` | **PASSED (`4,144` rows verified)** | Verified SHA-256 on all 11 splits, `0` duplicates/encoding errors/lang mismatches, and identified `8` cross-cohort `fk_*` product `group_id` overlaps. |

---

## 2. Pre-Existing Failing Checks (Observed & Left Deferred to Phase 2 / Phase 7)

During our initial targeted run (`40 passed, 3 failed, 1 deselected`), we observed **2 pre-existing documentation-sync failures** caused by uncommitted pre-Phase-0 modifications in `experiments/artifacts/research_v5/multiseed_runs.json` (which added local `seed=7` runs to `char_cnn_script_only` and `calibrated_linear_svm` without regenerating `README.md` or `docs/RESULTS.md`):
- `tests/test_dataset_v5.py::test_v5_forensic_audit_and_governance` — **FAILED** (`README.md: out of sync with canonical evaluation artifacts; run python -m nexus generate-reports`, `docs/RESULTS.md: out of sync...`).
- `tests/test_evaluation_consistency.py::test_documentation_consistency_and_dataset_hashes` — **FAILED** (same 2 doc-sync errors).
- `.venv\Scripts\python.exe -m nexus validate-results` — **EXIT 1** (same 2 doc-sync errors).

Per Phase 1 scope (*"Do not execute or modify ... Final README overhaul"*), `README.md` and `docs/RESULTS.md` were **preserved untouched**; reconciliation belongs in Phase 2 / Phase 7.

Also note `test_opt_in_pinned_pretrained_hf_dual_stream_integration` (`@pytest.mark.neural`) was deselected to avoid loading full pretrained HuggingFace weights locally during Phase 1.
