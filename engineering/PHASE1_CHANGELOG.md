# NEXUS-SLM Phase 1 Changelog & Protected Baseline Record

**Date (UTC):** `2026-12-14`

---

## 1. Protected Pre-Existing Working Tree Baseline (Preserved Intact)

Before Phase 1 edits began, `git status --porcelain` recorded:
- **25 modified tracked files (`M`):** `.github/workflows/ci.yml`, `.gitignore`, `Dockerfile`, `api/main.py`, `experiments/artifacts/forensic_dataset_audit.json`, `experiments/artifacts/load_and_failure_report.json`, `experiments/artifacts/research_v5/multiseed_runs.json`, `experiments/artifacts/safety_red_team_report_v5.json`, `experiments/artifacts/security_audit_report.json`, `experiments/artifacts/shadow_escalations.jsonl`, `experiments/artifacts/shadow_predictions.jsonl`, `nexus/cli.py`, `nexus/reports.py`, `nexus/reproduce.py`, `nexus/research_runner.py`, `nexus/statistical_validation.py`, `scripts/training/run_remote_research_v5.py`, `src/data/schemas.py`, `src/evaluation/error_analysis.py`, `src/evaluation/evaluator.py`, `src/evaluation/robustness.py`, `src/pilot/shadow_pipeline.py`, `src/quantization/quantizer.py`, `src/training/tracker.py`, `src/training/trainer.py`.
- **Pre-existing untracked files/dirs (`??`):** `api/shadow.py`, `docs/PHASE5_MODEL_AND_DATA_AUDIT.md`, `evaluation/`, `evidence/`, `experiments/artifacts/research_v5/logs/`, `experiments/artifacts/shadow_local_sim/`, `pilot/`, `scripts/deployment/run_shadow_local_simulation.py`, `scripts/evaluation/run_phase5_model_audit.py`, `scripts/evidence/`, `scripts/experiments/compile_five_seed_report.py`, `scripts/experiments/reproduce_complete_suite.py`, `src/utils/seeding.py`, `tests/test_evaluation_package.py`, `tests/test_mlops_and_regression.py`, `tests/test_seeding_determinism.py`, `tests/test_shadow_endpoints.py`.

All pre-existing changes were preserved (zero `git reset`, zero `git clean`, zero stashing).

---

## 2. Phase 1 Source Files Modified

1. `src/inference/engine.py`: Added `max_bytes` and `max_chars` fields to `ClassifierInferenceEngine` (defaulting to `max(512, max_len*4)` / `max(256, max_len*2)` to match `MultilingualTicketDataset` training limits), loaded `max_bytes`/`max_chars` and optional `temperature_cat`/`temperature_prio` metadata in `from_checkpoint`, and removed the truncated `max_len*2` / `max_len` limits in `predict()`.
2. `src/models/calibration.py`: Added `None` and `math.isfinite` guards to `TemperatureScalingCalibrator.calibrate_probability` and fixed `CalibrationEvaluator.compute_ece` to compute `ece`, `brier_score`, and `num_samples` over finite scored samples rather than total list length.
3. `src/models/loader.py`: Fixed `ModelLoader.load_tokenizer` local-path detection for POSIX/forward-slash relative paths (`./`, `models/`, `experiments/`, `checkpoints/`) and propagated `trust_remote_code` into `ORTModelForCausalLM.from_pretrained`.
4. `src/training/trainer.py`: Replaced hardcoded V1 dataset paths (`data/train/train.jsonl`, `data/validation/validation.jsonl`) with config-driven `dataset.train_path` / `dataset.val_path` (keeping V1 defaults for backward compatibility), added `dataloader_num_workers` passthrough, and aligned 4-bit compute dtype with `bf16` hardware support.
5. `nexus/research_runner.py`: Added `max_bytes=512`, `max_chars=256`, `num_categories`, `num_priorities`, and `dropout` to saved `.pt` checkpoint payloads; fixed pre-existing `ruff` lint (`F401`, `E741`).
6. `scripts/evaluation/run_phase5_model_audit.py`: Replaced hardcoded unverified prose metrics (`0.9037`, `0.9351`, `0.6594`, `0.5944`) with dynamically computed values from V5 artifacts, added `within_cohort_group_overlaps` and `cross_cohort_group_overlaps` tracking, and regenerated `evidence/experiments/phase5_model_audit.json` and `docs/PHASE5_MODEL_AND_DATA_AUDIT.md`.
7. `tests/test_mlops_and_regression.py`: Separated `test_verified_model_regression_floors` (verifying artifact integrity, SHA-256 checksums, and observed Kaggle T4 floors `>= 0.81` Nat / `>= 0.68` ML / `>= 0.78` escalation recall) from `test_formal_promotion_gate_status_disclosure` (asserting strict `MODEL_PROMOTION_POLICY.md` promotion gates remain unpassed: `G2`, `G7`, and `<0.80` seed-1337 escalation recall).

## 3. Phase 1 Files Added

- `tests/test_phase1_ml_fixes.py` — 5 focused unit/regression tests for Phase 1 fixes.
- `engineering/PHASE1_MODEL_ARCHITECTURE_REPORT.md`
- `engineering/PHASE1_DATASET_QUALITY_REPORT.md`
- `engineering/PHASE1_ML_ENGINEERING_REPORT.md`
- `engineering/PHASE1_TEST_REPORT.md`
- `engineering/PHASE1_CHANGELOG.md`
