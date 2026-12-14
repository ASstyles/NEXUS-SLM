# NEXUS-SLM Technical Debt Register

**Last Updated (UTC):** `2026-12-14`  
**Source:** Phase 0 Initial Technical Audit

| ID | Severity | Area | Finding & Exact Location | Target Phase |
|---|---|---|---|---|
| `TD-01` | **CRITICAL** | Testing / Evidence Integrity | `tests/test_mlops_and_regression.py` (`L72-L73`) asserts `category_macro_f1 >= 0.85` on `dual_stream_gated_muril` Nat & ML test splits; real `multiseed_runs.json` values are `0.8214–0.8438` (Nat) and `0.6916–0.7482` (ML). Test will fail CI/pytest. | Phase 1 / Phase 5 |
| `TD-02` | **CRITICAL** | Documentation / Evidence Integrity | `scripts/evaluation/run_phase5_model_audit.py` (`L251-L256`), `docs/PHASE5_MODEL_AND_DATA_AUDIT.md`, and `evidence/experiments/phase5_model_audit.json` contain hardcoded prose metrics (`0.9037`, `0.9351`, `0.6594`, `0.5944`) that contradict the actual computed V5 table (`0.8438`, `0.7162`, `0.2943`, `0.3704`). | Phase 1 / Phase 7 |
| `TD-03` | **HIGH** | Reproducibility / Five-Seed | `experiments/artifacts/research_v5/multiseed_runs.json` has asymmetric uncommitted seed `7` runs only for `calibrated_linear_svm` and `char_cnn_script_only`, while `pending_seeds` still reads `[7, 99]`, transformer finalists lack `[7, 99]`, and `experiments/five_seed_*` + `reproduce_experiments.md` do not exist. | Phase 2 |
| `TD-04` | **HIGH** | Reports / Provenance | `nexus/reports.py` (`L111` uncommitted diff) hardcodes `[7, 99] on local RTX 2050 GPU` instead of reading actual `run_metadata` hardware per seed. | Phase 2 / Phase 7 |
| `TD-05` | **HIGH** | Human Evaluation | Duplicate/disconnected human evaluation subsystems exist (`api/reviewer_portal.py` + `data/human_eval_v2/` vs `evaluation/annotation_dashboard.py` + `evaluation/annotation_dataset_template.csv`). Phase 3 target `evaluation/annotation_template.csv` is named `annotation_dataset_template.csv`. `0 / 300` external annotations collected. | Phase 3 |
| `TD-06` | **HIGH** | Security / API | `GET /shadow/metrics` and `GET /shadow/status` in `api/shadow.py` are unauthenticated, potentially exposing internal drift/latency/distribution telemetry without `verify_admin_access`. | Phase 4 / Phase 6 |
| `TD-07` | **MEDIUM** | Security / Shadow Pilot | `ShadowPipeline` (`src/pilot/shadow_pipeline.py`) falls back to ephemeral `secrets.token_hex(16)` HMAC salt when `NEXUS_PILOT_HMAC_SALT` is unset, breaking cross-restart pseudonym stability in staging/prod. | Phase 4 / Phase 6 |
| `TD-08` | **MEDIUM** | Model / Capability Scope | No sentiment classification head exists (`ScriptAwareDualStreamClassifier` predicts category, priority, risk/escalation only); documentation must explicitly bound supported vs unsupported tasks. | Phase 1 / Phase 7 |
| `TD-09` | **MEDIUM** | Serving / Registry | `api/main.py`, `.env.example`, and `models/registry.json` still default `ACTIVE_MODEL_VERSION` to legacy `nexus-qlora-v1` (SmolLM-135M), and `Dockerfile` defaults `NEXUS_FALLBACK_ONLY=true`. | Phase 1 / Phase 4 / Phase 6 |
| `TD-10` | **MEDIUM** | Evidence Package | `evidence/` is missing `human_evaluation/`, `performance/`, `security/`, `reproducibility/`, and `ci/`; `scripts/evidence/build_evidence_package.py` writes `test_reports/` instead of `ci/` and has not been run. | Phase 7 |
| `TD-11` | **MEDIUM** | Audit Deliverables | Dedicated Phase 6 reports (`security/SECURITY_AUDIT.md`, `performance/PERFORMANCE_REPORT.md`, `reliability/RELIABILITY_REPORT.md`) do not exist yet. | Phase 6 |
| `TD-12` | **LOW** | Security / Static Analysis | Legacy HF model loaders (`src/models/loader.py`, `src/quantization/quantizer.py`) trigger Bandit medium `B615` advisories (unpinned revision); `ALLOWED_ORIGINS` defaults to `*` outside production. | Phase 6 |
| `TD-13` | **LOW** | Repo Hygiene | 25 modified tracked files and multiple untracked artifacts (`shadow_*.jsonl` 1-line diffs, `logs/`, `evaluation/`, `pilot/`, `evidence/`) sit uncommitted in working tree. | Phase 1–7 incremental commits |
