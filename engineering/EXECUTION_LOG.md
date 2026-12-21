# NEXUS-SLM Engineering Execution Log

## Session 1 — Phase 0: Initial Technical Audit (`2026-12-14`)

- **Mode:** Read-only repository audit (no source code modified, no dependencies installed, no models downloaded, no training or expensive tests run).
- **Files Created:** `engineering/INITIAL_TECHNICAL_AUDIT.md`, `engineering/TECHNICAL_DEBT.md`, `engineering/PROJECT_STATUS.md`, `engineering/PROJECT_STATUS.json`, `engineering/EXECUTION_LOG.md`.

---

## Session 2 — Phase 1: Model & ML Engineering Excellence (`2026-12-14`)

- **Mode:** Targeted ML engineering fixes, streaming Dataset V5 audit, evaluation parity audit, and lightweight targeted tests (zero training, zero large model downloads, preserved all 25 pre-existing modified files and all pre-existing untracked files).
- **Verification Executed (Post-Final-Edit):** `ruff check` (`0` errors), `run_phase5_model_audit.py` (`ModelsCompared=17`, `V5CrossLeakage=0`), core Phase 1 pytest (`30 passed, 1 deselected`), `test_dataset_v5.py` (`4 passed, 1 deselected`).
- **Files Created:** `tests/test_phase1_ml_fixes.py`, `engineering/PHASE1_MODEL_ARCHITECTURE_REPORT.md`, `engineering/PHASE1_DATASET_QUALITY_REPORT.md`, `engineering/PHASE1_ML_ENGINEERING_REPORT.md`, `engineering/PHASE1_TEST_REPORT.md`, `engineering/PHASE1_CHANGELOG.md`.

---

## Session 3 — Phase 2: Five-Seed Experimental Reproducibility (`2026-12-14`)

- **Mode:** Evidence verification of existing `[42, 1337, 2026]` transformer runs, reproducibility & atomic-write upgrades, single-model/single-seed cloud GPU workflow & notebook preparation, preliminary 5-seed report/matrix generation (no local training; Kaggle credentials not configured in local environment).
- **3-Seed Evidence Audit (`4 finalists x 3 seeds = 12 runs`):**
  - Verified all 12 runs (`muril_cls`, `hing_roberta_cls`, `dual_stream_gated_muril`, `dual_stream_concat_muril` × `[42, 1337, 2026]`) have `COMPLETED` status, `cuda:0` (`fp16_gradscaler`), pinned HF revisions, existing `.pt` checkpoints with matching SHA-256 checksums, remote Kaggle T4 logs (`versions/v8/kaggle_execution.log`, `versions/v11/kaggle_execution.log`), and all 7 evaluation splits.
  - Confirmed non-finalist `seed=7` entries (`calibrated_linear_svm`, `char_cnn_script_only`) do not count toward the 4×5 transformer matrix.
- **Fixes Applied:**
  - `nexus/reports.py`: Removed false pre-Phase-0 `"local RTX 2050 GPU"` claim (`TD-04`); computed completed transformer seeds strictly as intersection across the 4 transformer finalists.
  - `nexus/research_runner.py`, `scripts/training/run_remote_research_v5.py`, `scripts/training/submit_kaggle_research_v5.py`: Added `--model-subset` single-model-single-seed selection, atomic `_write_json` temp-replace writes, config/manifest SHA-256 run provenance, and subset-aware output validation.
  - `scripts/experiments/compile_five_seed_report.py`: Fixed `KeyError: 'per_class_category_f1'` (`-> 'per_category_f1'`), fixed `completed_seeds_set` bug so partial non-finalist seeds don't mark transformer seeds complete, added `experiment_matrix.json`, atomic writes, preliminary status labels, Student's $t$ methodology disclosure, and mirrored outputs to `evidence/experiments/`.
- **Deliverables Created:** `experiments/five_seed_results.json`, `experiments/five_seed_comparison.csv`, `experiments/five_seed_report.md`, `experiments/seed_manifest.json`, `experiments/experiment_matrix.json`, `experiments/reproduce_experiments.md`, `notebooks/phase2_single_seed_cloud_gpu.ipynb`, `tests/test_phase2_reproducibility.py`, and mirrored `evidence/experiments/*`.
- **Verification Executed (Post-Final-Edit):**
  - `compile_five_seed_report.py`: **PASSED** (`Completed=[42, 1337, 2026]`, `Pending=[7, 99]`, `AllComplete=False`).
  - `run_remote_research_v5.py --validate-only`: **PASSED** (`VALIDATED_READY`, 11/11 V5 SHA-256 splits verified).
  - `submit_kaggle_research_v5.py --prepare-only --stage multiseed --best-backbone muril --model-subset muril_cls --seed-subset 7`: **PASSED** (90 files bundled).
  - `ruff check` (6 files): **PASSED (`0` errors)**.
  - `mypy` (`nexus/reports.py`, `nexus/research_runner.py`, `src/utils/seeding.py`): **PASSED (`0` issues)**.
  - Targeted Phase 2 `pytest` (`25 items`): **25 PASSED**.
- **Phase 2 Status:** `BLOCKED_EXTERNAL_COMPUTE` (12/20 verified; 8 missing `[7, 99]` transformer runs await cloud GPU execution starting with `("muril_cls", 7)`).
- **Next Step:** Either authorize/execute the next single cloud GPU job `("muril_cls", 7)` or explicitly instruct to proceed to **Phase 3**.

---

## Session 4 — Phase 3: Independent Human Evaluation & Annotation Infrastructure (`2026-12-14`)

- **Mode:** Subsystems audit, canonical consolidation, RBAC & SQLite constraint hardening, IAA + model-vs-human enhancement, documentation, and synthetic-only automated verification (zero fabricated annotations; count strictly preserved at `0 / 300`).
- **Subsystem Consolidation (`TD-05` Mitigated):**
  - Created `evaluation/canonical_store.py` (`CanonicalAnnotationStore`) backing the 300-sample cohort with SQLite relational tables (`samples`, `reviewers`, `assignments` with `UNIQUE` slot & reviewer constraints, `annotation_drafts`, immutable `independent_annotations`, separate non-destructive `adjudications`, `reference_labels`, and SHA-256 hash-chained `audit_log`) plus atomic CSV synchronization.
  - Updated `evaluation/annotation_schema.json` (`v2.2.0` metadata/provenance properties preserving original 9 `required` fields for backward compatibility).
  - Updated `evaluation/annotation_dashboard.py` (`BlindAnnotationStore` alias, RBAC `X-Reviewer-Token` + `Authorization: Bearer` admin endpoints `/api/admin/*`, save/resume `/api/draft`, `/api/queue`, notes, flagging, CSV/JSON/JSONL exports, blind UI).
  - Bridged `api/reviewer_portal.py` via `GET /human-eval/v2/canonical/status` so both portals report unified 300-sample campaign progress.
  - Enhanced `evaluation/inter_annotator_agreement.py` with observed percentage agreement, `per_label_disagreement_counts`, `assignments_created`, `samples_assigned`, full `model_vs_human` (`category_macro_f1`, `category_weighted_f1`, `category_confusion_matrix`, `per_category_agreement`, `human_model_disagreement_count`), and updated Markdown reporting (`evaluation/human_evaluation_report.md`, `evaluation/iaa_summary.json`).
  - Added `*.sqlite3` ignore rule to `.gitignore`.
- **Documentation & Evidence:** Updated `evaluation/human_evaluation_protocol.md` (with exclusion criteria, privacy/consent, limitations); authored `evaluation/ANNOTATION_ADMIN_GUIDE.md` (with installation, `NEXUS_ADMIN_KEY`, troubleshooting), `evaluation/ANNOTATOR_GUIDE.md` (with flagging & prohibited rules), and `evaluation/ANNOTATION_SECURITY.md` (exact `120,000` PBKDF2 iterations + known security limitations); exported deterministic metadata-enriched CSV/JSON/JSONL records (`assignment_status`, annotation/adjudication IDs, schema & dataset versions); populated `evidence/human_evaluation/` including captured `evidence/human_evaluation/phase3_test_results.txt`.
- **Verification Executed (Post-Final-Edit):**
  - `python -m evaluation.inter_annotator_agreement --csv evaluation/annotation_dataset_template.csv --output-json evaluation/iaa_summary.json --output-md evaluation/human_evaluation_report.md`: **PASSED** (`Paired=0/300 | Completed=0`).
  - `ruff check evaluation/ api/reviewer_portal.py tests/test_phase3_human_eval.py`: **PASSED (`0` errors)**.
  - `mypy evaluation/ api/reviewer_portal.py --ignore-missing-imports --follow-imports=silent`: **PASSED (`0` issues across 5 files)**.
  - `pytest tests/test_phase3_human_eval.py tests/test_evaluation_package.py tests/test_human_eval_v2_portal.py tests/test_human_eval_v2.py -v --tb=short`: **16 PASSED** (output saved to `evidence/human_evaluation/phase3_test_results.txt`).
- **Phase 3 Sub-Statuses:**
  - Infrastructure Implementation: `COMPLETED`
  - Documentation: `COMPLETED`
  - Automated Verification: `PASSED`
  - External Annotation Collection: `IMPLEMENTED — AWAITING INDEPENDENT EXTERNAL ANNOTATORS` (`0 / 300`)
  - Final Human Evaluation: `NOT_STARTED` (`0 / 300`)
- **Next Step:** Do not start Phase 4 until explicitly instructed; or begin Phase 4 upon user command / onboard external annotators for 300-sample collection.

---

## Session 5 — Phase 4: Production-Grade Shadow Pilot, Security & Reliability (`2026-12-14`)

- **Mode:** Security remediation (`TD-06`, `TD-07`), persistent HMAC secret & key rotation management, transactional SQLite WAL persistence & restart recovery, extended PII scrubbing, bounded retry & malformed output isolation, synthetic local simulation, and targeted security/reliability pytest execution.
- **Defects Resolved & Hardening Applied:**
  - `TD-06` (`api/shadow.py`): Protected `GET /shadow/status` and `GET /shadow/metrics` with `Depends(verify_admin_access)`. Added minimal non-sensitive public probe `GET /shadow/health`. Added blank/null-byte Pydantic rejection and optional/required `X-Nexus-Signature` + `X-Nexus-Timestamp` verification.
  - `TD-07` (`src/pilot/shadow_pipeline.py`, `src/utils/config.py`, `.env.example`): Added `validate_hmac_secret` (`>= 32` chars, insecure placeholder blocklist) enforced fail-closed in `AUTHORIZED_STAGING`, `AUTHORIZED_PRODUCTION_SHADOW`, `authorization_granted=True`, and `NEXUS_PILOT_REQUIRE_PERSISTENT_HMAC=true`. Added constant-time `verify_ticket_pseudonym`, `verify_payload_signature`, key versioning (`NEXUS_PILOT_HMAC_KEY_VERSION`), and previous-key rotation (`NEXUS_PILOT_HMAC_SALT_PREVIOUS`).
  - **Persistence, Isolation & Recovery (`src/pilot/shadow_pipeline.py`):** Implemented SQLite WAL database (`shadow_store.sqlite3`) with `UNIQUE(environment_mode, idempotency_key)`, SHA-256 hash-chained `shadow_events` (`verify_audit_chain()`), environment-isolated restart hydration (`_hydrate_state_from_db()`), bounded transient retries (`max_inference_retries`), malformed output safety forcing (`output_validity=False`, `requires_human=True`, `unsupported_inputs`), atomic JSONL+SQLite retention purge, and extended observability (`cpu_percent`, `pending_review_backlog`, `per_environment_prediction_counts`, `resource_failures`).
  - **PII Scrubbing (`src/pilot/privacy_redactor.py`):** Added prefixed/titled person names (`[REDACTED_NAME]`), postal addresses (`[REDACTED_ADDRESS]`), account/customer IDs (`[REDACTED_ACCOUNT_ID]`), and recursive `sanitize_metadata()`.
  - **Test Hygiene (`tests/test_shadow_pilot.py`):** Isolated 4 existing unit tests onto `tmp_path` so local pytest runs never pollute tracked `experiments/artifacts/shadow_*.jsonl` or create repo-root SQLite files.
- **Verification Executed (Post-Final-Code-Edit):**
  - `ruff check` (Phase 4 modules, sim script & test suites): **PASSED (`0` errors)**.
  - `mypy` (`api/shadow.py`, `src/pilot/shadow_pipeline.py`, `src/pilot/privacy_redactor.py`, `src/utils/config.py`): **PASSED (`0` issues across 4 source files)**.
  - `python scripts/deployment/run_shadow_local_simulation.py`: **PASSED** (`Mode=LOCAL_SIMULATION`, `Simulated=10`, `ProdLive=0`, `P50=0.35ms`, `P95=34.46ms`, `P99=55.42ms`, `pii_leaked_into_logs=false`).
  - `pytest tests/test_phase4_shadow_security.py tests/test_shadow_endpoints.py tests/test_shadow_pilot.py tests/test_security_remediation.py -v --tb=short`: **53 PASSED, 1 SKIPPED** (`test_redis_rate_limiter_atomic_concurrency_cannot_exceed_limit` skipped due to absent Redis daemon; output archived at `evidence/security/phase4_shadow_test_results.txt`).
- **Phase 4 Counters & Status:**
  - Deployment Status: `READY_FOR_AUTHORIZED_DEPLOYMENT` (Not yet running in staging/production)
  - Synthetic Local Tickets: `10` | Authorized Staging Tickets: `0` | Authorized Production Shadow Tickets: `0`
- **Next Step:** Do not begin Phase 5 until explicitly instructed by the user.

---

## Session 6 — Phase 5: MLOps, Experiment Tracking & Automated QA (`2026-12-14`)

- **Mode:** Centralized experiment indexing, streaming Dataset V5 integrity & zero-leakage verification, formal model registry lifecycle state machine + promotion gate enforcement, strict pytest marker categorization, CI/CD & Redis integration hardening, evidence automation, and targeted MLOps verification (zero local training, zero weight downloads).
- **Implementation Summary:**
  - Created `nexus/mlops.py`: normalized `experiments/experiment_index.json` across `multiseed_runs.json` + `experiment_matrix.json`, streaming `verify_v5_dataset_integrity` (`11/11` splits verified, `0` missing fields, `0` train/heldout leakage), `verify_registry_and_artifacts`, `build_model_regression_report` (separating observed floors from `MODEL_PROMOTION_POLICY.md` gates `G1`–`G8`), and `generate_mlops_evidence`.
  - Upgraded `src/models/registry.py` (`MODEL_LIFECYCLE_STATES`, transition validator, `evaluate_promotion_eligibility` blocking unverified `APPROVED` transitions) and `models/registry.json` (added standardized `lifecycle_state` on all 8 existing models + registered 4 V5 transformer finalists as `EVALUATED` / `EXPERIMENTAL_NOT_PROMOTED`).
  - Registered 11 pytest markers in `pyproject.toml`, tagged `@pytest.mark.redis` / `data` / `inference` / `unit` / `security` tests, and updated `.github/workflows/ci.yml` (`cache: pip`, strict markers, non-skip live `redis:7.4-alpine` integration verification, MLOps evidence generation/upload) + `scripts/evidence/build_evidence_package.py` (`ci/` support).
  - Authored `engineering/PHASE5_{MLOPS_ARCHITECTURE,EXPERIMENT_TRACKING,DATA_VERSIONING,MODEL_REGISTRY,CI_CD_GUIDE,TEST_STRATEGY,EXECUTION_REPORT}.md`.
- **Verification Executed (Post-Final-Edit):**
  - `ruff check`: **PASSED (`0` errors)**.
  - `mypy` (`nexus/mlops.py`, `src/models/registry.py`): **PASSED (`0` issues)**.
  - `python -m nexus.mlops verify-all --generate-evidence`: **PASSED** (`DatasetV5=True | Registry=True | 5Seed=12/20 (BLOCKED_CLOUD_COMPUTE)`).
  - `python scripts/evidence/build_evidence_package.py`: **PASSED** (`Tasks=10`).
  - Targeted `pytest --strict-markers` (`tests/test_phase5_mlops.py`, `tests/test_mlops_and_regression.py`, `tests/test_phase2_reproducibility.py`, `tests/test_rollback_and_governance.py`, `tests/test_redis_production_acceptance.py`, live Redis test): **25 PASSED, 1 SKIPPED (`test_redis_rate_limiter_atomic_concurrency_cannot_exceed_limit` skipped locally — no Redis daemon at `localhost:6379`), 0 FAILED**. Output saved to `evidence/ci/phase5_test_results.txt`.
- **Next Step:** Do not begin Phase 6 until explicitly instructed by the user.


---

## Session 7 — Phase 6: Independent Security, Performance & Reliability Audit (`2026-12-14`)

- **Mode:** Independent security, supply-chain, PII/privacy, CPU/API performance, and failure/recovery audit with targeted code fixes and verification tests (no local model training, no weight downloads, offline sandbox).
- **Remediations Implemented:**
  - `SEC-01` (`src/models/loader.py`, `api/main.py`): Added `KNOWN_PINNED_HF_REVISIONS` & `resolve_hf_revision()` wiring explicit HF commit SHAs into runtime tokenizer/model loads (`Bandit -ll` `MEDIUM` reduced `25 -> 19`, `HIGH: 0`).
  - `SEC-02` (`api/middleware.py`, `api/main.py`): Added & registered `SecurityHeadersMiddleware` (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `Permissions-Policy`, `Cache-Control`, `Pragma`, plus `HSTS` in `production`).
  - `SEC-03` (`api/main.py`, `monitoring/telemetry.py`): Wrapped `validation_exception_handler` error summaries and `TelemetryLogger.log_request` `error_msg` with `sanitize_pii()`.
  - `REL-03` (`src/pilot/shadow_pipeline.py`): Implemented SQLite WAL online backup (`backup_database()`) + backup verification & hash-chain validator (`verify_backup()`).
  - `REL-04` (`src/inference/engine.py`, `scripts/evaluation/run_phase6_benchmarks.py`): Fixed `ClassifierInferenceEngine.from_checkpoint()` to support research V5 `"trainable_state_dict"` + LoRA merging + scalar `temperature_cat`/`temperature_prio` loading.
  - `REL-05` (`tests/conftest.py`): Added `_sync_app_config_around_tests()` teardown so `monkeypatch` + `reload_config()` calls never leak across test files.
- **Measured CPU & Recovery Evidence:**
  - Fallback engine (`n=150`): `cold=56.298 ms`, `warm P50=0.818 ms`, `P95=1.628 ms`, `P99=2.434 ms`, `1053.49 req/s`.
  - Cached `dual_stream_gated_muril` (`s42` merged LoRA, CPU `8` threads, `n=18`): `P50=129.378 ms`, `P95=155.644 ms` (**fails `<= 150 ms` G6 gate**; `98.99%` inside Transformer forward pass), `RSS delta=+734.52 MB`.
  - DR drill (`AUTHORIZED_STAGING`, `n=40`): `online_wal_backup_ms=18.73 ms`, `restored_processed_count=40`, `audit_chain_valid_after_restore=true`, `idempotent_replay_blocked_after_restore=true`, `tamper_detected_after_mutation=true`.
- **Verification Executed (Post-Final-Edit):**
  - `ruff check`: **PASSED (`0` errors)** across all touched Phase 6 files.
  - `mypy --explicit-package-bases` (6 modified source files): `0` errors in `monitoring/telemetry.py` & `src/pilot/shadow_pipeline.py`; `15` pre-existing typing gaps in `api/main.py`, `api/middleware.py:371`, `src/models/loader.py:161-172`, `src/inference/engine.py:305`.
  - `bandit -r src api nexus evaluation -ll`: **`0` HIGH, `19` MEDIUM** (`17` offline script `B615` + `2` `B104`).
  - `pip-audit --local`: **`BLOCKED` (`exit 1`, offline sandbox `403 Forbidden` to PyPI)**.
  - Targeted `pytest --strict-markers` (`6` suites, `tests/test_phase6_security_perf_reliability.py` + security/shadow/rollback/concurrency): **`57 passed, 0 failed, 1 skipped`** (`test_redis_rate_limiter_atomic_concurrency_cannot_exceed_limit` skipped locally — no Redis daemon). Standalone Phase 6 suite: **`7 passed, 0 failed`**.
- **Next Step:** Do not begin Phase 7 until explicitly instructed by the user.


---

## Session 8 — Phase 7: Centralized Evidence, Research Documentation & Professional Portfolio (`2026-12-14`)

- **Mode:** Centralized evidence architecture (`evidence/EVIDENCE_INDEX.md` + `evidence/manifests/evidence_manifest.json`), completion tracker synchronization (`project_completion_status.json` `v2` aligned with `engineering/PROJECT_STATUS.json`), portfolio documentation overhaul (`README.md`, `RESULTS.md`, `docs/RESULTS.md`), link/claim validator (`nexus/validate_documentation.py`), and lightweight verification tests (zero local model training, zero weight downloads).
- **Contradictions Resolved & Fixes:**
  - Updated `scripts/evidence/build_evidence_package.py` to generate schema `v2` `evidence/manifests/evidence_manifest.json` (`44` SHA-256 verified files) + `project_completion_status.json` (`source_of_truth: engineering/PROJECT_STATUS.json`), removing premature Phase 7/8 `VERIFIED` statuses and stale Phase 4/6 labels.
  - Overhauled `README.md` (preserving `SYNC:RESULTS_SUMMARY` canonical markers, separating CPU dev / Cloud GPU / Staging / Prod setups, disclosing `12/20` partial 5-seed, `0/300` human eval, `10` synthetic / `0` prod shadow tickets, and Phase 6 `155.644 ms > 150 ms` `G6` CPU failure).
  - Created top-level `RESULTS.md`, synchronized `docs/RESULTS.md` Sections 4–7 (replacing stale Nov 2026 / PR #4 `221 passed` / Fallback v2 text) and ran `python -m nexus generate-reports`.
  - Fixed non-portable `file:///c:/Users/...` links in `pilot/SHADOW_PILOT_REPORT.md` and `security/SHADOW_SECURITY_TEST_REPORT.md`, and removed non-existent local `pip_audit_local.json` reference in `security/DEPENDENCY_SECURITY_REPORT.md`.
- **Verification Executed:** Run post-final-edit checks (`python scripts/evidence/build_evidence_package.py`, `python -m nexus.validate_documentation`, `python -m nexus validate-results`, `ruff check`, and Phase 7 pytest).
- **Next Step:** Do not begin Phase 8 until explicitly instructed by the user.


---

## Session 9 — Phase 8: Final Independent Technical, Research & Recruiter Audit (`2026-12-14`)

- **Mode:** Strictly non-invasive independent technical, research, MLOps, security, performance, reliability, and hiring-panel audit across Phases 0–7 (zero local training, zero weight downloads, zero threshold changes, zero fabricated evidence).
- **Verified Baseline Confirmed:**
  - Base Git SHA `df7265e2acbca36933a606f48c47ee98bbf6e9f3`; `12 / 20` `.pt` checkpoints verified present on disk (`0` missing); `Dataset V5` `4,144` rows (`11` splits) verified (`8` cross-cohort Flipkart product overlaps, `0` unseen-org/future-time, `0` shared text); `0 / 300` human annotations (`iaa_summary.json`); `10` synthetic / `0` staging / `0` prod shadow tickets (`READY_FOR_AUTHORIZED_DEPLOYMENT`); `Bandit` `0` `HIGH` / `19` `MEDIUM`; offline `pip-audit` `403 Forbidden`; local Redis test `PENDING_REMOTE_VERIFICATION`; `dual_stream_gated_muril` CPU `P95 = 155.644 ms > 150.0 ms` (`FAILED G6`, `n=18`, `98.99%` forward pass) vs fallback `1.628 ms` P95 (`n=150`); SQLite WAL backup `18.73 ms` (`40/40` restored, tamper detection verified).
- **Honest Final Scorecard:**
  - **Weighted Total:** **`75.0 / 100`** (`deserves_10_out_of_10 = false` due to `8/20` incomplete GPU seeds, `0/300` external human evaluations, `0` live staging/production shadow tickets, G6 CPU failure, `19` MEDIUM Bandit findings, offline `pip-audit` blocker, and `PENDING_REMOTE_VERIFICATION` Redis CI).
  - **Dimension Sub-Scores (`/10`):** ML Engineering `8.0`, Research Credibility `8.5`, Reproducibility `7.5`, Production Readiness `6.5`, Security `8.0`, MLOps `8.0`, Portfolio Quality `8.8`, Technical Interview Strength `9.0`.
- **Deliverables Written:** `engineering/PHASE8_{FINAL_TECHNICAL_AUDIT,RESEARCH_ASSESSMENT,RECRUITER_ASSESSMENT,REMEDIATION_ROADMAP,EXECUTION_REPORT}.md` and `engineering/PHASE8_FINAL_SCORECARD.json`.
- **Next Step:** Repository transformation Phases 0–8 complete; review [engineering/PHASE8_REMEDIATION_ROADMAP.md](PHASE8_REMEDIATION_ROADMAP.md) (`GAP-01..08`) for commit hygiene, connected CI execution, and external unblocking.