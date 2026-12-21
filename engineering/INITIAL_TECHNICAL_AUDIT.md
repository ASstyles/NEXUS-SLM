# NEXUS-SLM Initial Technical Audit (Phase 0)

**Audit Date (UTC):** `2026-12-14`  
**Repository:** `https://github.com/ASstyles/NEXUS-SLM` (HEAD: `df7265e` + uncommitted working tree edits)  
**Audit Scope:** Read-only lightweight inspection of codebase, configs, datasets, experiments, tests, security, MLOps, human evaluation, shadow pilot, and documentation. Zero source code modified, zero models downloaded, zero training executed.

---

## 1. Executive Summary & Honest Baseline Assessment

NEXUS-SLM is a **multilingual (English, Devanagari Hindi, Romanized Hinglish) customer support ticket triage system** with deterministic safety escalation guardrails, classical calibrated baselines (`TF-IDF + LogReg / Calibrated LinearSVC`), and experimental transformer / Dual-Stream neural classifiers (`ScriptAwareDualStreamClassifier`).

The committed baseline (`df7265e`) is already well-structured and unusually honest about its gaps (`docs/FINAL_10_OF_10_EVIDENCE_AUDIT.md` scores it `80.0 / 100`). However, the local working tree contains **uncommitted modifications across 25 tracked files and multiple untracked directories** (`evaluation/`, `pilot/`, `evidence/`, `src/utils/seeding.py`, `api/shadow.py`, `scripts/experiments/compile_five_seed_report.py`, `tests/test_mlops_and_regression.py`, etc.) from an incomplete prior automation pass. That uncommitted pass introduced **critical integrity and test defects** (e.g., hardcoded contradictory metrics in `run_phase5_model_audit.py`, a failing `>= 0.85` regression threshold in `tests/test_mlops_and_regression.py` against `0.6916–0.8438` actual artifacts, and partial asymmetric seed-7 edits in `multiseed_runs.json`).

---

## 2. Current Architecture

1. **Dual-Stream & Encoder Research Architecture (`src/models/multilingual_dual_stream.py`, `nexus/research_runner.py`):**
   - `ScriptAwareDualStreamClassifier` fuses:
     - Contextual transformer encoder (`MuRIL`, `HingRoBERTa`, `IndicBERTv2`, `XLM-R`, `mBERT`, `Distil-mBERT`) with LoRA (`r=16`/`r=8`) or full fine-tuning,
     - Byte (`vocab=258`) + Unicode character (`vocab=512`) `CharMorphologyEncoder` (multi-scale Conv1d + BiGRU),
     - 16-dimensional script/code-switch/lexicon metadata (`SCRIPT_FEATURE_NAMES`),
     - Pluggable fusion (`concat`, `gated`, `attention`, `residual`) and 3 multi-task heads (`cat_head` 14 classes, `prio_head` 4 classes, `risk_head` binary) + post-hoc `temperature_cat` / `temperature_prio`.
2. **Legacy Generative SLM Pipeline (`src/models/loader.py`, `src/inference/engine.py`, `src/training/trainer.py`):**
   - `SmolLM-135M-Instruct` / `Qwen2.5-0.5B-Instruct` ChatML JSON generation (`InferenceEngine`) and `ClassifierInferenceEngine`. Superseded on V5 due to Devanagari subword fracturing (`4.510` subwords/word) and low V5 Natural Macro-F1 (`0.4298`).
3. **Deterministic Safety & Policy Engine (`src/inference/rules.py`, `src/inference/policy.py`):**
   - `HumanEscalationPolicy` (V3.1) with NFKD + homoglyph folding, Devanagari vowel-matra-preserving normalization, physical safety / fraud / legal / systemic outage keyword tiers, and `NaN`/Inf/OOB fail-closed overrides.
4. **Serving API & Frontend (`api/main.py`, `api/shadow.py`, `api/reviewer_portal.py`, `api/middleware.py`, `api/auth.py`, `dashboard/`):**
   - FastAPI runtime with `threading.RLock` + `asyncio.Lock` atomic model swaps, sliding-window rate limiting (Redis or in-memory), trusted-proxy IP resolution, bounded JSONL `TelemetryLogger`, and Next.js 16 + React 19 dashboard.

---

## 3. Implemented vs. Missing vs. Broken Functionality

### 3.1 Implemented Functionality (Verified in Files)
- **Dataset V5 (`data/v5/`):** `4,144` unique deduplicated records (`3,363` natural, `577` multilingual, `204` challenge) with SHA-256 locks (`data/v5/dataset_v5_manifest.json`) and zero train-to-heldout normalized text leakage.
- **V5 Research Artifacts (`experiments/artifacts/research_v5/`):** Stage 1 (`tokenizer_study.json`), Stage 2 (`classical_baselines.json`), Stage 3 (`model_ladder_neural.json` — 12 candidates), Stage 4 (`ablations_and_curves.json` — 25 runs), `qwen_hybrid_v5.json`, `statistical_validation_report.json`, and 47+ saved `.pt` checkpoints.
- **Clean Reproduction CLI (`nexus/cli.py`, `nexus/reproduce.py`):** `validate-results`, `audit-data`, `generate-reports`, `reproduce`, `reproduce-verify` (and uncommitted `reproduce-suite`).
- **Centralized Seeding (`src/utils/seeding.py` [untracked]):** `configure_deterministic_seeds`, isolated Python/NumPy/PyTorch RNGs, `make_dataloader_worker_init_fn`.
- **Human Evaluation Infrastructure (Duplicate Systems):** Both committed `api/reviewer_portal.py` + `data/human_eval_v2/` and uncommitted `evaluation/` (`annotation_dashboard.py`, `inter_annotator_agreement.py`, `annotation_schema.json`, `annotation_dataset_template.csv` with 300 anonymized slots).
- **Shadow Pilot Infrastructure (`src/pilot/shadow_pipeline.py`, `src/pilot/privacy_redactor.py`, `api/shadow.py` [untracked], `pilot/*.md` [untracked]):** Non-mutating async queue, PII redaction, HMAC pseudonymization, timeout isolation, review logging, purge, and metrics.

### 3.2 Missing Functionality
1. **Five-Seed Consolidated Artifacts:** `experiments/five_seed_results.json`, `experiments/five_seed_comparison.csv`, `experiments/five_seed_report.md`, `experiments/seed_manifest.json`, and `experiments/reproduce_experiments.md` do **not** exist yet.
2. **Missing Seed Experiments:** Transformer finalists (`muril_cls`, `hing_roberta_cls`, `dual_stream_gated_muril`, `dual_stream_concat_muril`) are missing seeds `[7, 99]`. `calibrated_linear_svm` and `char_cnn_script_only` are missing seed `99` (seed `7` exists only in uncommitted working tree).
3. **Phase 6 Audit Reports:** `security/SECURITY_AUDIT.md`, `performance/PERFORMANCE_REPORT.md`, and `reliability/RELIABILITY_REPORT.md` do not exist.
4. **Evidence Centralization:** `evidence/` currently contains only `evidence/experiments/phase5_model_audit.json` and `evidence/shadow_pilot/local_simulation_results.json`. Subfolders `evidence/human_evaluation/`, `evidence/performance/`, `evidence/security/`, `evidence/reproducibility/`, and `evidence/ci/` are missing.
5. **Sentiment Head:** Neither `ScriptAwareDualStreamClassifier` nor `InferenceEngine` predicts sentiment (category, priority, language, and `requires_human` only).
6. **External Validation:** `0 / 300` human annotations collected; `0` staging and `0` live production shadow tickets processed.

### 3.3 Broken / Defective Functionality Observed
1. **Guaranteed Failing Regression Test (`tests/test_mlops_and_regression.py`):** Asserts `dual_stream_gated_muril` achieves `category_macro_f1 >= 0.85` on both `v5_natural_test` and `v5_multilingual_test`, whereas actual Kaggle T4 artifacts record `0.8214–0.8438` (Nat) and `0.6916–0.7482` (ML).
2. **Hardcoded Contradictory Metrics in Audit Script (`scripts/evaluation/run_phase5_model_audit.py`):** Lines 251–256 hardcode fabricated/stale prose values (`0.9037`, `0.9351`, `0.6594`, `0.5944`) that contradict the computed table in the exact same output (`docs/PHASE5_MODEL_AND_DATA_AUDIT.md` and `evidence/experiments/phase5_model_audit.json`).
3. **Asymmetric / Inconsistent `multiseed_runs.json` Working-Tree State:** Seed `7` was added locally only to `calibrated_linear_svm` and `char_cnn_script_only`, while `pending_seeds` still reads `[7, 99]` and `experiment_status.json` still reads `3/5` (`[42, 1337, 2026]`).
4. **Premature/Inaccurate Scope Header in `nexus/reports.py`:** Uncommitted diff hardcodes `[7, 99] on local RTX 2050 GPU` if `all_5_done` becomes true, even though seed 99 and transformer seeds 7 & 99 have not run.
5. **Disconnected Human Evaluation Portals:** `api/reviewer_portal.py` (`data/human_eval_v2/`) and `evaluation/annotation_dashboard.py` (`evaluation/annotation_dataset_template.csv`) operate independently, and `evaluation/annotation_template.csv` (specified in Phase 3) is named `annotation_dataset_template.csv`.

---

## 4. Existing Tests & Collection Status

- **Discovery (`pytest --collect-only -q`):** `369` tests collected across `tests/` (including 4 new untracked test files: `test_evaluation_package.py`, `test_mlops_and_regression.py`, `test_seeding_determinism.py`, `test_shadow_endpoints.py`).
- **Execution in Phase 0:** Intentionally **NOT** executed per Phase 0 constraint ("Do not ... execute expensive tests").
- **Known Broken Test:** `tests/test_mlops_and_regression.py::test_verified_model_regression_floors` (uncommitted) will fail against actual `multiseed_runs.json` values.

---

## 5. Verified Experimental Results (Direct Artifact Inspection)

From `experiments/artifacts/research_v5/classical_baselines.json`, `model_ladder_neural.json`, `qwen_hybrid_v5.json`, and `multiseed_runs.json` (committed `HEAD` 3-seed Kaggle T4 results):

| Model | Seeds Verified (HEAD) | Nat Test Macro-F1 | ML Test Macro-F1 | Unseen-Org Macro-F1 | Future-Time Macro-F1 |
|---|---|---:|---:|---:|---:|
| `production_heuristic_v3_1` | 42 | 0.4010 | 0.4554 | 0.4646 | 0.2058 |
| `qwen25_05b_hybrid_v2` | 42 | 0.4298 | 0.6024 | 0.4070 | 0.1618 |
| `tfidf_word_char_lr` | 42 | 0.8413 | 0.6310 | 0.7543 | 0.2833 |
| `calibrated_linear_svm` | 42, 1337, 2026 | 0.8332 ± 0.0000 | 0.6023 ± 0.0000 | 0.7977 ± 0.0000 | 0.2943 |
| `char_cnn_script_only` | 42, 1337, 2026 | 0.7345 ± 0.0104 | 0.4908 ± 0.0392 | 0.6979 ± 0.0475 | 0.3420 |
| `muril_cls` | 42, 1337, 2026 | 0.8407 ± 0.0086 | 0.7256 ± 0.0217 | 0.7389 ± 0.0416 | 0.3899 |
| `hing_roberta_cls` | 42, 1337, 2026 | 0.8635 ± 0.0043 | 0.7232 ± 0.0041 | 0.8067 ± 0.0324 | 0.3580 |
| `dual_stream_concat_muril` | 42, 1337, 2026 | 0.8396 ± 0.0034 | 0.7239 ± 0.0226 | 0.7715 ± 0.0331 | 0.3214 |
| `dual_stream_gated_muril` | 42, 1337, 2026 | 0.8345 ± 0.0117 | 0.7187 ± 0.0284 | 0.7390 ± 0.0191 | 0.3704 |

*Note:* Working tree also has an unmerged local `cuda:0` seed-7 run for `calibrated_linear_svm` (`0.8332` / `0.6023`) and `char_cnn_script_only` (`0.7543` / `0.4474`, `logs/char_cnn_..._s7.log`). All 4 transformer finalists remain at **3 / 5** seeds.

---

## 6. Dataset & Evaluation Limitations

- **Licensing:** `1,476 / 4,144` V5 rows come from `mo-customer-support-tweets-945k` (`CC-BY-NC-SA-4.0`, non-commercial).
- **Multilingual Test Composition:** `v5/multilingual/test.jsonl` (`n=190`) blends `73` real public rows with `117` curated cross-script stress rows (`61.6%` curated).
- **Temporal Skew (`v5_future_time`, `n=197`):** Contains only 5 of 14 categories (`billing=129`, `fraud_report=52`, `account_access=9`, `payment_failure=4`, `account_closure=3`), depressing unweighted Macro-F1 (`0.20–0.44`).
- **Imbalance & Calibration Strata:** `comb_train` (`n=1,901`) has `5.36:1` imbalance (`min=50`, `max=268`); `cal` splits have rare single-sample classes.
- **No Sentiment Head:** Ground-truth sentiment is `UNANNOTATED_IN_UPSTREAM_V5` and unsupported by models.

---

## 7. Human Evaluation & Shadow Pilot Status

- **Human Evaluation:** `NOT_STARTED` for data collection (`0 / 300` paired independent human annotations; infrastructure `IMPLEMENTED` with 300 anonymized slots in `evaluation/annotation_dataset_template.csv` and `api/reviewer_portal.py`).
- **Shadow Pilot:** `READY FOR AUTHORIZED DEPLOYMENT — NOT YET RUNNING IN PRODUCTION` (`0` live production tickets, `0` authorized staging tickets; `10` synthetic `LOCAL_SIMULATION` tickets verified in `evidence/shadow_pilot/local_simulation_results.json`).

---

## 8. Security & Infrastructure Weaknesses

1. **Unauthenticated Shadow Read Endpoints:** `GET /shadow/metrics` and `GET /shadow/status` in `api/shadow.py` lack `Depends(verify_admin_access)`, exposing operational/distribution metrics publicly if deployed as-is.
2. **Ephemeral Shadow HMAC Salt Fallback:** `ShadowPipeline` generates `secrets.token_hex(16)` in memory when `NEXUS_PILOT_HMAC_SALT` is unset, breaking cross-restart ticket pseudonym correlation.
3. **Container Default Fallback & Legacy Registry Entry:** `Dockerfile` sets `NEXUS_FALLBACK_ONLY=true` by default; `api/main.py` and `.env.example` default `ACTIVE_MODEL_VERSION=nexus-qlora-v1` (legacy SmolLM-135M).
4. **Unpinned HF `from_pretrained` Revisions in Legacy Modules:** Bandit medium advisories (`B615`) noted in `security_audit_report.json` for legacy `loader.py` / `quantizer.py`.
5. **Local `npm audit` Offline Proxy Block:** Relying on CI Trivy for Node dependency vulnerability scanning.
6. **Working-Tree Hygiene:** 25 modified tracked files and multiple untracked artifacts from an incomplete run sit uncommitted alongside local `.venv`, `.venv-gpu`, and `tools/llama_cpp_bin`.

---

## 9. Documentation Inaccuracies

1. `docs/PHASE5_MODEL_AND_DATA_AUDIT.md` (and `scripts/evaluation/run_phase5_model_audit.py` + `evidence/experiments/phase5_model_audit.json`) state `0.9037`, `0.9351`, `0.6594`, and `0.5944` in prose while their own table in the same file reports `0.8438`, `0.7162`, `0.2943`, and `0.3704`.
2. `nexus/reports.py` uncommitted diff hardcodes `[7, 99] on local RTX 2050 GPU` as a future `all_5_done` string before seed 99 or transformer seeds 7/99 have ever run.
3. `models/registry.json` does not reflect the V5 calibrated classical / Dual-Stream MuRIL candidates as active entries.
4. `README.md` does not yet index the new `evaluation/`, `pilot/`, `evidence/`, or `engineering/` structures.
