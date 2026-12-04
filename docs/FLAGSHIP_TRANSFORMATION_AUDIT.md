# NEXUS-SLM Flagship Transformation Audit (Phase Zero)

**Audit Timestamp (UTC):** `2026-12-04T07:10:00Z`  
**Repository:** `https://github.com/ASstyles/NEXUS-SLM`  
**Branch:** `sprint/flagship-ml-research-transformation`  
**Base Commit (`HEAD` / `origin/main`):** `463c304cf6c1b96d9872a34621c91869418aa778`  
**Audit Method:** Direct read-only inspection of source files, manifests, canonical JSON artifacts, workflow YAML, Dockerfiles, dependency lockfiles, Git working tree state, and lightweight static analyzers (`ruff`, `mypy`, `bandit`, `nexus validate-results`). Zero neural training, zero model downloads, and zero full-suite stress runs were executed on the local host.

---

## 1. Current Architecture

NEXUS-SLM is organized across five functional layers:

1. **Inference & Deterministic Safety Policy (`src/inference/`, `api/`):**
   - **Rule / Heuristic Engine V3.1 (`src/inference/rules.py`):** Token-boundary-anchored multilingual regex cascade detecting language (`english`, `hindi` Devanagari, `hinglish` Romanized/Urdu) and classifying 14 support categories and 4 operational priorities (`low`, `medium`, `high`, `critical`) in `< 1 ms` CPU latency.
   - **Deterministic Escalation & Safety Policy (`src/inference/policy.py`):** `HumanEscalationPolicy.evaluate_escalation` and `assess_safety_risk` implement 5 safety-risk tiers (`tier_1_account_fraud`, `tier_2_privacy_legal`, `tier_3_physical_outage`, `tier_4_adversarial_injection`, `tier_5_ambiguity_sparsity`, plus `none`), prompt-injection interception (`src/utils/security.py`), benign negative-control exemptions, and conservative fallback escalation.
   - **Neural Inference Engines (`src/inference/engine.py`, `src/models/multitask_v2.py`, `src/models/multilingual_dual_stream.py`):** Supports PyTorch/PEFT causal Qwen LoRA, ONNX Runtime, GGUF (`llama-cpp-python`), single-forward hybrid Qwen+TF-IDF SVD heads (`NexusMultitaskNeuralHead`, `GatedDualStreamNeuralHead`), and a newly introduced (uncommitted) `ScriptAwareDualStreamClassifier`.
   - **FastAPI Serving Layer (`api/main.py`, `api/middleware.py`, `api/auth.py`, `api/reviewer_portal.py`):** Exposes `/predict`, `/health`, `/ready`, `/live`, `/metrics` (JSON & Prometheus), `/model`, `/model/rollback`, `/evaluation/summary`, `/registry`, `/experiments`, `/human-eval`, and new RBAC endpoints under `/human-eval/v2/*` (also dual-mounted at `/api/v1/*`). Protected by sliding-window in-memory / Redis Lua rate limiting, request body size cap (64 KB), concurrency/timeout middleware, and constant-time Bearer admin auth.

2. **Governance CLI & Evaluation Framework (`nexus/`):**
   - `nexus/cli.py` exposes `evaluate`, `audit`, `audit-data`, `build-v3`, `build-v4`, `data validate`, `train-baselines`, `benchmark`, `validate-results`, `generate-reports`, `sync-results`, `test`, and `fetch-models`.
   - Uncommitted modules extend `nexus/` with V5 dataset construction (`nexus/v5_builder.py`, `nexus/v5_source_mappings.py`, `nexus/v5_multilingual_corpus.py`), statistical power analysis (`nexus/power_analysis.py`), statistical validation (`nexus/statistical_validation.py`, `nexus/statistical_postprocess.py`), research runner (`nexus/research_runner.py`), Human Eval V2 portal storage (`nexus/human_eval_portal.py`), and pilot CLI (`nexus/pilot_cli.py`).

3. **Data Assets (`data/`):**
   - Immutable historical corpora: `data/train|val|test/`, `data/v2/`, `data/v2_clean_template_grouped/` (`4,797/449/746`), `data/v3/` (`829/242/68/150`), `data/v3_diverse/`, `data/v4/` (`679/94/62/144`), `data/human_eval/` (`184` dev-exposed + `16` pending), `data/evaluation/high_risk_challenge_set.jsonl` (`N=70`), and `data/human_eval_v2/` (`0` collected / `400`-slot scaffold).
   - Uncommitted V5 corpus (`data/v5/`): `4,144` records segregated into `natural/` (`3,363`), `multilingual/` (`577`), and `challenge/` (`204`).

4. **Frontend Dashboard (`dashboard/`):**
   - Next.js `16.4.6` / React `19.3.1` dashboard using a server-side catch-all proxy (`dashboard/pages/api/backend/[[...path]].ts` + `dashboard/lib/backendProxy.ts`) with path-traversal and cross-origin SSRF guards, plus side-by-side TypeScript 6/7 tooling.

5. **MLOps, Containers & CI/CD (`.github/workflows/`, `Dockerfile`, `docker-compose.yml`):**
   - Multi-stage non-root Python `3.11.11-slim-bookworm` API container, Node `22-alpine` non-root dashboard container, Redis `7.4-alpine` compose stack, and GitHub Actions CI (`lint-and-tests`, `docker-production-smoke`, `build-dashboard`).

---

## 2. Working Components

Verified directly via artifact inspection, static checks, and code reading:

- **Canonical Data & Doc Sync (`nexus/validate.py`, `nexus/reports.py`):** `.venv\Scripts\python.exe -m nexus validate-results` exits `0` (`PASS: All canonical evaluation artifacts, hashes, manifests, and synced documentation verified`) for V2/V3/V4 canonical files and synced markers in `README.md`, `docs/RESULTS.md`, `docs/dataset_card.md`, `docs/model_card.md`.
- **Dataset V3 & V4 Leakage Prevention (`data/v3/`, `data/v4/`):** Zero duplicates, zero label conflicts, and zero cross-split overlap verified by `forensic_dataset_audit.json`.
- **Dataset V5 Leakage & Natural Provenance Separation (`nexus/v5_builder.py`, `data/v5/`):** `natural/` splits (`N=3,363`) contain strictly `real_public_*` sources (`Banking77`, CFPB complaints, customer support tweets, Flipkart reviews) with `0` exact/normalized/`>=0.85` cross-split collisions, `0` unseen-org overlap in `test_unseen_org` (`N=270`), and `timestamp_utc >= 2023-07-01` in `test_future_time` (`N=197`).
- **Human Eval V2 RBAC Governance Store (`nexus/human_eval_portal.py`, `api/reviewer_portal.py`):** Enforces PBKDF2-HMAC-SHA256 tokens (`120,000` iterations), role separation (`author`, `annotator_a`, `annotator_b`, `adjudicator`, `study_admin`), duplicate/leak rejection, SHA-256 hash-chained audit logs, and honest `PENDING` status (`0/300` paired scenarios).
- **Pilot Anonymization & Shadow Pipeline (`src/pilot/`, `nexus/pilot_cli.py`):** Read-only `ShadowPipeline` raises `PermissionError` on `execute_customer_action()`, redacts PII, and enforces `HOLD_OR_MORE_DATA_NEEDED` below sample gates.
- **API Middleware & Auth Core (`api/auth.py`, `api/middleware.py`, `src/utils/config.py`):** Constant-time `hmac.compare_digest` Bearer auth, production guard rejecting missing/weak/placeholder `ADMIN_API_KEY`, trusted-proxy `X-Forwarded-For` handling, 64 KB body size cap, and Redis Lua sliding-window rate limiting.
- **Bandit High-Severity Scan:** `.venv\Scripts\python.exe -m bandit -r src api nexus -lll -q` exited `0` (`0` High-severity findings).

---

## 3. Incomplete Components

1. **Multilingual Neural Experiment Suite (`experiments/artifacts/research_v5/`):**
   - Only `tokenizer_study.json`, `classical_baselines.json`, `qwen_hybrid_v5.json`, and 3 of 9+ ladder runs in `model_ladder_neural.json` (`char_cnn_script_only`, `distil_mbert_cls`, `mbert_cls`) completed before the local run halted.
   - Missing completely: `hing_roberta_cls`, `muril_cls`, `indicbert_v2_cls`, `xlmr_cls`, all `dual_stream_gated_*` runs, `ablations_and_curves.json` (fusion, component, adaptation, DAPT, sequence length, learning curves), `multiseed_runs.json` (5 seeds), `statistical_validation_report.json` (never generated because `nexus/statistical_postprocess.py` fails without `multiseed_runs.json`).
2. **Independent Human Evaluation V2 (`data/human_eval_v2/`):**
   - Infrastructure, guidelines, and RBAC portal exist, but `authored_scenarios = 0`, `paired_annotations = 0`, `sealed_final_eval_ready = 0 / 300`, `kappa = null` (`PENDING`).
3. **Real-World Shadow Pilot:**
   - Infrastructure exists, but `0` partner organizations onboarded, `0` live tickets ingested (`PENDING` external DPA and authorized data).
4. **Canonical V5 Validation Integration:**
   - `nexus/validate.py`, `nexus/cli.py`, and `nexus/reports.py` do not yet verify `data/v5/dataset_v5_manifest.json` or sync V5 / `BASELINE_MODEL_COMPARISON.md` / `DATASET_V3_RESULTS.md` / `PRIORITY_MODEL_RESEARCH.md`.
5. **Required Flagship Deliverables (Prompt Section 16):**
   - `docs/RESEARCH_GAP_AND_NOVELTY.md`, `docs/DATASET_GOVERNANCE.md`, `docs/EXPERIMENTAL_PROTOCOL.md`, `docs/INDEPENDENT_VALIDATION_PROTOCOL.md`, `docs/REAL_WORLD_PILOT_PROTOCOL.md`, `docs/SECURITY_ACCEPTANCE_REPORT.md`, `docs/REPRODUCIBILITY_REPORT.md`, and `docs/FINAL_RECRUITER_AUDIT.md` do not yet exist under their canonical deliverables structure. (`docs/RESEARCH_PAPER.md` is intentionally withheld until remote GPU and human evaluation evidence are complete.)

---

## 4. Known Bugs

### Finding BUG-01 — `ruff` and `mypy` Type/Lint Failures in Uncommitted Research Modules
- **Severity:** High
- **File path:** `nexus/research_runner.py` (lines 35, 415, 493, 676), `nexus/statistical_postprocess.py` (lines 129, 144)
- **Evidence:**
  - `ruff check src api nexus tests` failed with exit code `1`: `F401 'torch.utils.data.WeightedRandomSampler' imported but unused` at `nexus/research_runner.py:35`.
  - `mypy nexus src/utils/hashing.py src/inference/policy.py src/inference/rules.py --ignore-missing-imports --follow-imports=silent` failed with exit code `1` (`7 errors in 2 files`).
- **Root cause:** Uncommitted edits introduced type-narrowing bugs (`model.encoder` optionality, `.base_model` access, `float(p)` sorting in `holm_bonferroni` arg typing, unannotated empty lists) and an unused import after `FINAL_SECURITY_AND_REPRODUCIBILITY_REPORT.md` was written.
- **Recommended fix:** Remove unused import, add proper `isinstance` / `assert` / type annotations in `nexus/research_runner.py` and `nexus/statistical_postprocess.py`.
- **Verification method:** Re-run `ruff check src api nexus tests` and `mypy nexus src/utils/hashing.py src/inference/policy.py src/inference/rules.py --ignore-missing-imports --follow-imports=silent` and confirm exit code `0`.

### Finding BUG-02 — UTF-8 Byte Stream Truncates Devanagari 3x Earlier Than Latin & Blurs Multi-Byte Boundaries
- **Severity:** High
- **File path:** `src/models/multilingual_dual_stream.py` (lines 167–217)
- **Evidence:** `encode_utf8_bytes_batch(texts, max_bytes=256)` encodes UTF-8 raw bytes where ASCII Latin takes `1` byte/char and Devanagari (`\u0900-\u097F`) takes `3` bytes/char. `Conv1d(kernel_size=3,4,5)` runs directly over raw bytes.
- **Root cause:** Byte-level encoding treats 3-byte UTF-8 Devanagari codepoints identically to 1-byte Latin characters, truncating Devanagari tickets at ~85 characters vs 256 Latin characters and misaligning character n-gram receptive fields across scripts.
- **Recommended fix:** Add Unicode codepoint / script-aware character stream encoding (e.g., hashed Unicode character unigram/trigram embeddings or `max_chars` codepoint IDs alongside UTF-8 byte indicators) with consistent character-length coverage across Devanagari and Latin.
- **Verification method:** Unit test verifying equal character retention for 180-character Devanagari vs 180-character Latin tickets and forward-pass shape/gradient checks.

### Finding BUG-03 — `Dataset V5` `_assign_group_stratified` Does Not Stratify by Class, Language, or Script
- **Severity:** High
- **File path:** `nexus/v5_builder.py` (lines 626–653), `data/v5/dataset_v5_manifest.json` (lines 69–162, 339–444)
- **Evidence:** `_assign_group_stratified` assigns groups using `key=lambda s: targets[s] - len(buckets[s])` (total count deficit only), ignoring category, priority, language, and script. Consequently, `natural/cal.jsonl` has only `1` `account_closure`, `2` `order_cancel`, and `3` `subscription` rows; `natural/val.jsonl` has `2` `account_closure` rows; `multilingual/cal.jsonl` has `1` `fraud_report` and `1` `account_access` row; `multilingual/val.jsonl` has `1` `password_reset` row.
- **Root cause:** Missing multi-label stratification term in the group-assignment objective.
- **Recommended fix:** Preserve existing `data/v5/` splits immutably if needed for continuity with partial artifacts OR explicitly document severe `val`/`cal` rare-class sparsity in `docs/DATASET_GOVERNANCE.md`, and implement true label+language+script-stratified group assignment in `nexus/v5_builder.py` (with regression tests and guarded rebuild option). Note: Because `val`/`cal` rare-class sparsity impacts temperature scaling & early-stopping variance on rare classes, document exact per-split supports and either stratify V5.1 cleanly or enforce minimum support checks before remote GPU training.
- **Verification method:** Acceptance test checking minimum per-category and per-language counts across `train`/`val`/`cal`/`test`.

### Finding BUG-04 — `HumanEscalationPolicy` Default `enforce_devanagari_fallback=True` Masks Multilingual Neural Selective-Classification Metrics
- **Severity:** High
- **File path:** `src/inference/policy.py` (lines 208–212), `nexus/research_runner.py` (lines 120, 208, 657)
- **Evidence:** `HumanEscalationPolicy.evaluate_escalation()` unconditionally returns `(True, "native_hindi_devanagari_unreliable_tokenization", ...)` on every Devanagari string whenever `enforce_devanagari_fallback=True` (the default). `nexus/research_runner.py` calls it without disabling that legacy Qwen-tokenizer safeguard when evaluating `XLM-R`, `MuRIL`, `IndicBERTv2`, or `DualStream`.
- **Root cause:** A legacy rule built specifically for Qwen/SmolLM BPE Devanagari fragmentation was left enabled globally inside research evaluation of Indic-native encoders (`MuRIL`, `IndicBERTv2`, `mBERT`), forcing 100% escalation (and high false-positive benign over-escalation) on all Devanagari tickets.
- **Recommended fix:** Parameterize and report **both** (a) policy-guarded production escalation (`enforce_devanagari_fallback=True` for legacy BPE/heuristic vs `False` for validated Devanagari-capable models) and (b) raw model selective confidence escalation (`p_max < tau`) separately in `nexus/research_runner.py` and `nexus/statistical_validation.py`.
- **Verification method:** Unit and audit test showing benign Devanagari control tickets are not blindly escalated when `enforce_devanagari_fallback=False`, while Devanagari safety/fraud/hazard tickets still escalate at 100%.

### Finding BUG-05 — `nexus/evaluate.py` Inconsistently Reports Post-Policy vs Pre-Policy Category/Priority Across Engines and Reports Cached Head Latency as Full Latency
- **Severity:** Medium
- **File path:** `nexus/evaluate.py` (lines 257–260, 297–309, 411, 428–440, 469–470)
- **Evidence:** `_run_heuristic_engine` populates `"category": fc, "priority": fp` (post-policy), whereas `_run_qwen_true_base` and `_run_qwen_hybrid_v2` populate `"category": cat, "priority": prio` (raw pre-policy) while putting `fc`/`fp` into unused `policy_category`/`policy_priority` keys. Meanwhile, `_run_qwen_hybrid_v2` computes `batch_ms` over cached embedding retrieval (`0.60 ms` in `canon_v3_test_qwen_hybrid.json` vs `368.10 ms` in `canon_v4_test_qwen_hybrid.json`).
- **Root cause:** Asymmetric result dictionaries and disk-cached embeddings inside timing blocks.
- **Recommended fix:** Report both raw model metrics and policy-adjusted metrics explicitly in canonical artifacts, and explicitly tag cached-embedding latency vs uncached end-to-end latency.
- **Verification method:** Schema check in `nexus/validate.py` and `tests/test_evaluation_consistency.py`.

### Finding BUG-06 — Broken End-to-End `X-Request-ID` Trace Correlation in `api/main.py`
- **Severity:** Medium
- **File path:** `api/main.py` (lines 261, 323), `api/middleware.py` (lines 319–328)
- **Evidence:** `RequestTracingMiddleware` assigns `request.state.request_id` and returns it in `response.headers["X-Request-ID"]`, but `predict_ticket` (`req_id = str(uuid.uuid4())` at line 323) and `unhandled_exception_handler` (`req_id = str(uuid.uuid4())` at line 261) overwrite it with a fresh UUID instead of reading `getattr(request.state, "request_id", str(uuid.uuid4()))`.
- **Root cause:** Duplicate UUID generation inside route/exception handlers.
- **Recommended fix:** Use `getattr(request.state, "request_id", None) or str(uuid.uuid4())` in both handlers.
- **Verification method:** FastAPI `TestClient` test asserting `resp.headers["X-Request-ID"] == resp.json()["request_id"]`.

### Finding BUG-07 — `nexus/research_runner.py` Monolithic Execution, Redundant 5-Seed Classical Refits, and Missing `cal_rows` Calibration for SVM
- **Severity:** Medium
- **File path:** `nexus/research_runner.py` (lines 188–195, 804–1080)
- **Evidence:** `calibrated_linear_svm` fits `CalibratedClassifierCV(..., cv=3)` on `train_rows` and never uses `cal_rows` (unlike neural models calibrated on `cal_rows`); the 5-seed loop calls `run_classical_and_heuristic_eval` 5 times (re-running heuristic and all 4 TF-IDF models each seed just to grab `calibrated_linear_svm`); `run_all_research_experiments` has no `--stage` selector for single-step remote GPU execution.
- **Root cause:** Rapid prototyping of the all-in-one runner script.
- **Recommended fix:** Add `--stage` CLI controls, reuse `cal_rows` cleanly for post-hoc SVM calibration comparison (alongside CV Platt baseline), deduplicate classical runs in the 5-seed loop, and add reproducible remote GPU configs/scripts.
- **Verification method:** `tests/test_research_runner_smoke.py` + dry-run CLI validation.

---

## 5. Conflicting Metrics

### Finding MET-01 — `README.md` vs `docs/BASELINE_MODEL_COMPARISON.md` / `docs/DATASET_V3_RESULTS.md` / `docs/PRIORITY_MODEL_RESEARCH.md` on `Production Heuristic V3.1` & `Calibrated Linear SVM`
- **Severity:** High
- **File path:** `README.md` (lines 18, 34, 85–86), `docs/BASELINE_MODEL_COMPARISON.md` (lines 19–20), `docs/DATASET_V3_RESULTS.md` (lines 13–49), `docs/PRIORITY_MODEL_RESEARCH.md` (lines 34–54), `experiments/results/baseline_ladder_results.json`, `experiments/results/canonical/canon_v3_test_heuristic.json`, `experiments/results/priority_research_results.json`
- **Evidence:**
  | Metric (`data/v3/test.jsonl`, $N=150$) | `README.md` Table (Synced `2026-11-28`) | `BASELINE_MODEL_COMPARISON.md` (`2026-11-25`) | `DATASET_V3_RESULTS.md` (`2026-11-25`) | `baseline_ladder_results.json` (`2026-11-28T15:16Z`) |
  |---|---:|---:|---:|---:|
  | Heuristic V3.1 Category Accuracy | **94.67%** | **64.00%** | **64.00%** | **94.67%** |
  | Heuristic V3.1 Category Macro-F1 | **0.9414** | **0.6636** | **0.6636** | **0.9414** |
  | Heuristic V3.1 Priority Accuracy | **73.33%** | **54.67%** | **54.67%** | **73.33%** |
  | Heuristic V3.1 Priority Macro-F1 | **0.7699** | **0.5681** | **0.5681** | **0.7699** |
  | Heuristic V3.1 Language Accuracy | **98.00%** | **94.67%** | **94.67%** | **98.00%** |
  | Heuristic V3.1 P95 Latency | **0.269 ms** | **0.34 ms** | — | **0.2686 ms** |
  | Calibrated Linear SVM P95 Latency / Size | **7.98 ms** (table) vs **17.37 ms / 4.29 MB** (prose L18/L34) | **17.37 ms / 4.29 MB** | — | **7.9779 ms / 4.294 MB** |
  | Priority Gate (`v3_priority_gate_passed`) | — | — | — | `PRIORITY_MODEL_RESEARCH.md`: `false` vs `priority_research_results.json`: `True` (`84.00%`) |
- **Root cause:** On `2026-11-25`, `src/inference/rules.py` scored `64.00%` on `v3/test` and those numbers were manually written into `BASELINE_MODEL_COMPARISON.md`, `DATASET_V3_RESULTS.md`, `PRIORITY_MODEL_RESEARCH.md`, and `README.md` prose. On `2026-11-28`, `rules.py` was expanded during V4 hardening (raising `v3/test` to `94.67%` via rule exposure while `v4/test` scored `77.08%`), and `nexus/reports.py` regenerated ONLY the `<!-- SYNC:... -->` blocks in `README.md`, `docs/RESULTS.md`, `docs/dataset_card.md`, and `docs/model_card.md` — leaving the other documents and `README.md` prose stale and contradictory.
- **Recommended fix:** Extend `nexus/reports.py` to generate canonical synced blocks for `docs/BASELINE_MODEL_COMPARISON.md`, `docs/DATASET_V3_RESULTS.md`, `docs/PRIORITY_MODEL_RESEARCH.md`, and `README.md` summary stats from `experiments/results/` JSONs, add historical archive notes explaining why V3 heuristic accuracy jumped from `64.00%` to `94.67%` (development exposure of `rules.py`), and enforce sync checks in `nexus/validate.py`.
- **Verification method:** `python -m nexus generate-reports && python -m nexus validate-results`.

### Finding MET-02 — Pool-Overlap Inflated `96.53%` (`canon_v4_test_qwen_hybrid.json`) vs `85.65%` (`v4_baseline_ladder`)
- **Severity:** High
- **File path:** `experiments/results/canonical/canon_v4_test_qwen_hybrid.json`, `experiments/results/baseline_ladder_results.json`, `nexus/evaluate.py` (lines 382, 548–549), `api/main.py` (line 801)
- **Evidence:** `canon_v4_test_qwen_hybrid.json` reports `96.53%` category accuracy (`0.9653` Macro-F1) because `nexus/evaluate.py` loads `nexus_v2_hybrid_multitask_head.pt`, which was trained on `v2_dedup_plus_v3_diverse_mix` containing templates/records later partitioned into `data/v4/test.jsonl`. Strictly isolated training on `v4/train` yields `85.65% ± 0.87%` (`0.8582` Macro-F1). Similarly, `qwen_hybrid_v5.json` reports `0.9653` on `v4_test` (`0.4298` Macro-F1 on `v5_natural_test`).
- **Root cause:** Serving a legacy V2-trained checkpoint as the canonical V4 evaluation target in `api/main.py` and `nexus/evaluate.py`.
- **Recommended fix:** Explicitly label `canon_v4_test_qwen_hybrid.json` as `CONTAMINATED_LEGACY_CHECKPOINT_DO_NOT_COMPARE` in generated tables and dashboard summaries, and surface strictly isolated V4/V5 runs separately.
- **Verification method:** `nexus/reports.py` table audit and `nexus/validate.py` check.

### Finding MET-03 — `README.md` Heuristic V3.1 P95 Latency (`0.34 ms` vs `0.269 ms` vs `0.377 ms` vs `1.295 ms`)
- **Severity:** Low
- **File path:** `README.md` (lines 17, 86, 98), `experiments/artifacts/research_v5/classical_baselines.json`
- **Evidence:** `README.md` architecture diagram says `0.34 ms P95` (2026-11-25 V3 run), V3 table says `0.269 ms`, V4 table says `0.377 ms`, and V5 `classical_baselines.json` measures `1.295 ms` P95 (including `HumanEscalationPolicy.evaluate_escalation` on longer CFPB complaints).
- **Root cause:** Latency depends on dataset text length and whether `HumanEscalationPolicy` is timed alongside `get_fallback_prediction`, plus stale manual text in the Mermaid diagram.
- **Recommended fix:** Standardize end-to-end latency measurement and sync diagram labels / notes with exact dataset scope.
- **Verification method:** `python -m nexus validate-results`.

---

## 6. Invalid or Unsupported Claims

### Finding CLM-01 — `docs/FINAL_SECURITY_AND_REPRODUCIBILITY_REPORT.md` Falsely Claims `ruff` and `mypy` Pass Cleanly
- **Severity:** High
- **File path:** `docs/FINAL_SECURITY_AND_REPRODUCIBILITY_REPORT.md` (lines 3, 52, 54)
- **Evidence:** Claims `ruff check src api nexus tests` -> `Exit 0 (All checks passed!)` and `mypy nexus ...` -> `Exit 0 (Success: no issues found in 24 files)`. Live execution on the working tree produced `1` Ruff error (`F401`) and `7` Mypy errors in `nexus/research_runner.py` and `nexus/statistical_postprocess.py`.
- **Root cause:** Report was written before or without re-running `ruff` and `mypy` after adding `research_runner.py` and `statistical_postprocess.py`.
- **Recommended fix:** Fix the lint/type errors and replace static prose with verified post-fix command outputs in `docs/SECURITY_ACCEPTANCE_REPORT.md` and `docs/REPRODUCIBILITY_REPORT.md`.
- **Verification method:** Run `ruff` and `mypy` directly and check exit codes.

### Finding CLM-02 — Premature "10/10" Naming and Overstated Completion Claims Across `docs/FINAL_*`
- **Severity:** High
- **File path:** `docs/FINAL_10_OUT_OF_10_ENGINEERING_REPORT.md`, `docs/FINAL_NEURAL_MODEL_RESEARCH.md`, `docs/archive/FINAL_10_OUT_OF_10_*.md`, `models/registry.json` (line 4)
- **Evidence:**
  - `docs/FINAL_10_OUT_OF_10_ENGINEERING_REPORT.md` claims "Final 10/10 Engineering & Research Execution Report" despite `Human Eval V2 = 0/300 PENDING`, `Real-World Pilot = NOT_DEPLOYED`, `XLM-R / MuRIL = NOT_RUN`, and `V4 N=144` being statistically underpowered (`20.55%` power for `+3 pp` per `v5_statistical_power_analysis.json`).
  - `models/registry.json` (line 4) still lists `nexus-qlora-v1` (SmolLM-135M, `40.89%` Macro-F1 on V1) as `"status": "production"`, while the live API actually falls back to `Heuristic V3.1` (`NEXUS_FALLBACK_ONLY=true`).
  - `docs/FINAL_NEURAL_MODEL_RESEARCH.md` claims neural model research is "Complete" on V4 (`N=144`) while ignoring the unfinished `research_v5/` experiments (`model_ladder_neural.json` stopped at 3 models).
- **Root cause:** Over-optimistic milestone reporting on partial/underpowered artifacts.
- **Recommended fix:** Clearly tag historical `FINAL_*` docs as superseded/historical snapshots, mark unrun neural models as `NOT_RUN`, mark external validation/pilot as `PENDING_EXTERNAL_DEPENDENCY`, and update `models/registry.json` metadata/status honesty (without silently deleting history).
- **Verification method:** Cross-check `docs/FINAL_RECRUITER_AUDIT.md` against actual artifacts and `nexus/validate.py`.

### Finding CLM-03 — Dataset V5 Multilingual & Natural Generalization Caveats Under-Stated in `data/v5/` Summaries
- **Severity:** Medium
- **File path:** `nexus/v5_builder.py`, `nexus/v5_source_mappings.py`, `data/v5/dataset_v5_manifest.json`
- **Evidence:**
  1. `data/v5/multilingual/test.jsonl` (`N=190`) contains `117 / 190` (`61.58%`) author-curated items (`curated_multilingual_stress_v5`) and only `73 / 190` (`38.42%`) `real_public_*` items (`42` tweets + `21` `IndicSentiment` + `8` Flipkart + `2` Banking77). Worse, all `21` `real_public_ai4bharat_indicsentiment_hi` test rows share the single category `product_complaint`.
  2. `data/v5/natural/test_future_time.jsonl` (`N=197`) comes 100% from CFPB and covers only `5` of `14` categories (`billing=129, fraud_report=52, account_access=9, payment_failure=4, account_closure=3`).
  3. `TWEET_INTENT_RULES` and `map_cfpb_record` (`nexus/v5_source_mappings.py`) use deterministic regex/issue rules to assign labels (`deterministic_mapped_source_rubric_v5`), meaning lexical classifiers may learn rule-mapping signatures rather than independent human annotations.
- **Root cause:** Lack of large permissive real-world 14-class Hindi/Hinglish enterprise support corpora and absence of multi-source future-dated corpora.
- **Recommended fix:** Explicitly disclose and evaluate `real_public_*` vs `curated_multilingual_stress_v5` slices separately, mark deterministic mapping bias clearly, and avoid claiming general 14-class real-world Hindi/Hinglish or 14-class future-time validation from V5 alone.
- **Verification method:** Slice reporting in `nexus/statistical_validation.py` and `docs/DATASET_GOVERNANCE.md`.

### Finding CLM-04 — Human Eval V1 (`N=184`) Documentation Inconsistency & Non-Blind Origin
- **Severity:** Medium
- **File path:** `data/human_eval/README.md` (line 26 vs line 8), `data/human_eval/annotation_template.jsonl`
- **Evidence:** `data/human_eval/README.md` states `184` adjudicated records in Section 1 and `164` in Section 2. Inspection of `annotation_template.jsonl` shows identical batch timestamps (`2026-11-21T10:00:00Z` / `2026-11-22T09:00:00Z` / `11:30:00Z`) and generic `"Secondary independent review."` notes, and the split was exposed during `rules.py` hardening (`87.50%` heuristic accuracy).
- **Root cause:** Early development-exposed evaluation artifact inconsistently documented.
- **Recommended fix:** Fix the `164` -> `184` typo and explicitly quarantine Human Eval V1 as `DEVELOPMENT_EXPOSED_NON_BLIND` everywhere.
- **Verification method:** Text inspection & `check_documentation_consistency.py`.

---

## 7. Research Limitations

1. **All Modern Indic/Multilingual Neural Models Remain Unrun (`NOT_RUN`):** `xlm-roberta-base`, `google/muril-base-cased`, `ai4bharat/IndicBERTv2-MLM-only`, and `l3cube-pune/hing-roberta` (though cached locally in `~/.cache/huggingface/hub/`) have **zero** completed V5 training/evaluation artifacts, and `ScriptAwareDualStreamClassifier` has **zero** trained runs, ablations, or 5-seed statistical tests.
2. **Pre-Registered Protocol Gaps (`docs/research/RESEARCH_PROTOCOL.md`):** No genuine peer-reviewed literature synthesis document (`docs/RESEARCH_GAP_AND_NOVELTY.md`) exists yet distinguishing `ScriptAwareDualStreamClassifier` from prior Hinglish/code-mixed fusion literature (e.g., CoMix, HingRoBERTa, MuRIL, IndicBERTv2).
3. **Underpowered V3/V4 Splits & Multilingual V5 Power Deficit:** V3 (`N=150`) and V4 (`N=144`) have only `~20.5%` McNemar power for `+3 pp` (`v5_statistical_power_analysis.json`). Even V5 `multilingual/test.jsonl` (`N=190`, `93` Hindi / `77` Hinglish) leaves wide Wilson CIs (`±7.3 pp` to `±8.0 pp`), falling short of `>=200` natural rows per Indic language.
4. **Compute & Laptop Stability Constraint:** Local host (16 GB RAM, i5 12th gen, Windows, unexpected shutdown history) cannot safely run multi-epoch, multi-seed transformer sweeps or DAPT MLM locally. All transformer experiments must be packaged for remote GPU execution.
5. **Heuristic Overfitting Exposed on V5:** `Production Heuristic V3.1` scored `94.67%` on dev-exposed `v3/test` and `77.08%` on `v4/test`, but drops to `40.10%` Category Macro-F1 on real-world `v5_natural_test` (`classical_baselines.json`), demonstrating that regex rules do not generalize to diverse real consumer phrasing (`Calibrated Linear SVM`: `83.32%` Macro-F1; `TF-IDF Word+Char LR`: `84.13%` Macro-F1).

---

## 8. Security Issues

### Finding SEC-01 — Unauthenticated Static Exposure of Entire `experiments/artifacts/` Directory
- **Severity:** High
- **File path:** `api/main.py` (lines 303–305)
- **Evidence:** `app.mount("/artifacts", StaticFiles(directory=str(artifacts_mount_dir)), name="artifacts")` serves the entire `experiments/artifacts/` directory over HTTP without authentication, exposing training checkpoints, intermediate logs, security audit reports, and internal experiment outputs.
- **Root cause:** Convenience mount added during early dashboard/demo work.
- **Recommended fix:** Remove the blanket `/artifacts` static mount or protect/restrict it exclusively to an explicit safe allowlist or admin Bearer auth.
- **Verification method:** `TestClient` verifying unauthenticated `GET /artifacts/security_audit_report.json` returns `401`/`404`.

### Finding SEC-02 — Unauthenticated Legacy `POST /human-eval` Endpoint Accepting Raw Unvalidated Dicts
- **Severity:** High
- **File path:** `api/main.py` (lines 774–785)
- **Evidence:** `@app.post("/human-eval")` accepts arbitrary `Dict[str, Any]` without `Depends(verify_admin_access)`, without Pydantic length/enum validation, and writes unsanitized `review_data["text"]` via `HumanEvaluator.record_review()`.
- **Root cause:** Legacy V1 review endpoint left unguarded after RBAC `/human-eval/v2` was added.
- **Recommended fix:** Require `Depends(verify_admin_access)`, apply strict Pydantic validation + PII redaction, and document deprecation in favor of `/human-eval/v2`.
- **Verification method:** `TestClient` asserting `401` on unauthenticated `POST /human-eval`.

### Finding SEC-03 — Permissive `ALLOWED_ORIGINS='*'` Default in Production Mode
- **Severity:** Medium
- **File path:** `src/utils/config.py` (lines 84–88, 164–187), `api/main.py` (lines 295–301)
- **Evidence:** `AppConfig.allowed_origins` defaults to `["*"]` when `ALLOWED_ORIGINS` is unset, and `AppConfig.validate()` does not flag or reject wildcard `*` in `production` mode (`scripts/deployment/run_security_audit.py` explicitly notes this as a residual risk).
- **Root cause:** Local dev convenience default leaked into production defaults.
- **Recommended fix:** In `production` mode, default `ALLOWED_ORIGINS` to empty/explicit localhost or require explicit `ALLOWED_ORIGINS` (or `NEXUS_ALLOW_WILDCARD_CORS=true` escape hatch if tested) and validate cleanly without breaking existing `AppConfig(env="production", admin_api_key=...)` unit tests unless `NEXUS_STRICT_PROD_CORS` or safe default origin is used. Specifically, changing the default when `env == "production"` and `ALLOWED_ORIGINS` is unset to `[]` (no cross-origin CORS wildcard by default in production!) preserves all existing tests while eliminating wildcard CORS exposure!
- **Verification method:** Unit test verifying `AppConfig(env="production", admin_api_key=...)` does not default to `["*"]`.

### Finding SEC-04 — Hardcoded Fallback Salt in `nexus/pilot_cli.py` & Split PII Redactor Coverage
- **Severity:** Medium
- **File path:** `nexus/pilot_cli.py` (lines 48–52), `src/pilot/privacy_redactor.py` (lines 18–72)
- **Evidence:** `pseudonymize_ticket_id()` falls back silently to `"nexus_local_dev_salt_do_not_reuse"` if `NEXUS_PSEUDONYM_SALT` is unset. Meanwhile `PrivacyRedactor.redact_sensitive_data()` in `src/pilot/privacy_redactor.py` does not redact Aadhaar, PAN, UPI VPA, OTP, URLs, or Bearer JWTs (only `nexus/pilot_cli.py` wraps it with `redact_pilot_text()`), so callers invoking `ShadowPipeline.ingest_ticket()` directly miss Indian financial/identity PII!
- **Root cause:** Extended PII regexes were placed only in `nexus/pilot_cli.py` instead of `src/pilot/privacy_redactor.py`.
- **Recommended fix:** Move Indian/financial PII patterns into `PrivacyRedactor` (while keeping backward-compatible return counts or dedicated `redact_extended()` used by `ShadowPipeline`), and fail closed in `ingest_and_anonymize()` / `pseudonymize_ticket_id()` when `ENVIRONMENT=production` and `NEXUS_PSEUDONYM_SALT` is unset.
- **Verification method:** Unit tests on `ShadowPipeline.ingest_ticket()` with Aadhaar/PAN/UPI/OTP/Bearer inputs and production missing-salt rejection.

### Finding SEC-05 — Unpinned Trivy Tag, Suppressed Medium Bandit/Audit Checks, and Unpinned Docker `requirements-runtime.txt`
- **Severity:** Medium
- **File path:** `.github/workflows/ci.yml` (lines 41, 52, 57, 116), `Dockerfile` (lines 6, 25), `docker-compose.yml` (lines 23–120)
- **Evidence:**
  - `ci.yml:116` uses `ghcr.io/aquasecurity/trivy:latest` (violating pinned scanner requirement).
  - `ci.yml:52` masks Bandit medium findings with `|| echo ...` without tracking accepted exceptions.
  - `ci.yml:57` masks `pip-audit --local` on Python 3.10 where `.venv` has 65 local advisories (`transformers 4.57.6`, `pillow`, `diskcache`, `filelock<4.2.1` per `FINAL_SECURITY_AND_REPRODUCIBILITY_REPORT.md`).
  - `Dockerfile:25` installs `-r requirements-runtime.txt` (`>=` ranges) instead of `-r requirements-lock.txt` (`==` exact pins).
  - `docker-compose.yml` omits `security_opt: ["no-new-privileges:true"]` and `cap_drop: ["ALL"]`.
- **Root cause:** Incremental CI/Docker hardening left unpinned scanner tag and unconstrained runtime install path.
- **Recommended fix:** Pin Trivy to an explicit release tag (e.g., `0.58.2` or verified stable version), verify `requirements-lock.txt` in `Dockerfile` (keeping `requirements-runtime.txt` for flexible compatibility checks), add `cap_drop: [ALL]` and `no-new-privileges:true` in `docker-compose.yml`, and document explicit severity policy + accepted dev-only exceptions in `docs/SECURITY_ACCEPTANCE_REPORT.md`.
- **Verification method:** `docker compose config -q`, YAML/Dockerfile validation, and `pip-audit` checks.

### Finding SEC-06 — `trust_remote_code: true` in Training Config and Legacy Trainer
- **Severity:** Medium
- **File path:** `configs/model/candidate_models.yaml` (line 94), `src/training/trainer.py` (lines 93, 113)
- **Evidence:** Sets `trust_remote_code: true` when loading HuggingFace models/tokenizers.
- **Root cause:** Legacy template default before Qwen2.5 native `transformers` support.
- **Recommended fix:** Set `trust_remote_code: false` across config and `NexusTrainer`.
- **Verification method:** Static scan (`grep`/`Select-String`) confirming zero `trust_remote_code=True` / `trust_remote_code: true`.

### Finding SEC-07 — `datetime.utcnow()` Deprecation & Naive Timestamps
- **Severity:** Low
- **File path:** `monitoring/telemetry.py` (line 70), `src/pilot/shadow_pipeline.py` (line 105), `src/pilot/evaluation_protocol.py` (lines 70, 107)
- **Evidence:** Uses deprecated `datetime.utcnow().isoformat()`.
- **Root cause:** Legacy Python 3.10 timestamp calls.
- **Recommended fix:** Replace with `datetime.now(timezone.utc).isoformat()`.
- **Verification method:** `ruff` / `pytest` telemetry and pilot tests.

---

## 9. Missing External Evidence

1. **Human Eval V2 Independent Scenarios & Annotations (`0 / 300`):** Requires external bilingual/multilingual authors, two blind annotators per scenario, and independent third-party adjudicators. Cannot be simulated.
2. **Real-World Partner Pilot (`0` organizations / `0` live tickets):** Requires a signed Data Processing Addendum (DPA) and authorized support-ticket exports from a real organization. Cannot be simulated.
3. **Remote GPU Neural Benchmarks & 5-Seed Statistical Proof (`NOT_RUN`):** Requires an authorized remote GPU environment (e.g., Kaggle/Colab/cloud GPU) to train & evaluate `XLM-RoBERTa`, `MuRIL`, `IndicBERTv2`, `HingRoBERTa`, `ScriptAwareDualStreamClassifier` fusions, ablations, DAPT MLM, and 5-seed comparisons without risking the local Windows laptop.

---

## 10. Prioritised Implementation Plan

| Priority | Milestone | Safe Concrete Actions | Target Verification |
|---:|---|---|---|
| **P0** | **Milestone A: Audit, Benchmark Consistency & Code Hygiene** | Fix `ruff` & `mypy` errors in `nexus/research_runner.py` & `nexus/statistical_postprocess.py`; extend `nexus/reports.py` & `nexus/validate.py` to synchronize `README.md`, `BASELINE_MODEL_COMPARISON.md`, `DATASET_V3_RESULTS.md`, `PRIORITY_MODEL_RESEARCH.md` and disclose `canon_v4_test_qwen_hybrid.json` overlap; correct `models/registry.json` & stale `FINAL_*` claims. | `ruff`, `mypy`, `python -m nexus generate-reports`, `python -m nexus validate-results`. |
| **P1** | **Milestone B: Dataset Governance & Validation Protocols** | Add `data/v5/` manifest/leakage validation to `nexus/validate.py`; strengthen `tests/test_dataset_v5.py` cross-split checks; report `real_public` vs `curated_stress` slices cleanly in `statistical_validation.py`; fix `nexus/v5_builder.py` stratification algorithm for future builds while keeping locked V5 artifacts intact or documenting exact `cal`/`val` caveats; create `docs/DATASET_GOVERNANCE.md`, `docs/EXPERIMENTAL_PROTOCOL.md`, `docs/INDEPENDENT_VALIDATION_PROTOCOL.md`, `docs/REAL_WORLD_PILOT_PROTOCOL.md`. | Targeted `pytest` (`test_dataset_v5.py`, `test_human_eval_v2.py`, `test_human_eval_v2_portal.py`, `test_statistical_validation.py`). |
| **P1** | **Milestone C: Security, CI & MLOps Hardening** | Remove/lock `/artifacts` static mount and authenticate `POST /human-eval` in `api/main.py`; fix `X-Request-ID` correlation; drop wildcard production CORS default; unify Indian PII redaction inside `PrivacyRedactor` and enforce non-default salt in production `pilot_cli.py`; remove `trust_remote_code: true`; fix `datetime.utcnow()`; pin Trivy in `.github/workflows/ci.yml`; harden `Dockerfile` (`requirements-lock.txt`) and `docker-compose.yml`; create `docs/SECURITY_ACCEPTANCE_REPORT.md` & `docs/REPRODUCIBILITY_REPORT.md`. | `bandit`, `scripts/deployment/run_security_audit.py`, targeted API/security/pilot `pytest` suites. |
| **P1** | **Milestone D: Related Work & Script-Aware Dual-Stream Research Architecture** | Conduct verifiable peer-reviewed literature search (`search_web` with DOIs/venues); write `docs/RESEARCH_GAP_AND_NOVELTY.md`; upgrade `src/models/multilingual_dual_stream.py` (fix Devanagari UTF-8 truncation via Unicode character+script stream + gated/residual/attention fusion + safety-risk auxiliary head); upgrade `nexus/research_runner.py` (modular `--stage` CLI, Devanagari fallback toggle evaluation, `cal`-calibrated SVM, remote GPU launcher & config); add targeted unit tests. | Targeted `pytest` (`test_multilingual_dual_stream.py`, `test_research_runner_smoke.py`), `ruff`, `mypy`. |
| **P2** | **Milestone E/F: Remote GPU Execution & External Validation (Gated)** | Prepare reproducible remote GPU notebook/script & experiment status ledger (`NOT_RUN` for unexecuted encoders/ablations/5-seed runs); keep Human Eval V2 and Pilot honestly `PENDING` until external compute/participants/data are supplied. | Remote execution instructions & explicit `NOT_RUN` / `PENDING` machine-readable registry. |
| **P2** | **Milestone G: Final Recruiter & Evidence Scorecard** | Update `README.md` for 5-minute recruiter clarity; write `docs/FINAL_RECRUITER_AUDIT.md` with honest evidence-tagged Section 15 scorecard; withhold `docs/RESEARCH_PAPER.md` until experimental & external validation evidence is completed. | Final targeted safe checks + `python -m nexus validate-results`. |
