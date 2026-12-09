# NEXUS-SLM — Final 10/10 Independent Gap Analysis

> **Audit Date:** `2026-12-09`  
> **Base Branch Audited:** `origin/main` (`ebf4a0b`, PR `#34`) + local `0837cc0` cherry-picked onto `feat/nexus-slm-final-evidence-closure` (`775d200`)  
> **Audit Standard:** Every claim is assigned one of `{VERIFIED_BY_TEST, VERIFIED_BY_ARTIFACT, VERIFIED_BY_CI, INDEPENDENTLY_REPRODUCED, PENDING_EXTERNAL_DEPENDENCY, NOT_RUN, BLOCKED}`. Bare `VERIFIED` is never used without naming the exact command, artifact, or CI run inspected.

---

## 1. Verified Existing Capabilities & Results

| Capability / Claim | Evidence / Source Artifact | Exact Verification Executed | Status |
|---|---|---|---|
| **Core Non-Neural Test, Lint & Type Suite** | `pytest` (`298 passed, 1 skipped [Redis local], 27 deselected`), `ruff`, `mypy` (`24` files), `bandit -lll` (`0` High) | Executed directly in `.venv` (`Python 3.10.11`) on `2026-12-09` | `VERIFIED_BY_TEST` |
| **Remote Linux CI & CodeQL** | GitHub Actions Run `#121` (`48238510070`, `main`), Run `#122` (`48238668693`), CodeQL `#92` (`48238510059`), `#93` (`48238668827`) | Inspected via GitHub REST API `actions/runs` on `2026-12-09` (all `completed / success`) | `VERIFIED_BY_CI` |
| **Dashboard Lint, Typecheck & Unit Tests** | `dashboard/` (`eslint .` 0 errors, `tsc --noEmit` 0 errors, `node --test tests/dashboard.test.tsx` `6/6` passed) | Executed directly in `dashboard/` on `2026-12-09` | `VERIFIED_BY_TEST` |
| **Dataset V5 Leakage & Provenance Audit** | `data/v5/dataset_v5_manifest.json` (`4,144` unique: `3,363` natural + `577` ML + `204` challenge; `3,617` real public + `527` curated; `0` cross-split/org/temporal leaks) | Executed `python -m nexus audit-data` & `python -m nexus validate-results` on `2026-12-09` | `VERIFIED_BY_TEST` |
| **Stage 1 Tokenizer Study (`7/7` models)** | `experiments/artifacts/research_v5/tokenizer_study.json` (Kaggle `v6`; `MuRIL` restored to `197,285` tokens vs broken `5` in `transformers 5.20.2`; `Qwen2.5` Devanagari `4.510` fertility) | Verified JSON artifact + `versions/v6/kaggle_execution.log` + `artifact_checksums.json` | `VERIFIED_BY_ARTIFACT` |
| **Stages 2–3 Model Ladder (`18/18` systems, `seed=42`)** | `classical_baselines.json`, `model_ladder_neural.json` (`12` `.pt` checkpoints in `versions/v8/`), `qwen_hybrid_v5.json` (`hing_roberta_cls` Nat `0.8680` F1 / Unseen-Org `0.8397`; `dual_stream_gated_indicbert_v2` ML `0.7386` / Crit Rec `87.50%`; `tfidf_word_char_lr` `0.8413` Nat F1 at `9.13 ms` CPU P95) | Verified JSON predictions, `statistical_validation_report.json` (`LADDER_CHECK`), & `v8` execution log | `VERIFIED_BY_ARTIFACT` |
| **Stage 4 Controlled Ablation Matrix (`25` checkpoints)** | `ablations_and_curves.json` (Kaggle `v9`: `fusion`, `component`, `adaptation`, `risk_head`, `seq_len`, `learning_curve` `10%–100%`) | Verified JSON artifact + `versions/v9/kaggle_execution.log` | `VERIFIED_BY_ARTIFACT` |
| **Stage 5 Partial Multi-Seed (`3/5` seeds `[42, 1337, 2026]`)** | `multiseed_runs.json` (`6` finalists x `[42, 1337, 2026]`), `statistical_validation_report.json` (`hing_roberta_cls` `0.8635 ± 0.0043`, `muril_cls` `0.8407 ± 0.0086`, `dual_stream_gated_muril` `0.8345 ± 0.0117`) | Verified `seed=42` hashes match `v8` (`ALL_MODEL_S42_MATCH: True`) and `1337`/`2026` match `v11` logs | `VERIFIED_BY_ARTIFACT` |
| **Baseline Red-Team & Security Audit** | `safety_red_team_report_v5.json` (`14/14` adversarial, `6/6` negative controls, `0` PII leaks) & `security_audit_report.json` (`0` secret leaks) | Executed `run_adversarial_red_team_v5.py` & `run_security_audit.py` on `2026-12-09` | `VERIFIED_BY_TEST` |
| **Dependency Sync & Manifest Checksums** | `scripts/ci/check_dependency_sync.py` (`18` runtime specs synced), `models/artifact_manifest.json` | Executed `check_dependency_sync.py` & `validate-results` on `2026-12-09` | `VERIFIED_BY_TEST` |

---

## 2. Incomplete Experiments & External Dependencies

| Item | Current Verified State | Blocking / Root Cause | Status |
|---|---|---|---|
| **Multi-Seed GPU Batch 2 (`seeds [7, 99]`)** | Only `[42, 1337, 2026]` completed (`3/5`). Kaggle `ApiGetAcceleratorQuotaStatisticsRequest` queried on `2026-12-09T06:36Z` reports `gpuQuota.timeUsed = 22737.179s` / `totalTimeAllowed = 21600s`, `isPayToScaleEnabled = false`, `quotaRefreshTime = 2026-12-12T00:00:00.000Z`. Remaining free GPU quota = **`0.0s`**. | Kaggle weekly free T4 quota exhausted until `2026-12-12T00:00:00.000Z`; paid compute disallowed. Also Chrome DevTools port (`DevToolsActivePort`) was unavailable for browser session. | `BLOCKED` / `NOT_RUN` |
| **Full 5-Seed Statistical Report** | `statistical_validation_report.json` covers `N=3` seeds only; `5`-seed confidence intervals and variance across `[42, 1337, 2026, 7, 99]` cannot be finalized yet. | Depends on Kaggle seeds `[7, 99]` after quota refresh. | `BLOCKED` |
| **Human Evaluation V2 (`0 / 300` sealed scenarios)** | `human_eval_v2_validation_status.json`: `status = "PENDING"`, `authored_scenarios = 0`, `paired_blind_annotations = 0`, `consent_and_privacy_checklist.json = "PENDING_LEGAL_AND_DPA_SIGNOFF"`. | Requires real external bilingual authors, blind annotators, adjudicator, and signed consent. | `PENDING_EXTERNAL_DEPENDENCY` |
| **Real-World Shadow Pilot (`0` live tickets)** | `pilot_metrics.json`: `production_tickets_ingested = 0`, `observation_days_elapsed = 0`, `canary_rollout_permitted = false`, blockers `BLK-01..03` active. | Requires signed CRM DPA, provisioned production cluster/Redis, and assigned triage reviewers. | `PENDING_EXTERNAL_DEPENDENCY` |

---

## 3. Unresolved Engineering, Serving & Security Defects Found in Audit

1. **Non-Atomic Model Lifecycle & Concurrency Race in `api/main.py` (`P0`):**
   - `ACTIVE_VERSION` and `inference_engine` are separate mutable globals (`api/main.py:53-54`, `374-444`, `611-622`). During concurrent `POST /predict` and `POST /model/rollback`, an in-flight request can run inference against the old `inference_engine` (`await asyncio.to_thread(...)`) and then read the new `ACTIVE_VERSION` at response construction (`line 444`), breaking version-isolation invariants.
   - `load_model_instance(target_version)` executes synchronous blocking I/O inside `async def rollback_model` without an atomic swap lock or rollback-on-failure helper, and `api/main.py:234` omits `trust_remote_code=False` in `AutoTokenizer.from_pretrained(tok_target)`.
   - Neither `api/main.py` nor an integration test exercises real neural PyTorch/transformer inference serving through `/predict`, concurrent `/model/rollback`, invalid/corrupt checkpoint failure, or NaN/Inf model outputs.

2. **`NaN` / Non-Finite Confidence Bypass in `HumanEscalationPolicy` (`P0` Security/Safety Defect):**
   - `src/inference/policy.py:287-290` checks `if raw_confidence is None` and `if raw_confidence < cls.CONFIDENCE_THRESHOLD`. Because `float("nan") < 0.85` evaluates to `False` in Python, a `NaN` (or `Inf` / out-of-range) confidence value **bypasses conservative escalation** and triggers JSON serialization errors (`500`) instead of failing closed (`requires_human=True`).

3. **Unbounded Memory & Log Growth (`P1`):**
   - `SlidingWindowRateLimiter.history` (`api/middleware.py:82`) uses `defaultdict(deque)` without evicting stale/empty `client_id` entries, allowing memory growth under rotating client IPs.
   - `TelemetryLogger` (`monitoring/telemetry.py:92-112`) appends to `monitoring/telemetry.jsonl` without rotation/bounding and re-reads the entire JSONL file on every `/metrics` and `/monitoring/drift` call.
   - `scripts/evaluation/run_adversarial_red_team_v5.py` imports `api.main` without setting `NEXUS_TELEMETRY_LOG_FILE` to a temp file, dirtying tracked `monitoring/telemetry.jsonl` whenever run locally.

4. **Kaggle Seed-Subset Retrieval Overwrite Bug (`P0` Research Pipeline Defect):**
   - `scripts/training/submit_kaggle_research_v5.py:162-173` (`_compact_resume_json_bytes`) strips `"predictions"` from existing runs in `multiseed_runs.json` before remote push, and `retrieve_v5_outputs` (`line 630`) blindly overwrites local `multiseed_runs.json` with the remote output — which would wipe out stored per-sample predictions for seeds `[42, 1337, 2026]` when running `--seed-subset 7,99`.
   - `run_remote_research_v5.py` `validate_research_outputs` fails if `--seed-subset` is validated without merging prior local seeds first.

5. **Dual-Stream Edge-Case & Audit Findings (`P1`):**
   - `CharMorphologyEncoder.forward` (`src/models/multilingual_dual_stream.py:235, 241`): when `byte_mask` or `char_mask` is all zero (empty text), `(h - (1.0 - m_exp) * 1e4).max(dim=-1)` injects `-10000.0` into `LayerNorm`/`Linear` instead of `0.0`.
   - `_pool_contextual` (`line 343`) uses attention-masked **mean pooling** even on single-stream baselines named `*_cls`; this architectural detail is undocumented in research reports.
   - With `fusion_type == "gated"`, disabled branches (`encoder_char`, `encoder_script`) still receive nonzero softmax mass in `gate_net`.
   - `tests/test_multilingual_dual_stream.py` lacks gradient-flow verification across all 4 fusions + 7 ablations, padding/masking invariance, determinism, serialization roundtrip, and mixed-precision stability tests.

6. **Missing Engineering & Research Deliverables (`P1`):**
   - **No Reproduction CLI Entry Point:** `python -m nexus reproduce` and `docs/INDEPENDENT_REPRODUCTION_GUIDE.md` do not exist.
   - **No Load Testing & Failure Injection Suite / Report:** `docs/NEURAL_SERVING_AND_LOAD_TEST_REPORT.md` and raw load-test benchmark artifacts do not exist.
   - **No Dedicated Research Contribution & Ablation Report:** `docs/RESEARCH_CONTRIBUTION_AND_ABLATION_FINAL_REPORT.md` does not exist.
   - **No Threat Model Matrix & Limited Adversarial Scope:** Only 14 static red-team probes exist (`run_adversarial_red_team_v5.py`); Cyrillic/homoglyph obfuscation (`а`/`е`/`о`/`р`/`с` mixed with Latin), combining-diacritic attacks on Latin tokens, malformed outputs, and property-based randomized probes are untested.
   - **No Dedicated `docs/FINAL_10_OF_10_EVIDENCE_AUDIT.md`** with an auditable claim ledger and non-inflated 100-point rubric.

7. **Stale & Contradictory Documentation (`P1`):**
   - Multiple docs (`FINAL_RECRUITER_READINESS_REPORT.md`, `FINAL_10_OF_10_TRANSFORMATION_REPORT.md`, `RESEARCH_COMPLETION_REPORT.md`, `RESEARCH_STATISTICAL_VALIDATION_REPORT.md`, `FINAL_FLAGSHIP_AUDIT_V5.md`, `FINAL_RECRUITER_AUDIT.md`, `FINAL_10_OF_10_BASELINE_AUDIT.md`) still report pre-PR#34 state (`70.0/100`, `QUEUED` v4 Kaggle kernels, `9` models, `294` tests).
   - `README.md` Mermaid diagram (`lines 18-20`) lists pre-PR#34 local CPU latencies (`7.79–10.10 ms`, `90–522 ms`, `1.30 ms`) inconsistent with Kaggle V5 ladder latencies (`9.13–14.68 ms`, `57.93–198.90 ms`, `2.27 ms`).
   - `docs/RESULTS.md` header (`lines 1-99`) still presents November V2 as current before the V5 `SYNC:RESULTS_SUMMARY` block; `docs/README.md` omits all V5 research/Kaggle/governance reports; `experiments/artifacts/pilot_metrics.json` still cites Oct CI Run `37972082549`.
   - `README.md` and `DATASET_V5_DATA_CARD.md` need explicit prominence for `CC-BY-NC-SA-4.0` non-commercial restrictions on `mo-customer-support-tweets-945k`.

---

## 4. Research Limitations (Documented Honestly)

1. **Negative / Null Result for MuRIL Dual-Stream Overall:** Across 3 seeds (`[42, 1337, 2026]`), `dual_stream_gated_muril` (`0.8345 ± 0.0117` Nat F1, `0.7187 ± 0.0284` ML F1) does not significantly outperform single-stream `muril_cls` (`0.8407 ± 0.0086`, $p = 0.871$ nat, $p = 1.0$ ml) and trails single-stream `hing_roberta_cls` (`0.8635 ± 0.0043` Nat F1, `0.8067 ± 0.0324` Unseen-Org F1).
2. **Classical CPU Pareto Dominance:** `tfidf_word_char_lr` (`0.8413` Nat F1, `9.13 ms` P95) and `calibrated_linear_svm` (`0.8332` Nat F1, `14.68 ms` P95) are ~`12.5x–19.4x` faster on CPU than transformer models (`113.9–198.9 ms`), making them superior for latency-constrained English routing.
3. **Dataset V5 Constraints:** `v5_natural` (`N=3,363`) is English-only; `v5_multilingual/test.jsonl` (`N=190`) has `61.6%` (`117`) curated stress rows vs `38.4%` (`73`) genuine public rows; `natural/cal.jsonl` and `multilingual/cal.jsonl` have `<5`-row tail classes; `v5_future_time` (`N=197`) spans only 5 of 14 classes.
4. **Incomplete External Evidence:** Seeds `[7, 99]` (2/5 seeds), Human Eval V2 (`0/300`), and Shadow Pilot (`0` tickets) remain unexecuted due to external quota/consent/infra dependencies.

---

## 5. Prioritized Remediation Plan (Executing Now)

| Priority | Workstream | Concrete Actions | Target Files |
|---|---|---|---|
| **P0** | **Neural Serving & Lifecycle Integrity** | Introduce atomic `ModelRuntimeState` + swap lock, add `trust_remote_code=False` everywhere, NaN/Inf fail-closed handling in `HumanEscalationPolicy` + `InferenceEngine`, support classifier & causal neural serving + lifecycle/concurrency/rollback/timeout tests + opt-in pinned pretrained HF test. | `api/main.py`, `src/inference/policy.py`, `src/inference/engine.py`, `tests/test_neural_inference_and_lifecycle.py` |
| **P0** | **Kaggle Batch-2 Safe Resumption** | Fix `_compact_resume_json_bytes` & `retrieve_v5_outputs` to merge `(model_key, seed)` without overwriting `[42, 1337, 2026]` predictions; add regression tests; prepare exact `[7, 99]` command ready for `2026-12-12T00:00:00Z`. | `scripts/training/submit_kaggle_research_v5.py`, `tests/test_research_runner_smoke.py` |
| **P0** | **Reproducibility CLI & Clean-Env Execution** | Implement `python -m nexus reproduce --suite v5 --model ... [--seed 42]` capturing env/lockfile/HF revisions/dataset hashes/predictions/checksums; run lightweight V5 benchmarks locally and compare against canonical artifacts; write `docs/INDEPENDENT_REPRODUCTION_GUIDE.md`. | `nexus/reproduce.py`, `nexus/cli.py`, `docs/INDEPENDENT_REPRODUCTION_GUIDE.md`, `tests/test_reproduce_cli.py` |
| **P1** | **Dual-Stream Audit, Empty-Mask Fix & Research Report** | Fix `-1e4` empty-mask pooling edge case in `CharMorphologyEncoder`, add comprehensive gradient/masking/determinism/serialization tests, and author `docs/RESEARCH_CONTRIBUTION_AND_ABLATION_FINAL_REPORT.md` from verified `v8`/`v9`/`v11` artifacts. | `src/models/multilingual_dual_stream.py`, `tests/test_multilingual_dual_stream.py`, `docs/RESEARCH_CONTRIBUTION_AND_ABLATION_FINAL_REPORT.md` |
| **P1** | **Bounded Memory/Logs, Load Testing & Failure Injection** | Bound `SlidingWindowRateLimiter.history` & `TelemetryLogger` rotation/windowing, isolate red-team telemetry path, build executable load + failure-injection suite + `docs/NEURAL_SERVING_AND_LOAD_TEST_REPORT.md`. | `api/middleware.py`, `monitoring/telemetry.py`, `scripts/evaluation/run_load_and_failure_suite.py`, `docs/NEURAL_SERVING_AND_LOAD_TEST_REPORT.md` |
| **P1** | **Adversarial Security & Threat Model** | Normalize Cyrillic homoglyphs & Latin-attached combining diacritics safely (preserving Devanagari matras), fail-closed NaN/Inf/missing confidence, expand adversarial & randomized probes beyond 14, and write threat model. | `src/utils/security.py`, `scripts/evaluation/run_adversarial_red_team_v5.py`, `tests/test_safety_adversarial_comprehensive.py`, `docs/SECURITY_FINAL_ACCEPTANCE_REPORT.md` |
| **P1** | **Dataset Governance, Human Eval V2 & Pilot Polish** | Add explicit V5 licensing/permissible-use audit & verification check, verify Human Eval V2 recruitment kit & synthetic portal tests, verify Shadow Pilot runbooks & `pilot_metrics.json` consistency. | `docs/DATASET_GOVERNANCE.md`, `docs/DATASET_V5_DATA_CARD.md`, `experiments/artifacts/pilot_metrics.json` |
| **P1** | **Documentation Reconciliation & Final Scorecard** | Mark stale PR#32/PR#33 reports as `[HISTORICAL / SUPERSEDED]`, update `README.md`, `docs/README.md`, `docs/RESULTS.md`, and write `docs/FINAL_10_OF_10_EVIDENCE_AUDIT.md` with honest evidence-earned scorecard. | `README.md`, `docs/README.md`, `docs/RESULTS.md`, `docs/FINAL_10_OF_10_EVIDENCE_AUDIT.md`, stale `docs/*` |
