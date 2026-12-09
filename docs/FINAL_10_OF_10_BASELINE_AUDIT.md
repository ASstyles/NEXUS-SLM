# NEXUS-SLM — Final 10/10 Transformation Baseline Re-Audit

> **[HISTORICAL / SUPERSEDED — PR #33 SNAPSHOT]** Preserved for baseline comparison against `origin/main` (`4999573d`) prior to Kaggle GPU Stages 1–4 + 3/5 multi-seed completion and final closure hardening. For authoritative current evidence, see [`FINAL_10_OF_10_EVIDENCE_AUDIT.md`](FINAL_10_OF_10_EVIDENCE_AUDIT.md).

> **Audited `main` Commit:** `4999573d60404cab71d10fc06610dbd7f6963abe` (`Merge pull request #32 from ASstyles/feat/nexus-slm-10-of-10-transformation`)  
> **Working Branch Created:** `feat/nexus-slm-evidence-closure-10-of-10` (branched directly from `main` at `4999573d`)  
> **Audit Date:** `2026-12-07`  
> **Evidence Standard:** Zero unearned points for planned work, zero fabricated annotations or pilot traffic, and direct re-verification of every repository artifact, test suite, CI run, and external Kaggle GPU kernel.

---

## 1. Re-Verification of Prior Reference Points

| Reference Point | Prior Claim / Baseline | Verified State on `2026-12-07` | Evidence Status |
|---|---|---|---|
| **Latest `main` commit** | `4999573d60404cab71d10fc06610dbd7f6963abe` | Confirmed exact HEAD of `origin/main` (local `main` fast-forwarded from stale `3caab0b` to `4999573d`). Open PRs: `0`. | `VERIFIED_BY_ARTIFACT` |
| **Latest CI on `main`** | Run `#112`, successful | Confirmed GitHub Run ID `47553344052` (Run `#112`, `NEXUS-SLM CI/CD & Quality Pipeline`) passed all 10 jobs; Run `#82` (`47553343908`, `CodeQL`) passed Python & JS/TS. | `VERIFIED_BY_CI` |
| **Prior audit scores** | `76.5/100` (`FINAL_RECRUITER_AUDIT.md`) | Confirmed `76.5/100` in `FINAL_RECRUITER_AUDIT.md` (earlier sprint rubric) and `83.5/100` in `FINAL_FLAGSHIP_AUDIT_V5.md` (PR `#32`, 8-dimension rubric). Re-scored below on strict 11-domain 100-point rubric: **`61.0 / 100`**. | `VERIFIED_BY_ARTIFACT` |
| **Dataset V5** | `4,144` unique examples; `natural/test` = `750` | Verified directly on disk: `4,144` total (`3,363` natural + `577` multilingual + `204` challenge; `natural/test.jsonl = 750`, `real_public_* = 3,617`, `curated_* = 527`), `0` cross-split duplicates or org/temporal leakage. | `VERIFIED_BY_TEST` |
| **Human Eval V2** | `0 / 300` | Verified `experiments/artifacts/human_eval_v2_validation_status.json`: `status = "PENDING"`, `authored_scenarios = 0`, `paired_blind_annotations = 0`, `sealed_final_eval_ready = 0`. | `PENDING_EXTERNAL_DEPENDENCY` |
| **Real-World Shadow Pilot** | `0` production tickets | Verified `experiments/artifacts/pilot_metrics.json`: `production_tickets_ingested = 0`, `observation_days_elapsed = 0`, `canary_rollout_permitted = false`, blockers `BLK-01..03` active. | `PENDING_EXTERNAL_DEPENDENCY` |
| **Remote GPU Model Ladder** | Previously marked `NOT_RUN` (Kaggle `QUEUED`) | On `main` (`4999573d`), only `3/11+` local CPU single-seed (`seed=42`) checkpoints (`char_cnn_script_only`, `distil_mbert_cls`, `mbert_cls`) exist. Inspection of Kaggle kernels `aviralsangal12/nexus-slm-research-v5-remote-gpu` and `aviralsangal12/nexus-slm-v5-gpu-p100` shows **both finished with `KernelWorkerStatus.ERROR`** after crashing at Stage 4 (`learning_curve` `10%`), leaving Stage 5 (`multiseed_runs.json`) and `statistical_validation_report.json` unexecuted. | `NOT_RUN` / `BLOCKED` (bug root-caused) |

---

## 2. Verified Current Strengths (Direct Tool & Source Inspection)

1. **Core Automated Verification (`VERIFIED_BY_TEST`):**
   - `pytest -m "not neural and not onnx and not llamacpp" -q`: **`288 passed, 1 skipped`** (local Windows skips live Redis daemon integration test; live Redis passes in Ubuntu CI), `27 deselected`.
   - `ruff check`: `0` errors across `src`, `api`, `nexus`, `tests`, `scripts/ci`, `scripts/training/run_remote_research_v5.py`.
   - `mypy` (24 core files): `0` errors.
   - `bandit -lll`: `0` High-severity findings.
   - `python -m nexus validate-results`: `PASS` across all canonical JSONs, SHA-256 locks (`V2–V5`), `archive_v1`, and 7 auto-synced docs.
   - `scripts/ci/check_dependency_sync.py`: `PASS` (`18` runtime specs synchronized with `pyproject.toml`).
   - `scripts/deployment/run_security_audit.py`: `PASS` (`0` leaked secrets; fail-closed production `ADMIN_API_KEY` & CORS guards verified).
   - Dashboard (`dashboard/`): `eslint .` (`0` warnings/errors), `tsc --noEmit` (`0` errors), `npm test` (`6/6` passed).
2. **Dataset V5 Governance & Provenance Integrity (`VERIFIED_BY_TEST`, `VERIFIED_BY_ARTIFACT`):**
   - Clean provenance segregation between 100% public English corpora (`natural/`, `N=3,363`), mixed public/curated multilingual (`multilingual/`, `N=577`; `test.jsonl` explicitly separates `73` `real_public_*` vs `117` `curated_multilingual_stress_v5`), and isolated safety challenge (`challenge/`, `N=204`).
   - Verified zero normalized/group overlap and temporal cutoff (`>= 2023-07-01`, `N=197` in `test_future_time.jsonl`).
3. **Production Architecture & Safety Policy Separation (`VERIFIED_BY_TEST`):**
   - `HumanEscalationPolicy` (`src/inference/policy.py`) operates independently of neural confidence, handles NFKC + `Cf` invisible-character stripping (`normalize_for_safety_scan`), enforces Devanagari word boundaries (`_WB_L`/`_WB_R`), and cleanly separates `safety_risk_tier` (`assess_safety_risk`) from operational `priority`.
   - `api/main.py` enforces `64 KB` body caps, `4000`-char validation, constant-time Bearer admin auth, trusted-proxy `X-Forwarded-For` resolution, Redis Lua sliding-window rate limiting with cooldown recovery, and `strict_neural_mode`.

---

## 3. Verified Outstanding Defects (Root-Caused From Code & Logs)

### Critical Research & Remote GPU Blockers (`P0`)
1. **Stage 4 Learning-Curve Crash in `nexus/research_runner.py` (`L312–L318`, `L1346–L1355`):**
   - Both Kaggle GPU kernels (`nexus-slm-research-v5-remote-gpu` and `nexus-slm-v5-gpu-p100`) aborted at `frac = 0.10` (~190 training samples) with:
     `ValueError: Requesting 3-fold cross-validation but provided less than 3 examples for at least one class.`
     from `CalibratedClassifierCV(LinearSVC(...), cv=3)`.
   - Because Stage 4 crashed at the 10% learning curve, Stage 5 (`multiseed_runs.json` over `[42, 1337, 2026, 7, 99]`) and `statistical_postprocess.py` (`statistical_validation_report.json`) never executed.
2. **Emulated `bf16` Instability on Tesla T4 (`sm_75`) Collapsing `muril_cls` (`nexus/research_runner.py:664`):**
   - Kaggle log line 20 shows `GPU: Tesla T4 | BF16 supported: True` because PyTorch `2.11.0+cu130` returns `True` for emulated `bf16` even though Turing `sm_75` lacks native BF16 hardware units.
   - Running without `GradScaler` in emulated `bf16` caused `muril_cls` (`google/muril-base-cased`) to collapse to `val_f1 = 0.0645` (`v5_natural_test` Macro-F1 `0.0184`, `risk_roc_auc = 0.5000`) and degraded `dual_stream_gated_muril` (`val_f1 = 0.4180`).
3. **Omitted Dual-Stream on Top Multilingual Backbone (`hing_roberta`) (`nexus/research_runner.py:1235–1242`):**
   - `hing_roberta_cls` scored the highest `v5_multilingual_test` Macro-F1 (`0.7454`; `real_public_only = 0.6859`, `curated_stress = 0.7449`) in the partial Kaggle logs, yet `max_dual_backbones=3` + fixed list order `("xlmr", "muril", "indicbert_v2", "hing_roberta", ...)` skipped `dual_stream_gated_hing_roberta`.
4. **Missing Component Ablations (`char_only` and `script_only`) (`src/models/multilingual_dual_stream.py`, `nexus/research_runner.py`):**
   - `ablation_mode` supports `full`, `encoder_only`, `encoder_char`, `encoder_script`, and `char_script_only` (combined), but lacks isolated **`char_only`** (morphology stream without script features) and **`script_only`** (16 script-linguistic features without char CNN or contextual encoder) required by the full ablation matrix.
   - Also in partial Kaggle ablations on `indicbert_v2`, `fusion = concat` achieved higher `val_combined_score` (`0.7758`) than `fusion = gated` (`0.7323`), while `encoder_script` scored `0.7459` on `real_public_only` vs `full` (`0.6572`) — proving why multi-seed (`N=5`) statistical comparison of `concat` vs `gated` vs `encoder_only` vs `calibrated_linear_svm` is essential rather than assuming `gated` is superior.

### Dataset & Statistical Gaps (`P1`)
5. **V5 Calibration Split Tail Sparsity (`VERIFIED_BY_ARTIFACT`):**
   - `data/v5/natural/cal.jsonl` (`account_closure=1`, `order_cancel=2`, `subscription=3`) and `data/v5/multilingual/cal.jsonl` (`fraud_report=1`, `account_access=1`, `order_cancel=1`) contain `<5` samples for rare labels; temperature scaling fits globally on `cal` log-likelihood and cannot reliably calibrate per-class tail thresholds.
6. **Curated vs. Public Multilingual Ratio (`VERIFIED_BY_ARTIFACT`):**
   - `data/v5/multilingual/test.jsonl` (`N=190`) consists of `73` (`38.4%`) genuine public records and `117` (`61.6%`) curated cross-script stress items; all tables must keep these disaggregated.

### Human Eval V2 & Shadow Pilot Defects (`P1`)
7. **Safety Risk Tier Vocabulary Drift Across Docs vs. Code (`VERIFIED_BY_ARTIFACT`):**
   - `nexus/human_eval_portal.py` & `src/inference/policy.py` enforce `{"none", "tier_1_account_fraud", "tier_2_privacy_legal", "tier_3_physical_outage", "tier_4_adversarial_injection", "tier_5_ambiguity_sparsity"}`.
   - `docs/human_eval/REVIEWER_INSTRUCTIONS.md` specifies `{"critical_safety_risk", "high_safety_risk", "legal_compliance_risk", "security_adversarial_risk", "none"}`, while `docs/INDEPENDENT_VALIDATION_PROTOCOL.md` lists `{"none", "low", "medium", "high", "critical_hazard"}`. External annotators following the guide would trigger HTTP `400` rejections in `/human-eval/v2/annotations`.
8. **Missing PII Check on Portal Scenario Intake & Language Quota Enforcement (`nexus/human_eval_portal.py`):**
   - `submit_authored_scenario()` checks duplicates/novelty but does not reject PII via `PrivacyRedactor`.
   - `allocation_plan_v2.json` targets `100` English, `80` Hindi, `90` Hinglish, `50` mixed_language (`<100` standalone Hindi and Hinglish), and `evaluate_status()` / `export_sealed()` lacks per-language/per-category Kappa breakdowns and `>= 100` per-language coverage checks.
9. **Shadow Pilot Gaps (`src/pilot/shadow_pipeline.py`):**
   - Line 188 uses deprecated naive `datetime.utcnow().isoformat() + "Z"`.
   - Hardcodes `confidence_status: "uncalibrated_heuristic"` and `inference_mode="neural"` regardless of predictor; simulates `conf=0.90` when `predictor_fn=None` instead of using real fallback or failing closed; omits `model_version`, `dataset_version`, `safety_risk_tier`, sampling rate, and retention purge helpers.

### API, Security, MLOps & Container Defects (`P1–P2`)
10. **Fail-Closed API Gaps (`api/main.py`):**
    - `POST /model/rollback` returns `200 SUCCESS` and mutates `ACTIVE_VERSION` even if `strict_neural_mode=True` and `load_model_instance(target_version)` returns `None`.
    - `GET /ready` ignores `_MANIFEST_INTEGRITY_CACHE["verified"] == False` instead of failing closed (`503`) on corrupted manifests/artifacts.
    - `src/evaluation/human_eval.py:57` uses naive `datetime.utcnow()`.
11. **Security & Supply-Chain Hygiene (`bandit -ll` = 23 Medium findings):**
    - `src/models/loader.py` defaults `trust_remote_code: bool = True` (`L17`, `L49`).
    - `nexus/models_fetch.py:38` uses `urllib.request.urlopen` without validating `https://` scheme (`Bandit B310`).
    - `PrivacyRedactor` (`src/pilot/privacy_redactor.py`) lacks explicit patterns for AWS `AKIA...`, OpenAI/Stripe `sk-...` without `bearer` prefix, PEM private keys, and Indian IFSC codes.
    - `Dockerfile` installs `requirements-runtime.txt` directly rather than `--require-hashes -r requirements-lock.txt` (though CI `lockfile-verification` tests hash-checked installation separately).

---

## 4. Research Experiments Completed vs. Pending (on `main` `4999573d`)

- **Completed on `main` (`VERIFIED_BY_ARTIFACT`):**
  - `tokenizer_study.json` (`7/7` tokenizers audited).
  - `classical_baselines.json` (5 models across all V5 + V4 + challenge splits, `seed=42`).
  - `qwen_hybrid_v5.json` (`qwen25_05b_hybrid_v2` on V5/V4/challenge).
  - `model_ladder_neural.json` (`PARTIAL`: `char_cnn_script_only`, `distil_mbert_cls`, `mbert_cls` at `seed=42` only).
- **Pending (`NOT_RUN` on `main`; Kaggle partial run crashed before completion):**
  - Remaining neural baselines (`xlmr_cls`, `muril_cls` fixed precision, `indicbert_v2_cls`, `hing_roberta_cls`).
  - `ScriptAwareDualStreamClassifier` across top backbones (`indicbert_v2`, `hing_roberta`, `xlmr`, `muril`).
  - Complete ablations (`fusion`: `concat`/`gated`/`attention`/`residual`; `component`: `full`, `encoder_only`, `encoder_char`, `encoder_script`, `char_only`, `script_only`, `char_script_only`; `adaptation`; `seq_len`; `learning_curve`).
  - Five-seed reproducibility suite (`[42, 1337, 2026, 7, 99]`) for classical baseline, `char_cnn_script_only`, `char_only`, best single-stream encoder, best `concat` dual-stream, and best `gated` dual-stream.
  - Statistical validation (`statistical_validation_report.json`: 5-seed mean±std, paired McNemar, Holm-Bonferroni, cluster bootstrap 95% CIs, Wilson CIs, ECE/Brier/AURC, `real_public_only` vs `curated_stress`, error analysis).

---

## 5. External Dependencies

1. **Kaggle Remote GPU (`NvidiaTeslaT4` / `P100`):** Required for heavy multi-seed transformer training (`~/.kaggle/access_token` verified for `aviralsangal12`, internet enabled for public HuggingFace weights).
2. **Independent Human Reviewers (`Human Eval V2`):** External authors, two blind annotators per item, and third-party adjudicator(s) with signed consent (`0/300` available locally — cannot be fabricated).
3. **Authorized Partner Ticket Stream & Cloud Environment (`Shadow Pilot`):** Executed DPA, CRM webhook/export access, provisioned production cluster, and assigned triage reviewers (`BLK-01..03` — cannot be fabricated).

---

## 6. Actual Evidence-Backed Baseline Score (Section 13 Fixed 100-Point Rubric)

| Domain | Max | Baseline Score | Classification | Grounded Rationale |
|---|---:|---:|---|---|
| Problem definition and architecture | 8 | **7.5** | `VERIFIED_BY_ARTIFACT` | Clear 14-class / 4-priority / multilingual + safety policy architecture; `-0.5` pending empirical dual-stream proof & risk-tier schema unification. |
| Dataset quality and governance | 10 | **8.5** | `VERIFIED_BY_TEST` | Zero leakage across `4,144` V5 rows; `-1.5` for sparse `<5` `cal` tail strata and `61.6%` curated ratio in `multilingual/test`. |
| ML implementation and benchmark quality | 12 | **8.5** | `VERIFIED_BY_ARTIFACT` | Classical/Qwen/tokenizer stacks verified; `-3.5` for `research_runner.py` 10% CV crash, T4 emulated `bf16` bug collapsing `muril_cls`, skipped `hing_roberta` dual-stream, and missing `char_only`/`script_only`. |
| Research contribution and experiment completion | 15 | **3.5** | `PARTIAL` / `NOT_RUN` | Only `3/11+` local CPU single-seed neural checkpoints + classical baselines exist on `main`; remote GPU model ladder, fusions, ablations, and 5-seed runs are incomplete (`ERROR` on Kaggle). |
| Statistical rigor and reproducibility | 10 | **5.0** | `VERIFIED_BY_TEST` / `NOT_RUN` | Statistical suite implemented and unit-tested (`test_statistical_validation.py`), but `multiseed_runs.json` and `statistical_validation_report.json` are `NOT_RUN` on `main`. |
| API and backend engineering | 10 | **9.0** | `VERIFIED_BY_TEST` / `VERIFIED_BY_CI` | Strong validation, Redis Lua limiter, RBAC portal, tracing; `-1.0` for rollback/readiness fail-closed gaps under `strict_neural_mode`/corrupted manifests and `utcnow()`. |
| Security, privacy and safety | 10 | **8.5** | `VERIFIED_BY_TEST` / `VERIFIED_BY_CI` | `0` High Bandit, `14/14` red-team + `6/6` negative controls; `-1.5` for missing portal PII enforcement, `ModelLoader` default `trust_remote_code=True`, `B310` URL scheme check, and PII regex gaps. |
| MLOps, CI/CD and deployment engineering | 10 | **9.0** | `VERIFIED_BY_CI` | All 10 CI jobs + CodeQL pass on `4999573d`; `-1.0` for `ShadowPipeline` metadata/retention/`utcnow()` gaps and unhashed runtime install in `Dockerfile`. |
| Independent human validation | 8 | **0.0** | `PENDING_EXTERNAL_DEPENDENCY` | `0 / 300` independently authored and blind-annotated scenarios collected. Infrastructure readiness does not earn external validation points. |
| Real-world shadow pilot | 5 | **0.0** | `PENDING_EXTERNAL_DEPENDENCY` | `0` live tickets / `0` observation days (`BLK-01..03`). |
| Documentation and recruiter presentation | 2 | **1.5** | `VERIFIED_BY_ARTIFACT` | Strong README & auto-synced tables; `-0.5` for Human Eval rubric vocabulary mismatch and missing interview walkthrough / lessons-learned synthesis. |
| **TOTAL EVIDENCE-EARNED BASELINE SCORE** | **100** | **61.0 / 100** | **RESEARCH-INCOMPLETE (on `main`)** | **Requires completed 5-seed remote GPU research (+~20 pts) and engineering/safety/docs fixes (+~4 pts) to reach max internally achievable `~85–87 / 100`, while `13 / 100` remain strictly gated on external human/pilot validation.** |

---

## 7. Ranked Remediation Plan

1. **P0 — Fix `research_runner.py` & `multilingual_dual_stream.py` Bugs + Add Missing Ablations:**
   - Dynamically bound `CalibratedClassifierCV(cv=min(3, min_class_count))` (and fall back cleanly on `<2`-sample rare classes in learning curves) so 10% learning curves never crash.
   - Require `device_capability[0] >= 8` for BF16 (`use_bf16`); use `FP16 + GradScaler` on Tesla T4 (`sm_75`) and auto-retry/stabilize in FP32 if non-finite loss or gradient collapse (`muril`) occurs.
   - Add `char_only` and `script_only` ablation modes to `ScriptAwareDualStreamClassifier` and `research_runner.py`, include `hing_roberta` in dual-stream candidates (`max_dual_backbones >= 4`), and include `concat` vs `gated` dual-stream in 5-seed evaluation + `statistical_postprocess.py`.
2. **P0 — Execute Complete Kaggle GPU Suite (`--stage all`) & Synthesize Statistics:**
   - Run fixed script on Kaggle `NvidiaTeslaT4`, monitor until `KernelWorkerStatus.COMPLETE`, retrieve JSONs cleanly, run `python -m nexus.statistical_postprocess`, and regenerate canonical reports.
   - Assess research claim honestly against `Calibrated Linear SVM` and single-stream encoders (`McNemar + Holm-Bonferroni`, `real_public_only` vs `curated_stress`, calibration, latency).
3. **P1 — Close Human Eval V2 & Shadow Pilot Infrastructure Gaps (Without Fabrication):**
   - Unify `safety_risk_tier` taxonomy across `REVIEWER_INSTRUCTIONS.md`, `INDEPENDENT_VALIDATION_PROTOCOL.md`, `ADJUDICATOR_GUIDE.md`, and `human_eval_portal.py`; enforce PII rejection on portal scenario intake; update `allocation_plan_v2.json` and portal gates for `>= 100` English / `>= 100` Hindi / `>= 100` Hinglish + language/category Kappa reporting; build complete external reviewer recruitment kit.
   - Fix `ShadowPipeline` (`timezone.utc`, fail-closed when `predictor_fn is None`, `model_version`/`dataset_version`/`safety_risk_tier` tracking, configurable `sampling_rate`, and `purge_expired_records` retention helper) + end-to-end synthetic fixture tests.
4. **P1 — Harden API Fail-Closed Gates, Security & Supply Chain:**
   - Fail closed on `POST /model/rollback` under `strict_neural_mode=True` if weights cannot load, and on `GET /ready` if `_MANIFEST_INTEGRITY_CACHE["verified"]` is `False`; replace `utcnow()` in `human_eval.py`.
   - Default `trust_remote_code=False` in `ModelLoader`, enforce `https://` scheme validation in `nexus/models_fetch.py`, expand `PrivacyRedactor` (AWS keys, `sk-` keys, PEM private keys, IFSC), and expand adversarial safety tests (`14+` -> broader red-team coverage).
5. **P2 — Recruiter Presentation, Canonical Reports & Full CI Verification:**
   - Generate all final `docs/*_FINAL_REPORT.md` deliverables strictly from verified artifacts, enhance `README.md` with 5-question recruiter summary, `Input -> ... -> Monitoring` architecture diagram, interview demo script, and *"What I Built, What I Measured, and What I Learned"*.
   - Run local verification + push `feat/nexus-slm-evidence-closure-10-of-10` to GitHub + verify all GitHub Actions CI & CodeQL jobs pass.
