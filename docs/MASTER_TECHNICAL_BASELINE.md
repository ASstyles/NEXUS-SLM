# NEXUS-SLM Master Technical Baseline Report

> **Baseline Snapshot**: Branch `feat/nexus-slm-10-of-10-transformation` branched at `origin/main` commit `3caab0b80f1b3d30514eb9c19e9c7c0d7ff99332` (`Merge pull request #26 from ASstyles/dependabot/npm_and_yarn/dashboard/typescript-eslint-8.74.0`)
> **Generated**: `2026-12-05`
> **Verification Environment**: Windows laptop (`.venv` Python `3.10.11`, CPU-only `cuda_available=false`, Node/npm dashboard environment); Kaggle remote GPU verified authenticated (`aviralsangal12`, prior `KernelWorkerStatus.COMPLETE`); GitHub Actions verified on commit `3caab0b` (`0` self-hosted runners).

This baseline report establishes the verified technical state of **NEXUS-SLM** before any code modifications in the flagship transformation programme. Every factual assertion carries an explicit verification status tag:

- `VERIFIED_BY_TEST` — confirmed directly by executing commands or automated test suites in this session.
- `VERIFIED_BY_ARTIFACT` — confirmed directly from repository source files, manifests, schemas, or JSON artifacts inspected in this session.
- `INTERNALLY_REPRODUCED` — deterministically re-verified locally in this session (e.g., audits/validators matching canonical records).
- `NOT_RUN` — experiment, script, or evaluation stage absent or incomplete on disk.
- `PENDING_EXTERNAL_DEPENDENCY` — blocked on external human annotators, partner organizations, or live traffic (cannot be fabricated).
- `UNVERIFIED` — claim lacking direct independent verification or containing stale/conflicting metadata.

---

## 1. Current System Architecture

NEXUS-SLM is a multilingual customer-support triage and safety-gated routing system targeting 14 support categories, 4 operational priorities (`low`, `medium`, `high`, `critical`), language identification (`english`, `hindi`, `hinglish`, plus mixed-script detection), human intervention flags (`requires_human`), and safety risk metadata:

- **Canonical CLI & Governance (`nexus/`)**: Entry point `python -m nexus` (`nexus/cli.py`) exposing `build-data`, `evaluate`, `benchmark`, `audit-data`, `validate-results`, `generate-reports`, `human-eval-v2`, `pilot`, and `research` subcommands (`VERIFIED_BY_ARTIFACT`).
- **Production Serving & Deterministic Safety Stack (`api/`, `src/inference/`)**:
  - FastAPI application (`api/main.py`, `api/middleware.py`, `api/reviewer_portal.py`) enforcing Pydantic validation (`<=4000` chars), Bearer admin authentication, trusted-proxy `X-Forwarded-For` handling, fail-closed production security config (`src/utils/config.py`), and PII redaction (`src/pilot/privacy_redactor.py`) (`VERIFIED_BY_ARTIFACT`, `VERIFIED_BY_TEST`).
  - Current runtime executes deterministic token-anchored heuristic rules (`src/inference/rules.py`, V3.1) guarded by deterministic `HumanEscalationPolicy` (`src/inference/policy.py`), returning `confidence_status="unavailable"` (`confidence=null`) rather than uncalibrated heuristic floats (`VERIFIED_BY_ARTIFACT`, `VERIFIED_BY_TEST`).
  - **Honesty Discrepancy Found**: `models/registry.json` still lists `"nexus-qlora-v1"` as `"status": "production"`, even though API startup logs `"Service running with verified deterministic heuristic fallback for nexus-qlora-v1."` (`VERIFIED_BY_ARTIFACT`, `VERIFIED_BY_TEST`).
- **ML & Research Modeling (`src/models/`, `nexus/research_runner.py`, `nexus/statistical_validation.py`)**:
  - Historical QLoRA/GGUF/ONNX artifacts exist locally as gitignored binaries (`models/artifact_manifest.json`) alongside V2 hybrid TF-IDF + Qwen embedding head weights (`experiments/artifacts/v2_models/nexus_v2_hybrid_multitask_head.pt`) (`VERIFIED_BY_ARTIFACT`).
  - Dataset V5 research architecture adds `ScriptAwareDualStreamClassifier` and `CharMorphologyEncoder` (`src/models/multilingual_dual_stream.py`) supporting `concat`, `gated`, `attention`, and `residual` fusion plus a trainable `risk_head` and temperature buffers (`temperature_cat`, `temperature_prio`) (`VERIFIED_BY_ARTIFACT`).
- **Operations & Reviewer Portal (`dashboard/`, `nexus/human_eval_portal.py`, `src/pilot/`)**:
  - Next.js dashboard (`dashboard/pages/index.tsx`) proxying FastAPI via `dashboard/lib/backendProxy.ts` (`VERIFIED_BY_ARTIFACT`, `VERIFIED_BY_TEST`).
  - **Broken Dashboard Assets Found**: `api/main.py` removed the static `/artifacts` mount for security (`404`), yet `dashboard/pages/index.tsx` still renders 5 broken `<img src="/api/backend/artifacts/*.png">` tags (`lines 1773/1774, 1963/1964, 2018/2019, 2069/2070, 2159/2160`) triggering ESLint `@next/next/no-img-element` warnings and browser broken images (`VERIFIED_BY_ARTIFACT`, `VERIFIED_BY_TEST`). Dashboard `/evaluation/summary` also lacks `research_v5`, `dataset_v5_manifest`, and `pilot_metrics` fields (`VERIFIED_BY_ARTIFACT`).
  - File-backed Human Eval V2 RBAC portal (PBKDF2 auth, hash-chained audit logs) and read-only shadow pilot pipeline (`nexus/pilot_cli.py`, `src/pilot/shadow_pipeline.py`) exist and pass unit tests (`VERIFIED_BY_TEST`).

---

## 2. Verified Completed Features & Checks (Commit `3caab0b`)

| Check / Command | Scope | Result | Status Tag |
|---|---|---|---|
| `.\.venv\Scripts\python.exe -m ruff check src api nexus tests scripts/ci scripts/training/run_remote_research_v5.py` | Lint across Python packages, tests, CI & remote runner | Exit `0` (`All checks passed!`) | `VERIFIED_BY_TEST` |
| `.\.venv\Scripts\python.exe -m mypy nexus src/utils/hashing.py src/inference/policy.py src/inference/rules.py --ignore-missing-imports --follow-imports=silent` | Type checking (24 source files) | Exit `0` (`no issues found`) | `VERIFIED_BY_TEST` |
| `.\.venv\Scripts\python.exe -m bandit -r src api nexus -lll -q` | High-severity SAST scan | Exit `0` (0 High findings) | `VERIFIED_BY_TEST` |
| `.\.venv\Scripts\python.exe -m pytest -m "not neural and not onnx and not llamacpp" --durations=10 -q` | Core unit, API, security, dataset, governance, portal & smoke tests | Exit `0`: **279 passed, 1 skipped** (`test_security_remediation.py` Redis integration skipped because no Redis daemon on `localhost:6379`), **27 deselected** (`neural`/`onnx`/`llamacpp`), `113.12s` | `VERIFIED_BY_TEST` |
| `cd dashboard; npm run lint; npm run typecheck; npm test` | Frontend lint, TypeScript strict check, React 19 UI/proxy tests | Exit `0`: ESLint `0` errors (`5` `<img>` warnings), `tsc --noEmit` `0` errors, `6/6` tests passed | `VERIFIED_BY_TEST` |
| `.\.venv\Scripts\python.exe -m nexus validate-results` | Canonical JSONs, SHA-256 dataset locks, archives, auto-synced docs | Exit `0` (`PASS`) | `INTERNALLY_REPRODUCED` |
| `.\.venv\Scripts\python.exe scripts/ci/check_dependency_sync.py` | Runtime dependency sync (`18` specs) vs `pyproject.toml` | Exit `0` (`PASS`) | `VERIFIED_BY_TEST` |
| `.\.venv\Scripts\python.exe scripts/evaluation/check_documentation_consistency.py` | Auto-synced markdown tables and dataset manifests | Exit `0` (`PASS`) | `VERIFIED_BY_TEST` |
| `.\.venv\Scripts\python.exe scripts/deployment/run_security_audit.py` | Live FastAPI & config security probe suite | Exit `0` (`Overall Security Status: PASS`, 0 secrets findings, 3 non-prod allowlisted test fixtures) | `VERIFIED_BY_TEST` |
| `.\.venv\Scripts\python.exe scripts/training/run_remote_research_v5.py --validate-only` | V5 remote runner pre-flight dataset/config verification | Exit `0` (`VALIDATED_READY`, `dataset_grand_total=4144`, `cuda_available=false`) | `VERIFIED_BY_TEST` |
| `.\.venv\Scripts\python.exe scripts/training/submit_kaggle_gpu_job.py --check-only` | Remote free Kaggle T4 GPU credential & kernel connectivity check | Exit `0`: authenticated as `aviralsangal12`, prior `nexus-qwen25-clean-v2-training` status `KernelWorkerStatus.COMPLETE` | `VERIFIED_BY_TEST` |

---

## 3. Completed Experiments & Reproducible Benchmark Results

### 3.1 Canonical Pre-V5 Evaluations (`experiments/results/canonical/`)

All 7 canonical evaluations verify via `python -m nexus validate-results` (`VERIFIED_BY_ARTIFACT`, `INTERNALLY_REPRODUCED`):

| Artifact File | Dataset (`N`) | Engine | Cat Acc | Cat Macro-F1 | Prio Macro-F1 | High-Risk Recall | Critical Recall | CPU P95 (ms) | Status Tag |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `canon_synthetic_test_heuristic.json` | `synthetic-test` (746) | Heuristic V3.1 | 0.9263 | 0.9300 | 0.3820 | 0.8517 | 1.0000 | 0.5901 | `VERIFIED_BY_ARTIFACT` |
| `canon_synthetic_test_qwen.json` | `synthetic-test` (746) | Qwen QLoRA V1 | 0.5389 | 0.5375 | 0.2491 | 1.0000 | 1.0000 | 1384.63 | `VERIFIED_BY_ARTIFACT` |
| `canon_human_development_heuristic.json` | `human-development` (184) | Heuristic V3.1 | 0.8750 | 0.8814 | 0.6763 | 0.9206 | 1.0000 | 0.5224 | `VERIFIED_BY_ARTIFACT` |
| `canon_v3_test_heuristic.json` | `v3-test` (150) | Heuristic V3.1 | 0.9467 | 0.9414 | 0.7699 | 0.8941 | 1.0000 | 0.5941 | `VERIFIED_BY_ARTIFACT` |
| `canon_v3_test_qwen_hybrid.json` | `v3-test` (150) | Qwen Hybrid V2 | 0.8600 | 0.8569 | 0.5132 | 0.9176 | 1.0000 | 0.6000* | `VERIFIED_BY_ARTIFACT` |
| `canon_v4_test_heuristic.json` | `v4-test` (144) | Heuristic V3.1 | 0.7708 | 0.7900 | 0.6780 | 0.9592 | 1.0000 | 0.7736 | `VERIFIED_BY_ARTIFACT` |
| `canon_v4_test_qwen_hybrid.json` | `v4-test` (144) | Qwen Hybrid V2 | 0.9653 | 0.9653 | 0.6038 | 0.8980 | 1.0000 | 368.10 | `VERIFIED_BY_ARTIFACT` |

*\*Note: `canon_v3_test_qwen_hybrid.json` records amortized cached-embedding head latency rather than end-to-end transformer encoding (`VERIFIED_BY_ARTIFACT`).*

### 3.2 Dataset V5 Tokenizer Study (`experiments/artifacts/research_v5/tokenizer_study.json`)

7/7 tokenizers `COMPLETED` (`VERIFIED_BY_ARTIFACT`):
- Subword fertility (subwords/word) on Devanagari (`n=18`): `indicbert_v2` `1.084`, `muril` `1.116`, `xlmr`/`hing_roberta` `1.320`, `mbert`/`distil_mbert` `2.014`, vs `qwen25_05b` `4.510` (with `94.44%` truncation at length 64).
- Mixed-script (`n=12`): `indicbert_v2` `1.377`, `muril` `1.437`, `xlmr`/`hing_roberta` `1.558`, `mbert`/`distil_mbert` `2.154`, vs `qwen25_05b` `3.912` (`58.33%` truncation at 64, `16.67%` at 128).
- Romanized Hinglish (`n=31`): `indicbert_v2` `1.263`, `muril` `1.284`, `xlmr`/`hing_roberta` `1.349`, `qwen25_05b` `1.365`, `mbert`/`distil_mbert` `1.502`.

### 3.3 Dataset V5 Completed Model Runs (Single Seed `42` Only)

From `classical_baselines.json`, `qwen_hybrid_v5.json`, and the 3 completed rows of `model_ladder_neural.json` (`VERIFIED_BY_ARTIFACT`):

| Model | Nat Test Macro-F1 (N=750) | Nat Test Prio F1 | Nat ECE | Nat AURC | ML Test Macro-F1 (N=190) | Unseen Org F1 (N=270) | Future Time F1 (N=197) | Challenge F1 (N=204) | CPU P95 (ms) | Status Tag |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `production_heuristic_v3_1` | 0.4010 | 0.4263 | 0.3047 | 0.5056 | 0.4554 | 0.4646 | 0.2058 | 0.4447 | 1.295 | `VERIFIED_BY_ARTIFACT` |
| `tfidf_word_lr` | 0.8126 | 0.8116 | 0.2503 | 0.0556 | 0.5524 | 0.8124 | 0.2847 | 0.3513 | 2.456 | `VERIFIED_BY_ARTIFACT` |
| `tfidf_char_lr` | 0.8243 | 0.8027 | 0.1969 | 0.0541 | 0.6423 | 0.7052 | 0.4079 | 0.3193 | 4.602 | `VERIFIED_BY_ARTIFACT` |
| `tfidf_word_char_lr` | 0.8413 | 0.8175 | 0.1479 | 0.0437 | 0.6310 | 0.7543 | 0.2833 | 0.3559 | 7.787 | `VERIFIED_BY_ARTIFACT` |
| `calibrated_linear_svm` | 0.8332 | 0.8200 | 0.1423 | 0.0425 | 0.6023 | 0.7977 | 0.2943 | 0.3304 | 10.099 | `VERIFIED_BY_ARTIFACT` |
| `qwen25_05b_hybrid_v2` | 0.4298 | 0.2945 | 0.3437 | 0.3342 | 0.6024 | 0.4070 | 0.1618 | 0.3715 | 476.95 | `VERIFIED_BY_ARTIFACT` |
| `char_cnn_script_only` | 0.6912 | 0.7043 | 0.0575 | 0.1039 | 0.4329 | 0.6771 | 0.3602 | 0.1516 | 22.83 | `VERIFIED_BY_ARTIFACT` |
| `distil_mbert_cls` | 0.8133 | 0.7715 | 0.0212 | 0.0522 | 0.4934 | 0.7745 | 0.4230 | 0.2466 | 90.23 | `VERIFIED_BY_ARTIFACT` |
| `mbert_cls` | 0.8486 | 0.8090 | 0.0278 | 0.0358 | 0.5495 | 0.7330 | 0.3399 | 0.3114 | 521.87 | `VERIFIED_BY_ARTIFACT` |

**Key Empirical Baseline Observations (`VERIFIED_BY_ARTIFACT`)**:
1. Classical `tfidf_word_char_lr` (0.8413 Macro-F1 @ 7.79 ms P95) essentially matches full `mbert_cls` (0.8486 Macro-F1 @ 521.87 ms P95 — 67x slower on CPU) on English-dominant natural V5 tickets, while `tfidf_char_lr` (0.6423 ML F1) currently leads the incomplete multilingual test comparison!
2. Both `production_heuristic_v3_1` (0.7900 V4 -> 0.4010 V5 natural) and `qwen25_05b_hybrid_v2` (0.9653 V4 -> 0.4298 V5 natural) collapse under independent Dataset V5 domain shift.
3. Escalation false-positive rates on `v5_natural_test` are severely elevated across classical models (`65.1%–83.7%`) and uncalibrated char CNN (`71.3%`) because heuristic/policy/escalation coupling was never jointly tuned with thresholded calibration or `risk_logit`.

---

## 4. Incomplete Experiments (`NOT_RUN`)

Verified directly from `experiments/artifacts/research_v5/experiment_status.json` and directory inventory (`VERIFIED_BY_ARTIFACT`):

- `model_ladder_neural.json`: `PARTIAL` (`3` of `11+` planned neural runs completed; only `seed=42`).
  - `hing_roberta_cls` — `NOT_RUN`
  - `muril_cls` — `NOT_RUN`
  - `indicbert_v2_cls` — `NOT_RUN`
  - `xlmr_cls` — `NOT_RUN`
  - `ScriptAwareDualStreamClassifier` variants (`concat`, `gated`, `attention`, `residual`) — `NOT_RUN`
- `ablations_and_curves.json` (fusion, component, adaptation/LoRA/head-only/DAPT, sequence length, learning curve) — `NOT_RUN`
- `multiseed_runs.json` (5 independent training seeds across finalists) — `NOT_RUN`
- `statistical_validation_report.json` (paired McNemar, Holm-Bonferroni, Cohen's `h`, cluster bootstrap, research contribution verdicts) — `NOT_RUN`
- Also in current `research_v5` JSONs: `provenance_breakdown` (`real_public_only` vs `curated_stress` inside `v5_multilingual_test`) is empty (`{}`), meaning existing artifacts predate `statistical_validation.py` provenance slicing (`VERIFIED_BY_ARTIFACT`).

---

## 5. Research Pipeline Bugs & Integrity Gaps Discovered

Direct inspection of `nexus/research_runner.py`, configs, and docs revealed concrete bugs blocking valid GPU execution and scientific reporting (`VERIFIED_BY_ARTIFACT`):

1. **Critical CUDA Device Mismatch (`nexus/research_runner.py` lines 526–538)**: `_move_model_to_device` moves `encoder`, `ctx_proj`, `char_stream`, `script_proj`, `fuse`, `cat_head`, `prio_head`, `gate_net`, `attn`, `res_proj`, `temperature_cat`, and `temperature_prio` to `device`, **omitting `model.unicode_char_stream` and `model.risk_head`**. Any GPU run of `ScriptAwareDualStreamClassifier` or `char_cnn_script_only` using `unicode_char_stream` or `risk_head` will fail with a CPU/CUDA device mismatch (`RuntimeError`).
2. **Broken `--stage` Indentation (`nexus/research_runner.py` lines 977–1032)**: Lines `982–1028` are dedented outside `if stage in ("all", "ablations"):`, raising `UnboundLocalError: cannot access local variable 'ablations'` whenever `--stage neural` or `--stage multiseed` is invoked.
3. **Offline-Only HF Cache Gate & API Drift (`nexus/research_runner.py` lines 78–90, 402–404, 500)**: `resolve_cached_hf_snapshot` returns `None` if an encoder (`xlmr`, `muril`, `indicbert_v2`, `hing_roberta`) is not already in `~/.cache/huggingface/hub`, blocking remote GPU runs without an explicit `allow_hf_download` mode + revision SHA capture. Also `dtype=` vs `torch_dtype=` compatibility needs verification across `transformers` versions.
4. **Omitted `risk_logit` & Priority Calibration Evaluation (`nexus/research_runner.py` lines 699–716)**: `risk_head` is trained (`L644`), yet evaluation omits `risk_logits` when computing safety/escalation/abstention metrics, and classical models (`tfidf_word_char_lr`, `calibrated_linear_svm`) do not run `cal_rows` recalibration or multi-seed disclosure checks.
5. **Process RSS Contamination (`model_ladder_neural.json` line 29)**: `cpu_benchmark` reports cumulative `peak_process_rss_mb` (`2110.1` -> `3053.5` MB) across sequential runs instead of isolated single-model process/delta memory.
6. **Configuration & Protocol Drift**: `configs/training/research_v5_remote_gpu.yaml` configures `seeds: [42, 1337, 2026, 7, 99]` whereas `docs/EXPERIMENTAL_PROTOCOL.md` lists `[42, 123, 456, 789, 2026]`; similarly `docs/SECURITY_ACCEPTANCE_REPORT.md` cites `trivy:0.58.2` while `.github/workflows/ci.yml` L245 runs `ghcr.io/aquasecurity/trivy:0.77.0` (`VERIFIED_BY_ARTIFACT`).

---

## 6. Dataset Limitations (`VERIFIED_BY_ARTIFACT`)

1. **Dataset V5 Composition (`4,144` records total)**:
   - `Natural`: `3,363` records (primarily English; `v5_natural_test N=750`, `v5_unseen_org N=270`, `v5_future_time N=197`).
   - `Multilingual`: `577` records (`v5_multilingual_test N=190`, blending `73` public records tagged `real_public_*` with `117` curated stress examples tagged `curated_multilingual_stress_v5`). All reports MUST disaggregate `real_public_only` vs `curated_stress` and `english` / `hindi` / `hinglish` / `mixed_script`.
   - `Challenge`: `204` records (`v5_challenge N=204`, `hr70_challenge N=70`).
2. **Calibration Split Sparsity**: Committed V5 `natural/cal.jsonl` (`account_closure=1`, `order_cancel=2`, `subscription=3`) and `multilingual/cal.jsonl` (`fraud_report=1`, `account_access=1`) suffer rare-class sparsity because V5 files predate `_assign_group_stratified` improvements (`VERIFIED_BY_ARTIFACT`).
3. **Lack of Live Customer Operations Data**: No authorized partner organization ticket stream exists; real-world multilingual traffic must never be manufactured or mislabeled (`PENDING_EXTERNAL_DEPENDENCY`).

---

## 7. Security & Container State

- **Application & Secrets Security (`VERIFIED_BY_TEST`, `VERIFIED_BY_ARTIFACT`)**: `run_security_audit.py` passes (`0` leaked secrets; `.env` gitignored; prod fail-closed admin key & empty `ALLOWED_ORIGINS` default; XSS/input length caps; trusted-proxy XFF logic; `/artifacts` static mount disabled; Human Eval V2 PBKDF2 + hash-chained audit logs; Bandit high-severity `0`).
- **Residual & Container Packaging Gaps (`VERIFIED_BY_ARTIFACT`)**:
  - `Dockerfile` (L6, L45) was updated by Dependabot to `python:3.15-slim-trixie@sha256:08a4c22c92b79ec821a7ad49768480039ee5b7accac3955228e75366e30abc8e`, which mismatches its OCI labels (`org.opencontainers.image.base.name="python:3.11-slim-trixie"` at L51–52), mismatches `pyproject.toml` (`3.10–3.13`), and mismatches `requirements-lock.txt` (`# Matches Dockerfile python:3.11.11-slim-bookworm`). Furthermore, `Dockerfile` installs `requirements-runtime.txt` instead of strictly pinned `requirements-lock.txt`.
  - Redis distributed rate-limiting falls back to per-worker memory locally without Redis 7+ (`test_security_remediation.py` skips live Redis locally).

---

## 8. CI State (`VERIFIED_BY_ARTIFACT`, `VERIFIED_BY_TEST`)

- Latest `origin/main` (`3caab0b`): GitHub API Run `47484220393` (`NEXUS-SLM CI/CD & Quality Pipeline`) passed all 10 jobs (`lint-and-tests` Py 3.10–3.13 + Redis 7.4, `neural-compatibility`, `optional-inference-compatibility`, `lockfile-verification`, `docker-production-smoke` with `trivy:0.77.0`, `build-dashboard`) and Run `47484220344` (`CodeQL Security Analysis`) passed Python & JS/TS (`VERIFIED_BY_ARTIFACT`).
- **Trigger Gap**: `.github/workflows/ci.yml` and `.github/workflows/codeql.yml` trigger on `main`, `sprint/**`, and `fix/**`, **omitting `feat/**`** (`VERIFIED_BY_ARTIFACT`).

---

## 9. External Validation Requirements (`PENDING_EXTERNAL_DEPENDENCY`)

These items remain genuinely external dependencies and **MUST NOT** be fabricated or simulated as completed human/live data:

1. **Independent Human Eval V2 (`experiments/artifacts/human_eval_v2_validation_status.json`)**: Currently `0/300` human-authored / blind multi-annotator records (`PENDING_EXTERNAL_DEPENDENCY`).
2. **Real-World Shadow Pilot (`experiments/artifacts/pilot_metrics.json`)**: Currently `0` live tickets, `0` observation days, `0` partner organizations (`NOT_DEPLOYED` / `PENDING_EXTERNAL_DEPENDENCY`).

---

## 10. Research Gaps Summary

1. Complete the model comparison ladder (`xlmr`, `muril`, `indicbert_v2`, `hing_roberta`) against `distil_mbert`, `mbert`, `char_cnn_script_only`, and classical TF-IDF/SVM baselines on identical Dataset V5 partitions.
2. Execute `ScriptAwareDualStreamClassifier` across all 4 fusion designs (`concat`, `gated`, `attention`, `residual`) and full component/adaptation/DAPT/sequence-length/learning-curve ablations.
3. Run 5 genuinely independent training seeds (`multiseed_runs.json`) — strictly separating deterministic classical fits from neural seed variance — and compute paired McNemar, Holm-Bonferroni, cluster bootstrap CIs, Cohen's `h`, ECE/Brier/AURC, and `real_public_only` vs `curated_stress` slices (`statistical_validation_report.json`).
4. Establish a quantitative, safety-gated `MODEL_PROMOTION_POLICY.md` determining honestly whether any model should be promoted over heuristic rules (and whether dual-stream improves classification, calibration, or selective abstention enough to offset CPU inference cost).

---

## 11. Prioritized Remediation Plan

| Priority | Phase | Scope | Key Deliverables |
|---|---|---|---|
| **P0** | Phase 1 | Data & Reproducibility Foundation | Unify 5-seed protocol; capture full run provenance (Git SHA, dataset SHA-256, HF revision, hardware/package versions, artifact MB); extend `nexus/audit_data.py` & `nexus/validate.py` for V5 provenance slices (`real_public_only` vs `curated_stress`), calibration sparsity documentation, and explicit pre/post-policy evaluation parity. |
| **P0** | Phase 2 | Fix `research_runner.py` & Run Kaggle T4 GPU Suite | Fix CUDA device transfer (`unicode_char_stream`, `risk_head`), `--stage` indentation, HF download/revision tracking, `risk_logit` evaluation, and isolated CPU latency/RSS measurement. Execute full encoder ladder, dual-stream fusions, ablations, and 5-seed runs on Kaggle `NvidiaTeslaT4`. Synthesize statistics honestly and formalize `MODEL_PROMOTION_POLICY.md`. |
| **P1** | Phase 3 | Safety Red-Teaming & Human Eval V2 Hardening | Build comprehensive automated adversarial, negative-control, script/code-mix fuzz, and fail-closed tests; add reproducible safety audit artifacts; harden Human Eval V2 onboarding/export tooling while keeping `0/300` status strictly honest. |
| **P1** | Phase 4 | Production Serving & Dashboard Upgrade | Correct `models/registry.json` honesty, replace `datetime.utcnow()`, add cryptographic model manifest checks, expand `/evaluation/summary` with V5 + pilot status, remove 5 broken `/artifacts/*.png` links in `dashboard/pages/index.tsx`, add V5/research/safety/pilot panels with explicit source labeling, and add concurrency/failure-injection tests. |
| **P0** | Phase 5 | Containers, Lockfile & Remote CI Verification | Reconcile `Dockerfile` Python version/labels (`3.11`/`3.12`/`3.15` wheel verification) & lockfile pinning, add `feat/**` to CI/CodeQL triggers, fix stale Trivy docs (`0.77.0`), push branch, and verify all 10+ remote GitHub Actions + CodeQL jobs pass cleanly. |
| **P1** | Phase 6 | Hostile Independent Audit & Final Scorecard | Audit every file, SHA-256, split, metric, and security control against the 100-point rubric; withhold `RESEARCH_PAPER.md` unless complete empirical + external validation gates warrant it; publish honest final audit report. |
