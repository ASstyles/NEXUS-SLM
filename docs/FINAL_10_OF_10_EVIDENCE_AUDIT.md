# NEXUS-SLM — Final Evidence Audit & 100-Point Technical Scorecard

> **Branch:** `feat/nexus-slm-final-evidence-closure` (branched from `origin/main` `ebf4a0b` + `0837cc0`)  
> **Audit Date:** `2026-12-09`  
> **Evidence Standard:** Zero fabricated benchmarks, zero synthetic human agreement, zero fake production traffic, zero simulated GPU runs. Every score below is backed strictly by repository files, executable tests, and retrieved artifacts. Because genuine external dependencies (`2` remaining GPU seeds, external human annotators, live pilot traffic) remain incomplete, **the honest score is `80.0 / 100` — `10/10` (`>= 95/100`) is explicitly NOT claimed.**

---

## 1. Honest Evidence-Earned Scorecard (100-Point Rubric)

| Rubric Domain | Max Points | Awarded | Score Rationale & Deducted Gaps |
|---|---:|---:|---|
| **Architecture & Problem Definition** | 8 | **8.0** | Rigorous EN/HI/Hinglish triage scope, deterministic policy separation, dual-stream vs. classical trade-off framing, and explicit threat/latency boundaries |
| **Dataset Quality & Governance** | 10 | **8.5** | `4,144` unique V5 rows (`0` cross-split/org/temporal leakage, SHA-256 locks, `public` vs `curated` separation, `CC-BY-NC-SA-4.0` documented). **`-1.5`** deducted for immutable `V5.0.0` `cal` single-row tail strata and `117/190` curated share in `ml/test` |
| **ML Implementation** | 12 | **11.0** | Reproducible TF-IDF/SVM (`EXACT_MATCH`), `6` HuggingFace encoders + LoRA, fixed `CharMorphologyEncoder` empty-mask handling, `ClassifierInferenceEngine` + HF serving verified (`tests/test_dual_stream_architecture_comprehensive.py`, `tests/test_neural_inference_and_lifecycle.py`). **`-1.0`** deducted for pending `[7, 99]` seed completion |
| **Research Contribution** | 15 | **11.5** | Stages 1–4 complete on Kaggle T4 (`tokenizer_study`, 12-model ladder, 25 ablations, 5-point learning curve), honest negative overall dual-stream finding documented (`dual_stream_gated_muril` vs `muril_cls` $p=0.871$), plus significant Devanagari/ML subgroup evidence. **`-3.5`** deducted until `[7, 99]` completes the 5-seed protocol |
| **Statistical Validation** | 10 | **7.5** | Exact McNemar, Holm-Bonferroni, 2,000-resample cluster bootstrap, Deva/Hinglish/Real-vs-Curated subgroups, calibration ECE/AURC, SVM determinism disclosure across `[42, 1337, 2026]`. **`-2.5`** deducted strictly for `3/5` vs. `5/5` seeds |
| **API & Backend Engineering** | 10 | **10.0** | Atomic `_MODEL_STATE_LOCK` + `_get_swap_lock()` fixing concurrent swap use-after-close & version-mixing races, `504` per-request inference timeout, corrupt/OOM swap protection keeping healthy engine alive, bounded rate limiter (`max_clients=10000`) & bounded `TelemetryLogger` rotation/reads, Next.js SSR/proxy error handling (`12/12` failure-injection checks pass) |
| **Security & Safety** | 10 | **9.5** | Deterministic critical policy overriding neural confidence, NFKD + Cyrillic/Greek homoglyph folding + non-Indic combining mark stripping preserving Devanagari matras, `self-harm`/`ombudsman` escalation, `NaN`/OOB/unexpected-label fail-closed guards, `trust_remote_code=False`, HTTPS-only fetcher, `0` High Bandit/secret leaks (`32/32` red-team + `100` fuzz trials + Threat Model). **`-0.5`** residual note: offline `npm audit` proxy limit (covered in Trivy CI) + finite red-team boundary |
| **MLOps & Deployment** | 10 | **9.5** | Reproducible `python -m nexus reproduce` (`EXACT_MATCH` classical + `.pt` hashes + `predictions.jsonl`), pinned HF SHAs, multi-stage `Dockerfile` (`python:3.15-slim-trixie`), Compose, 10-job CI + Trivy + CodeQL, resumable batch-2 Kaggle merge fix. **`-0.5`** because container default uses `NEXUS_FALLBACK_ONLY=true` offline (real neural weights tested in pytest) |
| **Independent Human Validation** | 8 | **1.5** | RBAC portal, blinding, COI, PII intake blocking, hash-chained audit logs, `>= 100` EN/HI/HG quotas, Cohen's $\kappa$, and external onboarding kit verified (`tests/test_human_eval_v2_portal.py`). **`-6.5`** strictly withheld (`0 / 300` external annotations collected — `PENDING_EXTERNAL_DEPENDENCY`) |
| **Real-World Shadow Pilot** | 5 | **1.0** | Shadow pipeline, HMAC pseudonymization, redaction, timeout/backpressure isolation, escalation audit, log purge, and runbooks verified (`tests/test_shadow_pilot.py`). **`-4.0`** strictly withheld (`0` live production tickets / `BLK-01..03` — `PENDING_EXTERNAL_DEPENDENCY`) |
| **Documentation & Reproducibility** | 2 | **2.0** | Single-source-of-truth README aligned with canonical JSONs (`python -m nexus generate-reports`), stale PR#32/PR#33 reports preserved with `[HISTORICAL / SUPERSEDED]` banners, runnable reproduction guide & full ledger |
| **TOTAL** | **100** | **`80.0`** | **Earnest Score: `80.0 / 100`** (`17.5` points gated by external quota/human/pilot blockers; `2.5` points reflect irreducible V5/CI boundaries) |

### Sub-Score Summary (Required Breakdown)

- **Honest Evidence-Earned Score:** **`80.0 / 100`**
- **Engineering Readiness Score:** **`31.0 / 32.0` (`96.9%`)** — (`API 10.0 + Security 9.5 + MLOps 9.5 + Repro Docs 2.0`)
- **Research Readiness Score:** **`46.5 / 55.0` (`84.5%`)** — (`Arch 8.0 + Dataset 8.5 + ML 11.0 + Research 11.5 + Stats 7.5`)
- **External Validation Score:** **`2.5 / 13.0` (`19.2%`)** — (`Human Eval 1.5 + Shadow Pilot 1.0`)

---

## 2. Complete Claim-to-Artifact Evidence Ledger

| Claim | Evidence Artifact | Verification Command | Status | Limitation |
|---|---|---|---|---|
| **Dataset V5 integrity (`4,144` rows, `0` cross-split/org/temporal leakage)** | [`data/v5/dataset_v5_manifest.json`](../data/v5/dataset_v5_manifest.json) | `python -m nexus validate-results && python -m nexus audit-data` | `VERIFIED_BY_TEST` | `cal` split has single-row tail classes; `ml/test` blends `73` real + `117` curated rows; `CC-BY-NC-SA-4.0` on tweets |
| **Stages 1–4 V5 GPU experiments (Tokenizer, 5 Classical, 12 Neural, 25 Ablations, 5 LC)** | [`experiments/artifacts/research_v5/`](../experiments/artifacts/research_v5/) (`v6`, `v8`, `v9`) | `python scripts/training/run_remote_research_v5.py --validate-only` | `VERIFIED_BY_ARTIFACT` | Single-seed (`seed=42`) on ladder & ablations; executed on remote Kaggle `NvidiaTeslaT4`, not local CPU |
| **Multi-seed statistical validation (`[42, 1337, 2026]` complete)** | [`experiments/artifacts/research_v5/statistical_validation_report.json`](../experiments/artifacts/research_v5/statistical_validation_report.json) | `pytest tests/test_kaggle_merge_and_stats.py tests/test_metrics_math.py -q` | `VERIFIED_BY_ARTIFACT` | Only `3/5` seeds completed; SVM marked deterministic CV; batch-2 `[7, 99]` `BLOCKED` on free GPU quota until `2026-12-12T00:00:00Z` |
| **Dual-stream architecture implementation & ablation isolation** | [`src/models/multilingual_dual_stream.py`](../src/models/multilingual_dual_stream.py), [`docs/RESEARCH_CONTRIBUTION_AND_ABLATION_FINAL_REPORT.md`](RESEARCH_CONTRIBUTION_AND_ABLATION_FINAL_REPORT.md) | `pytest tests/test_dual_stream_architecture_comprehensive.py -q` | `VERIFIED_BY_TEST` | Overall 3-seed dual-stream vs. single-stream MuRIL difference is null ($p=0.871$ nat); improvements concentrate in Devanagari/risk calibration |
| **Clean-environment V5 reproduction (`predictions.jsonl` traceability)** | [`nexus/reproduce.py`](../nexus/reproduce.py), [`docs/INDEPENDENT_REPRODUCTION_GUIDE.md`](INDEPENDENT_REPRODUCTION_GUIDE.md) | `python -m nexus reproduce --suite v5 --model tfidf_word_char_lr --verify && python -m nexus reproduce --suite v5 --model calibrated_linear_svm --verify` | `INDEPENDENTLY_REPRODUCED` | Classical `EXACT_MATCH` (`0.0` diff) reproduced locally; full Transformer reproduction requires CUDA GPU or `--allow-cpu` |
| **Real PyTorch & HF neural serving lifecycle + concurrency swap** | [`api/main.py`](../api/main.py), [`src/inference/engine.py`](../src/inference/engine.py) | `pytest tests/test_neural_inference_and_lifecycle.py -q` & `pytest tests/test_neural_inference_and_lifecycle.py -m neural -q` | `VERIFIED_BY_TEST` | Opt-in HF test verifies unfinetuned-head backbone integration; Docker default smoke uses `NEXUS_FALLBACK_ONLY=true` |
| **Local serving load sweep & 12 failure-injection guards** | [`experiments/artifacts/load_and_failure_report.json`](../experiments/artifacts/load_and_failure_report.json), [`docs/NEURAL_SERVING_AND_LOAD_TEST_REPORT.md`](NEURAL_SERVING_AND_LOAD_TEST_REPORT.md) | `python scripts/evaluation/run_load_and_failure_suite.py` | `VERIFIED_BY_TEST` | In-process ASGI benchmark on local Windows CPU; live Redis daemon test skips when Redis container absent |
| **Safety & Unicode adversarial hardening (`32/32` probes, `100` fuzz trials)** | [`experiments/artifacts/safety_red_team_report_v5.json`](../experiments/artifacts/safety_red_team_report_v5.json), [`docs/SECURITY_FINAL_ACCEPTANCE_REPORT.md`](SECURITY_FINAL_ACCEPTANCE_REPORT.md) | `python scripts/evaluation/run_adversarial_red_team_v5.py && pytest tests/test_safety_adversarial_comprehensive.py -q` | `VERIFIED_BY_TEST` | Finite red-team & fuzz suite cannot guarantee immunity to novel unseen bypass patterns |
| **Static analysis, types, dependency sync, & secrets audit** | [`.github/workflows/ci.yml`](../.github/workflows/ci.yml), [`experiments/artifacts/security_audit_report.json`](../experiments/artifacts/security_audit_report.json) | `ruff check`, `mypy`, `bandit -lll`, `scripts/ci/check_dependency_sync.py`, `scripts/deployment/run_security_audit.py` | `VERIFIED_BY_CI` | Local `npm audit` blocked by sandbox proxy HTTP 502 (verified via Trivy in CI) |
| **Dashboard lint, TypeScript check, & React functional suite** | [`dashboard/tests/dashboard.test.tsx`](../dashboard/tests/dashboard.test.tsx) | `cd dashboard && npm run lint && npx tsc --noEmit && npm test` | `VERIFIED_BY_TEST` | Exercises mocked `fetch` offline/503 contracts in happy-dom |
| **Independent Human Evaluation V2 (`0/300` external annotations)** | [`experiments/artifacts/human_eval_v2_validation_status.json`](../experiments/artifacts/human_eval_v2_validation_status.json), [`docs/HUMAN_EVAL_V2_FINAL_REPORT.md`](HUMAN_EVAL_V2_FINAL_REPORT.md) | `python scripts/data/human_eval_v2_manager.py validate && pytest tests/test_human_eval_v2_portal.py -q` | `PENDING_EXTERNAL_DEPENDENCY` | No real external annotators recruited yet; `0` real human labels exist |
| **Real-World Shadow Pilot (`0` live production tickets)** | [`experiments/artifacts/pilot_metrics.json`](../experiments/artifacts/pilot_metrics.json), [`docs/REAL_WORLD_PILOT_FINAL_REPORT.md`](REAL_WORLD_PILOT_FINAL_REPORT.md) | `pytest tests/test_shadow_pilot.py tests/test_pilot_cli.py -q` | `PENDING_EXTERNAL_DEPENDENCY` | Strictly blocked (`BLK-01..03`) awaiting signed DPA, prod cluster, and reviewer panel |

---

## 3. Remaining Blockers & Exact Closure Path to `>= 95 / 100`

1. **Kaggle Multi-Seed Batch-2 (`+7.0` Research + Stats + ML points -> `87.0`):**
   - **Blocker:** `0.0 s` free weekly Kaggle GPU quota remaining until **`2026-12-12T00:00:00.000Z`**.
   - **Exact Closure Steps (once quota refreshes):**
     1. Run `python scripts/training/submit_kaggle_research_v5.py --stage multiseed --seed-subset 7,99 --resume-artifacts-dir experiments/artifacts/research_v5 --machine-shape NvidiaTeslaT4 --timeout-sec 1800`
     2. On completion, run `--retrieve-only` (now safely merges `[7, 99]` with `[42, 1337, 2026]` without losing batch-1 predictions), then `python -m nexus.statistical_postprocess --research-dir experiments/artifacts/research_v5`, `python -m nexus generate-reports`, and `python -m nexus validate-results`.
2. **External Human Evaluation V2 (`+6.5` points -> `93.5`):**
   - **Blocker:** Recruitment & DPA/consent onboarding of independent bilingual annotators (`>= 100` EN, `>= 100` Devanagari Hindi, `>= 100` Hinglish scenarios).
   - **Exact Closure Steps:** Execute onboarding via `docs/human_eval/INVITATION_KIT.md` & `CONSENT_FORM.md`, collect `>= 300` blind double-annotated & adjudicated items through `api/reviewer_portal.py`, and run `python scripts/data/human_eval_v2_manager.py export-sealed`.
3. **Authorized Shadow Pilot (`+4.0` points -> `97.5`):**
   - **Blocker:** Signed customer DPA (`BLK-01`), production Kubernetes+Redis+GPU cluster (`BLK-02`), and assigned human audit panel (`BLK-03`).
   - **Exact Closure Steps:** Ingest `>= 5,000` authorized redacted shadow tickets across `>= 14` days verifying Gate 1–6 pass (`zero Sev-1 escapes`, `high-risk recall >= 98%`, `concordance >= 60%`) before any canary decision.
