# NEXUS-SLM Final Engineering Recovery Report

**Branch:** `sprint/data-integrity-recovery`  
**Date:** 2026-11-25  
**Scope:** End-to-end remediation of external audit findings, canonical metric unification, dataset forensics, Dataset V3 construction, 7-model baseline comparison, safety/calibration hardness, containerization, CI/CD, observability, and repository hygiene.

---

## 1. Executive Verdict

NEXUS-SLM has been converted from fragmented scripts, contradictory static markdown metrics, duplicate/noise-corrupted evaluation sets, and root Dockerfiles into a **reproducible, statistically honest, single-source-of-truth ML + FastAPI engineering repository**. Every claim in this report maps to an executed command and machine-readable JSON artifact in this branch. Unfinished external dependencies (independent human annotation `Human Eval V2`, remote weight mirrors, local `docker` daemon builds, and offline XLM-R/MuRIL training) are explicitly reported as **`PENDING`** or **`NOT_RUN`** rather than papered over.

---

## 2. Priority Checklist & Concrete Remediation Evidence

| Area | What Was Broken / Unverified | Implemented Remediation & Evidence |
|---|---|---|
| **Claude Audit Reproduction** | Unverified claims in external review (`84.7%` esc recall, `36.5%` prio acc, `291/746` uniq, `41` conflicts, `50.5%` always-med, missing adapters, `215 vs 221` tests, 4x `11.4 MB` tokenizers) | Executed against both `origin/main` blobs and workspace state; reproduced & traced stochastic `priority`/`requires_human` root cause in [`generate_dataset_v2.py`](../scripts/data/generate_dataset_v2.py#L693-L703) -> [`CLAUDE_AUDIT_REPRODUCTION.md`](CLAUDE_AUDIT_REPRODUCTION.md). |
| **Canonical Evaluation & Auto-Docs** | Multiple conflicting scripts updating docs separately + stale badges (`tests-236 passed`) | Built unified `nexus/` CLI (`audit-data`, `evaluate`, `build-v3`, `train-baselines`, `fetch-models`, `generate-reports`, `validate-results`) producing standardized 25-field JSON under [`experiments/results/canonical/`](../experiments/results/canonical/) and auto-syncing `README.md`, `RESULTS.md`, `dataset_card.md`, `model_card.md`. |
| **Dataset Forensic Audit & V3** | `746` rows in `test_clean` compressed to `66` templates with `41` priority conflicts and `18/66` (`27.3%`) skeleton leakage against `train_clean` | Preserved V2 immutably; built deduplicated, zero-conflict, group-isolated **Dataset V3** (`data/v3/`: `829/242/68/150`) with full `347`-group conflict adjudication log -> [`DATASET_FORENSIC_AUDIT.md`](DATASET_FORENSIC_AUDIT.md), [`DATASET_V3_SPECIFICATION.md`](DATASET_V3_SPECIFICATION.md), [`DATASET_V3_RESULTS.md`](DATASET_V3_RESULTS.md). |
| **Priority Classification & 7-Model Ladder** | Historical heuristic priority `36.5%` (`< 50.5%` always-medium) & no classical ML baseline comparison justifying Qwen2.5-0.5B | Evaluated 3-seed 7-model ladder + priority formulations on `v3/test` (`N=150`). Proved `Calibrated Linear SVM` (`4.29 MB`, `17.37 ms` P95, `86.67%` V3 / `88.87%` V2 cat acc, `0.046` ECE) dominates standalone generative `Qwen2.5-0.5B LoRA` (`53.89%`, `1,385 ms`) -> [`BASELINE_MODEL_COMPARISON.md`](BASELINE_MODEL_COMPARISON.md), [`PRIORITY_MODEL_RESEARCH.md`](PRIORITY_MODEL_RESEARCH.md). |
| **Model Artifacts & Non-Mock Neural Proof** | Missing weight binaries in git & mock-only smoke paths | Verified all 8 local weights + HF snapshot SHA-256s via `nexus fetch-models`, implemented atomic corrupted-download rejection, and executed genuine PyTorch `Qwen2.5-0.5B + LoRA` and `Hybrid V2` inference -> [`MODEL_ARTIFACT_REPRODUCIBILITY.md`](MODEL_ARTIFACT_REPRODUCIBILITY.md). |
| **Independent Human Validation** | Only `184` dev-exposed scenarios; external Human Eval V2 still at `0/300` | Preserved strict dev-vs-blind separation and honest `PENDING` blocking status -> [`INDEPENDENT_HUMAN_VALIDATION.md`](INDEPENDENT_HUMAN_VALIDATION.md). |
| **Safety Separation & Calibration** | Confounded urgency vs safety; generic `"uncalibrated_heuristic"` string on neural mode; false positives on educational fraud text | Separated 5-tier safety risk (`tier_1`..`tier_5`), fixed negative control regexes (`10/10` controls passed; `0` critical FN across all datasets), enforced `confidence_status`, plotted risk-coverage (`45.3%` cov at `100%` acc for `tau=0.7`) -> [`SAFETY_POLICY_REVALIDATION.md`](SAFETY_POLICY_REVALIDATION.md), [`CONFIDENCE_AND_ABSTENTION_REPORT.md`](CONFIDENCE_AND_ABSTENTION_REPORT.md). |
| **Cross-Platform, Docker, CI & Observability** | Root single-stage Dockerfile with `>` pip bug, missing Redis Compose service, plain text logs, incomplete Prometheus metrics | Multi-stage non-root `Dockerfile`, `redis:7.4-alpine` in `docker-compose.yml`, env-configurable `dashboard/next.config.js`, `.gitattributes` LF rules, `JsonLogFormatter`, 10 Prometheus metrics, live HTTP smoke, Python `3.10–3.12` CI matrix + CodeQL + Dependabot -> [`CROSS_PLATFORM_REPRODUCIBILITY.md`](CROSS_PLATFORM_REPRODUCIBILITY.md), [`DOCKER_PRODUCTION_HARDENING.md`](DOCKER_PRODUCTION_HARDENING.md), [`CI_QUALITY_AND_COMPATIBILITY.md`](CI_QUALITY_AND_COMPATIBILITY.md), [`OBSERVABILITY_ACCEPTANCE.md`](OBSERVABILITY_ACCEPTANCE.md). |
| **Repository Hygiene** | 4x duplicate `11.4 MB` tokenizers, pytest mutating tracked artifacts, `nexus-v1.0` legacy telemetry rows, hardcoded `file:///c:/Users/...` paths, `10/10` docs | `git rm` 9 duplicate tokenizer/vocab/merges files (`34.3 MB`), isolated `tests/test_extended.py` to `tmp_path`, archived 42 legacy telemetry rows, sanitized 35 docs, moved `FINAL_10_OUT_OF_10_*` to archive, added `CONTRIBUTING.md`/`CHANGELOG.md`/`SECURITY.md`/`CITATION.cff`/`docs/README.md` -> [`REPOSITORY_HYGIENE_AUDIT.md`](REPOSITORY_HYGIENE_AUDIT.md). |

---

## 3. Authoritative Final Verification Summary (Post-Final Edit)

| Gate | Command | Verified Result |
|---|---|---|
| **Full Test Suite & Coverage** | `.venv\Scripts\python.exe -m pytest -v --cov=src --cov=api --cov=nexus --cov-report=term-missing` | **251 passed, 1 skipped** (`61%` overall coverage; `0` failed) |
| **Ruff Lint Check** | `.venv\Scripts\python.exe -m ruff check src api nexus tests` | **PASS** (`All checks passed!`) |
| **Mypy Static Types** | `.venv\Scripts\python.exe -m mypy nexus src/utils/hashing.py src/inference/policy.py src/inference/rules.py --ignore-missing-imports --follow-imports=silent` | **PASS** (`Success: no issues found in 13 source files`) |
| **Canonical Validation** | `.venv\Scripts\python.exe -m nexus validate-results` | **PASS** |
| **Model Checksums & Real Inference** | `.venv\Scripts\python.exe -m nexus fetch-models` | **PASS** (8/8 local weights + HF snapshot SHA-256 ok; 2 real neural smoke passes ok) |
| **Security & Safety Audits** | `scripts/deployment/run_security_audit.py` + `run_multilingual_and_safety_audit.py` | **PASS** (`0` secrets, `100%` critical recall, `0.0` neg-control FPR) |
| **Live API & Next.js Dashboard** | Live `uvicorn api.main:app` HTTP probe + `dashboard && npm run build` | **PASS** (`/health`, `/ready`, `/live`, `/api/v1/predict`, 10 Prometheus metrics, Next `14.2.35` build ok) |
| **Python 3.14 Compatibility Subset** | `C:\Python314\python.exe -m pytest -v tests/test_multilingual_and_safety_regression.py` | **3 passed in 0.25s** |

### Open / Pending Items (Transparently Disclosed)
- **Independent Human Eval V2 (`N>=300`):** `PENDING` external blind human annotators (`0/300` sealed ready).
- **Standalone Priority 4-Class Classical Gate:** `v3_priority_gate_passed: false` in `priority_research_results.json` because TF-IDF LogReg misses 2/9 critical tickets on its raw softmax head (`77.78% < 95%`), though Hybrid Qwen+Lexical retrained on V3 hits `100.0%` critical recall and deterministic escalation achieves `100.0% (0 FN)` everywhere.
- **Model Promotion Status:** All Qwen2.5-0.5B checkpoints remain **`EXPERIMENTAL_NOT_PROMOTED`** until independent Human Eval V2 passes and LM serving justifies latency over `Calibrated Linear SVM`.
- **Multilingual Encoders (`xlm-roberta-base`, `muril-base-cased`):** `NOT_RUN_NO_OFFLINE_PRETRAINED_CACHE_AND_CPU_ONLY_HOST`.
- **`pip-audit` Advisory Findings:** `73` known CVEs flagged across 7 local packages (`certifi`, `diskcache`, `filelock`, `opentelemetry-api`, `pillow`, `setuptools`, `transformers 4.57.6`) documented in [`CI_QUALITY_AND_COMPATIBILITY.md`](CI_QUALITY_AND_COMPATIBILITY.md).
- **Local Container Execution:** `docker` CLI unavailable on Windows host; multi-stage build and Compose startup execute in CI (`docker-production-smoke`).
