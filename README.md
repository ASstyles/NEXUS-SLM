# NEXUS-SLM: Multilingual Customer Support Intelligence & Safety-Gated Triage System

[![CI Pipeline](https://github.com/ASstyles/NEXUS-SLM/actions/workflows/ci.yml/badge.svg)](https://github.com/ASstyles/NEXUS-SLM/actions/workflows/ci.yml)
[![Python 3.10 | 3.11 | 3.12 | 3.13](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](pyproject.toml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)

NEXUS-SLM is a multilingual (English, Devanagari Hindi, and Romanized Hinglish) customer support triage platform combining **deterministic safety/policy guardrails**, **classical calibrated NLP baselines**, and **experimental Small Language Model (SLM) architectures** under a single unified evaluation pipeline (`python -m nexus`).

---

## System Architecture

```mermaid
flowchart LR
    A["Incoming Ticket\n(EN / HI / HG)"] --> B["Security & Injection Filter\n(src/utils/security.py)"]
    B --> C{"Inference Runtime\n(api/main.py)"}
    C -->|"Default CPU Path"| D["Heuristic Engine V3.1\n0.27–0.38 ms P95 / 0 MB"]
    C -->|"ML Supervised Baseline"| E["Calibrated Linear SVM\n7.36–10.10 ms P95 / 4.29 MB"]
    C -->|"Experimental SLM"| F["Hybrid Qwen2.5-0.5B + Lexical\n288.8 ms P95 / Unpromoted"]
    D --> G["HumanEscalationPolicy V3.1\n5-Tier Safety Risk vs Operational Priority"]
    E --> G
    F --> G
    G --> H["PredictResponse + Prometheus /metrics\n+ Redis Sliding-Window Rate Limiter"]
```

---

## Key Recovery Findings & Current Reality

Following an independent external audit ([`docs/CLAUDE_AUDIT_REPRODUCTION.md`](docs/CLAUDE_AUDIT_REPRODUCTION.md)), a complete engineering and data-integrity recovery established:

1. **Historical V2 Clean Test Redundancy & Label Noise:** `data/v2_clean_template_grouped/test_clean.jsonl` (`N=746` rows) contains only `291` unique raw texts and `66` template skeletons, with `41 / 291` contradictory priority ground truths caused by stochastic label sampling in `generate_dataset_v2.py` (making an always-medium baseline score `50.54%`).
2. **Dataset Version 3 (`data/v3/`):** Built from deduplicated, rubric-adjudicated clusters (`1,289` total rows -> `train=829`, `val=242`, `cal=68`, `test=150`), enforcing `0` duplicates, `0` priority/escalation label conflicts, and `0` cross-split template skeleton leakage.
3. **Baseline vs. SLM Cost-Benefit Verdict:** Across 3 seeds on `v3/test`, **Calibrated Linear SVM (`4.29 MB`, `7.98 ms P95`)** achieves `86.67%` category accuracy (`0.0460` Cat ECE, `0.0506` Prio ECE) and `88.87%` on historical `test_clean` — outperforming standalone generative **Qwen2.5-0.5B LoRA (`53.89%` category accuracy, `1,385 ms P95`)** by `+34.98 pp`. Hybrid frozen Qwen+Lexical V2 achieves `88.89% ± 1.13%` (`+2.22 pp` over Linear SVM) at `~36x` higher CPU latency (`288.78 ms` full backbone P95) and `5.8x` higher peak RSS (`2,429.9 MB` vs `421.2 MB`), so all Qwen candidates remain **`EXPERIMENTAL_NOT_PROMOTED`**.
4. **Dataset V5 Out-of-Distribution Reality & Research Status:** On real public tickets (`data/v5/natural/test.jsonl`, `N=750`), **Production Heuristic V3.1** drops to `0.4010` Category Macro-F1 while **Calibrated Linear SVM** sustains `0.8332` (`10.10 ms` P95). Script-aware dual-stream transformer encoders (`XLM-R`, `MuRIL`, `IndicBERTv2`, `HingRoBERTa`, `ScriptAwareDualStreamClassifier`) are implemented and packaged for remote GPU execution (`NOT_RUN` locally on CPU safety constraints), while independent external **Human Eval V2 (`N>=300`)** and real-world pilot metrics remain **`PENDING`** human annotator intake.

---

## 5-Minute Reviewer & Recruiter Evidence Navigator

| Area | Primary Artifact / Entry Point | Current Verified Status |
|---|---|---|
| **Full Audit & Evidence Scorecard** | [`docs/FINAL_RECRUITER_AUDIT.md`](docs/FINAL_RECRUITER_AUDIT.md) & [`docs/FLAGSHIP_TRANSFORMATION_AUDIT.md`](docs/FLAGSHIP_TRANSFORMATION_AUDIT.md) | `VERIFIED` — explicit evidence labels (`NOT_RUN` / `PENDING` separated) |
| **Canonical Benchmarks (`V2–V5`)** | `python -m nexus validate-results` & [`docs/RESULTS.md`](docs/RESULTS.md) | `VERIFIED_BY_ARTIFACT` across `7` auto-synced documents |
| **Data Governance & Leakage (`N=4,144`)** | [`docs/DATASET_GOVERNANCE.md`](docs/DATASET_GOVERNANCE.md) & [`data/v5/dataset_v5_manifest.json`](data/v5/dataset_v5_manifest.json) | `VERIFIED_BY_TEST` (`0` cross-split duplicates / org / temporal leakage) |
| **Dual-Stream Research & Remote GPU** | [`docs/RESEARCH_GAP_AND_NOVELTY.md`](docs/RESEARCH_GAP_AND_NOVELTY.md) & [`scripts/training/run_remote_research_v5.py`](scripts/training/run_remote_research_v5.py) | `3/11+` local CPU-safe checkpoints completed; GPU ladder **`NOT_RUN`** |
| **Security & Reproducibility** | [`docs/SECURITY_ACCEPTANCE_REPORT.md`](docs/SECURITY_ACCEPTANCE_REPORT.md) & [`docs/REPRODUCIBILITY_REPORT.md`](docs/REPRODUCIBILITY_REPORT.md) | `PASS` (`0` High Bandit findings, fail-closed prod CORS/keys/salt) |
| **External Human Eval V2 & Pilot** | [`docs/INDEPENDENT_VALIDATION_PROTOCOL.md`](docs/INDEPENDENT_VALIDATION_PROTOCOL.md) & [`docs/REAL_WORLD_PILOT_PROTOCOL.md`](docs/REAL_WORLD_PILOT_PROTOCOL.md) | **`PENDING_EXTERNAL_DEPENDENCY`** (`0 / 300` human annotations, `0` pilot tickets) |

---

## Authoritative Benchmark Summary

All numbers below are auto-generated directly from canonical JSON artifacts (`experiments/results/canonical/`) via `python -m nexus generate-reports`. Do not edit manually.

<!-- SYNC:RESULTS_SUMMARY:START -->
**Historical Synthetic Test (`v2_clean_template_grouped`):** `data/v2_clean_template_grouped/test_clean.jsonl` (`N=746` rows, `291` unique raw texts, `66` template clusters; LF SHA-256 `7e32c5111284db50...`, Logical SHA-256 `d5c8b4f75ef645c3...`)  
**Exact Language Support Counts (`test_clean`):** English `246`, Hindi (Devanagari) `178`, Hinglish (Romanized) `322`  
**Deduplicated Adjudicated V3 Test (`data/v3/test.jsonl`):** `N=150` unique rows (`150` independent groups, 0 label conflicts; LF SHA-256 `7c39ee5cdb4fabaa...`)  
**Archive Notice:** Superseded historical runs (`Policy V1`, pre-PR#4 `13:47Z`, and double-adapter contaminated `scratch_merged_qwen`) are preserved immutably under [`experiments/results/archive_v1/`](experiments/results/archive_v1/ARCHIVE_MANIFEST.json).

### Historical Locked Synthetic Test (`test_clean.jsonl`, $N=746$ rows / $291$ unique texts)

| Metric | Heuristic Policy V1 (Archive) | Heuristic Policy V2 (Refined) | Current Hardened Heuristic V3.1 | Qwen2.5-0.5B LoRA (True Uncontaminated Base) |
|---|---:|---:|---:|---:|
| **Category Accuracy** | 57.51% | 57.51% | **92.63%** | 53.89% |
| - Cluster Bootstrap 95% CI | — | — | [83.92%, 99.86%] | [40.28%, 66.86%] |
| **Category Macro-F1** | 0.6516 | 0.6516 | **0.9300** | 0.5375 |
| **Priority Accuracy** *(50.54% Always-Medium)* | 35.79% | 36.46% | 42.49% | **44.24%** |
| **Priority Macro-F1** | 0.3816 | 0.3827 | **0.3820** | 0.2491 |
| **Language ID Accuracy** | 81.23% | 81.23% | **94.64%** | 84.58% |
| **High-Risk Escalation Recall** | 100.00% (0 FN) | 84.69% (32 FN) | 85.17% (31 FN*) | 100.00% (0 FN, conf=null) |
| **Critical Priority Recall** | 100.00% (0 FN) | 100.00% (0 FN) | **100.00% (0 FN)** | **100.00% (0 FN)** |
| **Overall Escalation Rate** | 100.00% | 70.64% | **72.92%** | 100.00% (Rule 12 conservative) |
| **Direct CPU P50 / P95 Latency** | ~0.04 ms | 0.04 / 0.18 ms | **0.148 / 0.590 ms** | 1006.3 / 1384.6 ms |

*Note on `test_clean` false negatives:* 19 of the non-critical FN rows are stochastic label noise injected by `generate_dataset_v2.py` (random 10% priority flip on routine queries); critical safety recall is **100.00% (0 FN)**.

### Development-Exposed Human Scenario Audit ($N=184$ Active + $16$ Pending)

| Metric | Heuristic V1 ($N=184$) | Refined Policy V2 ($N=184$) | Hardened Policy V3.1 ($N=184$) |
|---|---:|---:|---:|
| **Category Accuracy / Macro-F1** | 56.52% / 0.5965 | 60.33% / 0.6278 | **87.50% / 0.8814** |
| **Priority Accuracy / Macro-F1** | 51.09% / 0.5280 | 59.78% / 0.6519 | **63.59% / 0.6763** |
| **Language Accuracy (EN 80 / HI 46 / HG 58)** | 97.28% | 97.28% | **99.46%** |
| **Overall Escalation Rate** | 100.00% | 58.70% | **63.04%** |
| **High-Risk Recall / FN** | 100.00% (0 FN) | 85.71% (9 FN) | 92.06% (5 FN) |
| **Critical Safety Recall** | 100.00% (0 FN) | 100.00% (0 FN) | **100.00% (0 FN)** |

### Dataset V3 Baseline Ladder (`data/v3/test.jsonl`, $N=150$, Zero Duplicates & Zero Label Conflicts, 3 Seeds)

| Model / Engine | Cat Acc (Mean±Std) | Cat Macro-F1 | Prio Acc (Mean±Std) | Prio Macro-F1 | Lang Acc | P95 Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| **Majority Class Baseline** | 6.67% | 0.0089 | 39.33% | 0.1411 | 42.67% | 0.000 |
| **TF-IDF Word (1-2) + LogReg** | 78.00% ± 0.00% | 0.7687 ± 0.0000 | 62.67% ± 0.00% | 0.6536 ± 0.0000 | 96.00% | 1.58 |
| **TF-IDF CharWB (3-5) + LogReg** | 86.67% ± 0.00% | 0.8623 ± 0.0000 | 71.33% ± 0.00% | 0.7708 ± 0.0000 | 95.33% | 2.47 |
| **TF-IDF Word+Char + LogReg** | 84.67% ± 0.00% | 0.8409 ± 0.0000 | 70.67% ± 0.00% | 0.7771 ± 0.0000 | 97.33% | 3.33 |
| **Calibrated Linear SVM** | 86.67% ± 0.00% | 0.8646 ± 0.0000 | 72.00% ± 0.00% | 0.7741 ± 0.0000 | 98.67% | 7.98 |
| **Production Heuristic V3.1** | 94.67% | 0.9414 | 73.33% | 0.7699 | 98.00% | 0.269 |
| **Hybrid Qwen2.5-0.5B + Lexical V2** | 88.89% ± 1.13% | 0.8847 ± 0.0105 | 72.89% ± 0.31% | 0.8033 ± 0.0017 | 97.33% | 288.78 |

*Note on `Production Heuristic V3.1` on `v3/test`:* `94.67%` reflects `2026-11-28` regex hardening after V3 error inspection (pre-hardening `2026-11-25` scored `64.00%`); on unseen V4 (`77.08%`) and V5 natural (`40.10%` Macro-F1), regex generalization degrades sharply.

### Dataset V4 Baseline Ladder (`data/v4/test.jsonl`, $N=144$ Conflict-Free Rubric V4.0.0 Test)

| Model / Engine | Cat Acc (Mean±Std) | Cat Macro-F1 | Prio Acc (Mean±Std) | Prio Macro-F1 | HR Recall | HR Precision | P95 Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Majority Class Baseline** | 9.03% | 0.0118 | 58.33% | 0.1842 | 100.00% | 34.27% | 0.000 |
| **TF-IDF Word (1-2) + LogReg** | 79.17% ± 0.00% | 0.7955 ± 0.0000 | 70.14% ± 0.00% | 0.6976 ± 0.0000 | 95.92% | 38.52% | 1.66 |
| **TF-IDF CharWB (3-5) + LogReg** | 85.42% ± 0.00% | 0.8548 ± 0.0000 | 66.67% ± 0.00% | 0.6911 ± 0.0000 | 95.92% | 40.52% | 1.68 |
| **TF-IDF Word+Char + LogReg** | 84.72% ± 0.00% | 0.8502 ± 0.0000 | 72.22% ± 0.00% | 0.7438 ± 0.0000 | 95.92% | 40.87% | 3.92 |
| **Calibrated Linear SVM** | 83.33% ± 0.00% | 0.8342 ± 0.0000 | 71.53% ± 0.00% | 0.6977 ± 0.0000 | 95.92% | 40.52% | 7.36 |
| **Production Heuristic V3.1** | 77.08% | 0.7900 | 64.58% | 0.6780 | 95.92% | 48.45% | 0.377 |
| **Hybrid Qwen2.5-0.5B + Lexical V2** | 85.65% ± 0.87% | 0.8582 ± 0.0089 | 71.76% ± 1.31% | 0.7319 ± 0.0060 | 93.88% | 41.07% | 288.78 |

### Dataset V5 Benchmark Summary (`data/v5/`, $N=4144$ Unique: Natural 3363 + Multilingual 577 + Challenge 204)

> **Scope & Status Disclosure:** Natural (`N=3,363`) is 100% public human data (`real_public_*`); `multilingual/test.jsonl` (`N=190`) blends `73` `real_public_*` rows with `117` curated cross-script stress rows (`curated_multilingual_stress_v5`). `Char-CNN+Script`, `Distil-mBERT`, and `mBERT` are single-seed (`seed=42`) local checkpoints; `XLM-RoBERTa`, `MuRIL`, `IndicBERTv2`, `HingRoBERTa`, `ScriptAwareDualStreamClassifier` fusions, ablations, and 5-seed runs remain **`NOT_RUN`** (packaged for remote GPU execution).

| Model / Engine | Status | Nat Test (`N=750`) Cat F1 | Unseen Org (`N=270`) Cat F1 | Future Time (`N=197`) Acc / F1* | ML Test (`N=190`) Cat F1 | Challenge (`N=204`) Prio F1 | CPU P95 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Production Heuristic V3.1** | VERIFIED_BY_ARTIFACT | 0.4010 | 0.4646 | 22.84% / 0.2058 | 0.4554 | 0.2341 | 1.29 |
| **TF-IDF Word (1-2) + LogReg** | VERIFIED_BY_ARTIFACT | 0.8126 | 0.8124 | 75.13% / 0.2847 | 0.5524 | 0.3044 | 2.46 |
| **TF-IDF CharWB (3-5) + LogReg** | VERIFIED_BY_ARTIFACT | 0.8243 | 0.7052 | 74.11% / 0.4079 | 0.6423 | 0.3622 | 4.60 |
| **TF-IDF Word+Char + LogReg** | VERIFIED_BY_ARTIFACT | 0.8413 | 0.7543 | 73.60% / 0.2833 | 0.6310 | 0.3124 | 7.79 |
| **Calibrated Linear SVM** | VERIFIED_BY_ARTIFACT | 0.8332 | 0.7977 | 75.13% / 0.2943 | 0.6023 | 0.3308 | 10.10 |
| **Qwen2.5-0.5B Hybrid V2 (Legacy Head)** | VERIFIED_BY_ARTIFACT | 0.4298 | 0.4070 | 20.30% / 0.1618 | 0.6024 | 0.3517 | 476.95 |
| **Char-CNN + Script Stream (No Encoder)** | VERIFIED_BY_ARTIFACT (seed 42) | 0.6912 | 0.6771 | 77.66% / 0.3602 | 0.4329 | 0.2247 | 22.83 |
| **Distil-mBERT LoRA r=16** | VERIFIED_BY_ARTIFACT (seed 42) | 0.8133 | 0.7745 | 78.68% / 0.4230 | 0.4934 | 0.2892 | 90.23 |
| **mBERT LoRA r=16** | VERIFIED_BY_ARTIFACT (seed 42) | 0.8486 | 0.7330 | 82.74% / 0.3399 | 0.5495 | 0.3778 | 521.87 |
| **XLM-RoBERTa / MuRIL / IndicBERTv2 / HingRoBERTa (Single-Stream)** | `NOT_RUN` (Remote GPU Ready) | — | — | — | — | — | — |
| **ScriptAwareDualStreamClassifier (Gated / Residual / Attention) + 5-Seed + Ablations** | `NOT_RUN` (Remote GPU Ready) | — | — | — | — | — | — |

*Note on `v5_future_time` (`N=197`):* Composed 100% of post-2023-07-01 CFPB complaints covering 5 of 14 categories (`billing=129`, `fraud_report=52`, `account_access=9`, `payment_failure=4`, `account_closure=3`), so unweighted Macro-F1 penalizes sparse 3–4 row tail classes even when accuracy is ~82.7%.
<!-- SYNC:RESULTS_SUMMARY:END -->

For per-class metrics, confusion matrices, cluster bootstrap 95% confidence intervals, and archived superseded runs, see [`docs/RESULTS.md`](docs/RESULTS.md).

---

## Quick Start & Canonical Reproduction

### 1. Environment Setup (Linux / macOS / Windows)

```bash
git clone https://github.com/ASstyles/NEXUS-SLM.git
cd NEXUS-SLM
python -m venv .venv

# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.5.0,<2.16.0"
pip install -e ".[dev]"
pip check

# Optional isolated inference/training extras (see docs/DEPENDENCY_AND_LOCKFILE_POLICY.md):
#   pip install -e ".[neural]"
#   pip install -e ".[test,onnx]"
#   pip install --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu --prefer-binary -e ".[test,llamacpp]"
```

### 2. Canonical CLI (`python -m nexus`)

```bash
# Forensic dataset duplicate, leakage, and effective sample size audit across 24 corpora
python -m nexus audit-data

# Canonical evaluations (produce standardized 25-field JSON under experiments/results/canonical/)
python -m nexus evaluate --dataset synthetic-test --engine heuristic
python -m nexus evaluate --dataset human-development --engine heuristic
python -m nexus evaluate --dataset synthetic-test --engine qwen
python -m nexus evaluate --dataset v3-test --engine heuristic
python -m nexus evaluate --dataset v3-test --engine qwen-hybrid

# Train 7-model 3-seed baseline ladder & priority formulation experiments on Dataset V3
python -m nexus train-baselines

# Verify local/remote SHA-256 model manifests and run real neural smoke inference
python -m nexus fetch-models

# Regenerate README/docs benchmark tables & validate invariants + documentation consistency
python -m nexus generate-reports
python -m nexus validate-results

# Validate remote GPU experiment config & V5 manifest safely (no local GPU/CPU training)
python scripts/training/run_remote_research_v5.py --validate-only
```

### 3. Production API & Docker Compose Stack (API + Redis + Next.js Dashboard)

```bash
# Local development API server (with structured JSON logging)
uvicorn api.main:app --host 0.0.0.0 --port 8000

# Full Docker Compose stack (Redis 7.4 Alpine + FastAPI + Next.js Dashboard)
docker compose up --build
```

---

## Documentation Directory

Browse [`docs/README.md`](docs/README.md) for the full documentation map, including:

- **Flagship Audits & Evidence:** [`FINAL_RECRUITER_AUDIT.md`](docs/FINAL_RECRUITER_AUDIT.md), [`FLAGSHIP_TRANSFORMATION_AUDIT.md`](docs/FLAGSHIP_TRANSFORMATION_AUDIT.md), [`FINAL_ENGINEERING_RECOVERY_REPORT.md`](docs/FINAL_ENGINEERING_RECOVERY_REPORT.md), [`CLAUDE_AUDIT_REPRODUCTION.md`](docs/CLAUDE_AUDIT_REPRODUCTION.md)
- **Data Integrity & Governance:** [`DATASET_GOVERNANCE.md`](docs/DATASET_GOVERNANCE.md), [`DATASET_V5_DATA_CARD.md`](docs/DATASET_V5_DATA_CARD.md), [`DATASET_V5_STATISTICAL_POWER_ANALYSIS.md`](docs/DATASET_V5_STATISTICAL_POWER_ANALYSIS.md), [`DATASET_FORENSIC_AUDIT.md`](docs/DATASET_FORENSIC_AUDIT.md), [`DATASET_V3_SPECIFICATION.md`](docs/DATASET_V3_SPECIFICATION.md), [`DATASET_V3_RESULTS.md`](docs/DATASET_V3_RESULTS.md), [`dataset_card.md`](docs/dataset_card.md)
- **Research, Models & Safety:** [`RESEARCH_GAP_AND_NOVELTY.md`](docs/RESEARCH_GAP_AND_NOVELTY.md), [`EXPERIMENTAL_PROTOCOL.md`](docs/EXPERIMENTAL_PROTOCOL.md), [`BASELINE_MODEL_COMPARISON.md`](docs/BASELINE_MODEL_COMPARISON.md), [`PRIORITY_MODEL_RESEARCH.md`](docs/PRIORITY_MODEL_RESEARCH.md), [`MODEL_ARTIFACT_REPRODUCIBILITY.md`](docs/MODEL_ARTIFACT_REPRODUCIBILITY.md), [`CONFIDENCE_AND_ABSTENTION_REPORT.md`](docs/CONFIDENCE_AND_ABSTENTION_REPORT.md), [`SAFETY_POLICY_REVALIDATION.md`](docs/SAFETY_POLICY_REVALIDATION.md), [`INDEPENDENT_VALIDATION_PROTOCOL.md`](docs/INDEPENDENT_VALIDATION_PROTOCOL.md), [`INDEPENDENT_HUMAN_VALIDATION.md`](docs/INDEPENDENT_HUMAN_VALIDATION.md), [`REAL_WORLD_PILOT_PROTOCOL.md`](docs/REAL_WORLD_PILOT_PROTOCOL.md), [`model_card.md`](docs/model_card.md)
- **Security, Engineering & Ops:** [`SECURITY_ACCEPTANCE_REPORT.md`](docs/SECURITY_ACCEPTANCE_REPORT.md), [`REPRODUCIBILITY_REPORT.md`](docs/REPRODUCIBILITY_REPORT.md), [`CROSS_PLATFORM_REPRODUCIBILITY.md`](docs/CROSS_PLATFORM_REPRODUCIBILITY.md), [`CI_QUALITY_AND_COMPATIBILITY.md`](docs/CI_QUALITY_AND_COMPATIBILITY.md), [`DOCKER_PRODUCTION_HARDENING.md`](docs/DOCKER_PRODUCTION_HARDENING.md), [`OBSERVABILITY_ACCEPTANCE.md`](docs/OBSERVABILITY_ACCEPTANCE.md), [`REPOSITORY_HYGIENE_AUDIT.md`](docs/REPOSITORY_HYGIENE_AUDIT.md)
