# NEXUS-SLM: Multilingual Customer Support Intelligence & Safety-Gated Triage System

[![CI Pipeline](https://github.com/ASstyles/NEXUS-SLM/actions/workflows/ci.yml/badge.svg)](https://github.com/ASstyles/NEXUS-SLM/actions/workflows/ci.yml)
[![Python 3.10 | 3.11 | 3.12 | 3.13](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](pyproject.toml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)

NEXUS-SLM is a multilingual (English, Devanagari Hindi, and Romanized Hinglish) customer support triage platform combining **deterministic safety/policy guardrails**, **classical calibrated NLP baselines**, and **experimental Small Language Model (SLM) architectures** under a single unified evaluation pipeline (`python -m nexus`).

---

## System Architecture

```mermaid
flowchart LR
    A["Ticket Input\n(EN / Devanagari HI / Hinglish)"] --> B["Security & PII/Injection Filter\n(NFKC + Cf Strip + Redactor)"]
    B --> C["Language & Script Detection\n(Latin / Devanagari / Mixed)"]
    C --> D{"Inference Runtime\n(api/main.py)"}
    D -->|"Default CPU Path"| E["Heuristic Engine V3.1\n1.30 ms P95 (V5)"]
    D -->|"Classical ML Baseline"| F["Calibrated Linear SVM / Word+Char LR\n7.79–10.10 ms P95 / 4.29 MB"]
    D -->|"Neural Research"| G["Multilingual Transformer / Dual-Stream\n90–522 ms P95 / Low ECE"]
    E --> H["HumanEscalationPolicy V3.1\n6-Tier Safety Risk vs. Priority"]
    F --> H
    G --> H
    H --> I{"Confidence & Abstention Gate"}
    I -->|"High Risk / Low Conf / Parse Err"| J["Human Escalation + Audit Queue"]
    I -->|"Verified Safe Routine"| K["API + Prometheus /metrics\n+ Redis Rate Limiter + Dashboard"]
```

---

## Five Questions for Reviewers (< 5 Minutes)

1. **What problem does this solve and why does it matter?**
   Enterprise support streams mix English, Devanagari Hindi, and Romanized Hinglish alongside high-consequence financial fraud, physical safety hazards, legal demands, and Unicode/prompt-injection attacks. Naive keyword heuristics fail out-of-domain (`0.4010` Macro-F1 on real public V5 tickets), while unguarded generative SLMs misclassify or under-escalate risk at high CPU latency (`477–1,385 ms`).
2. **What distinguishes the research from standard fine-tuning or heuristic baselines?**
   NEXUS-SLM benchmarks deterministic heuristics, word/character linear models (`tfidf_char_lr`, `calibrated_linear_svm`), pretrained multilingual encoders (`Distil-mBERT`, `mBERT`, `XLM-RoBERTa`, `MuRIL`, `IndicBERTv2`, `HingRoBERTa`), and `ScriptAwareDualStreamClassifier` (fusing subword context with parallel UTF-8 byte & Unicode character CNN morphology and `16` explicit script-switching features plus an auxiliary safety-risk head), disaggregated strictly on `real_public_only` vs. `curated_stress` slices.
3. **Why was the dataset benchmark rebuilt across versions (`V1 -> V5`)?**
   A forensic audit uncovered massive duplication and stochastic priority noise in early synthetic splits (`test_clean`: `746` rows = `291` unique texts, `41` contradictory groups). We preserved immutable `V1–V4` archives, built leak-free adjudicated `V3`/`V4`, and constructed **Dataset V5** (`4,144` unique rows: `3,617` real public complaints/tweets across unseen-organization and post-`2023-07-01` temporal splits + `527` curated cross-script & safety challenge cases, `0` cross-split duplicates).
4. **How do the production safety policy and fallback architecture prevent high-risk failures?**
   Safety escalation (`HumanEscalationPolicy`) operates independently of neural confidence, normalizes text via Unicode `NFKC` + invisible `Cf` character stripping, separates 6-tier `safety_risk_tier` from SLA urgency, fails closed on low confidence, missing confidence, corrupt manifests (`/ready -> 503`), or strict rollback failures (`/model/rollback -> 503`), and never executes customer-facing actions automatically.
5. **What metrics are actually proven versus what validation stages remain pending?**
   - **Proven (`VERIFIED_BY_ARTIFACT` / `VERIFIED_BY_TEST`):** Dataset V5 integrity (`0` collisions), complete remote Kaggle `Tesla T4` execution of Stages 1–4 (`tokenizer_study.json`, `classical_baselines.json`, all `12` neural ladder candidates including `ScriptAwareDualStreamClassifier` across `MuRIL`/`IndicBERTv2`/`XLM-R`/`HingRoBERTa`, and all `25` controlled ablation runs + `5`-point learning curve) plus `3/5` multi-seed runs (`[42, 1337, 2026]` across `6` finalists, `47` checkpoints saved). `hing_roberta_cls` reaches `0.8635 ± 0.0043` Nat F1 and `0.8067 ± 0.0324` Unseen-Org F1 (significantly exceeding `calibrated_linear_svm` on both Natural $p_{\text{adj}} = 0.0335$ and Multilingual $p_{\text{adj}} = 0.0120$), while `dual_stream_gated_indicbert_v2` leads Multilingual (`0.7386` F1) and `dual_stream_gated_muril` outperforms classical word+char linear models on Devanagari (`+0.6093` F1, $p_{\text{adj}} = 0.0238$). Meanwhile, `tfidf_word_char_lr` (`0.8413` Nat F1 at `9.13 ms` P95 CPU latency) and `calibrated_linear_svm` (`0.8332` Nat F1 at `14.68 ms` P95) remain the overwhelmingly strongest sub-15ms CPU Pareto baselines (~`12–19x` faster than transformers). Red-team safety (`14/14` adversarial probes, `6/6` negative controls, `0` PII leaks), `300+` tests, and containerized CI pass.
   - **Pending / Blocked:** Multi-seed runs for seeds `[7, 99]` remain `PENDING` Kaggle free GPU quota reset (`2026-12-12T00:00:00Z`; `22,737s / 21,600s` weekly quota consumed completing v6–v11); **Human Eval V2 (`0/300` external annotations)** and **Shadow Pilot (`0` live production tickets)** remain `PENDING_EXTERNAL_DEPENDENCY` with zero fabricated data.

---

## What I Built, What I Measured, and What I Learned

- **What I Built:** A clean-room multilingual triage platform spanning leakage-audited Dataset V5 (`4,144` rows), Dual-Stream morphology+script neural architecture, statistically rigorous McNemar/Holm-Bonferroni/cluster-bootstrap validation, resumable Kaggle `NvidiaTeslaT4` GPU execution (`tar.xz` bundles + `--seed-subset`), fail-closed FastAPI microservice (`Redis` rate limiting, Prometheus metrics, Next.js dashboard), and RBAC double-blind Human Eval V2 + HMAC-pseudonymized Shadow Pilot pipelines.
- **What I Measured:** On real public V5 tickets (`N=750`), calibrated linear TF-IDF models achieve `0.8332–0.8413` Macro-F1 at `9.13–14.68 ms` P95 CPU latency (`12–19x` faster than encoder LoRA models). Across encoders, `hing_roberta_cls` reaches `0.8635 ± 0.0043` Nat F1 and `0.8067 ± 0.0324` Unseen-Org F1, `dual_stream_gated_indicbert_v2` peaks at `0.7386` Multilingual F1 (`87.50%` critical recall), and `dual_stream_gated_muril` yields `+0.5894` to `+0.6093` Devanagari Macro-F1 over linear baselines ($p_{\text{adj}} \le 0.0387$) — though adding dual-stream branches onto MuRIL did not significantly beat single-stream `muril_cls` overall on clean English or 3-seed means ($p = 0.871$ nat, $p = 1.0$ ml). Meanwhile, `qwen25_05b_hybrid_v2` exposes severe curated overfit (`0.7397` curated vs. `0.2926` real public multilingual).
- **What I Learned:** Disaggregating public vs. curated data prevents misleading benchmark averages; container dependency drift (`transformers 5.20.2` breaking MuRIL to `0.0645` F1 vs. `transformers==4.57.6` restoring `0.7505` val / `0.8443` Nat F1) silently corrupts pretrained encoders unless caught by invariant checks; and probabilistic classifiers still under-recall rare adversarial hazards without a deterministic policy & fail-closed escalation layer.

### 15-Minute Technical Reviewer Demo Walkthrough
```bash
# 1. Verify dataset integrity, zero leakage, and canonical benchmark sync (<15s)
python -m nexus audit-data && python -m nexus validate-results

# 2. Execute safety red-team probes & fail-closed security audit (<10s)
python scripts/evaluation/run_adversarial_red_team_v5.py && python scripts/deployment/run_security_audit.py

# 3. Verify Human Eval V2 honest PENDING state & Shadow Pilot test suite (<10s)
python scripts/data/human_eval_v2_manager.py validate
pytest tests/test_shadow_pilot.py tests/test_api_concurrency_and_failure.py -q
```

---

## 5-Minute Reviewer & Recruiter Evidence Navigator

| Area | Primary Artifact / Entry Point | Current Verified Status |
|---|---|---|
| **Transformation & Readiness Summary** | [`docs/FINAL_10_OF_10_BASELINE_AUDIT.md`](docs/FINAL_10_OF_10_BASELINE_AUDIT.md), [`docs/FINAL_RECRUITER_READINESS_REPORT.md`](docs/FINAL_RECRUITER_READINESS_REPORT.md), & [`docs/FINAL_10_OF_10_TRANSFORMATION_REPORT.md`](docs/FINAL_10_OF_10_TRANSFORMATION_REPORT.md) | `VERIFIED` — evidence-first scorecard; `NOT_RUN`/`PENDING` separated honestly |
| **Canonical Benchmarks (`V2–V5`)** | `python -m nexus validate-results` & [`docs/RESULTS.md`](docs/RESULTS.md) | `VERIFIED_BY_ARTIFACT` across `7` auto-synced documents |
| **Data Governance & Leakage (`N=4,144`)** | [`docs/DATASET_GOVERNANCE.md`](docs/DATASET_GOVERNANCE.md) & [`data/v5/dataset_v5_manifest.json`](data/v5/dataset_v5_manifest.json) | `VERIFIED_BY_TEST` (`0` cross-split duplicates / org / temporal leakage) |
| **Research & Statistical Validation** | [`docs/REMOTE_GPU_MODEL_LADDER_FINAL_REPORT.md`](docs/REMOTE_GPU_MODEL_LADDER_FINAL_REPORT.md), [`docs/FIVE_SEED_STATISTICAL_VALIDATION_REPORT.md`](docs/FIVE_SEED_STATISTICAL_VALIDATION_REPORT.md), & [`docs/KAGGLE_GPU_RECOVERY_REPORT.md`](docs/KAGGLE_GPU_RECOVERY_REPORT.md) | `PARTIAL` — Stages 1–4 + `3/5` GPU seeds (`[42, 1337, 2026]`) COMPLETE on Kaggle T4; seeds `[7, 99]` PENDING quota reset |
| **Security & Reproducibility** | [`docs/SECURITY_FINAL_ACCEPTANCE_REPORT.md`](docs/SECURITY_FINAL_ACCEPTANCE_REPORT.md) & [`docs/REPRODUCIBILITY_FINAL_REPORT.md`](docs/REPRODUCIBILITY_FINAL_REPORT.md) | `PASS` (`0` High Bandit findings, `0` `B310`, `trust_remote_code=False`, fail-closed `/ready` & `/model/rollback`) |
| **External Human Eval V2 & Pilot** | [`docs/HUMAN_EVAL_V2_FINAL_REPORT.md`](docs/HUMAN_EVAL_V2_FINAL_REPORT.md) & [`docs/REAL_WORLD_PILOT_FINAL_REPORT.md`](docs/REAL_WORLD_PILOT_FINAL_REPORT.md) | **`PENDING_EXTERNAL_DEPENDENCY`** (`0 / 300` human annotations, `0` pilot tickets) |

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

> **Remote GPU Evaluation (`best_backbone=muril` — Stages 1–4 Complete; Multi-Seed 3/5 Completed):** Natural (`N=3,363`) is 100% public human data (`real_public_*`); `multilingual/test.jsonl` (`N=190`) is explicitly reported both overall and disaggregated (`real_public_only` $n=73$ vs. `curated_stress` $n=117$). Completed Kaggle T4 seeds: `[42, 1337, 2026]`; remaining seeds `[7, 99]` are **PENDING** Kaggle GPU quota refresh (`2026-12-12T00:00:00Z`).

| Model / Engine | Status | Nat F1 | Unseen Org F1 | Future Time Acc / F1* | ML Overall F1 (Real / Curated) | Nat ECE / AURC | CPU P95 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Production Heuristic V3.1** | COMPLETED | 0.4010 | 0.4646 | 22.84% / 0.2058 | 0.4554 (0.212 / 0.504) | 0.305 / 0.536 | 2.27 |
| **TF-IDF Word (1-2) + LogReg** | COMPLETED | 0.8126 | 0.8124 | 75.13% / 0.2847 | 0.5524 (0.610 / 0.473) | 0.028 / 0.049 | 3.63 |
| **TF-IDF CharWB (3-5) + LogReg** | COMPLETED | 0.8243 | 0.7052 | 74.11% / 0.4079 | 0.6423 (0.763 / 0.564) | 0.054 / 0.050 | 5.38 |
| **TF-IDF Word+Char + LogReg** | COMPLETED | 0.8413 | 0.7543 | 73.60% / 0.2833 | 0.6310 (0.735 / 0.576) | 0.038 / 0.041 | 9.13 |
| **Calibrated Linear SVM** | COMPLETED | 0.8332 | 0.7977 | 75.13% / 0.2943 | 0.6023 (0.762 / 0.527) | 0.033 / 0.042 | 14.68 |
| **Qwen2.5-0.5B Hybrid V2 (Legacy)** | COMPLETED | 0.4298 | 0.4070 | 20.30% / 0.1618 | 0.6024 (0.293 / 0.740) | 0.344 / 0.334 | 476.95 |
| **Char-CNN + Script Stream** | COMPLETED | 0.7412 | 0.6452 | 74.62% / 0.3420 | 0.4616 (0.593 / 0.368) | 0.040 / 0.086 | 58.84 |
| **Distil-mBERT LoRA r=16** | COMPLETED | 0.7914 | 0.7883 | 78.17% / 0.3242 | 0.5060 (0.552 / 0.463) | 0.025 / 0.053 | 57.93 |
| **mBERT LoRA r=16** | COMPLETED | 0.8307 | 0.7401 | 76.65% / 0.3728 | 0.5316 (0.541 / 0.493) | 0.040 / 0.040 | 112.45 |
| **HingRoBERTa LoRA r=16** | COMPLETED | 0.8680 | 0.8397 | 77.66% / 0.3580 | 0.7242 (0.690 / 0.726) | 0.035 / 0.036 | 117.84 |
| **MuRIL LoRA r=16** | COMPLETED | 0.8443 | 0.7307 | 80.71% / 0.3899 | 0.7028 (0.675 / 0.707) | 0.030 / 0.041 | 113.86 |
| **IndicBERTv2 LoRA r=16** | COMPLETED | 0.8647 | 0.7364 | 79.70% / 0.4243 | 0.6889 (0.681 / 0.685) | 0.033 / 0.034 | 115.20 |
| **XLM-RoBERTa LoRA r=16** | COMPLETED | 0.8642 | 0.8308 | 80.20% / 0.4388 | 0.6805 (0.608 / 0.695) | 0.037 / 0.034 | 116.72 |
| **ScriptAwareDualStream (concat: muril)** | COMPLETED | 0.8403 | 0.7411 | 75.63% / 0.3214 | 0.7059 (0.770 / 0.680) | 0.049 / 0.041 | 178.69 |
| **ScriptAwareDualStream (gated: hing_roberta)** | COMPLETED | 0.8547 | 0.8070 | 78.17% / 0.4298 | 0.6986 (0.568 / 0.719) | 0.025 / 0.041 | 198.90 |
| **ScriptAwareDualStream (gated: indicbert_v2)** | COMPLETED | 0.8627 | 0.8091 | 77.66% / 0.4119 | 0.7386 (0.670 / 0.748) | 0.031 / 0.038 | 181.44 |
| **ScriptAwareDualStream (gated: muril)** | COMPLETED | 0.8438 | 0.7401 | 78.17% / 0.3704 | 0.7162 (0.742 / 0.699) | 0.036 / 0.040 | 176.73 |
| **ScriptAwareDualStream (gated: xlmr)** | COMPLETED | 0.8561 | 0.8074 | 81.73% / 0.4325 | 0.6543 (0.590 / 0.685) | 0.037 / 0.043 | 187.56 |

### Dataset V5 Multi-Seed Stability (3/5 Executed: `[42, 1337, 2026]`; Pending: `[7, 99]`)

| Model | Stochastic Init? | `N` Seeds | Nat Test Macro-F1 (Mean ± Std) | Unseen-Org Macro-F1 (Mean ± Std) | ML Test Macro-F1 (Mean ± Std) | Nat ECE / AURC |
|---|:---:|---:|---:|---:|---:|---:|
| **calibrated_linear_svm** | No (Convex Solver CV) | 3 | 0.8332 ± 0.0000 | 0.7977 ± 0.0000 | 0.6023 ± 0.0000 | 0.033 / 0.042 |
| **char_cnn_script_only** | Yes (Neural) | 3 | 0.7345 ± 0.0104 | 0.6979 ± 0.0475 | 0.4908 ± 0.0392 | 0.048 / 0.084 |
| **muril_cls** | Yes (Neural) | 3 | 0.8407 ± 0.0086 | 0.7389 ± 0.0416 | 0.7256 ± 0.0217 | 0.033 / 0.041 |
| **hing_roberta_cls** | Yes (Neural) | 3 | 0.8635 ± 0.0043 | 0.8067 ± 0.0324 | 0.7232 ± 0.0041 | 0.031 / 0.036 |
| **dual_stream_gated_muril** | Yes (Neural) | 3 | 0.8345 ± 0.0117 | 0.7390 ± 0.0191 | 0.7187 ± 0.0284 | 0.037 / 0.045 |
| **dual_stream_concat_muril** | Yes (Neural) | 3 | 0.8396 ± 0.0034 | 0.7715 ± 0.0331 | 0.7239 ± 0.0226 | 0.043 / 0.044 |

*Note on `v5_future_time` (`N=197`):* Composed 100% of post-2023-07-01 CFPB complaints covering 5 of 14 categories (`billing=129`, `fraud_report=52`, `account_access=9`, `payment_failure=4`, `account_closure=3`), so unweighted Macro-F1 penalizes sparse 3–4 row tail classes regardless of binary/top accuracy.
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

- **Flagship Transformation & Recruiter Reports:** [`FINAL_10_OF_10_BASELINE_AUDIT.md`](docs/FINAL_10_OF_10_BASELINE_AUDIT.md), [`FINAL_10_OF_10_TRANSFORMATION_REPORT.md`](docs/FINAL_10_OF_10_TRANSFORMATION_REPORT.md), [`FINAL_RECRUITER_READINESS_REPORT.md`](docs/FINAL_RECRUITER_READINESS_REPORT.md), [`RESEARCH_COMPLETION_REPORT.md`](docs/RESEARCH_COMPLETION_REPORT.md), [`RESEARCH_STATISTICAL_VALIDATION_REPORT.md`](docs/RESEARCH_STATISTICAL_VALIDATION_REPORT.md), [`HUMAN_EVAL_V2_FINAL_REPORT.md`](docs/HUMAN_EVAL_V2_FINAL_REPORT.md), [`REAL_WORLD_PILOT_FINAL_REPORT.md`](docs/REAL_WORLD_PILOT_FINAL_REPORT.md), [`SECURITY_FINAL_ACCEPTANCE_REPORT.md`](docs/SECURITY_FINAL_ACCEPTANCE_REPORT.md), [`REPRODUCIBILITY_FINAL_REPORT.md`](docs/REPRODUCIBILITY_FINAL_REPORT.md), [`FINAL_RECRUITER_AUDIT.md`](docs/FINAL_RECRUITER_AUDIT.md), [`FLAGSHIP_TRANSFORMATION_AUDIT.md`](docs/FLAGSHIP_TRANSFORMATION_AUDIT.md)
- **Data Integrity & Governance:** [`DATASET_GOVERNANCE.md`](docs/DATASET_GOVERNANCE.md), [`DATASET_V5_DATA_CARD.md`](docs/DATASET_V5_DATA_CARD.md), [`DATASET_V5_STATISTICAL_POWER_ANALYSIS.md`](docs/DATASET_V5_STATISTICAL_POWER_ANALYSIS.md), [`DATASET_FORENSIC_AUDIT.md`](docs/DATASET_FORENSIC_AUDIT.md), [`DATASET_V3_SPECIFICATION.md`](docs/DATASET_V3_SPECIFICATION.md), [`DATASET_V3_RESULTS.md`](docs/DATASET_V3_RESULTS.md), [`dataset_card.md`](docs/dataset_card.md)
- **Research, Models & Safety:** [`KAGGLE_GPU_RECOVERY_REPORT.md`](docs/KAGGLE_GPU_RECOVERY_REPORT.md), [`REMOTE_GPU_MODEL_LADDER_FINAL_REPORT.md`](docs/REMOTE_GPU_MODEL_LADDER_FINAL_REPORT.md), [`FIVE_SEED_STATISTICAL_VALIDATION_REPORT.md`](docs/FIVE_SEED_STATISTICAL_VALIDATION_REPORT.md), [`RESEARCH_GAP_AND_NOVELTY.md`](docs/RESEARCH_GAP_AND_NOVELTY.md), [`EXPERIMENTAL_PROTOCOL.md`](docs/EXPERIMENTAL_PROTOCOL.md), [`BASELINE_MODEL_COMPARISON.md`](docs/BASELINE_MODEL_COMPARISON.md), [`PRIORITY_MODEL_RESEARCH.md`](docs/PRIORITY_MODEL_RESEARCH.md), [`MODEL_ARTIFACT_REPRODUCIBILITY.md`](docs/MODEL_ARTIFACT_REPRODUCIBILITY.md), [`CONFIDENCE_AND_ABSTENTION_REPORT.md`](docs/CONFIDENCE_AND_ABSTENTION_REPORT.md), [`SAFETY_POLICY_REVALIDATION.md`](docs/SAFETY_POLICY_REVALIDATION.md), [`INDEPENDENT_VALIDATION_PROTOCOL.md`](docs/INDEPENDENT_VALIDATION_PROTOCOL.md), [`INDEPENDENT_HUMAN_VALIDATION.md`](docs/INDEPENDENT_HUMAN_VALIDATION.md), [`REAL_WORLD_PILOT_PROTOCOL.md`](docs/REAL_WORLD_PILOT_PROTOCOL.md), [`model_card.md`](docs/model_card.md)
- **Security, Engineering & Ops:** [`SECURITY_ACCEPTANCE_REPORT.md`](docs/SECURITY_ACCEPTANCE_REPORT.md), [`REPRODUCIBILITY_REPORT.md`](docs/REPRODUCIBILITY_REPORT.md), [`CROSS_PLATFORM_REPRODUCIBILITY.md`](docs/CROSS_PLATFORM_REPRODUCIBILITY.md), [`CI_QUALITY_AND_COMPATIBILITY.md`](docs/CI_QUALITY_AND_COMPATIBILITY.md), [`DOCKER_PRODUCTION_HARDENING.md`](docs/DOCKER_PRODUCTION_HARDENING.md), [`OBSERVABILITY_ACCEPTANCE.md`](docs/OBSERVABILITY_ACCEPTANCE.md), [`REPOSITORY_HYGIENE_AUDIT.md`](docs/REPOSITORY_HYGIENE_AUDIT.md)
