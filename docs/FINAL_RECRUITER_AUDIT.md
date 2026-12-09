# NEXUS-SLM — Final Independent Technical & Recruiter Readiness Audit

> **[HISTORICAL / SUPERSEDED]** Preserved for historical audit lineage. For the authoritative current audit and scorecard, see [`FINAL_10_OF_10_EVIDENCE_AUDIT.md`](FINAL_10_OF_10_EVIDENCE_AUDIT.md).

> **Branch:** `sprint/flagship-ml-research-transformation` | **Hardware Policy:** Local CPU-only safety enforced (16 GB Windows laptop; zero unapproved local neural training)  
> **Zero-Fabrication Posture:** Every claim below is tagged with explicit verification evidence. Unrun GPU experiments are labeled **`NOT_RUN`**; unstaffed human evaluations and real enterprise traffic are labeled **`PENDING_EXTERNAL_DEPENDENCY`**. **`docs/RESEARCH_PAPER.md` is intentionally withheld** until remote GPU runs and external Human Eval V2 complete.

---

## 1. Authoritative Evidence-Tagged Scorecard (100-Point Technical Rubric)

Each domain separates **earned internally verified evidence** from **unearned external / remote GPU gates** (`0` unearned points awarded).

| Category | Max | Earned | Primary Evidence Status | Concrete Grounding & Honest Gaps |
|---|---:|---:|---|---|
| **1. Problem Clarity, Architecture & Pareto Honesty** | 10 | **9.5** | `VERIFIED_BY_ARTIFACT` / `INTERNALLY_REPRODUCED` | Rejects over-claiming generative Qwen (`53.89%`, `1,385 ms` P95) in favor of `Calibrated Linear SVM` (`86.67%` on `v3/test`, `0.8332` Macro-F1 on `v5_natural_test`, `7.98–10.10 ms` P95) + deterministic safety policy (`0` critical FN). `-0.5` until remote GPU dual-stream vs. Linear SVM Pareto frontier finishes. |
| **2. Single-Source Truth & Benchmark Consistency** | 10 | **10.0** | `VERIFIED_BY_TEST` / `VERIFIED_BY_ARTIFACT` | Reconciled `2026-11-25` vs `2026-11-28` heuristic shift across `README.md`, `BASELINE_MODEL_COMPARISON.md`, `DATASET_V3_RESULTS.md`, and `PRIORITY_MODEL_RESEARCH.md`; all `7` synced documents verified by `python -m nexus validate-results`. |
| **3. Dataset Governance, Leakage Prevention & Power** | 12 | **10.5** | `VERIFIED_BY_TEST` / `VERIFIED_BY_ARTIFACT` | Preserves V1–V4 immutably; Dataset V5 (`N=4,144`) enforces `0` exact/normalized/near-dup (`>=0.85`), `0` org overlap (`unseen_org=270`), temporal cutoff (`future_time>=2023-07-01`, `N=197`), & statistical power analysis (`82.9%` McNemar power on `v5_natural_test`). Discloses `117` curated stress rows inside `ml/test` (`190`) and historical `V5` `cal` single-row sparsity (`_assign_group_stratified` fixed for V5.1+). |
| **4. ML Research Contribution & Dual-Stream Design** | 14 | **8.0** | `VERIFIED_BY_TEST` / `NOT_RUN` (Remote GPU) | Implemented Unicode slot encoding (`encode_unicode_chars_batch`, removing Devanagari 3-byte truncation), dual byte+Unicode morphology + script-feature fusion (`ScriptAwareDualStreamClassifier`), auxiliary safety `risk_logit`, `enforce_devanagari_fallback=False` fair scoring, & verified NLP bibliography ([`RESEARCH_GAP_AND_NOVELTY.md`](RESEARCH_GAP_AND_NOVELTY.md)). Local `char_cnn`, `distil_mbert` (`0.8133` Nat F1), `mbert` (`0.8486` Nat F1) completed at `seed=42`; **`XLM-R`, `MuRIL`, `IndicBERTv2`, `HingRoBERTa`, fusions, ablations & 5-seed runs are `NOT_RUN`** (packaged for CUDA). |
| **5. Statistical Rigor, Calibration & Safety Separation** | 10 | **9.0** | `VERIFIED_BY_TEST` | Group-clustered bootstrap CIs, exact Wilson 95% CIs (now with explicit numerators on high-risk/critical/escalation recall), exact McNemar + Holm-Bonferroni, 15-bin ECE/Brier/AURC, `real_public_only` vs `curated_stress` slicing, and separate `policy_adjusted_metrics`. Multi-seed pairwise tests await remote GPU completion. |
| **6. Production Backend, API Hardening & Telemetry** | 12 | **11.5** | `VERIFIED_BY_TEST` / `VERIFIED_BY_CI` | FastAPI validation, `64 KB` payload cap, Redis Lua + failover sliding-window rate limiting, proxy-spoof resistance, UTC telemetry, `/artifacts` static mount removed (`404`), `POST /human-eval` protected by `verify_admin_access` + Pydantic `HumanReviewRequest`, `request_id` propagation fixed, fail-closed prod `allowed_origins=[]`. Live multi-container Redis runs in CI (`skipped` locally on Windows). |
| **7. Security, Privacy & MLOps Reproducibility** | 10 | **9.5** | `VERIFIED_BY_TEST` / `VERIFIED_BY_CI` | `0` High Bandit findings, `pip-audit` clean on runtime lockfile, `trust_remote_code: false`, unified Indian PII redactor (PAN, Aadhaar, UPI VPA, OTP, URL, Bearer, card, CVV, email, phone), prod `NEXUS_PSEUDONYM_SALT` enforcement, Trivy pinned (`0.58.2`), `cap_drop: [ALL]` + `no-new-privileges:true` in Compose. Linux container build verified in CI, not locally on Windows (`-0.5`). |
| **8. Independent External Human Evaluation (`V2`)** | 10 | **2.5** | `PENDING_EXTERNAL_DEPENDENCY` | Double-blind portal (`api/reviewer_portal.py`, `nexus/human_eval_portal.py`), Cohen's/weighted Kappa suite, duplicate/PII gates, and reviewer onboarding kit verified by tests. **`0 / 300` external annotations collected** — scoring strictly reflects infrastructure readiness only (`INDEPENDENTLY_VALIDATED = 0%`). |
| **9. Real-World Shadow Pilot Validation** | 8 | **2.0** | `PENDING_EXTERNAL_DEPENDENCY` | Passive async `ShadowPipeline`, PII pre-redactor, HMAC pseudonymization CLI, and 6 quantitative canary gates tested locally. **`0` pilot days, `0` live tickets** (`BLK-01..03` active) — **`REAL_WORLD_VALIDATED = false`**. |
| **10. Documentation Integrity & Reviewer Clarity** | 4 | **4.0** | `VERIFIED_BY_ARTIFACT` | Zero-fabrication audit trail ([`FLAGSHIP_TRANSFORMATION_AUDIT.md`](FLAGSHIP_TRANSFORMATION_AUDIT.md)), 5-minute README navigator, crystal separation of completed vs unrun/pending evidence. |
| **Total Earned Score (Evidence-Verified)** | **100** | **76.5 / 100** | — | **~95+/100 Engineering & Governance Readiness**; capped at **76.5** strictly because remote GPU experiments (**`-6.0`** neural completion) and external human/pilot validation (**`-13.5`** `PENDING_EXTERNAL_DEPENDENCY`) remain unexecuted by design on a local dev host. |

---

## 2. Explicit Inventory by Evidence Category

### `VERIFIED_BY_ARTIFACT` / `INTERNALLY_REPRODUCED`
- **V3 Baseline Ladder (`v3/test`, `N=150`):** `Production Heuristic V3.1` (`94.67%` Cat Acc, `0.269 ms` P95, post-hardening vs historical `2026-11-25` `64.00%`); `Calibrated Linear SVM` (`86.67%` Cat Acc, `0.8646` F1, `7.98 ms` P95, `0.0460` Cat ECE, `0.0506` Prio ECE); `Hybrid Qwen2.5-0.5B + Lexical V2` (`88.89% ± 1.13%` Cat Acc, `288.78 ms` full CPU P95, `2,429.9 MB` RSS — remains `EXPERIMENTAL_NOT_PROMOTED`).
- **V4 Unseen Ladder (`v4/test`, `N=144`):** `Heuristic V3.1` (`77.08%`, `0.7900` F1); `Calibrated Linear SVM` (`83.33%`, `0.8342` F1, `7.36 ms` P95); `TF-IDF CharWB LogReg` (`85.42%`, `1.68 ms` P95).
- **V5 Multi-Source Benchmarks (`N=4,144` unique):**
  - `Heuristic V3.1`: drops to **`0.4010`** Category Macro-F1 on `v5_natural_test` (`N=750`).
  - `Calibrated Linear SVM`: **`0.8332`** Cat Macro-F1 (`v5_natural_test`), **`0.7977`** (`v5_unseen_org`), **`75.13%`** Acc (`v5_future_time`), **`0.6023`** (`v5_multilingual_test`), **`10.10 ms`** CPU P95.
  - `mBERT LoRA r=16` (`seed=42`): `0.8486` (`v5_natural_test`), `82.74%` Acc (`v5_future_time`), `521.87 ms` CPU P95.
- **Safety Taxonomy Audit (`N=23`):** `100.0%` high-risk escalation recall (`0` FN, Wilson 95% CI `[0.8318, 1.0000]`), `0.0%` negative-control false positive rate (`experiments/artifacts/multilingual_and_safety_audit_v3.json`).

### `NOT_RUN` (Packaged Reproducibly for Remote CUDA GPU)
- Config & Entrypoint: [`configs/training/research_v5_remote_gpu.yaml`](../configs/training/research_v5_remote_gpu.yaml) & [`scripts/training/run_remote_research_v5.py`](../scripts/training/run_remote_research_v5.py) (`--validate-only` verified locally).
- Pending models & analyses recorded in [`experiments/artifacts/research_v5/experiment_status.json`](../experiments/artifacts/research_v5/experiment_status.json): `hing_roberta_cls`, `muril_cls`, `indicbert_v2_cls`, `xlmr_cls`, all `ScriptAwareDualStreamClassifier` fusions (`concat`, `gated`, `attention`, `residual`), component/DAPT/sequence-length/learning-curve ablations (`ablations_and_curves.json`), `multiseed_runs.json`, and `statistical_validation_report.json`.

### `PENDING_EXTERNAL_DEPENDENCY`
- **Human Eval V2:** `0 / 300` independently authored & blind-adjudicated scenarios (`experiments/artifacts/human_eval_v2_validation_status.json` -> `PENDING`).
- **Real-World Shadow Pilot:** `0` observation days / `0` live tickets; blocked by `BLK-01_UNAUTHORISED_TICKET_ACCESS`, `BLK-02_PROD_CLUSTER_UNPROVISIONED`, and `BLK-03_REVIEWER_ROSTER_UNASSIGNED` (`experiments/artifacts/pilot_metrics.json`).

---

## 3. Research Paper Decision (`docs/RESEARCH_PAPER.md`)

`docs/RESEARCH_PAPER.md` is **withheld** under strict scientific-integrity rules (`Section 12` & `Section 16 #9`): writing a manuscript before `XLM-R`, `MuRIL`, `IndicBERTv2`, `HingRoBERTa`, `ScriptAwareDualStreamClassifier` 5-seed runs, and `Human Eval V2` ($N \ge 300$) finish would require placeholder or speculative empirical tables. Once a CUDA GPU run completes `scripts/training/run_remote_research_v5.py --stage all` and external `Human Eval V2` is sealed, every artifact needed for paper generation is automatically produced in `experiments/artifacts/research_v5/statistical_validation_report.json`.
