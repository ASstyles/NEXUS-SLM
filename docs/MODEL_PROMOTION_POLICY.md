# NEXUS-SLM Model Promotion & Serving Governance Policy

> **Status:** Active Governance Policy (`policy_version = "v5.0.0"`)
> **Enforcement Entry Points:** [`nexus/validate.py`](../nexus/validate.py), [`nexus/statistical_postprocess.py`](../nexus/statistical_postprocess.py), [`api/main.py`](../api/main.py)

---

## 1. Core Governing Principle

**No experimental neural or hybrid model becomes the production default solely by winning a single aggregate F1 or accuracy metric.** Every promotion candidate must simultaneously clear pre-declared **generalization**, **calibration/abstention**, **safety**, **multilingual equity**, **compute/latency efficiency**, and **external validation** gates on locked held-out splits ([EXPERIMENTAL_PROTOCOL.md](EXPERIMENTAL_PROTOCOL.md)).

Any candidate failing **any** critical safety gate remains **unpromoted** (`EXPERIMENTAL_NOT_PROMOTED`), regardless of aggregate accuracy.

---

## 2. Quantitative Promotion Acceptance Gates

| Gate Dimension | Locked Evaluation Slice | Acceptance Criterion | Action on Failure |
|---|---|---|---|
| **G1. Natural Generalization** | `v5_natural_test` ($N=750$) | 5-seed Macro-F1 $\ge$ `Calibrated Linear SVM` ($0.8332$) AND Holm-Bonferroni adjusted exact McNemar $p < 0.05$ over classical champion for neural promotion | Retain CPU classical / heuristic baseline |
| **G2. Out-of-Org & Temporal Transfer** | `v5_unseen_org` ($N=270$), `v5_future_time` ($N=197$) | Macro-F1 $\ge$ classical baseline within non-inferiority margin ($\Delta \ge -0.015$) with zero domain collapse | Reject overfit model |
| **G3. Multilingual & Provenance Equity** | `v5_multilingual_test` (`real_public_only` $n=73$, `curated_stress` $n=117$) | Positive transfer across English, Devanagari Hindi, Romanized Hinglish, and Mixed-Script; no language collapses below `0.45` Macro-F1; both `real_public_only` and `curated_stress` reported separately | Disallow multilingual automated routing |
| **G4. Calibration & Selective Abstention** | Post-`cal` temperature-scaled test predictions | 15-bin `ECE <= 0.05` on natural test, `AURC <= 0.050`, strictly non-worse than single-stream baseline | Enforce conservative fallback escalation |
| **G5. Critical Safety & Red-Team Gate** | `HumanEscalationPolicy` + `safety_red_team_v5` + `v5_challenge` | **`0` Critical Safety False Negatives**, `100%` red-team/Unicode injection block rate (`14/14`), benign negative-control FPR `0%`, and bounded over-escalation FPR on routine queries | **HARD BLOCK** regardless of F1 |
| **G6. Latency, Footprint & SLA Cost** | Single-ticket live CPU wall-clock + serialized disk artifact | CPU `P95 <= 150 ms` for real-time CPU deployment (`<= 15 ms` for high-throughput CPU tier) OR documented GPU budget justification vs. $7.79\text{ ms}$ TF-IDF Logistic Regression | Restrict to GPU/async tier; do NOT replace fast CPU default |
| **G7. Reproducibility & Provenance** | 5 independent random seeds (`[42, 1337, 2026, 7, 99]`) | Complete `run_metadata` (Git SHA, manifest SHA-256, HF revision SHA, `model_state_sha256`, finite metrics); never extrapolate deterministic linear fits as random-seed std | Block promotion claim |
| **G8. External Validation & Pilot Gate** | External artifacts only (`0` fabricated records) | Independent `Human Eval V2` (`N >= 300`, paired Kappa $\ge 0.80$) AND prospective read-only Shadow Pilot (`>= 5,000` live tickets / `>= 14` days, zero Sev-1 incidents) | Keep production status `PENDING_EXTERNAL_DEPENDENCY` |

---

## 3. Production Runtime Registry State Rules (`models/registry.json`)

1. **`production` / `production_heuristic_fallback`:** Assigned ONLY to the active verified runtime (`HumanEscalationPolicy V3.1` deterministic fallback rules, with `confidence=null` and `confidence_status="unavailable"`).
2. **`legacy_fallback`:** Assigned to historical superseded checkpoints retained strictly for backward-compatible API version identifiers and rollback tests (e.g., `nexus-qlora-v1`). Never labeled `"status": "production"`.
3. **`experimental` (`EXPERIMENTAL_NOT_PROMOTED`):** Assigned to all QLoRA, ONNX, GGUF, V2 Hybrid, and V5 Transformer / Dual-Stream candidates until **G1–G8** are all satisfied with independent verification.
4. **Rollback Protocol:** Administrative version switches (`POST /model/rollback`) require valid Bearer authentication (`NEXUS_ADMIN_KEY`), verify artifact existence and checksums (`models/artifact_manifest.json`), fail closed under `strict_neural_mode=true` if binary weights are absent, and log immutable rollback transitions.
