# Authoritative Model Promotion Decision — Ultimate Final Mission (Phase Ten)

**Generated (UTC):** `2026-12-28T05:36:00Z`  
**Policy Reference:** [`docs/MODEL_PROMOTION_POLICY.md`](../../docs/MODEL_PROMOTION_POLICY.md) (`policy_version = "v5.0.0"`)  
**Decision:** **`HOLD — 0 NEURAL MODELS PROMOTED`**  
**Active Safe Default:** **`heuristic_fallback_v3`** (`HumanEscalationPolicy V3.1` + `layer_b_tfidf_lr_v2_synthetic_seed_norm`, `confidence=null`, `confidence_status="unavailable"`, zero customer-mutating actions).

---

## Single-Candidate Simultaneous Gate Evaluation

No candidate is allowed to mix passing metrics from different lineages. Below is the simultaneous evaluation of our strongest research candidate lineages:

| Gate | Requirement | `ens_v3_40_muril_40_translit_20` (Best ML F1) | `ens_v3_35_v2dual_20_muril_30_tr_15` (Best ECE) | `ens_v3_40_muril_40_tfidf_20` (Benchmarked Exact Latency) |
|---|---|---|---|---|
| **G1. Natural (`N=750`)** | 5-seed `>= 0.8332` | **PASS** (`0.8765 ± 0.0038`) | **PASS** (`0.8814 ± 0.0017`) | **PASS** (`0.8765 ± 0.0038`) |
| **G2. Out-of-Org & Multilingual** | Org `Δ >= -0.015`, ML `>= 0.8500` | **FAIL** (`ML=0.8170 ± 0.0230`, `-0.0330`) | **FAIL** (`ML=0.8121 ± 0.0153`, `-0.0379`) | **FAIL** (`ML=0.8118 ± 0.0240`, `-0.0382`) |
| **G3. Language & Provenance Equity** | No lang `< 0.45`, real/cur reported | **PASS** (`EN=0.7906, HI=0.8640, HG=0.7562`) | **PASS** (`EN=0.8144, HI=0.8379, HG=0.7597`) | **PASS** (`EN=0.7912, HI=0.8527, HG=0.7507`) |
| **G4. Calibration & AURC** | `ECE <= 0.05` (nat/ml), `AURC <= 0.05` | **FAIL** (ML `ECE=0.0919`, `AURC=0.0482`) | **FAIL** (ML `ECE=0.0686`, `AURC=0.0455`) | **FAIL** (ML `ECE=0.0895`, `AURC=0.0492`) |
| **G5. Critical Safety** | `0` crit FN + **blind** red-team | **PARTIAL** (`HR70=[0]*5`, internal `v4=13/13`, blind=`false`) | **PARTIAL** (`HR70=[0]*5`, internal `v4=13/13`, blind=`false`) | **PARTIAL** (`HR70=[0]*5`, internal `v4=13/13`, blind=`false`) |
| **G6. Exact Candidate CPU Latency** | `P95 <= 150 ms` | Pending direct bench (same 3-way arch as v5) | Not benchmarked (4-model + dual-stream) | **PASS locally** (`112.22–114.40 ms` `n=1000` par2t mixed INT8pc+FP32; server CPU pending) |
| **G7. Reproducibility** | 5 seeds `[7,42,99,1337,2026]` + hashes | **PASS** | **PASS** | **PASS** |
| **G8. External Human + Shadow** | `600/300` κ≥0.80 & `5,000` / 14d | **FAIL (`0/600`, `0/5,000`)** | **FAIL (`0/600`, `0/5,000`)** | **FAIL (`0/600`, `0/5,000`)** |
| **Commercial Rights** | Legal sign-off & cleared HI/HG | **FAIL (`RESEARCH_ONLY`)** | **FAIL (`RESEARCH_ONLY`)** | **FAIL (`RESEARCH_ONLY`)** |

**Authoritative Verdict:** **Retain `heuristic_fallback_v3` as the sole `APPROVED` runtime.** Update promotion status only when a single exact artifact lineage simultaneously satisfies `G1–G8` + blind independent safety + commercial rights clearance (if used commercially).
