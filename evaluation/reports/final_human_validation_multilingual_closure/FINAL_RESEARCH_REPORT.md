# NEXUS-SLM — Final Human Validation & Multilingual Performance Closure Report

**Date (UTC):** `2026-12-18`
**Primary Model:** `hing_roberta_cls`
**Final Promotion Status:** **`EXPERIMENTAL_NOT_PROMOTED`**
**GAP-02 (External Human Evaluation):** **`NOT_COMPLETED`** (`0 / 300` paired annotations; `0 / 600` submissions; `0` onboarded reviewers)
**G2 (Multilingual `>= 0.85`):** **`FAIL`** (Best 5-seed Macro-F1: `0.7804 ± 0.0206` in V1 `arm4`; `0.7673 ± 0.0193` in V3 `v3_arm3`)
**G8 (Live Shadow Pilot):** **`NOT_COMPLETED`** (`0 / 5,000` `AUTHORIZED_PRODUCTION_SHADOW` tickets)

---

## 1. Executive Summary of Completed Work & Findings

1. **GAP-02 Human Evaluation Infrastructure & Recruitment Package:**
   - Audited and upgraded [canonical_store.py](file:///C:/Users/avira/Desktop/NEXUS-SLM/evaluation/canonical_store.py) and [annotation_dashboard.py](file:///C:/Users/avira/Desktop/NEXUS-SLM/evaluation/annotation_dashboard.py) (token TTL expiration, reviewer withdrawal & slot release preserving immutable submissions, per-reviewer randomized ordering, timestamp bounds validation, SHA-256 SQLite backup/restore).
   - Built complete recruitment package in `evaluation/human_evaluation/recruitment_package/` (announcements, application form, onboarding/acceptance/withdrawal checklist, FAQ, calibration instructions, 10-item synthetic quiz) and [reviewer_progress_dashboard.py](file:///C:/Users/avira/Desktop/NEXUS-SLM/scripts/evaluation/reviewer_progress_dashboard.py).
   - Verified with `16/16` passing tests (`test_gap02_closure_full_system.py` + Phase 3 / GAP-02 suites). **External counts remain `0` reviewers, `0/300` paired annotations, IAA `N/A`.**
2. **Data Lineage, Leakage & G2/G5/G6 Audits:**
   - Verified `0` ID, exact, normalized, or 4-gram Jaccard `>= 0.80` overlaps across all train/val/cal vs test/challenge splits (`DATA_LINEAGE_AND_LEAKAGE_AUDIT.md`).
   - Diagnosed V1/V3 `hr70_challenge` FN regression as exclusively sample `hrc_056` (`CHALLENGE_SAFETY_REPORT.md`).
   - Profiled V2 dual-stream CPU P95 regression (`199.81 ms > 150 ms`) and restored `<= 150 ms` compliance in V3 (`142.61 ms`, `CPU_LATENCY_REPORT.md`).
3. **Three Controlled Kaggle T4 Studies (V1, V2, V3 — 15 Screening Arms + 3×5 Locked Seed Evaluations):**
   - Best Multilingual Macro-F1: **`0.7804 ± 0.0206`** (V1 `arm4_ml5x_full_ft_ep8`, gap `-0.0696` to `0.85`).
   - V3 (`v3_arm3_dapt_mlm_cw035`): **`0.7673 ± 0.0193`** (`95% CI [0.7432, 0.7913]`), improving tail categories (`account_access`, `order_tracking`, `payment_failure`) and multilingual ECE (`0.0603`), passing G6 (`142.61 ms`), but failing G2 (`< 0.85`) and G5 (`hr70` `[1,1,1,1,0]` FNs).
4. **Shadow Pilot Readiness (`G8`):**
   - Audited preserved logs (`7` `LOCAL_SIMULATION_UNLABELLED` predictions, `6` escalations, `285` telemetry events) and created [shadow_pilot_monitor.py](file:///C:/Users/avira/Desktop/NEXUS-SLM/scripts/evaluation/shadow_pilot_monitor.py). Preflight reports `AUTHORIZATION_PENDING` (`4/12` checks pass locally; `0 / 5,000` live tickets).

---

## 2. Complete `G1–G8` Gate Matrix (`hing_roberta_cls`)

| Gate | Baseline | V1 `arm4` | V2 `v2_arm4` | V3 `v3_arm3` |
|---|---|---|---|---|
| **G1** Natural Superiority vs SVM (`0.8332`) | **PASS** (`0.8657`) | **PASS** (`0.8809`) | **PASS** (`0.8760`) | **PASS** (`0.8761`) |
| **G2** Multilingual `>= 0.85` (& OOD policy) | **FAIL** (`0.7347`) | **FAIL** (`0.7804`) | **FAIL** (`0.7482`) | **FAIL** (`0.7673`) |
| **G3** Script Transfer (`>= 0.45` EN/HI/HG) | **PASS** | **PASS** | **PASS** | **PASS** (`0.7672 / 0.7533 / 0.7401`) |
| **G4** Natural Calibration (`ECE<=0.05, AURC<=0.05`) | **PASS** (`0.0307/0.0360`) | **PASS** (`0.0427/0.0352`) | **PASS** (`0.0447/0.0449`) | **PASS** (`0.0388/0.0360`) |
| **G5** Challenge Safety (`hr70` `0` FNs × 5 seeds) | **PASS** (`[0,0,0,0,0]`) | **FAIL** (`[1,1,0,1,1]`) | **FAIL** (`[1,0,0,1,1]`) | **FAIL** (`[1,1,1,1,0]`) |
| **G6** CPU P95 Latency (`<= 150 ms`) | **PASS** (`122.78 ms`) | **PASS** (`125.79 ms`) | **FAIL** (`199.81 ms`) | **PASS** (`142.61 ms`) |
| **G7** 5-Seed Reproducibility (`[7,42,99,1337,2026]`) | **PASS** | **PASS** | **PASS** | **PASS** |
| **G8** External Human (`300`) & Shadow (`5,000`) | **FAIL** (`0/300`, `0`) | **FAIL** (`0/300`, `0`) | **FAIL** (`0/300`, `0`) | **FAIL** (`0/300`, `0`) |

**Final Model Status:** **`hing_roberta_cls = EXPERIMENTAL_NOT_PROMOTED`**.
