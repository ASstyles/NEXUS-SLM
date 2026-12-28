# Calibration & Uncertainty Report — Ultimate Final Mission (Phase Three)

**Generated (UTC):** `2026-12-28T05:36:00Z`  
**Authoritative Evidence:** [`evidence/research/calibration_uncertainty_v4.json`](../../evidence/research/calibration_uncertainty_v4.json), [`evidence/research/calibration_reliability_v4.png`](../../evidence/research/calibration_reliability_v4.png)  
**Target:** `ECE <= 0.0500` (unchanged). **Status:** Natural test **`PASS` (`0.0278`)**; Multilingual test **`FAIL` (`0.0686–0.0713`, `+0.0186` above target)**; Selective-prediction **`AURC = 0.0444` (`PASS <= 0.050`)**.  
**Discipline:** All calibrators fitted strictly on `nat_cal` (`N=232`) and/or `ml_cal` (`N=46`), evaluated on `v5_multilingual_test` (`BENCHMARK_REPORTED_NOT_BLIND`). Zero test-set fitting.

---

## 1. Method Comparison (`5-seed` Mean, `ValBal #1`: `ens_v3_30_hing_15_v2dual_15_muril_25_tr_15`)

| Calibrator | `ECE` (15-bin) | `ECE` (Adap-10) | Classwise `ECE` | Brier | NLL | `AURC` | `ML` F1 | `Nat` `ECE15` | `<=0.05`? |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `uncalibrated_blend` | `0.1503` | `0.1478` | `0.0330` | `0.2735` | `0.6462` | `0.0457` | `0.8076` | `0.0282` | FAIL |
| `temp_ml_cal_mle` | `0.0741` | **`0.0582`** | — | **`0.2496`** | **`0.5563`** | **`0.0444`** | `0.8076` | — | FAIL |
| `temp_ml_cal_l2` | `0.0778` | `0.0612` | — | `0.2505` | `0.5603` | `0.0446` | `0.8076` | — | FAIL |
| `temp_nat_cal_only_shift` | `0.0757` | `0.0634` | — | `0.2503` | `0.5595` | `0.0445` | `0.8076` | `0.0278` | FAIL |
| **`temp_pooled_nat_ml_cal`** (`N=278`) | **`0.0713`** | `0.0627` | — | `0.2502` | `0.5588` | `0.0445` | `0.8076` | — | FAIL |
| `temp_shrink_ml_to_nat` | `0.0748` | `0.0585` | — | `0.2497` | `0.5566` | `0.0445` | `0.8076` | — | FAIL |
| `temp_bias_pooled_cal` | `0.0797` | `0.0731` | — | `0.2538` | `0.5724` | `0.0453` | `0.8044` | — | FAIL |
| `vector_scaling_pooled_cal` | `0.1169` | `0.1069` | — | `0.2677` | `0.6249` | `0.0468` | `0.8021` | — | FAIL (overfit) |
| `isotonic_top_pooled_cal` | `0.0727` | `0.0683` | — | `0.2575` | `0.6830` | `0.0488` | `0.8044` | — | FAIL (NLL worse) |

*(Exact per-seed, `classwise_ece`, `nat_ece_15`, and 3-way `ens_v3_40_muril_40_tfidf_20` tables saved in `calibration_uncertainty_v4.json`; note 5-fold pooled-cal CV NLL on `s42` improved from `0.5856` uncalibrated → `0.5587` temp_pooled, whereas `temp_bias`/`vector` slightly overfit on out-of-distribution `ml_test` despite lower in-domain CV NLL `0.5479–0.5492`.)*

**Key findings:**
1. **Uncalibrated probability blending is severely underconfident (`ECE = 0.1503–0.1648`)** — averaging softens peak probabilities; temperature scaling (`T ≈ 0.78–0.79`) sharpens them and cuts ECE by **>52%**.
2. **Pooled / shrinkage temperature scaling dominates** small-`ml_cal` (`N=46`) calibration under shift; over-parameterized vector scaling (`ECE 0.1169`) and top-label isotonic (`NLL 0.6830`, F1 drop `-0.0203` on 3-way) must **not** be promoted.

## 2. Per-Language Calibration (`temp_pooled_nat_ml_cal`, `ECE10`)

- **Hinglish (`n=77`):** `0.0679` (`ValBal #1`) / `0.0639` (`3-way`)
- **Hindi (`n=93`):** `0.1037` (`ValBal #1`) / `0.1180` (`3-way`)
- **English (`n=20`):** `0.1959` (`ValBal #1`) / `0.2055` (`3-way`) — *tiny `n=20` finite-sample bin variance; on `nat_test` (`N=750`), English-dominated `ECE15 = 0.0278`!*

## 3. Distribution-Shift Sensitivity (`nat_cal` Temp `T=0.7908`, `s42`)

| Evaluation Split | `ECE15` | NLL | Brier |
|---|---:|---:|---:|
| `nat_test` (`N=750`, in-distribution) | **`0.0278`** (PASS) | `0.4192` | `0.1752` |
| `ml_test` (`N=190`, multilingual shift) | `0.0791` | `0.5550` | `0.2509` |
| `unseen_org` (`N=270`, org shift) | `0.1092` | `0.7279` | `0.3031` |
| `future_time` (`N=197`, temporal shift) | `0.1105` | `0.7152` | `0.2935` |

## 4. Risk-Coverage Curve (`ValBal #1`, `temp_pooled`, `s42`)

| Coverage | Min Confidence Threshold | Selective Accuracy | Selective Risk |
|---:|---:|---:|---:|
| `100%` | `0.2348` | `82.63%` | `17.37%` |
| `90%` | `0.4579` | `86.55%` | `13.45%` |
| `80%` | `0.5691` | `90.79%` | `9.21%` |
| `70%` | `0.6906` | `93.98%` | `6.02%` |
| `60%` | `0.7762` | `95.61%` | `4.39%` |
| **`50%`** | **`0.8391`** | **`98.95%`** | **`1.05%`** |

Fitted `s42` calibration parameters (`t_nat_mle=0.7908`, `t_ml_mle=0.7850`, `t_pool=0.7896`, `t_shrink=0.7857`) are persisted in [`evidence/research/calibration_uncertainty_v4.json`](../../evidence/research/calibration_uncertainty_v4.json) alongside reliability & risk-coverage plots in [`calibration_reliability_v4.png`](../../evidence/research/calibration_reliability_v4.png).
