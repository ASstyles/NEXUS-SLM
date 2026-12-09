# Statistical Validation Report (3/5 GPU Seeds Completed; `[7, 99]` Pending Quota Reset) — NEXUS-SLM

**Canonical Source Artifact:** [`experiments/artifacts/research_v5/statistical_validation_report.json`](../experiments/artifacts/research_v5/statistical_validation_report.json)  
**Executed GPU Seeds:** **`[42, 1337, 2026]`** (`3/5` complete on Kaggle `NvidiaTeslaT4` via versions `v8` + `v11`)  
**Remaining Seeds:** **`[7, 99]` — Strictly `PENDING`** Kaggle weekly free GPU quota reset (`2026-12-12T00:00:00.000Z`; `22,737.18s / 21,600s` consumed)  
**Campaign Status:** **`RESEARCH CAMPAIGN PARTIALLY COMPLETE`** (zero fabricated seeds or interpolated variance)

---

## 1. Executed Multi-Seed Stability Matrix (`N=3` Real Seeds: `[42, 1337, 2026]`)

All metrics below compute sample mean ± std (`ddof=1`) strictly across the `3` executed Kaggle runs; `calibrated_linear_svm` is disclosed as non-stochastic (seed varies only 3-fold `CalibratedClassifierCV` calibration splitting).

| Model | Stochastic? | `N` | Nat Test Macro-F1 (Mean ± Std) | Nat Acc | Nat Weighted-F1 | Unseen-Org Macro-F1 | ML Test Macro-F1 (Mean ± Std) | ML Real-Public F1 | Hindi / Hinglish F1 | Nat ECE / AURC | Nat High-Risk Rec |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `calibrated_linear_svm` | No | 3 | 0.8332 ± 0.0000 | 83.87% | 0.8369 | 0.7977 ± 0.0000 | 0.6023 ± 0.0000 | 0.7619 ± 0.0000 | 0.538 / 0.598 | 0.033 / 0.042 | 81.91% |
| `char_cnn_script_only` | Yes | 3 | 0.7345 ± 0.0104 | 75.15% | 0.7481 | 0.6979 ± 0.0475 | 0.4908 ± 0.0392 | 0.5492 ± 0.0390 | 0.431 / 0.472 | 0.048 / 0.084 | 77.63% |
| `muril_cls` | Yes | 3 | 0.8407 ± 0.0086 | 84.67% | 0.8461 | 0.7389 ± 0.0416 | **0.7256** ± 0.0217 | 0.7072 ± 0.0388 | **0.827** / 0.623 | 0.033 / 0.041 | 83.88% |
| **`hing_roberta_cls`** | Yes | 3 | **`0.8635` ± 0.0043** | **86.71%** | **0.8664** | **`0.8067` ± 0.0324** | 0.7232 ± 0.0041 | 0.6489 ± 0.0364 | 0.715 / **0.695** | **0.031 / 0.036** | 84.54% |
| `dual_stream_gated_muril` | Yes | 3 | 0.8345 ± 0.0117 | 84.04% | 0.8399 | 0.7390 ± 0.0191 | 0.7187 ± 0.0284 | **0.7703 ± 0.0375** | **0.827** / 0.628 | 0.037 / 0.045 | **84.87%** |
| `dual_stream_concat_muril` | Yes | 3 | 0.8396 ± 0.0034 | 84.75% | 0.8463 | 0.7715 ± 0.0331 | 0.7239 ± 0.0226 | 0.7385 ± 0.0315 | 0.795 / 0.648 | 0.043 / 0.044 | 82.24% |

*All 3-seed metrics match exact computed fields in [`statistical_validation_report.json`](../experiments/artifacts/research_v5/statistical_validation_report.json); full 5-seed matrix including remaining seeds `[7, 99]` is strictly `PENDING` Kaggle weekly GPU quota reset (`2026-12-12T00:00:00.000Z`).*

---

## 2. Paired McNemar Tests + Holm-Bonferroni Correction + Cluster Bootstrap (`seed=42`)

Exact paired tests (`2,000` cluster-aware bootstrap resamples, Holm-Bonferroni correction across 17 planned hypothesis pairs per split):

| Split / Subgroup | Model A vs. Model B | Δ Macro-F1 (A - B) | 95% Bootstrap CI | Exact McNemar ($n_{10}/n_{01}$) | Raw $p$ | Holm $p_{\text{adj}}$ | Sig ($\alpha=0.05$)? |
|---|---|---:|---|---|---:|---:|:---:|
| **`v5_natural_test`** ($N=750$) | `hing_roberta_cls` vs `calibrated_linear_svm` | **`+0.0348`** | `[+0.0146, +0.0584]` | 41 / 17 | 0.00223 | **0.03349** | **Yes** |
| **`v5_natural_test`** ($N=750$) | `dual_stream_gated_muril` vs `qwen25_05b_hybrid_v2` | **`+0.4139`** | `[+0.3717, +0.4617]` | 335 / 23 | <1e-6 | **<1e-6** | **Yes** |
| **`v5_natural_test`** ($N=750$) | `dual_stream_gated_muril` vs `calibrated_linear_svm` | `+0.0106` | `[-0.0129, +0.0341]` | 41 / 32 | 0.34918 | 1.0000 | No |
| **`v5_natural_test`** ($N=750$) | `dual_stream_gated_muril` vs `muril_cls` | `-0.0005` | `[-0.0187, +0.0177]` | 18 / 20 | 0.87142 | 1.0000 | No |
| **`v5_natural_test`** ($N=750$) | `char_cnn_script_only` vs `tfidf_word_char_lr` | `-0.1001` | `[-0.1273, -0.0757]` | 18 / 85 | <1e-6 | **<1e-6** | **Yes (SVM/LR wins)** |
| **`v5_multilingual_test`** ($N=190$) | `hing_roberta_cls` vs `calibrated_linear_svm` | **`+0.1219`** | `[+0.0479, +0.1993]` | 39 / 14 | 0.00080 | **0.01204** | **Yes** |
| **`v5_multilingual_test`** ($N=190$) | `dual_stream_gated_muril` vs `mbert_cls` | **`+0.1846`** | `[+0.1055, +0.2604]` | 36 / 11 | 0.00035 | **0.00554** | **Yes** |
| **`v5_multilingual_test`** ($N=190$) | `dual_stream_gated_muril` vs `qwen25_05b_hybrid_v2` | **`+0.1138`** | `[+0.0244, +0.1984]` | 52 / 23 | 0.00108 | **0.01511** | **Yes** |
| **`v5_multilingual_test`** ($N=190$) | `dual_stream_gated_muril` vs `calibrated_linear_svm` | `+0.1140` | `[+0.0263, +0.2042]` | 41 / 22 | 0.02258 | 0.27090 | No (Holm) |
| **`v5_multilingual_test`** ($N=190$) | `dual_stream_gated_muril` vs `muril_cls` | `+0.0134` | `[-0.0328, +0.0606]` | 7 / 7 | 1.00000 | 1.00000 | No |
| **Subgroup: `devanagari`** | `dual_stream_gated_muril` vs `calibrated_linear_svm` | **`+0.5894`** | `[+0.2850, +0.6567]` | — | 0.00258 | **0.03865** | **Yes** |
| **Subgroup: `devanagari`** | `dual_stream_gated_muril` vs `tfidf_word_char_lr` | **`+0.6093`** | `[+0.3062, +0.6672]` | — | 0.00149 | **0.02383** | **Yes** |
| **Subgroup: `hindi`** | `dual_stream_gated_muril` vs `qwen25_05b_hybrid_v2` | **`+0.2800`** | `[+0.1568, +0.4024]` | — | 0.00003 | **0.00058** | **Yes** |
| **`v4_test`** ($N=144$) | `dual_stream_gated_muril` vs `tfidf_word_char_lr` | **`+0.1442`** | `[+0.0570, +0.2387]` | 36 / 14 | 0.00260 | **0.03383** | **Yes** |
| **`v4_test`** ($N=144$) | `dual_stream_gated_muril` vs `mbert_cls` | **`+0.1555`** | `[+0.0832, +0.2404]` | 31 / 7 | 0.00012 | **0.00186** | **Yes** |

---

## 3. Honest Research Findings & Failure-Mode / Error Analysis

1. **Where Script-Aware Dual-Stream Helps Significantly:**
   - Paired with properly initialized Indic encoders (`MuRIL` under `transformers==4.57.6` or `IndicBERTv2`), dual-stream gating/concat yields significant improvements over classical linear baselines on **Devanagari** (`+0.5894` vs SVM, $p_{\text{adj}}=0.0387$; `+0.6093` vs Word+Char LR, $p_{\text{adj}}=0.0238$), **`v4_test`** (`+0.1442` vs Word+Char LR, $p_{\text{adj}}=0.0338$), and **genuine public multilingual** (`dual_stream_concat_muril` `0.770`, `dual_stream_gated_muril` `0.7703` 3-seed mean vs `hing_roberta_cls` `0.6489`), while `dual_stream_gated_indicbert_v2` reaches `0.7386` overall multilingual F1 (`+0.0497` over single-stream `indicbert_v2_cls`) and highest critical-tier recall (`87.50%`).
2. **Honest Negative Result on English (`v5_natural_test`) & MuRIL-Only Comparison:**
   - Once `transformers==4.57.6` fixed MuRIL's `197,285`-token WordPiece tokenizer (`1.116` Devanagari fertility), `dual_stream_gated_muril` did **not** statistically outperform single-stream `muril_cls` overall (`-0.0005` Nat F1, $p=0.871$; `+0.0134` ML F1, $p=1.0$) and trailed single-stream `hing_roberta_cls` on English (`0.8438` vs `0.8680` seed-42; `0.8345 ± 0.0117` vs `0.8635 ± 0.0043` 3-seed) and Unseen-Org (`0.7390` vs `0.8067`). Adding `~260K` randomly initialized Conv1d/BiGRU fusion parameters at `N=1,901` adds training variance on English unless paired with `IndicBERTv2` or `residual`/`concat` fusion (`residual` achieved lowest natural ECE `0.0316`).
3. **Pareto Latency Tradeoff & Dominant Classical CPU Path:**
   - `tfidf_word_char_lr` (`0.8413` Nat F1, `9.13 ms` P95) and `calibrated_linear_svm` (`0.8332` Nat F1, `14.68 ms` P95) run **`12.5x–19.4x` faster on CPU** than transformer encoders (`113.9–198.9 ms` P95) and outperform `char_cnn_script_only` (`p < 1e-6`), justifying keeping classical/heuristic routing for latency-bounded English traffic while routing Devanagari/Indic multilingual inputs or GPU deployments to Indic transformers.
4. **Top Dual-Stream Residual Error Confusions (`statistical_validation_report.json`):**
   - **`v5_natural_test`:** `fraud_report -> billing` (`12`), `delivery_issue -> order_tracking` (`7`), `delivery_issue -> general_query` (`6`), `account_access -> billing` (`4`), `order_tracking -> delivery_issue` (`4`).
   - **`v5_multilingual_test`:** `subscription -> technical_issue` (`4`), `account_access -> technical_issue` (`4`), `product_complaint -> technical_issue` (`3`), `technical_issue -> product_complaint` (`3`), `account_access -> password_reset` (`3`).
5. **Remaining Statistical Completion (`PENDING`):** Re-running `python -m nexus.statistical_postprocess --research-dir experiments/artifacts/research_v5` after executing seeds `[7, 99]` on `2026-12-12` will complete full 5-seed confidence intervals cleanly.
