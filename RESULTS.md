# NEXUS-SLM Consolidated Benchmark & Audit Results

**Last Synchronized (UTC):** `2026-12-14`  
**Authoritative Verification Sources:**  
- **Dataset V5 3/5-Seed & Classical Benchmarks:** [`experiments/five_seed_results.json`](experiments/five_seed_results.json), [`experiments/five_seed_report.md`](experiments/five_seed_report.md), [`experiments/experiment_matrix.json`](experiments/experiment_matrix.json)  
- **Phase 6 CPU Performance & DR Measurements:** [`evidence/performance/phase6_benchmark_results.json`](evidence/performance/phase6_benchmark_results.json), [`evidence/reliability/phase6_reliability_results.json`](evidence/reliability/phase6_reliability_results.json)  
- **Human Eval & Shadow Pilot Telemetry:** [`evaluation/iaa_summary.json`](evaluation/iaa_summary.json), [`evidence/shadow_pilot/local_simulation_results.json`](evidence/shadow_pilot/local_simulation_results.json)  
- **Promotion Governance Policy:** [`docs/MODEL_PROMOTION_POLICY.md`](docs/MODEL_PROMOTION_POLICY.md)

---

## 1. Executive Honesty Summary

| Verification Track | Verified Scope & Result | Pending / Failed Gate |
|---|---|---|
| **Transformer 5-Seed Matrix** | **`12 / 20` verified** on Kaggle T4 (`4` finalists × `[42, 1337, 2026]`) | `8 / 20` runs (`[7, 99]`) `BLOCKED_EXTERNAL_COMPUTE` |
| **Promoted Neural Models** | **`0` promoted** (`EXPERIMENTAL_NOT_PROMOTED`) | `HumanEscalationPolicy V3.1` remains production CPU default |
| **Neural CPU `G6` Gate (`<= 150 ms` P95)** | `dual_stream_gated_muril` CPU `P95 = 155.644 ms` (`n = 18`, `98.99%` forward pass) | **FAILED G6 (`155.644 ms > 150.0 ms`)** |
| **Fallback Rule Engine (`G6` CPU Fast Tier)** | `P50 = 0.818 ms`, `P95 = 1.628 ms`, `1053.49 req/s` (`n = 150`) | **PASSES** separate fallback tier |
| **Independent Human Evaluation (`GAP-02`)** | Canonical blind store `v2.2.1` & cohort tests verified; `300` clean rows | **`NOT_COMPLETED` (`0 / 300`** paired external human annotations) |
| **Multi-Judge AI Evaluation (`GAP-02A`)** | Separate 3-judge blind framework & rubric (`evaluation/ai_judge/results.md`) | **`BLOCKED_EXTERNAL_AUTHORIZATION` / `BLOCKED_PROVIDER_CONFIGURATION`** (`0` live requests) |
| **Shadow Pilot Deployment** | `READY_FOR_AUTHORIZED_DEPLOYMENT`; WAL backup `18.73 ms` (`40/40` restored) | **`10`** synthetic local; **`0`** staging; **`0`** production tickets |
| **Security & Static Hygiene** | Bandit **`0` HIGH, `19` MEDIUM**; `57` pytest passed, `1` Redis skipped | `pip-audit` offline blocked (`403`); `15` pre-existing Mypy errors |

---

## 2. Dataset V5 Model Comparison (`3/5` Completed Seeds `[42, 1337, 2026]`)

> Mean ± standard deviation and min/max ranges summarize variation across training seeds `[42, 1337, 2026]` on locked held-out Dataset V5 splits — **not** independent test sets. `calibrated_linear_svm` uses deterministic convex optimization (`std = 0.0`). Detailed per-class precision/recall and 95% Student-$t$ CIs live in [`experiments/five_seed_results.json`](experiments/five_seed_results.json).

| Model | Verified Seeds | `v5_natural_test` Macro-F1 (`N=750`) | `v5_unseen_org` Macro-F1 (`N=270`) | `v5_future_time` Macro-F1 (`N=197`) | `v5_multilingual_test` Macro-F1 (`N=190`) | `v5_challenge` Macro-F1 (`N=204`) | Peak VRAM (MB) | Promotion Status |
|---|---:|---|---|---|---|---|---|---|
| `Production Heuristic V3.1` | Deterministic | `0.4010` | `0.4646` | `0.2058` | `0.4554` (`0.212` real / `0.504` cur.) | — | `0.0` | **Active CPU Safe Fallback** |
| `TF-IDF Word+Char + LogReg` | Deterministic | `0.8413` | `0.7543` | `0.2833` | `0.6310` (`0.735` real / `0.576` cur.) | — | `0.0` | Fast CPU Classical Tier |
| `calibrated_linear_svm` | `4` *(7,42,1337,2026)* | `0.8332 ± 0.0000` | `0.7977 ± 0.0000` | `0.2943 ± 0.0000` | `0.6023 ± 0.0000` | `0.3304 ± 0.0000` | `0.0` | Reference CPU Champion (`G1`/`G2`) |
| `char_cnn_script_only` | `4` *(7,42,1337,2026)* | `0.7395 ± 0.0131` | `0.7012 ± 0.0393` | `0.3453 ± 0.0069` | `0.4800 ± 0.0387` | `0.2046 ± 0.0138` | `233.3` | Non-transformer ablation (`EXPERIMENTAL`) |
| `muril_cls` | `3` *(42,1337,2026)* | `0.8407 ± 0.0086` | `0.7389 ± 0.0416` | `0.3640 ± 0.0372` | **`0.7256 ± 0.0217`** | **`0.4544 ± 0.0200`** | `1571.0` | `EVALUATED` (Pending `[7, 99]`) |
| **`hing_roberta_cls`** | `3` *(42,1337,2026)* | **`0.8635 ± 0.0043`** | **`0.8067 ± 0.0324`** | **`0.3851 ± 0.0255`** | `0.7232 ± 0.0041` | `0.4348 ± 0.0188` | `1650.5` | `EVALUATED` (Pending `[7, 99]`) |
| `dual_stream_gated_muril` | `3` *(42,1337,2026)* | `0.8345 ± 0.0117` | `0.7390 ± 0.0191` | `0.3781 ± 0.0360` | `0.7187 ± 0.0284` | `0.4262 ± 0.0052` | `1575.2` | `EVALUATED` (**Fails G6 CPU, G2, G7**) |
| `dual_stream_concat_muril` | `3` *(42,1337,2026)* | `0.8396 ± 0.0034` | `0.7715 ± 0.0331` | `0.3216 ± 0.0029` | `0.7239 ± 0.0226` | `0.4395 ± 0.0166` | `1576.0` | `EVALUATED` (Pending `[7, 99]`) |

---

## 3. Documented Negative & Limiting Findings

1. **Dual-Stream Architecture Hypothesis Disproven Overall:** Across `[42, 1337, 2026]`, neither `dual_stream_gated_muril` (`0.8345` Nat / `0.7187` ML) nor `dual_stream_concat_muril` (`0.8396` Nat / `0.7239` ML) outperforms single-stream `muril_cls` (`0.8407` Nat / `0.7256` ML) or `hing_roberta_cls` (`0.8635` Nat), while increasing CPU forward-pass cost.
2. **Temporal Shift Weakness (`v5_future_time`):** Post-2023-07-01 CFPB complaints only populate `5 / 14` categories (`billing=129`, `fraud_report=52`, `account_access=9`, `payment_failure=4`, `account_closure=3`), dragging unweighted Macro-F1 down to `0.2943–0.3851`.
3. **Unseen-Organization Drop (`v5_unseen_org`):** `muril_cls` (`0.7389`) and `dual_stream_gated_muril` (`0.7390`) trail `calibrated_linear_svm` (`0.7977`) and `hing_roberta_cls` (`0.8067`) beyond the `-0.015` `G2` non-inferiority margin.
4. **CPU Latency Decomposition (`n = 18`, local laptop CPU, `8` threads):**
   - `dual_stream_gated_muril`: Total `P50 = 129.378 ms`, **`P95 = 155.644 ms`**, `P99 = 167.026 ms` (load `2.168 s`, RSS `+734.52 MB`).
   - Breakdown: WordPiece tokenizer `0.658 ms` mean (`0.51%`) + UTF-8 byte/char/script morphology `0.644 ms` mean (`0.50%`) + 12-layer BERT forward pass `128.284 ms` mean (**`98.99%`**). Tokenization is **not** the bottleneck.
5. **Local API Benchmarks Use In-Process `TestClient`:** Endpoint latencies (`POST /predict P95 = 9.988 ms`, `POST /shadow/ingest P95 = 23.304 ms`) exclude network TLS termination and multi-worker Redis latency; see [`performance/API_BENCHMARK.md`](performance/API_BENCHMARK.md).

---

## 4. Historical Lineages & Per-Class Reference

- Canonical V2 (`N=746`), Human Dev (`N=184`), V3 (`N=150`), V4 (`N=144`), and detailed historical lineage live in [`docs/RESULTS.md`](docs/RESULTS.md).
- Automated regression gates verification artifact: [`evidence/experiments/model_regression_report.json`](evidence/experiments/model_regression_report.json).
