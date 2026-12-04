# 7-Model Baseline Ladder & Cost-Benefit Justification (`data/v3/test.jsonl` & `data/v4/test.jsonl`)

**Canonical Generator:** `python -m nexus train-baselines` ([`nexus/baselines.py`](../nexus/baselines.py))  
**V3 Splits:** `train=829`, `val=242`, `cal=68`, `test=150` (`0` duplicates, `0` conflicts, `0` overlap) | **V4 Splits:** `train=679`, `val=94`, `cal=62`, `test=144`  
**Artifact:** [`experiments/results/baseline_ladder_results.json`](../experiments/results/baseline_ladder_results.json)

---

<!-- SYNC:BASELINE_LADDER:START -->
**Canonical Artifact Timestamp:** `2026-11-28T15:16:46.951163+00:00` | **Seeds:** `[42, 1337, 2026]`

## 1. Dataset V3 Baseline Ladder (`data/v3/test.jsonl`, $N=150$)

| # | Model Family | Cat Acc | Cat Macro-F1 | Prio Acc | Prio Macro-F1 | Prio Crit Rec | Lang Acc | Cat ECE | Prio ECE | P50 / P95 (ms) | Artifact Size | Peak RSS | Train Time |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| 1 | **Majority Class Baseline** | 6.67% | 0.0089 | 39.33% | 0.1411 | 0.00% | 42.67% | — | — | 0.000 / 0.000 | 0.00 MB | — | 0.06s |
| 2 | **TF-IDF Word (1–2) + LogReg** | 78.00% ± 0.00% | 0.7687 ± 0.0000 | 62.67% ± 0.00% | 0.6536 ± 0.0000 | 44.44% | 96.00% | 0.0742 | 0.1013 | 0.75 / 1.58 | 0.50 MB | 413.2 MB | 0.70s |
| 3 | **TF-IDF CharWB (3–5) + LogReg** | 86.67% ± 0.00% | 0.8623 ± 0.0000 | 71.33% ± 0.00% | 0.7708 ± 0.0000 | 77.78% | 95.33% | 0.0521 | 0.3629 | 1.36 / 2.47 | 1.03 MB | 417.0 MB | 0.40s |
| 4 | **TF-IDF Word+Char + LogReg** | 84.67% ± 0.00% | 0.8409 ± 0.0000 | 70.67% ± 0.00% | 0.7771 ± 0.0000 | 77.78% | 97.33% | 0.0769 | 0.3147 | 2.24 / 3.33 | 1.53 MB | 415.4 MB | 0.82s |
| 5 | **Calibrated Linear SVM (`cv=3` + temp on `cal`)** | 86.67% ± 0.00% | 0.8646 ± 0.0000 | 72.00% ± 0.00% | 0.7741 ± 0.0000 | 77.78% | 98.67% | 0.0460 | 0.0506 | 4.96 / 7.98 | 4.29 MB | 421.2 MB | 0.69s |
| 6 | **Production Heuristic V3.1** | 94.67% | 0.9414 | 73.33% | 0.7699 | 100.00% | 98.00% | — | — | 0.171 / 0.269 | 0.00 MB | — | 0.00s |
| 7 | **Hybrid Qwen2.5-0.5B + Lexical V2** | 88.89% ± 1.13% | 0.8847 ± 0.0105 | 72.89% ± 0.31% | 0.8033 ± 0.0017 | 100.00% | 97.33% | 0.0397 | 0.1471 | 186.37 / 288.78 | 20.61 MB | 2429.9 MB | 9.41s |
| 8 | **Gated Dual-Stream Hybrid (`exp_v4_hybrid_gated`)** | 87.11% ± 1.13% | 0.8661 ± 0.0123 | 69.11% ± 3.19% | 0.7464 ± 0.0425 | 66.67% | 98.22% | 0.0513 | 0.1739 | 186.37 / 288.78 | 19.92 MB | — | 14.60s |
| 9 | **Distilled Lexical Student (`exp_v4_distilled_student`)** | 85.11% ± 0.63% | 0.8479 ± 0.0089 | 70.66% ± 1.89% | 0.7393 ± 0.0284 | 55.56% | 95.33% | 0.0382 | 0.1760 | 2.65 / 3.86 | 3.16 MB | — | 5.63s |

## 2. Dataset V4 Baseline Ladder (`data/v4/test.jsonl`, $N=144$)

| # | Model Family | Cat Acc | Cat Macro-F1 | Prio Acc | Prio Macro-F1 | Prio Crit Rec | Lang Acc | Cat ECE | Prio ECE | P50 / P95 (ms) | Artifact Size | Peak RSS | Train Time |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| 1 | **Majority Class Baseline** | 9.03% | 0.0118 | 58.33% | 0.1842 | 0.00% | 40.28% | — | — | 0.000 / 0.000 | 0.00 MB | — | 0.08s |
| 2 | **TF-IDF Word (1–2) + LogReg** | 79.17% ± 0.00% | 0.7955 ± 0.0000 | 70.14% ± 0.00% | 0.6976 ± 0.0000 | 63.64% | 97.22% | 0.1131 | 0.1673 | 0.84 / 1.66 | 0.43 MB | 506.2 MB | 0.50s |
| 3 | **TF-IDF CharWB (3–5) + LogReg** | 85.42% ± 0.00% | 0.8548 ± 0.0000 | 66.67% ± 0.00% | 0.6911 ± 0.0000 | 63.64% | 97.22% | 0.0591 | 0.0706 | 0.98 / 1.68 | 0.82 MB | 506.4 MB | 1.11s |
| 4 | **TF-IDF Word+Char + LogReg** | 84.72% ± 0.00% | 0.8502 ± 0.0000 | 72.22% ± 0.00% | 0.7438 ± 0.0000 | 63.64% | 97.22% | 0.0809 | 0.1907 | 2.40 / 3.92 | 1.25 MB | 454.5 MB | 0.95s |
| 5 | **Calibrated Linear SVM (`cv=3` + temp on `cal`)** | 83.33% ± 0.00% | 0.8342 ± 0.0000 | 71.53% ± 0.00% | 0.6977 ± 0.0000 | 63.64% | 97.22% | 0.0487 | 0.0472 | 4.71 / 7.36 | 3.31 MB | 458.9 MB | 0.67s |
| 6 | **Production Heuristic V3.1** | 77.08% | 0.7900 | 64.58% | 0.6780 | 100.00% | 100.00% | — | — | 0.152 / 0.377 | 0.00 MB | — | 0.00s |
| 7 | **Hybrid Qwen2.5-0.5B + Lexical V2** | 85.65% ± 0.87% | 0.8582 ± 0.0089 | 71.76% ± 1.31% | 0.7319 ± 0.0060 | 72.73% | 98.61% | 0.0418 | 0.1843 | 186.37 / 288.78 | 17.70 MB | 2429.9 MB | 119.08s |
| 8 | **Gated Dual-Stream Hybrid (`exp_v4_hybrid_gated`)** | 84.49% ± 1.82% | 0.8466 ± 0.0171 | 70.60% ± 0.66% | 0.7311 ± 0.0092 | 63.64% | 97.92% | 0.0700 | 0.0712 | 186.37 / 288.78 | 17.01 MB | — | 9.83s |
| 9 | **Distilled Lexical Student (`exp_v4_distilled_student`)** | 81.71% ± 0.66% | 0.8192 ± 0.0042 | 70.14% ± 0.98% | 0.7081 ± 0.0225 | 81.82% | 96.30% | 0.0666 | 0.2188 | 1.96 / 3.07 | 3.16 MB | — | 3.57s |

> **Reconciliation & Historical Audit Note:** An earlier `2026-11-25` manual snapshot in this file recorded `Production Heuristic V3.1` at `64.00%` Category Acc / `0.6636` Macro-F1 / `54.67%` Prio Acc (`0.34 ms` P95) and `Calibrated Linear SVM` at `17.37 ms` P95. Subsequent `2026-11-28` heuristic hardening (`src/inference/rules.py`) raised `v3/test` accuracy to **`94.67%`** (`0.9414` Macro-F1, `0.269 ms` P95), whereas on unseen `v4/test` Heuristic V3.1 scored **`77.08%`** (`0.7900` Macro-F1) and on real public `v5_natural_test` scored **`40.10%`** Macro-F1 (`classical_baselines.json`). Note also that `288.78 ms` P95 and `2,429.9 MB` RSS for Qwen Hybrid models come from `experiments/artifacts/runtime_inference_benchmarks_v2.json`.
<!-- SYNC:BASELINE_LADDER:END -->

---

## 3. Answering the Core Question: Does NEXUS-SLM Actually Justify a Small LM?

**Direct engineering answer based on measured evidence (see also Dataset V5 out-of-distribution benchmarks in [`README.md`](../README.md) & [`docs/RESULTS.md`](RESULTS.md)):**

1. **For standalone generative Qwen2.5-0.5B LoRA: NO.**  
   Generative sequence decoding on uncontaminated `Qwen2.5-0.5B-Instruct + LoRA` takes `~1,385 ms P95` on CPU, uses uncalibrated token probabilities, and achieves only `53.89%` category accuracy on historical `test_clean` — losing by **`34.98 percentage points`** to `Calibrated Linear SVM` (`88.87%` on `test_clean`, `4.29 MB`, `7.98 ms P95` on `v3/test`).
2. **For Hybrid Frozen Qwen2.5-0.5B Embeddings + Lexical Multitask Head: MARGINAL / SITUATIONAL.**  
   On `v3/test` (`N=150`), the V3-retrained Qwen+Lexical fusion model (`88.89%` cat acc, `0.8033` prio Macro-F1, `100.0%` critical priority recall across 3 seeds) beats `Calibrated Linear SVM` (`86.67%` cat acc, `72.00%` prio acc) by **`+2.22 pp`** on category (`v4/test`: `85.65%` vs `83.33%`, `+2.32 pp`). That small accuracy increment costs **`~36x` higher CPU P95 latency** (`288.78 ms` full backbone vs `7.98 ms` on `v3/test` / `7.36 ms` on `v4/test`), **`~5.8x` higher resident memory** (`2,429.9 MB` vs `421.2 MB`), and **worse calibration ECE** (`0.1471` vs `0.0506` priority ECE on `v3/test`), so all Qwen candidates remain **`EXPERIMENTAL_NOT_PROMOTED`**. On public natural tickets (`data/v5/natural/test.jsonl`, `N=750`), `Calibrated Linear SVM` achieves `0.8332` Category Macro-F1 (`10.10 ms` P95) while `Production Heuristic V3.1` drops sharply to `0.4010`, proving why supervised ML (`Linear SVM` / encoder research) cannot be replaced by regex rules on real-world distributions.
3. **Architectural Verdict:**  
   **`Calibrated Linear SVM` (`TF-IDF Word+Char + LinearSVC + Calibration`)** is the validated CPU baseline for customer-support triage, paired with deterministic **`HumanEscalationPolicy V3.1`** for zero-FN critical safety gating. Pretrained multilingual & Devanagari/Hinglish dual-stream encoders remain the primary active research direction (partially `NOT_RUN` locally and packaged for remote GPU execution).
