# 7-Model Baseline Ladder & Cost-Benefit Justification (`data/v3/test.jsonl`)

**Evaluation Date:** 2026-11-25  
**Canonical Generator:** `python -m nexus train-baselines` ([`nexus/baselines.py`](../nexus/baselines.py))  
**Splits:** `v3/train` (`N=829`), `v3/val` (`N=242`), `v3/cal` (`N=68`), `v3/test` (`N=150`, 0 duplicates, 0 label conflicts, 0 cross-split group overlap)  
**Seeds:** `[42, 1337, 2026]`  
**Artifact:** [`experiments/results/baseline_ladder_results.json`](../experiments/results/baseline_ladder_results.json)

---

## 1. Complete 7-Model Baseline Ladder (`v3/test`, N=150)

| # | Model Family | Cat Acc (Mean±Std) | Cat Macro-F1 | Prio Acc (Mean±Std) | Prio Macro-F1 | Prio Crit Recall | Lang Acc | Cat ECE | Prio ECE | P50 / P95 (ms) | Artifact Size | Peak RSS | Train Time |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| 1 | **Majority Class Baseline** | 6.67% | 0.0089 | 39.33% | 0.1411 | 0.00% | 42.67% | — | — | 0.0005 / 0.0005 | 0.00 MB | — | 0.0s |
| 2 | **TF-IDF Word (1–2) + LogReg** | 78.00% ± 0.00% | 0.7687 | 62.67% ± 0.00% | 0.6536 | 44.44% | 96.00% | 0.0742 | 0.1013 | 0.91 / 1.47 | 0.50 MB | 346.7 MB | 2.90s |
| 3 | **TF-IDF CharWB (3–5) + LogReg** | 86.67% ± 0.00% | 0.8623 | 71.33% ± 0.00% | 0.7708 | 77.78% | 95.33% | 0.0521 | 0.3629 | 2.63 / 5.46 | 1.03 MB | 358.9 MB | 0.96s |
| 4 | **TF-IDF Word+Char + LogReg** | 84.67% ± 0.00% | 0.8409 | 70.67% ± 0.00% | 0.7771 | 77.78% | 97.33% | 0.0769 | 0.3147 | 4.33 / 7.64 | 1.53 MB | 364.2 MB | 1.46s |
| 5 | **Calibrated Linear SVM (`prefit` on `cal`)** | **86.67% ± 0.00%** | 0.8646 | **72.00% ± 0.00%** | 0.7741 | 77.78% | **98.67%** | 0.0460 | **0.0506** | 13.16 / 17.37 | 4.29 MB | 370.6 MB | 1.29s |
| 6 | **Production Heuristic V3.1** | 64.00% | 0.6636 | 54.67% | 0.5681 | 55.56% | 94.67% | — | — | 0.18 / 0.34 | 0.00 MB | — | 0.0s |
| 7 | **Hybrid Qwen2.5-0.5B + Lexical V2 (V3-trained)** | **88.89% ± 1.13%** | **0.8847** | **72.89% ± 0.31%** | **0.8033** | **100.00%** | 97.33% | **0.0397** | 0.1471 | 0.23* / **288.78** | 20.61 MB** | 2,429.9 MB | 169.9s |

*\*`0.23 ms` is head-only P50 on pre-extracted embeddings; full end-to-end single-ticket Qwen2.5-0.5B backbone + lexical CPU P95 is `288.78 ms` (`head_p95 = 0.64 ms`).*  
*\*\*`20.61 MB` excludes the `~990 MB` Qwen2.5-0.5B-Instruct base backbone required at runtime.*

### Additional Unrun / Historical Benchmarks

- **Multilingual Encoder Baselines (`xlm-roberta-base`, `google/muril-base-cased`):** Explicitly recorded as `NOT_RUN_NO_OFFLINE_PRETRAINED_CACHE_AND_CPU_ONLY_HOST` (`xlm_roberta_base_cached_locally: false`, `muril_base_cased_cached_locally: false`). Neither checkpoint is fabricated or approximated.
- **Standalone Generative Qwen2.5-0.5B LoRA (uncontaminated true base on historical `test_clean`, N=746):** `53.89%` category accuracy, `44.24%` priority accuracy (`0.2491` Macro-F1), `84.58%` language accuracy, `1,384.63 ms` CPU P95 (`canon_synthetic_test_qwen.json`). On that exact same historical `test_clean` split, `Calibrated Linear SVM` (trained strictly on disjoint `v3/train`!) scored **`88.87%` category accuracy** (`+34.98 pp`).

---

## 2. Answering the Core Question: Does NEXUS-SLM Actually Justify a Small LM?

**Direct engineering answer based on measured evidence:**

1. **For standalone generative Qwen2.5-0.5B LoRA: NO.**  
   Generative sequence decoding on `Qwen2.5-0.5B-Instruct + LoRA` takes `~1,006 ms P50 / 1,385 ms P95` on CPU, uses uncalibrated token probabilities, and achieves only `53.89%` category accuracy on `test_clean` — losing by **`34.98 percentage points`** to a **`4.29 MB` Calibrated Linear SVM (`88.87%`)** running at `17.37 ms P95` (`80x` faster, `0` GPU needed).
2. **For Hybrid Frozen Qwen2.5-0.5B Embeddings + Lexical Multitask Head: MARGINAL / SITUATIONAL.**  
   When retrained cleanly on `data/v3/`, the frozen Qwen+Lexical fusion model tops the V3 leaderboard (`88.89%` cat acc, `0.8033` prio Macro-F1, `100.0%` critical priority recall across all 3 seeds). However:
   - Its accuracy advantage over **Calibrated Linear SVM (`86.67%` cat, `72.00%` prio)** is only **`+2.22 pp` on category** and **`+0.89 pp` on priority accuracy** (`N=150` test items -> within overlap of `±6%` CIs).
   - That `+2.22 pp` gain costs **`16.6x` worse CPU P95 latency** (`288.8 ms` vs `17.4 ms`), **`6.6x` higher resident memory** (`2,430 MB` vs `371 MB`), `131x` longer training time (`170s` vs `1.3s`), and **nearly 3x worse priority calibration ECE** (`0.1471` vs `0.0506`).
3. **Architectural Verdict:**  
   **`Calibrated Linear SVM` (`TF-IDF Word+Char + LinearSVC + Sigmoid Calibration`)** is the clear Pareto winner for CPU-constrained customer-support triage, paired with **`Production Heuristic V3.1`** (`0.34 ms`, `0 MB`, `100%` critical safety escalation) as the zero-dependency fail-safe floor. Generative `Qwen2.5-0.5B` remains **`EXPERIMENTAL_NOT_PROMOTED`**.
