# Final Model Leaderboard (Workstream 3)

> **Status:** Complete | **Authoritative Artifact:** [`experiments/results/baseline_ladder_results.json`](file:///C:/Users/avira/Desktop/NEXUS-SLM/experiments/results/baseline_ladder_results.json) & [`experiments/artifacts/qwen25_05b_clean_v2_v4_test_eval.json`](file:///C:/Users/avira/Desktop/NEXUS-SLM/experiments/artifacts/qwen25_05b_clean_v2_v4_test_eval.json)  
> **Protocol:** Identical split partitions; hyperparameters tuned on `val`; calibration fitted on `cal`; multi-seed runs (`42, 1337, 2026`); deterministic `HumanEscalationPolicy V3.1` safety layer applied uniformly at inference time (raw unassisted high-risk recall also reported).

---

## 1. Dataset V4 Held-Out Leaderboard (`data/v4/test.jsonl`, `N = 144`, 0 Conflicts, 0 Leakage)

| Model | Cat Acc | Cat Macro-F1 | Weighted-F1 | Prio Acc | Prio Macro-F1 | Lang Acc | Raw HR Rec | Policy HR Rec / Prec | P95 Latency | Throughput | Model Size |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `majority_class` | 9.03% | 0.0118 | 0.0150 | 58.33% | 0.1842 | 40.28% | 0.00% | 100.00% / 34.27% | 0.0002 ms | 8.0M req/s | 0.0 MB |
| `qwen_05b_clean_v2_lora_true_base`* | 55.56% | 0.5580 | 0.5525 | 52.08% | 0.2657 | 88.19% | 65.31% | 100.00% / 34.27% | ~1480.0 ms/ex | 0.68 req/s | ~1.98 GB + LoRA |
| `heuristic_v3` (Rule Policy V3.1) | 77.08% | 0.7900 | 0.7923 | 64.58% | 0.6780 | **100.00%** | **93.88%** | 95.92% / **48.45%** | **0.38 ms** | **5,839.3 req/s** | **0.0 MB** |
| `tfidf_word_logreg` (3-seed) | 79.17%±0.00% | 0.7955±0.0000 | 0.7883 | 70.14%±0.00% | 0.6976±0.0000 | 97.22% | 73.47% | 95.92% / 38.52% | 1.66 ms | 953.9 req/s | 0.43 MB |
| `exp_v4_distilled_student` (3-seed) | 81.71%±0.66% | 0.8192±0.0042 | 0.8151 | 70.14%±0.98% | 0.7081±0.0225 | 96.30% | 67.35% | **97.28%** / 41.22% | 3.07 ms | 489.7 req/s | 3.16 MB |
| `linear_svm_calibrated` (3-seed) | 83.33%±0.00% | 0.8342±0.0000 | 0.8297 | 71.53%±0.00% | 0.6977±0.0000 | 97.22% | 61.22% | 95.92% / 40.52% | 7.36 ms | 198.4 req/s | 3.31 MB |
| `exp_v4_hybrid_gated` (3-seed) | 84.49%±1.82% | 0.8466±0.0171 | 0.8411 | 70.60%±0.66% | 0.7311±0.0092 | 97.92% | 68.71% | 95.24% / 41.30% | 288.78 ms** | 4.9 req/s | 17.01 MB + Qwen |
| `tfidf_word_char_logreg` (3-seed) | 84.72%±0.00% | 0.8502±0.0000 | 0.8449 | **72.22%**±0.00% | **0.7438**±0.0000 | 97.22% | 83.67% | 95.92% / 40.87% | 3.92 ms | 386.1 req/s | 1.25 MB |
| `tfidf_char_logreg` (3-seed) | 85.42%±0.00% | 0.8548±0.0000 | 0.8510 | 66.67%±0.00% | 0.6911±0.0000 | 97.22% | 73.47% | 95.92% / 40.52% | **1.68 ms** | 929.7 req/s | **0.82 MB** |
| `qwen_hybrid_multitask_v2` (3-seed) | **85.65%**±0.87% | **0.8582**±0.0089 | **0.8536** | 71.76%±1.31% | 0.7319±0.0060 | 98.61% | 67.35% | 93.88% / 41.07% | 288.78 ms** | 4.9 req/s | 17.70 MB + Qwen |
| `xlm-roberta-base` / `muril-base-cased` | **NOT_RUN** | — | — | — | — | — | — | — | — | — | Not cached offline |

*\*Evaluated live via [`qwen25_05b_clean_v2_v4_test_eval.json`](file:///C:/Users/avira/Desktop/NEXUS-SLM/experiments/artifacts/qwen25_05b_clean_v2_v4_test_eval.json) (`batch=16`, `213.11 s` total, `1479.95 ms/sample` amortized); note V2 LoRA had unified pool overlap prior to V4 isolation yet still scored only `55.56%`.*  
*\*\*Full end-to-end runtime requires frozen Qwen2.5-0.5B encoder forward pass (`P50 186.37 ms / P95 288.78 ms`, ~`2,429.9 MB` peak RSS in `runtime_inference_benchmarks_v2.json`).*

---

## 2. Dataset V3 Cross-Check Leaderboard (`data/v3/test.jsonl`, `N = 150`)

| Model | Cat Acc | Cat Macro-F1 | Prio Acc | Prio Macro-F1 | Lang Acc | Policy HR Rec / Prec | P95 Latency |
|---|---:|---:|---:|---:|---:|---|---:|
| `majority_class` | 6.67% | 0.0089 | 39.33% | 0.1411 | 42.67% | 100.00% / 57.43% | 0.0001 ms |
| `tfidf_word_logreg` | 78.00% | 0.7687 | 62.67% | 0.6536 | 96.00% | 100.00% / 65.89% | 1.58 ms |
| `tfidf_word_char_logreg` | 84.67% | 0.8409 | 70.67% | **0.7771** | 97.33% | 100.00% / 69.11% | 3.33 ms |
| `exp_v4_distilled_student` | 85.11%±0.63% | 0.8479±0.0089 | 70.66%±1.89% | 0.7393±0.0284 | 95.33% | 99.21% / 69.14% | 3.86 ms |
| `tfidf_char_logreg` | 86.67% | 0.8623 | 71.33% | 0.7708 | 95.33% | 100.00% / 66.41% | 2.47 ms |
| `linear_svm_calibrated` | 86.67% | 0.8646 | 72.00% | 0.7741 | **98.67%** | 95.29% / 68.64% | 7.98 ms |
| `exp_v4_hybrid_gated` | 87.11%±1.13% | 0.8661±0.0123 | 69.11%±3.19% | 0.7464±0.0425 | 98.22% | 96.08% / 70.02% | 288.78 ms |
| `qwen_hybrid_multitask_v2` | 88.89%±1.13% | 0.8847±0.0105 | 72.89%±0.31% | **0.8033**±0.0017 | 97.33% | 96.47% / 70.30% | 288.78 ms |
| `heuristic_v3` | **94.67%** | **0.9414** | **73.33%** | 0.7699 | 98.00% | 89.41% / **72.38%** | **0.27 ms** |

---

## 3. Per-Language V4 Performance (Seed 42 Reference)

| Model | English Acc / F1 (`N=47`) | Hindi Acc / F1 (`N=39`) | Hinglish Acc / F1 (`N=58`) | Hindi/Hinglish Gap vs. EN |
|---|---|---|---|---|
| `heuristic_v3` | 70.21% / 0.7024 | 79.49% / 0.7902 | 81.03% / 0.8083 | `+9.28 pp / +10.82 pp` |
| `tfidf_word_logreg` | 76.60% / 0.7985 | 76.92% / 0.7288 | 82.76% / 0.7726 | `+0.32 pp / +6.16 pp` |
| `tfidf_char_logreg` | 80.85% / 0.8293 | **84.62%** / **0.8308** | 89.66% / 0.8845 | `+3.77 pp / +8.81 pp` |
| `tfidf_word_char_logreg` | 78.72% / 0.8204 | **84.62%** / 0.7975 | 89.66% / 0.8704 | `+5.90 pp / +10.94 pp` |
| `linear_svm_calibrated` | 80.85% / 0.8293 | 82.05% / 0.7876 | 86.21% / 0.8393 | `+1.20 pp / +5.36 pp` |
| `qwen_hybrid_multitask_v2` | **87.23%** / **0.8856** | 79.49% / 0.8070 | **91.38%** / **0.8968** | `-7.74 pp / +4.15 pp` |
| `exp_v4_hybrid_gated` | 85.11% / **0.9000** | 82.05% / 0.8073 | 89.66% / 0.8859 | `-3.06 pp / +4.55 pp` |
| `exp_v4_distilled_student` | 76.60% / 0.7871 | 74.36% / 0.6899 | 89.66% / **0.9036** | `-2.24 pp / +13.06 pp` |

---

## 4. Objective Scientific Decision

**Does Qwen2.5-0.5B neural inference justify its complexity over TF-IDF + Linear classifiers?**  
**No — not for automatic production routing right now:**

1. On conflict-free, leak-free `data/v4/test.jsonl`, `qwen_hybrid_multitask_v2` (`85.65%` / `0.8582` F1) outperforms character n-gram TF-IDF Logistic Regression (`85.42%` / `0.8548` F1) by just **`+0.23 pp` accuracy / `+0.34 pp` F1** — within one-third of a single standard deviation (`±0.87%`) — while incurring **`172x` higher P95 latency** (`288.78 ms` vs. `1.68 ms`), **~2.4 GB runtime RSS** vs. `~506 MB`, and **`21.5x` larger artifact head** (`17.7 MB` + `~1.98 GB` backbone vs. `0.82 MB`).
2. `tfidf_word_char_logreg` (`1.25 MB`, `3.92 ms` P95) achieves higher raw high-risk recall (`83.67%` vs. `67.35%`) and slightly higher base priority Macro-F1 (`0.7438` vs. `0.7319`) than `qwen_hybrid_multitask_v2`.
3. When combined with deterministic `HumanEscalationPolicy V3.1` and `rule_assisted_priority` (see Workstream 4), a lightweight linear/char+word TF-IDF classifier dominates cost-quality tradeoffs. Both `nexus-v2-hybrid-multitask` and `nexus-qlora-v1` neural promotion remain **`EXPERIMENTAL_NOT_PROMOTED`**, awaiting `human_eval_v2` (`N >= 300`).
