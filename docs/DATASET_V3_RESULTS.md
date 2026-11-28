# NEXUS-SLM Dataset V3 Benchmark Results (`data/v3/test.jsonl`)

**Evaluation Date:** 2026-11-25  
**Split:** `data/v3/test.jsonl` (`N=150` rows, `150` unique raw/normalized texts, `150` independent template groups, `0` label conflicts)  
**Canonical Artifacts:**
- [`experiments/results/canonical/canon_v3_test_heuristic.json`](../experiments/results/canonical/canon_v3_test_heuristic.json)
- [`experiments/results/canonical/canon_v3_test_qwen_hybrid.json`](../experiments/results/canonical/canon_v3_test_qwen_hybrid.json)

---

## 1. Heuristic V3.1 vs. Hybrid Qwen2.5-0.5B + Lexical V2 on `v3/test`

| Metric | Production Heuristic V3.1 | Hybrid Qwen2.5-0.5B + Lexical V2 |
|---|---:|---:|
| **Category Accuracy** | 64.00% | **86.00%** |
| - Cluster Bootstrap 95% CI | [56.00%, 71.33%] | [80.00%, 91.33%] |
| - Row Wilson 95% CI | [56.06%, 71.24%] | [79.54%, 90.66%] |
| **Category Macro-F1** | 0.6636 [0.5849, 0.7171] | **0.8569** [0.7876, 0.9103] |
| **Category Weighted-F1** | 0.6637 | **0.8611** |
| **Priority Accuracy** *(46.0% High / 39.3% Medium)* | **54.67%** [46.67%, 62.67%] | 54.00% [46.00%, 62.00%] |
| **Priority Macro-F1** | **0.5681** [0.4508, 0.6609] | 0.5132 [0.3779, 0.6164] |
| **Priority Adjacent-Class Accuracy** | 84.00% | **97.33%** |
| **Priority 4-Class Critical Recall** *(label `critical`)* | **55.56%** | 33.33% |
| **Language ID Accuracy** | 94.67% | **98.67%** |
| **High-Risk Escalation Recall** | **83.53%** (14 FN) | 81.18% (16 FN) |
| **High-Risk Escalation Precision** | **74.74%** | 69.00% |
| **Overall Escalation Rate** | **63.33%** | 66.67% |
| **Escalation Critical Safety Recall** | **100.00%** (0 FN) | **100.00%** (0 FN) |
| **Safety Risk Separation Recall / Precision** | 62.50% / 81.40% | **69.64%** / **82.98%** |
| **JSON Validity Rate** | 100.00% | 100.00% |

---

## 2. Per-Language Breakdown (`v3/test`)

| Language (`support`) | Model | Lang ID Acc | Cat Acc | Cat Macro-F1 | Prio Acc | Prio Macro-F1 |
|---|---|---:|---:|---:|---:|---:|
| **English** (`N=45`) | Heuristic V3.1 | 100.00% | 73.33% | 0.6786 | **53.33%** | **0.5467** |
| **English** (`N=45`) | Hybrid Qwen+Lexical | 100.00% | **88.89%** | **0.8896** | 42.22% | 0.4225 |
| **Hindi (Devanagari)** (`N=41`) | Heuristic V3.1 | 100.00% | 63.41% | 0.6311 | 43.90% | 0.5379 |
| **Hindi (Devanagari)** (`N=41`) | Hybrid Qwen+Lexical | 100.00% | **78.05%** | **0.7298** | **65.85%** | **0.8096** |
| **Hinglish (Romanized)** (`N=64`) | Heuristic V3.1 | 87.50% | 57.81% | 0.5554 | **62.50%** | **0.5823** |
| **Hinglish (Romanized)** (`N=64`) | Hybrid Qwen+Lexical | **96.88%** | **89.06%** | **0.8902** | 54.69% | 0.3633 |

---

## 3. Honest Findings on V3 Performance

1. **Category generalization gap exposed:** Once template leakage (`27.3%`) and duplicate inflation (`7.3x`) are eliminated, rule-only Heuristic V3.1 drops from `73.19%` on `test_clean` to `64.00%` on diverse `v3/test`, whereas Hybrid Qwen2.5-0.5B + Lexical V2 maintains `86.00%` category accuracy (`+22.00 pp`, statistically non-overlapping cluster CIs `[56.00%, 71.33%]` vs `[80.00%, 91.33%]`).
2. **Priority remains the weakest axis:** Both systems reach only `~54%` 4-class priority accuracy on `v3/test`, and 4-class `critical` recall is `55.56%` (Heuristic) / `33.33%` (Hybrid V2 pre-retuning) — although the deterministic **escalation safety gate** guarantees `100.00% (0 FN)` human escalation on every critical ticket.
3. **Full 7-Model Baseline Ladder & Cost Trade-Off:** See [`docs/BASELINE_MODEL_COMPARISON.md`](BASELINE_MODEL_COMPARISON.md) for how classical TF-IDF/Linear SVM models compare against Hybrid Qwen2.5-0.5B on the exact same `v3/test` partition.

## 4. Reproduction Commands

```bash
python -m nexus evaluate --dataset v3-test --engine heuristic
python -m nexus evaluate --dataset v3-test --engine qwen-hybrid
python -m nexus validate-results
```
