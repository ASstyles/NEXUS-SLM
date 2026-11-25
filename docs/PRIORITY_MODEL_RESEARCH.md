# Priority Classification Model Research (`v3/test`, N=150)

**Evaluation Date:** 2026-11-25  
**Canonical Generator:** `python -m nexus train-baselines` ([`nexus/baselines.py`](../nexus/baselines.py))  
**Machine-Readable Results:** [`experiments/results/priority_research_results.json`](../experiments/results/priority_research_results.json)

---

## 1. Why Priority Failed Historically (`test_clean`, N=746)

Our forensic reproduction ([`CLAUDE_AUDIT_REPRODUCTION.md`](CLAUDE_AUDIT_REPRODUCTION.md)) confirmed that `generate_dataset_v2.py` sampled `priority` at random independently of ticket text, producing `41 / 291` conflicting priority ground truths on `test_clean` and `292 / 1,506` on `train_clean`. On corrupted V2 labels, an **always-medium** constant predictor achieved `50.54%` accuracy while the historical V2 heuristic scored `36.46%` (Refined V2 `38.47%` in current canonical re-eval).

Dataset V3 (`data/v3/`) eliminates every duplicate and label conflict under deterministic operational `rubric_v3.0.0`, providing a valid benchmark (`N=150` unique test scenarios: `critical=9`, `high=69`, `medium=59`, `low=13`).

---

## 2. Pre-Specified Priority Acceptance Criteria (Not Lowered Post-Hoc)

| Criterion | Required Threshold | Purpose |
|---|---:|---|
| Margin over Majority Class | >= +10.0 pp | Prove signal above class prior |
| Priority Macro-F1 | >= 0.7500 | Prevent collapse on minority `critical`/`low` classes |
| 4-Class `critical` Recall | >= 0.9500 | Avoid mislabeling critical urgency incidents |

---

## 3. Formulation Comparison on Same Fixed Split (`data/v3/test.jsonl`, N=150)

| Model / Formulation | Accuracy | Macro-F1 | Weighted-F1 | Adjacent-Class Acc | 4-Class `critical` Recall | Gate Status |
|---|---:|---:|---:|---:|---:|---|
| **Always-Medium Baseline** | 39.33% | 0.1411 | 0.2221 | 94.00% | 0.00% | Baseline |
| **Majority-Class Baseline** | 39.33% | 0.1411 | 0.2221 | 94.00% | 0.00% | Baseline |
| **Category-to-Priority Lookup** | 54.00% | 0.5641 | 0.5824 | 82.67% | 55.56% | **FAIL** |
| **Production Heuristic V3.1** | 54.67% | 0.5681 | 0.5852 | 84.00% | 55.56% | **FAIL** |
| **Ordinal Cumulative LogReg** | 39.33% | 0.3852 | 0.4215 | 75.33% | **100.00%** | **FAIL** (`macro_f1=0.3852`) |
| **Contextual Features + LogReg** (`cat` + length + urgency cues) | **74.00%** | 0.7381 | 0.7371 | 99.33% | 55.56% | **FAIL** |
| **Rule-Assisted Contextual Priority** | **74.00%** | 0.7381 | 0.7371 | 99.33% | 55.56% | **FAIL** |
| **TF-IDF Word+Char 4-Class LogReg** | 70.67% | **0.7771** | 0.7094 | **100.00%** | 77.78% | **FAIL** (`crit_rec < 0.95`) |
| **Binary Urgent (`high`/`critical`) vs Non-Urgent** | 76.67% | 0.7664 | 0.7661 | — *(2-class)* | — | Auxiliary binary formulation |
| **Calibrated Linear SVM (3-seed mean)** | 72.00% | 0.7741 | — | — | 77.78% | **FAIL** (`crit_rec < 0.95`) |
| **Hybrid Qwen2.5-0.5B + Lexical V2 (V3-retrained, 3-seed mean)** | 72.89% ± 0.31% | **0.8033 ± 0.0017** | — | — | **100.00%** | **PASS (in V3-trained baseline ladder)** |

### Confusion Matrix Inspection (`tfidf_4class_logreg` vs `always_medium`)
Labels order: `[low, medium, high, critical]`:
- `tfidf_4class_logreg`: `[[10, 3, 0, 0], [0, 46, 13, 0], [0, 26, 43, 0], [0, 0, 2, 7]]` -> ZERO non-adjacent errors (`100.0%` adjacent accuracy), strong `low` F1 (`0.8696`) and `critical` F1 (`0.8750`), with 2 critical cases predicted as `high`.
- `heuristic_policy_v3`: `[[13, 0, 0, 0], [23, 33, 3, 0], [24, 14, 31, 0], [0, 0, 4, 5]]` -> `4` critical tickets labeled `high` by raw priority rules (though escalated `100%` by safety policy).

---

## 4. Honest Architectural Conclusion on Priority Classification

1. **Pure heuristic priority (`54.67%`) is no longer worse than majority class (`39.33%`, `+15.34 pp`) once corrupted labels are fixed**, yet remains substantially below supervised TF-IDF/Linear SVM (`70.67%–72.00%` acc, `0.774–0.777` F1) and V3-retrained Hybrid Qwen+Lexical (`72.89%` acc, `0.8033` F1).
2. **`priority_research_results.json` standalone gate status is `v3_priority_gate_passed: false`** because the classical winner (`tfidf_4class_logreg`) misses 2 of 9 critical cases on its raw classifier head (`77.78% < 95.0%`), whereas an overly aggressive `ordinal_cumulative_logreg` reaches `100%` critical recall at the cost of collapsing overall accuracy (`39.33%`) and Macro-F1 (`0.3852`).
3. **Production safety mitigation:** Never rely solely on an ML classifier's `priority=="critical"` softmax argmax to trigger human escalation. `HumanEscalationPolicy.evaluate_escalation()` enforces `tier_1`–`tier_3` deterministic hazard/fraud/outage triggers, achieving **100.00% critical escalation recall (0 FN)** across every tested split.
4. **Operational taxonomy option:** Binary urgent (`high`+`critical`) vs non-urgent (`low`+`medium`) reaches `76.67%` accuracy / `0.7664` Macro-F1 without label ambiguity between `medium` vs `high` SLAs, making 2-tier SLA triage a viable simplified operational fallback when 4-tier fine-grained prioritization isn't strictly required.
