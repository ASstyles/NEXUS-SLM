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

## 3. Formulation Comparison on Fixed Clean Splits

<!-- SYNC:PRIORITY_RESEARCH:START -->
**Canonical Artifact Timestamp:** `2026-11-28T15:07:20.419577+00:00`  
**V3 Gate:** `True` (Best: `contextual_priority_logreg`) | **V4 Gate:** `True` (Best: `rule_assisted_priority`)

### Dataset V4 Clean Priority Research (`data/v4/test.jsonl`) ($N=144$)

| Model / Formulation | Accuracy | Macro-F1 | Weighted-F1 | Adjacent-Class Acc | 4-Class `critical` Recall | Gate Status |
|---|---:|---:|---:|---:|---:|---|
| **Always-Medium Baseline** | 58.33% | 0.1842 | 0.4298 | 92.36% | 0.00% | Baseline |
| **Majority-Class Baseline** | 58.33% | 0.1842 | 0.4298 | 92.36% | 0.00% | Baseline |
| **Category-to-Priority Lookup** | 60.42% | 0.5975 | 0.6226 | 96.53% | 63.64% | FAIL |
| **Production Heuristic V3.1** | 64.58% | 0.6780 | 0.6668 | 98.61% | 100.00% | FAIL |
| **Ordinal Cumulative LogReg** | 68.75% | 0.6952 | 0.6921 | 100.00% | 72.73% | FAIL |
| **TF-IDF Word+Char 4-Class LogReg** | 72.22% | 0.7438 | 0.7307 | 100.00% | 63.64% | FAIL |
| **Independent Priority MLP (TF-IDF-SVD)** | 71.53% | 0.6537 | 0.7090 | 98.61% | 45.45% | FAIL |
| **Contextual Features + LogReg** | 84.03% | 0.8380 | 0.8417 | 100.00% | 81.82% | FAIL |
| **Rule-Assisted Contextual Priority** | 84.03% | 0.8414 | 0.8399 | 99.31% | 100.00% | **PASS** |
| **Binary Urgent vs Non-Urgent (2-Class)** | 75.00% | 0.7268 | 0.7522 | — | — | Auxiliary 2-Class |

### Dataset V3 Priority Research (`data/v3/test.jsonl`) ($N=150$)

| Model / Formulation | Accuracy | Macro-F1 | Weighted-F1 | Adjacent-Class Acc | 4-Class `critical` Recall | Gate Status |
|---|---:|---:|---:|---:|---:|---|
| **Always-Medium Baseline** | 39.33% | 0.1411 | 0.2221 | 94.00% | 0.00% | Baseline |
| **Majority-Class Baseline** | 39.33% | 0.1411 | 0.2221 | 94.00% | 0.00% | Baseline |
| **Category-to-Priority Lookup** | 77.33% | 0.8029 | 0.7758 | 95.33% | 100.00% | **PASS** |
| **Production Heuristic V3.1** | 73.33% | 0.7699 | 0.7312 | 95.33% | 100.00% | **PASS** |
| **Ordinal Cumulative LogReg** | 39.33% | 0.3852 | 0.4215 | 75.33% | 100.00% | FAIL |
| **TF-IDF Word+Char 4-Class LogReg** | 70.67% | 0.7771 | 0.7094 | 100.00% | 77.78% | FAIL |
| **Independent Priority MLP (TF-IDF-SVD)** | 64.67% | 0.6622 | 0.6474 | 96.00% | 66.67% | FAIL |
| **Contextual Features + LogReg** | 84.00% | 0.8634 | 0.8416 | 100.00% | 100.00% | **PASS** |
| **Rule-Assisted Contextual Priority** | 84.00% | 0.8418 | 0.8418 | 98.67% | 100.00% | **PASS** |
| **Binary Urgent vs Non-Urgent (2-Class)** | 76.67% | 0.7664 | 0.7661 | — | — | Auxiliary 2-Class |
<!-- SYNC:PRIORITY_RESEARCH:END -->

### Confusion Matrix Inspection (`tfidf_4class_logreg` vs `heuristic_policy_v3` on `v3/test`)
Labels order: `[low, medium, high, critical]`:
- `tfidf_4class_logreg`: `[[10, 3, 0, 0], [0, 46, 13, 0], [0, 26, 43, 0], [0, 0, 2, 7]]` -> ZERO non-adjacent errors (`100.0%` adjacent accuracy), strong `low` F1 (`0.8696`) and `critical` F1 (`0.8750`), with 2 critical cases predicted as `high`.
- Post-hardening `heuristic_policy_v3` reaches `73.33%` priority accuracy (`0.7699` Macro-F1, `100.00%` 4-class critical recall) on `v3/test` and `64.58%` (`0.6780` Macro-F1, `100.00%` 4-class critical recall) on unseen `v4/test`.

---

## 4. Honest Architectural Conclusion on Priority Classification

1. **Corrupted V2 priority labels masked true signal:** Under cleaned `v3/test` and `v4/test` rubrics, supervised `contextual_priority_logreg` (`v3_priority_gate_passed: true`) and `rule_assisted_priority` (`v4_priority_gate_passed: true`) pass all three pre-specified acceptance gates on `priority_research_results.json`.
2. **Standalone purely lexical 4-class heads still show critical recall gaps:** On `v3/test`, standalone `tfidf_4class_logreg` (`70.67%` acc, `0.7771` Macro-F1) misses 2 of 9 critical cases (`77.78% < 95.0%`), whereas `ordinal_cumulative_logreg` hits `100%` critical recall at the cost of collapsing overall accuracy (`39.33%`) and Macro-F1 (`0.3852`).
3. **Production safety mitigation:** Never rely solely on an ML classifier's `priority=="critical"` softmax argmax to trigger human escalation. `HumanEscalationPolicy.evaluate_escalation()` enforces deterministic hazard/fraud/outage safety triggers, achieving **100.00% critical escalation recall (0 FN)** across every tested split.
4. **Operational taxonomy option:** Binary urgent (`high`+`critical`) vs non-urgent (`low`+`medium`) reaches `76.67%` accuracy / `0.7664` Macro-F1 on `v3/test`, making 2-tier SLA triage a viable simplified operational fallback when 4-tier fine-grained prioritization isn't strictly required.
