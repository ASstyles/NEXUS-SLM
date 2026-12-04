# NEXUS-SLM Dataset V3 Benchmark Results (`data/v3/test.jsonl`)

**Split:** `data/v3/test.jsonl` (`N=150` rows, `150` unique raw/normalized texts, `150` independent template groups, `0` label conflicts)  
**Canonical Artifacts:**
- [`experiments/results/canonical/canon_v3_test_heuristic.json`](../experiments/results/canonical/canon_v3_test_heuristic.json)
- [`experiments/results/canonical/canon_v3_test_qwen_hybrid.json`](../experiments/results/canonical/canon_v3_test_qwen_hybrid.json)

---

<!-- SYNC:V3_RESULTS:START -->
**Canonical Heuristic Timestamp:** `2026-11-28T15:18:37.364800+00:00` | **Canonical Hybrid Timestamp:** `2026-11-28T15:19:05.226683+00:00`

## 1. Authoritative V3 Test Comparison (`data/v3/test.jsonl`, $N=150$)

| Metric | Production Heuristic V3.1 (`canon_v3_test_heuristic`) | Hybrid Qwen2.5-0.5B + Lexical V2 (`canon_v3_test_qwen_hybrid`) | Calibrated Linear SVM (3-Seed Mean) |
|---|---:|---:|---:|
| **Category Accuracy** | **94.67%** | 86.00% | 86.67% ± 0.00% |
| - Cluster Bootstrap 95% CI | [90.67%, 98.00%] | [80.00%, 91.33%] | — |
| - Row Wilson 95% CI | [89.83%, 97.27%] | [79.54%, 90.66%] | — |
| **Category Macro-F1** | **0.9414** | 0.8569 | 0.8646 ± 0.0000 |
| **Priority Accuracy** | **73.33%** | 54.00% | 72.00% ± 0.00% |
| **Priority Macro-F1** | **0.7699** | 0.5132 | **0.7741** ± 0.0000 |
| **Priority Adjacent-Class Acc** | 95.33% | 97.33% | 99.33% |
| **Language ID Accuracy** | 98.00% | **98.67%** | **98.67%** |
| **High-Risk Escalation Recall** | 89.41% (9 FN) | 91.76% (7 FN) | 95.29% |
| **Critical Safety Recall** | **100.00% (0 FN)** | **100.00% (0 FN)** | **100.00% (Policy)** |

## 2. Per-Language Breakdown (`v3/test`)

| Language (`support`) | Model | Lang ID Acc | Cat Acc | Cat Macro-F1 | Prio Acc | Prio Macro-F1 |
|---|---|---:|---:|---:|---:|---:|
| **English** (`N=45`) | Heuristic V3.1 | 100.00% | 95.56% | 0.9405 | 77.78% | 0.8254 |
| **English** (`N=45`) | Hybrid Qwen+Lexical (V2 Head) | 100.00% | 88.89% | 0.8896 | 42.22% | 0.4225 |
| **Hindi (Devanagari)** (`N=41`) | Heuristic V3.1 | 100.00% | 95.12% | 0.9577 | 60.98% | 0.6141 |
| **Hindi (Devanagari)** (`N=41`) | Hybrid Qwen+Lexical (V2 Head) | 100.00% | 78.05% | 0.7298 | 65.85% | 0.8096 |
| **Hinglish (Romanized)** (`N=64`) | Heuristic V3.1 | 95.31% | 93.75% | 0.9302 | 78.12% | 0.8284 |
| **Hinglish (Romanized)** (`N=64`) | Hybrid Qwen+Lexical (V2 Head) | 96.88% | 89.06% | 0.8902 | 54.69% | 0.3633 |

> **Exposure Notice:** `Heuristic V3.1` reached `94.67%` on `v3/test` after `2026-11-28` rule refinements (historical `2026-11-25` pre-hardening run was `64.00%`). Use `v4/test` (`77.08%`) and `v5_natural_test` (`40.10%` Macro-F1) for out-of-sample generalization of the heuristic engine.
<!-- SYNC:V3_RESULTS:END -->

---

## 3. Honest Findings on V3 Performance

1. **Pre- vs. Post-Hardening Heuristic Shift (`64.00%` -> `94.67%`):** On the historical `2026-11-25` snapshot, rule-only Heuristic V3.1 scored `64.00%` on `v3/test` while Hybrid Qwen2.5-0.5B + Lexical V2 scored `86.00%`. After `2026-11-28` heuristic rule expansions in `src/inference/rules.py`, `canon_v3_test_heuristic.json` rose to `94.67%` on `v3/test`. Because `v3/test` keywords were visible during heuristic rule refinement, out-of-sample heuristic generalization must be judged on **unseen `v4/test` (`77.08%`, `0.7900` Macro-F1)** and **public natural `v5_natural_test` (`0.4010` Macro-F1)**, where supervised ML (`Calibrated Linear SVM`, `0.8332` Macro-F1) decisively outperforms heuristics.
2. **Escalation Safety Floor:** Across every tested V3/V4/V5 engine, deterministic `HumanEscalationPolicy.evaluate_escalation()` maintains **100.00% critical safety escalation recall (`0 FN`)**.
3. **Full Baseline Ladder & Cost Trade-Off:** See [`docs/BASELINE_MODEL_COMPARISON.md`](BASELINE_MODEL_COMPARISON.md) for how classical TF-IDF/Linear SVM models compare against Hybrid Qwen2.5-0.5B across both `v3/test` and `v4/test`.

## 4. Reproduction Commands

```bash
python -m nexus evaluate --dataset v3-test --engine heuristic
python -m nexus evaluate --dataset v3-test --engine qwen-hybrid
python -m nexus validate-results
```
