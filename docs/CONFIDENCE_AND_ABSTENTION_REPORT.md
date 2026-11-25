# Confidence Calibration & Abstention Analysis

**Evaluation Date:** 2026-11-25  
**Artifacts:**
- [`experiments/artifacts/calibration_and_safety_revalidation_v3.json`](../experiments/artifacts/calibration_and_safety_revalidation_v3.json)
- [`experiments/results/baseline_ladder_results.json`](../experiments/results/baseline_ladder_results.json)
- Reliability Plot: [`experiments/artifacts/calibration_reliability_v3.png`](../experiments/artifacts/calibration_reliability_v3.png)

---

## 1. Strict Epistemic Confidence Semantics (`api/main.py`)

A core finding of NEXUS recovery was eliminating misleading "confidence scores" from non-probabilistic components:

| Inference Engine / Mode | `confidence` Field | `calibrated_confidence` | `confidence_status` | Calibration Valid? |
|---|---|---|---|---|
| **Heuristic Fallback V3.1** | `null` | `null` | `unavailable` | N/A (rules emit no probability distribution) |
| **Generative Qwen2.5-0.5B LoRA** | sequence/token likelihood | `null` | `uncalibrated_generative_token_prob` | **No** (generative argmax token probability is not calibrated) |
| **Tuned Calibrated Linear SVM / Hybrid V2** | posterior probability | temperature/sigmoid probability | `calibrated_temperature` *(when calibrated)* | **Yes** (calibrated via held-out CV / validation split) |

*Note:* Previously `api/main.py` emitted `"uncalibrated_heuristic"` even for generative neural outputs and `src/evaluation/calibration.py` treated heuristics/generative strings poorly; that distinction is now explicitly enforced in API responses (`confidence_status`).

---

## 2. Multiclass Calibration Results on Dataset V3 Test (`N=150`)

### A. Cross-Model Comparison (`baseline_ladder_results.json` & `calibration_and_safety_revalidation_v3.json`)

| Model / Calibration Regime | Accuracy | Mean Conf | ECE | MCE | Brier | NLL | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| **Uncalibrated Softmax Margin LinearSVM (`C=1.0`)** | 86.67% | 0.1945 | 0.6722 | 0.7620 | 0.7144 | 1.7461 | Severe under-confidence from raw multi-class margin softmax |
| **Prefit Sigmoid on Tiny Cal Split (`N=68`, `~4.8/class`)** | 84.00% | 0.6016 | 0.2384 | 0.8081 | 0.2832 | 0.6529 | Over-regularized Platt fit due to `~4.8` examples per class |
| **CV=3 Sigmoid LinearSVM (`C=1.0`, untuned)** | 87.33% | 0.6443 | 0.2290 | 0.3004 | 0.2503 | 0.5689 | Under-confident (`-0.2290` gap) at low margin `C=1.0` |
| **Tuned `Calibrated Linear SVM` (Category, `baseline_ladder`)** | **86.67%** | — | **0.0460** | — | — | — | Strongest classical calibration on both Cat (`0.0460`) and Prio (`0.0506`) |
| **Hybrid Qwen2.5-0.5B + Lexical V2 (Temp-Scaled `cal`, Cat)** | **89.33%** | 0.9222 | **0.0397** | 0.6356 | 0.1680 | 0.3704 | Lowest Category ECE (`0.0397`), higher Priority ECE (`0.1471`) |

### B. Per-Language Calibration (`CV=3 Sigmoid LinearSVM`, `v3/test`, N=150)

| Language | Support | Accuracy | Mean Conf | ECE | Brier | NLL |
|---|---:|---:|---:|---:|---:|---:|
| **English** | 45 | 84.44% | 0.6500 | 0.1944 | 0.2525 | 0.5547 |
| **Hindi (Devanagari)** | 41 | 80.49% | 0.6276 | 0.1773 | 0.2932 | 0.6565 |
| **Hinglish (Romanized)** | 64 | 93.75% | 0.6510 | 0.2865 | 0.2212 | 0.5228 |

*(At untuned `C=1.0`, CV=3 Platt scaling is conservative across all three languages — highest accuracy occurs on Hinglish `93.75%` where probabilities stay around `0.65`, driving a negative overconfidence gap of `-0.2865`.)*

---

## 3. Selective Abstention & Risk-Coverage Curve (`CV=3 Sigmoid LinearSVM`, N=150)

Raising confidence abstention threshold $\tau$ (routing tickets with $\max p < \tau$ to human triage) trades automated coverage for higher selective accuracy:

| Confidence Threshold ($\tau$) | Automated Coverage | Selective Accuracy | Abstained (Routed to Human) |
|---:|---:|---:|---:|
| `0.00` *(no abstention)* | 100.00% | 87.33% | 0 / 150 |
| `0.40` | 86.00% | 92.25% | 21 / 150 |
| `0.50` | 76.00% | 94.74% | 36 / 150 |
| `0.60` | 63.33% | 96.84% | 55 / 150 |
| `0.70` | 45.33% | **100.00%** | 82 / 150 |
| `0.80` | 24.67% | **100.00%** | 113 / 150 |

![Calibration Reliability Diagram V3](../experiments/artifacts/calibration_reliability_v3.png)
