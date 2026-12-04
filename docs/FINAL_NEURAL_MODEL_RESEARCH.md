# Final Neural Model Research Report (Historical Workstream 5 Snapshot)

> [!NOTE]
> **Historical Workstream 5 Notice:** This report documents Workstream 5 experiments on Dataset V4 (`N=144`). The active V5 multilingual neural research suite (`Char-CNN+Script`, `Distil-mBERT`, `mBERT` completed locally; `XLM-R`, `MuRIL`, `IndicBERTv2`, `HingRoBERTa`, and `ScriptAwareDualStreamClassifier` packaged `NOT_RUN` for remote GPU) is tracked in [`docs/RESEARCH_GAP_AND_NOVELTY.md`](RESEARCH_GAP_AND_NOVELTY.md) and [`experiments/artifacts/research_v5/`](../experiments/artifacts/research_v5/).

> **Status:** Complete (V4 Scope) | **Deployment Gate Status:** `EXPERIMENTAL_NOT_PROMOTED`  
> **Code:** [`src/models/multitask_v2.py`](file:///C:/Users/avira/Desktop/NEXUS-SLM/src/models/multitask_v2.py), [`nexus/baselines.py`](file:///C:/Users/avira/Desktop/NEXUS-SLM/nexus/baselines.py)

---

## 1. Research Objective & Protocol Hygiene

Workstream 5 evaluates three neural architectures under strict split discipline on **Dataset V4** (`train N=679`, `val N=94`, `cal N=62`, `test N=144`, `0` leakage, seeds `42, 1337, 2026`):
- **Training only on `v4/train`** (`679` rows, `492` isolated semantic groups).
- **Model selection strictly on `v4/val`** (`N=94`).
- **Post-hoc temperature calibration strictly on `v4/cal`** (`N=62`).
- **One-shot evaluation on locked `v4/test`** (`N=144`).

We also evaluated the existing V2 generative `Qwen2.5-0.5B-Instruct + clean_v2 LoRA` checkpoint live on `v4/test` (`213.11 s` batched CPU inference; `experiments/artifacts/qwen25_05b_clean_v2_v4_test_eval.json`) to test generative decoding against single-forward architectures.

---

## 2. Candidate Architectures Evaluated

1. **`qwen_05b_clean_v2_lora_true_base` (Autoregressive Generative LoRA):** Generates strict JSON from ChatML prompt via greedy decoding (`50` tokens max).
2. **`qwen_hybrid_multitask_v2` (`NexusMultitaskNeuralHead`):** Single-forward pass concatenating frozen `Qwen2.5-0.5B` hidden states (`mean + last = 1792-d`), multilingual TF-IDF SVD (`384-d`), and Unicode script features (`8-d`) into a multitask residual MLP with independent category logits and cumulative ordinal priority logits (`K-1` binary logits).
3. **`exp_v4_hybrid_gated` (`GatedDualStreamNeuralHead`, new):** Modality-gated fusion dynamically weighting the Qwen semantic stream vs. TF-IDF SVD + script stream via learned sigmoid gates $\alpha = \sigma(W_g [h_{\text{sem}}; h_{\text{lex}}])$ before multitask category + ordinal priority heads, trained with label smoothing (`0.05`) and L2 weight decay (`2e-4`) tuned on `v4/val`.
4. **`exp_v4_distilled_student` (Zero-LM Deployment Student, new):** Teacher-student KL-distilled (`T_kd=2.0`) lightweight PyTorch MLP consuming **only** `384-d` sparse-lexical SVD + `8-d` script features (soft targets distilled from `exp_v4_hybrid_gated` + hard V4 labels), eliminating Qwen runtime cost completely (`3.16 MB` weights).

---

## 3. Quantitative Results on Clean Dataset V4 (`v4/test`, `N = 144`, 3 Seeds)

| Model | Cat Acc | Cat Macro-F1 | Prio Acc | Prio Macro-F1 | Lang Acc | Cat ECE | Prio ECE | P95 Latency | Model Size / RAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `qwen_05b_clean_v2_lora_true_base` | 55.56% | 0.5580 | 52.08% | 0.2657 | 88.19% | — | — | ~1480.0 ms/ex | ~1.98 GB + LoRA |
| `qwen_hybrid_multitask_v2` | **85.65%**±0.87% | **0.8582**±0.0089 | **71.76%**±1.31% | **0.7319**±0.0060 | **98.61%** | **0.0418** | 0.1843 | 288.78 ms | 17.7 MB + Qwen |
| `exp_v4_hybrid_gated` | 84.49%±1.82% | 0.8466±0.0171 | 70.60%±0.66% | 0.7311±0.0092 | 97.92% | 0.0700 | **0.0712** | 288.78 ms | 17.01 MB + Qwen |
| `exp_v4_distilled_student` | 81.71%±0.66% | 0.8192±0.0042 | 70.14%±0.98% | 0.7081±0.0225 | 96.30% | 0.0666 | 0.2188 | **3.07 ms** | **3.16 MB (no LLM)** |
| *(Comparison) `tfidf_char_logreg`* | *85.42%±0.00%* | *0.8548±0.0000* | *66.67%* | *0.6911* | *97.22%* | *0.0591* | *0.0706* | *1.68 ms* | *0.82 MB* |

### Key Scientific Insights

1. **Single-Forward vs. Autoregressive LoRA:** On identical V4 held-out data, single-forward Qwen+Lexical heads (`85.65%`) outperform causal autoregressive `Qwen2.5-0.5B LoRA` (`55.56%`) by **`+30.09 pp`** category accuracy while cutting CPU latency **`5.1x`** (`288.78 ms` vs. `1479.95 ms`). Even worse, Qwen LoRA Hindi Devanagari accuracy on V4 fell to **`38.46%`** (`0.3071` Macro-F1), proving generative JSON decoding is fragile across scripts compared with discriminative single-forward heads.
2. **Modality Gating Tradeoffs:** `exp_v4_hybrid_gated` significantly improves **priority probability calibration** (`Prio ECE 0.0712` vs `0.1843` on `qwen_hybrid_multitask_v2`, and achieves `0.9000` English Category Macro-F1 & `0.8060` Hinglish Priority Macro-F1), but on `N=679` training examples its extra gating parameters slightly raise seed variance (`±1.82%` vs `±0.87%`) vs direct concatenation.
3. **Zero-LM Knowledge Distillation:** `exp_v4_distilled_student` retains `95.4%` of teacher Category Macro-F1 (`0.8192 / 0.8582`) and achieves the highest policy high-risk recall among neural candidates (**`97.28%`**) at **`3.07 ms` P95 latency (`489.7 req/s`)** without loading any LLM at runtime.

---

## 4. Eight-Slice Error Analysis (`v4_error_analysis` on `v4/test`)

Error taxonomy extracted from `experiments/results/baseline_ladder_results.json`:

| Slice | Error Count | Dominant Confusions & Examples |
|---|---:|---|
| `english_errors` | 7 | `refund_request -> payment_failure` (`v4_test_00046`: `"Want my money back"`; `v4_test_00100`: completed refund missing on bank statement); `delivery_issue -> product_complaint` (`v4_test_00096`: sliced tamper seal) |
| `hindi_devanagari_errors` | 7 | `subscription -> general_query` (`v4_test_00006`: plan downgrade question); `delivery_issue -> order_tracking` (`v4_test_00037`) |
| `hinglish_code_mixed_errors` | 6 | `subscription -> billing` (`v4_test_00010`: `"Arrey bhai Sadasyata shulk kat gaya"`); `account_access -> password_reset` (`v4_test_00028`); `product_complaint -> delivery_issue` (`v4_test_00124`) |
| `underspecified_short_errors` | 0 | Zero failures across short underspecified category slice in analyzed head |
| `safety_or_fraud_errors` | 9 | Raw model misses nuance (`v4_test_00028` suspension misrouted to `password_reset`, `v4_test_00089` burning smell motor predicted `technical_issue`); safety policy layer intercepts these via deterministic overrides |
| `priority_underprediction_errors` | 20 | `critical -> medium` on raw neural output before policy override (`v4_test_00031`: electric kettle shock/sparks; `v4_test_00019`: phishing `critical -> high`) |
| `priority_overprediction_errors` | 21 | Non-urgent `billing` audit (`v4_test_00013` `low -> medium`), damaged item `medium -> high` |
| `category_boundary_confusions` | 20 | Natural semantic boundaries: `refund_request` vs `payment_failure` vs `order_cancel` (`v4_test_00103`), `delivery_issue` vs `order_tracking` |

---

## 5. Governance Verdict

All neural models remain **`EXPERIMENTAL_NOT_PROMOTED`**. Because `qwen_hybrid_multitask_v2` trails or ties `tfidf_char_logreg` within noise (`85.65%` vs `85.42%`) at `172x` slower CPU inference, heavier neural heads are kept behind explicit research artifacts until validated against `human_eval_v2`.
