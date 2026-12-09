# NEXUS-SLM — Research Contribution, Dual-Stream Audit & Ablation Report

> **Central Research Question:** *Can script-aware character morphology and code-mixing feature fusion improve multilingual support-ticket classification, calibration, and selective abstention beyond strong classical and pretrained multilingual baselines under realistic inference constraints?*  
> **Evidence Scope & Status:** Component/fusion/adaptation/sequence-length/learning-curve ablations from completed Kaggle T4 v9 (`ablations_and_curves.json`, `seed=42`); neural ladder from v8 (`model_ladder_neural.json`, `seed=42`); statistical tests from v11 partial multi-seed (`3/5` seeds `[42, 1337, 2026]` completed; seeds `[7, 99]` `BLOCKED` on free Kaggle T4 quota resetting `2026-12-12T00:00:00.000Z`). Architecture implementation independently verified via [`tests/test_dual_stream_architecture_comprehensive.py`](../tests/test_dual_stream_architecture_comprehensive.py).

---

## 1. Epistemic Taxonomy — Novelty vs. Reused Methods vs. Empirical Verdict

Following strict scientific attribution standards, `ScriptAwareDualStreamClassifier` (`src/models/multilingual_dual_stream.py`) is **not** claimed as fundamentally novel ML theory. Its components classify accurately as follows:

| Element | Classification | Concrete Basis |
|---|---|---|
| **Transformer Backbones & Pooling** | **Reused Pretrained Models** | Standard HuggingFace encoders (`MuRIL`, `HingRoBERTa`, `IndicBERTv2`, `XLM-R`, `mBERT`, `Distil-mBERT`) with LoRA (`peft`) and attention-masked mean pooling (`_pool_contextual`, note: `*_cls` keys use mean pooling over non-pad tokens, not `[CLS]` indexing) |
| **Post-Hoc Temperature Scaling & Selective Risk** | **Reused Literature Method** | Guo et al. (ICML 2017) LBFGS NLL temperature scaling + Geifman & El-Yaniv (2017) risk-coverage AURC analysis |
| **3-Stream Dual-Encodings Fusion for Code-Mixed Triage** | **Applied Architectural Synthesis** | Parallel fusion of contextual subwords + dual UTF-8 byte & Unicode codepoint multi-scale CNN+BiGRU morphology streams (`CharMorphologyEncoder` with Devanagari collision-free `[128..255]` slot mapping) + 16 explicit script-switching/urgency/negation features + multi-task category/priority/risk heads |
| **Overall Dual-Stream vs. Single-Stream Winner** | **Unconfirmed / Negative Result (3-Seed Avg)** | `dual_stream_gated_muril` (`0.8345 ± 0.0117` Nat, `0.7187 ± 0.0284` ML) does **not** statistically outperform single-stream `muril_cls` (`0.8407 ± 0.0086` Nat, $p=0.871$; `0.7256 ± 0.0217` ML, $p=1.0$) and adds `+63.7 ms` warm CPU P50 latency (`132.84 ms` vs `68.97 ms`) |
| **Genuine Positive Empirical Gains** | **Statistically Supported in Subgroups** | `dual_stream_gated_muril` significantly outperforms classical `tfidf_word_char_lr` (`+0.6093`, $p_{\text{adj}}=0.0238$) and `calibrated_linear_svm` (`+0.5894`, $p_{\text{adj}}=0.0387$) on Devanagari Hindi, `qwen25_05b_hybrid_v2` on Devanagari (`+0.5057`, $p_{\text{adj}}=9.7\times10^{-5}$) and Multilingual overall (`+0.28`, $p_{\text{adj}}=0.000577$), and `mbert_cls` on Multilingual overall (`+0.1846`, $p_{\text{adj}}=0.005536$) |

---

## 2. Implementation Audit Findings (`src/models/multilingual_dual_stream.py`)

Audit of `ScriptAwareDualStreamClassifier` and `CharMorphologyEncoder` identified and verified the following implementation details and fixes:

1. **Fixed Empty-Mask `-1e4` Spike Defect (`CharMorphologyEncoder.forward`):** Previously `(h - (1.0 - m_exp) * 1e4).max(dim=-1).values` produced `-10000.0` activations when `byte_mask.sum(dim=1) == 0` (completely padded or empty input), feeding extreme negative values into `LayerNorm`. Fixed via `has_valid = (byte_mask.sum(dim=1, keepdim=True) > 0).to(emb.dtype)` and pre-conv embedding masking (`emb * byte_mask.unsqueeze(-1)`), returning clean zero vectors with finite gradients (`test_char_morphology_encoder_empty_mask_zeroes_cleanly`).
2. **Gradient Flow & Stream Isolation Verified:** All `4` fusion modes (`concat`, `gated`, `attention`, `residual`) and all `7` ablation modes (`full`, `encoder_only`, `encoder_char`, `encoder_script`, `char_script_only`, `char_only`, `script_only`) were verified by unit tests (`test_dual_stream_architecture_comprehensive.py`): active streams receive non-zero finite gradients while disabled ablation streams receive strictly zero gradient.
3. **Padding Invariance, Determinism, Truncation & Mixed Precision:** `eval()` forward passes are deterministic, invariant to padding token values outside `attention_mask` / `byte_mask`, preserve calibrated temperature buffers across `state_dict` save/load roundtrips, truncate cleanly at `max_bytes` / `max_chars` / `max_len`, and run cleanly under `bfloat16`/`float16` autocast (matching the v5 Kaggle T4 fix where LoRA/classification/CNN heads run in FP32 while frozen base transformer runs FP16/BF16).

---

## 3. Tokenizer Fertility & Sequence-Length Evidence (`tokenizer_study.json`)

| Tokenizer | Vocab Size | Devanagari Fertility (subwords/word) | Mixed-Script Fertility | Hinglish Fertility | Latin `P95` Len | Latin Truncation `@64` / `@128` |
|---|---:|---:|---:|---:|---:|---:|
| **`indicbert_v2`** | 250,000 | **1.084** | **1.377** | **1.263** | 73 | 8.37% / 0.49% |
| **`muril`** | 197,285 | 1.116 | 1.437 | 1.284 | 74 | 7.88% / 0.49% |
| **`xlmr` / `hing_roberta`** | 250,002 | 1.320 | 1.558 | 1.349 | 79 / 79 | 9.36% / 0.00% |
| **`mbert` (Reference)** | — | 2.154 (Mixed) | 2.154 | 1.502 | 75 | 9.36% / 0.99% |
| **`qwen25_05b` (Causal SLM)** | 151,665 | **4.510** | **3.912** | 1.365 | 77 | 7.88% / 0.49% (Deva `@64`: **94.44%**) |

**Hypothesis & Finding:** Generative Qwen-2.5-0.5B fractures Devanagari into `4.510` tokens/word (`94.44%` truncated at `len=64`), explaining why encoder backbones with dedicated Indic vocabulary (`MuRIL`, `IndicBERTv2`, `HingRoBERTa`) outperform Qwen-2.5 on Devanagari by `+0.50` Macro-F1. Consistent with `P95=74–79` Latin lengths and longer complaint threads, increasing dual-stream `max_len` from `64` -> `512` improved single-seed Natural F1 (`0.8116` -> **`0.8343`**) and Multilingual F1 (`0.6738` -> **`0.7417`**).

---

## 4. Controlled Architecture Ablations (`MuRIL` Backbone, Seed 42, `v9`)

Every experiment below was extracted directly from `experiments/artifacts/research_v5/ablations_and_curves.json`.

### 4.1 Component Ablations (`fusion="gated"`)

| Variant | What Was Added / Active | Val Score | Nat F1 | Unseen-Org F1 | ML F1 | ML Deva F1 | ML Hinglish F1 | ML ECE | ML High-Risk Recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`encoder_only`** | MuRIL mean-pool + MLP heads | 0.7347 | 0.8329 | 0.7840 | 0.7275 | 0.8936 | **0.6831** | 0.0836 | 0.6154 |
| **`encoder_char`** | + UTF-8 byte & Unicode char CNN+BiGRU | 0.7372 | 0.8256 | 0.8064 | 0.7040 | **0.9054** | 0.6250 | 0.0888 | 0.5846 |
| **`encoder_script`** | + 16 explicit script/urgency/negation features | 0.7200 | 0.8103 | 0.7627 | **0.7328** | 0.8480 | 0.6377 | **0.0602** | **0.6769** |
| **`full`** | + Both char/Unicode & script streams | **0.7382** | **0.8514** | **0.8132** | 0.6804 | 0.8799 | 0.6047 | 0.0733 | 0.6154 |
| **`char_script_only`** | Char/Unicode CNN+BiGRU + 16 script feats (0.81M params, no Transformer) | 0.5634 | 0.7412 | 0.6452 | 0.4616 | 0.3128 | 0.4467 | 0.0788 | 0.4923 |
| **`char_only`** | Char/Unicode CNN+BiGRU alone | 0.5603 | 0.7480 | 0.6959 | 0.4419 | 0.2079 | 0.4587 | 0.0806 | 0.3846 |
| **`script_only`** | 16 engineered features alone | 0.2499 | 0.1923 | 0.1600 | 0.1432 | 0.0421 | 0.1092 | 0.0536 | 0.4154 |

**Interpretation of Component Ablations:**
1. *Where components helped:* Adding `char` helped Devanagari morphology (`0.9054` vs `0.8936`) and unseen-org generalization (`0.8064` vs `0.7840`); adding `script` helped overall ML F1 (`0.7328`), ML calibration ECE (`0.0602` vs `0.0836`), and ML safety high-risk recall (`0.6769` vs `0.6154`); `full` achieved highest Natural (`0.8514`) and Unseen-Org (`0.8132`) F1 at `seed=42`.
2. *Where dual-stream failed / regressed:* On `seed=42`, adding raw character/script streams hurt Hinglish (`0.6047` vs `0.6831` for `encoder_only`) and dropped overall `seed=42` ML F1 (`0.6804` vs `0.7275`). Across `3` seeds, `dual_stream_gated_muril` vs `muril_cls` converged to statistical parity (`0.7187` vs `0.7256` ML, $p=1.0$).
3. *Why `char_script_only` fell short cleanly:* Without contextual pretraining, Devanagari drops from `0.8936` to `0.3128`, confirming pretraining supplies the semantic transfer across languages.

### 4.2 Fusion Mechanism Comparison (`ablation_mode="full"`)

| Fusion | Val Score | Nat F1 | Unseen-Org F1 | ML F1 | ML Deva F1 | ML Hinglish F1 | Nat ECE | ML ECE | ML High-Risk Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`concat`** | 0.7277 | 0.8483 | 0.7695 | 0.7086 | 0.8786 | 0.5936 | 0.0462 | 0.0564 | 0.5846 |
| **`gated`** | 0.7382 | **0.8514** | **0.8132** | 0.6804 | **0.8799** | 0.6047 | 0.0432 | 0.0733 | 0.6154 |
| **`attention`** | 0.7312 | 0.8069 | 0.7169 | 0.7008 | 0.8404 | **0.6908** | 0.0385 | **0.0449** | 0.6462 |
| **`residual`** | **0.7475** | 0.8401 | 0.7812 | **0.7146** | 0.8564 | 0.6548 | **0.0316** | 0.0548 | **0.6769** |

**Finding:** `gated` was selected prior to test evaluation for single-stream-dominated English/Devanagari transfer (`Unseen-Org 0.8132`), whereas post-hoc inspection shows `residual` (`val=0.7475`) and multi-seed `concat` (`0.8396 ± 0.0034` Nat / `0.7239 ± 0.0226` ML across 3 seeds) provide stronger or lower-variance balance, and `attention` minimizes ML ECE (`0.0449`). We **do not** retroactively switch test winners; instead we preserve the pre-registered finalist set and report `residual` / `concat` trade-offs transparently.

### 4.3 Adaptation, Auxiliary Risk Head & Sequence-Length Grids

- **Adaptation Regime (`dual_stream_gated_muril`):** `frozen` (`0.5310` Nat / `0.4131` ML) is uncompetitive -> `lora_r16` (`0.8514` Nat / `0.8132` Unseen-Org / `0.6804` ML) outperforms `lora_r8` (`0.7735` / `0.6979` / `0.6861`) and `distil_full_ft_fp32` (`0.8310` / `0.7381` / `0.4863`). `dapt_lora` achieves highest validation score (`0.7413`, `0.8364` Nat / `0.6873` ML) while `hard_neg` helps ML (`0.7016`), making adaptation choice a legitimate trade-off rather than a single universal optimum.
- **Auxiliary Risk Head:** `with_risk_head` improved validation (`0.7382` vs `0.7220`) and ML Macro-F1 (`0.6804` vs `0.6633`) plus ML ECE (`0.0733` vs `0.0896`), while showing slightly lower Natural ECE (`0.0432` vs `0.0293`) and ML High-Risk Recall (`0.6154` vs `0.6462`) on single-seed v9 — leaving standalone risk-head utility **empirically mixed**.
- **Learning Curve (`n = 190` -> `1,901` train examples):**

| Train Fraction | `n_train` | `calibrated_linear_svm` Nat / ML F1 | `dual_stream_gated` Nat / ML F1 |
|---:|---:|---:|---:|
| `10%` | 190 | **0.4837 / 0.3169** | 0.1361 / 0.1202 |
| `25%` | 475 | **0.7140 / 0.5165** | 0.5306 / 0.4239 |
| `50%` | 950 | **0.8070 / 0.6105** | 0.7423 / 0.6641 |
| `75%` | 1,426 | **0.8285** / 0.5950 | 0.7642 / **0.6633** |
| `100%` | 1,901 | 0.8466 / 0.6081 | **0.8514 / 0.6804** |

**Crucial Negative & Sample-Efficiency Finding:** Below `~1,000` training samples, `calibrated_linear_svm` dramatically outperforms `dual_stream_gated` on in-domain English (`0.8070` vs `0.7423` at `50%`). Dual-stream transformers require `>= ~950+` labeled multilingual tickets to match or exceed classical TF-IDF+SVM.

---

## 5. Multi-Seed Summary & Pareto Deployment Verdict (`3/5` Seeds `[42, 1337, 2026]`)

*(All statistical figures from `statistical_validation_report.json`; SVM `std=0.0` explicitly flagged as non-stochastic LinearSVC convex optimization.)*

| Model | Stochastic? | Nat F1 (Mean ± Std) | Unseen-Org F1 | ML Overall F1 | ML Hindi | ML Hinglish | Nat ECE | CPU Warm P50 / P95 (ms) |
|---|---|---|---|---|---|---|---|---|
| **`tfidf_word_char_lr`** | Deterministic | `0.8413` | `0.7543` | `0.6310` | `~0.54–0.60` | — | `0.0385` | **7.26 / 9.13** |
| **`calibrated_linear_svm`** | Deterministic CV | `0.8332 ± 0.0` | `0.7977 ± 0.0` | `0.6023 ± 0.0` | `0.5375 ± 0.0` | `0.5980 ± 0.0` | `0.0330 ± 0.0` | **12.14 / 14.68** |
| **`char_cnn_script_only`** | Stochastic (3) | `0.7345 ± 0.0104` | `0.6979 ± 0.0475` | `0.4908 ± 0.0392` | `0.4306` | `0.4720` | `0.0483 ± 0.0089` | `56.91 / 58.84` |
| **`hing_roberta_cls`** | Stochastic (3) | **`0.8635 ± 0.0043`** | **`0.8067 ± 0.0324`** | `0.7232 ± 0.0041` | `0.7150` | **`0.6945`** | **`0.0306 ± 0.0084`** | `67.12 / 117.84` |
| **`muril_cls`** | Stochastic (3) | `0.8407 ± 0.0086` | `0.7389 ± 0.0416` | **`0.7256 ± 0.0217`** | **`0.8271`** | `0.6231` | `0.0329 ± 0.0027` | `68.97 / 113.86` |
| **`dual_stream_gated_muril`** | Stochastic (3) | `0.8345 ± 0.0117` | `0.7390 ± 0.0191` | `0.7187 ± 0.0284` | `0.8266` | `0.6279` | `0.0367 ± 0.0017` | `132.84 / 176.73` |
| **`dual_stream_concat_muril`** | Stochastic (3) | `0.8396 ± 0.0034` | `0.7715 ± 0.0331` | `0.7239 ± 0.0226` | `0.7954` | `0.6484` | `0.0433 ± 0.0081` | `130.51 / 178.69` |

*(Single-seed `dual_stream_gated_indicbert_v2` scored `0.7386` ML overall and `87.50%` critical recall on seed 42 and warrants future multi-seed follow-up.)*

### Scientifically Defensible Conclusions & Limitations

1. **Latency vs. Accuracy Justification:** For English-only sub-`15 ms` SLA budgets, `tfidf_word_char_lr` (`9.13 ms` P95, `0.8413` Nat F1 — **`19.4x` faster** than `dual_stream_gated_muril`) or `calibrated_linear_svm` (`14.68 ms` P95, `0.7977` Unseen-Org F1) is strictly superior. Dual-stream's `+63–167 ms` latency overhead is **not** statistically justified on English tickets.
2. **Single-Stream vs. Dual-Stream:** On multilingual triage, fine-tuned `hing_roberta_cls` (`0.8635` Nat, `0.8067` Unseen-Org, `0.6945` Hinglish, `117.84 ms` P95) and `muril_cls` (`0.8271` Hindi, `113.86 ms` P95) currently represent the stronger practical Transformer Pareto front over `dual_stream_gated_muril`.
3. **Where Script-Aware Features & Dual-Stream Still Show Signal:** Script features reduce ML ECE (`0.0602` vs `0.0836`) and raise ML high-risk recall (`0.6769` vs `0.6154`) in component ablation, while `dual_stream_gated_muril` lifts selective risk-coverage AURC slightly (`0.0399` vs `0.0410` single, `0.0414` LR) and leads HR70 challenge (`0.5549 ± 0.0261` vs `0.5180`). Whether seeds `[7, 99]` narrow or overturn variance awaits quota reset (`2026-12-12T00:00:00.000Z`).
4. **Key Limitations:** (a) Only `3/5` seeds completed; (b) future-time split shifts sharply (`0.32–0.38` macro-F1 across all models due to unseen label skew); (c) calibration split has rare strata (`<5` samples) causing single-scalar temperature tuning noise; (d) `v5_multilingual_test` (`n=190`) blends `73` public real examples and `117` curated stress examples (reported separately, never conflated).
