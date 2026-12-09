# NEXUS-SLM — Statistical Validation Report (Dataset V5 Verified Evidence)

> **[HISTORICAL / SUPERSEDED — PRE-MULTI-SEED]** Preserved for historical lineage prior to 3/5 multi-seed remote GPU execution (`v11`). For authoritative multi-seed and pairwise statistical significance, see [`FIVE_SEED_STATISTICAL_VALIDATION_REPORT.md`](FIVE_SEED_STATISTICAL_VALIDATION_REPORT.md).

> **Scope & Honesty Guarantee:** Every table and p-value below is computed directly over verified prediction artifacts present on disk in [`experiments/artifacts/research_v5/`](../experiments/artifacts/research_v5/) (`classical_baselines.json`, `model_ladder_neural.json`, `qwen_hybrid_v5.json`) using [`nexus/statistical_validation.py`](../nexus/statistical_validation.py).  
> **Pending Multi-Seed / Dual-Stream Status:** Full 5-seed `[42, 1337, 2026, 7, 99]` transformer variance (`multiseed_runs.json`) and dual-stream ablations (`ablations_and_curves.json`) are **`NOT_RUN / BLOCKED_REMOTE_GPU_QUEUE`** (`nexus-slm-research-v5-remote-gpu` v4 & `nexus-slm-v5-gpu-p100` v2 remain `QUEUED` on Kaggle). Single-seed (`seed=42`) neural results are labeled explicitly as single-seed observations.

---

## 1. Comprehensive Performance & Calibration Summary (On-Disk Models)

| Model (`seed` / Solver) | Nat Test (`N=750`) Acc / F1 | Unseen Org (`N=270`) F1 | Future Time (`N=197`) Acc / F1* | Nat ECE / Brier / AURC | CPU P95 (ms) |
|---|---:|---:|---:|---:|---:|
| `production_heuristic_v3_1` *(Deterministic)* | `34.53%` / `0.4010` | `0.4646` | `22.84%` / `0.2058` | `0.3047` / `0.3189` / `0.5056` | `1.295` |
| `qwen25_05b_hybrid_v2` *(Legacy V2 Head)* | `43.47%` / `0.4298` | `0.4070` | `20.30%` / `0.1618` | `0.3437` / `0.3226` / `0.3342` | `476.95` |
| `char_cnn_script_only` *(Neural `seed=42`)* | `71.47%` / `0.6912` | `0.6771` | `77.66%` / `0.3602` | `0.0575` / `0.1482` / `0.1039` | `22.83` |
| `tfidf_word_lr` *(Linear)* | `81.87%` / `0.8126` | **`0.8124`** | `75.13%` / `0.2847` | `0.2503` / `0.1868` / `0.0556` | `2.456` |
| `tfidf_char_lr` *(Linear)* | `82.80%` / `0.8243` | `0.7052` | `74.11%` / `0.4079` | `0.1969` / `0.1588` / `0.0541` | `4.602` |
| `calibrated_linear_svm` *(Linear SVM + Platt CV)* | `83.87%` / `0.8332` | `0.7977` | `75.13%` / `0.2943` | `0.1423` / `0.1184` / `0.0425` | `10.099` |
| `tfidf_word_char_lr` *(Linear Word+Char)* | `84.53%` / `0.8413` | `0.7543` | `73.60%` / `0.2833` | `0.1479` / `0.1293` / `0.0437` | `7.787` |
| `distil_mbert_cls` *(Neural `seed=42`)* | `82.27%` / `0.8133` | `0.7745` | `78.68%` / **`0.4230`** | **`0.0212`** / `0.1095` / `0.0522` | `90.23` |
| `mbert_cls` *(Neural `seed=42`)* | **`85.07%`** / **`0.8486`** | `0.7330` | **`82.74%`** / `0.3399` | `0.0278` / **`0.0927`** / **`0.0358`** | `521.87` |

*\*Note on `v5_future_time`: 197 post-2023-07-01 CFPB tickets covering 5/14 categories (`billing=129`, `fraud_report=52`, `account_access=9`, `payment_failure=4`, `account_closure=3`), so rare tail predictions pull down 14-class Macro-F1 even at `82.74%` top accuracy.*

---

## 2. Disaggregated Multilingual Evaluation (`real_public_only` $n=73$ vs. `curated_stress` $n=117$)

| Model | Overall ML (`N=190`) Acc / F1 | **Real Public (`n=73`) Macro-F1** | **Curated Stress (`n=117`) Macro-F1** | Hindi F1 | Hinglish F1 | Devanagari / Mixed-Script F1 |
|---|---:|---:|---:|---:|---:|---|
| `production_heuristic_v3_1` | `40.00%` / `0.4554` | **`0.2121`** | `0.5039` | `0.4956` | `0.4639` | `0.4620` / `0.5230` |
| `qwen25_05b_hybrid_v2` | `57.37%` / `0.6024` | **`0.2926`** | **`0.7397`** | `0.5738` | `0.5945` | `0.4364` / `0.7198` |
| `char_cnn_script_only` (`s=42`) | `47.89%` / `0.4329` | `0.5626` | `0.3364` | `0.3248` | `0.4240` | `0.1801` / `0.4888` |
| `distil_mbert_cls` (`s=42`) | `54.21%` / `0.4934` | `0.4694` | `0.4584` | `0.4038` | `0.5098` | `0.1863` / `0.6282` |
| `mbert_cls` (`s=42`) | `61.58%` / `0.5495` | `0.5339` | `0.4991` | `0.5242` | `0.5254` | `0.4582` / `0.6253` |
| `tfidf_word_lr` | `57.89%` / `0.5524` | `0.6099` | `0.4729` | `0.4391` | `0.5307` | `0.2779` / `0.5225` |
| `calibrated_linear_svm` | `62.63%` / `0.6023` | **`0.7619`** | `0.5266` | `0.5375` | `0.5980` | `0.3526` / `0.6470` |
| `tfidf_word_char_lr` | `65.26%` / `0.6310` | `0.7353` | `0.5762` | `0.5530` | **`0.6325`** | `0.3328` / `0.6658` |
| `tfidf_char_lr` | **`65.79%`** / **`0.6423`** | `0.7042` | `0.5639` | **`0.6004`** | `0.6317` | `0.3801` / **`0.7257`** |

**Critical Methodological Observation:** Combining `real_public_only` and `curated_stress` conceals extreme divergence — `qwen25_05b_hybrid_v2` scores `0.6024` overall ONLY because `curated_stress = 0.7397` masks `real_public_only = 0.2926`. On genuine public multilingual data (`n=73`), `calibrated_linear_svm` (`0.7619`) and `tfidf_word_char_lr` (`0.7353`) remain the strongest verified models on disk (`mbert_cls` trails at `0.5339`).

---

## 3. Exact McNemar, Holm-Bonferroni & Cluster-Aware Bootstrap 95% CIs (`B=1,000`)

### A. `v5_natural_test` ($N=750$)
| Planned Pair (`A` vs `B`) | $\Delta\text{Acc}$ (`A - B`) | $\Delta\text{Acc}$ 95% CI | $\Delta\text{F1}$ (`A - B`) | $\Delta\text{F1}$ 95% CI | $n_{10}$ / $n_{01}$ | Exact McNemar $p$ | Holm-Bonferroni ($\alpha=0.05$) |
|---|---:|---|---:|---|---:|---:|:---:|
| `calibrated_linear_svm` vs `production_heuristic_v3_1` | `+0.4933` | `[+0.4431, +0.5436]` | `+0.4322` | `[+0.3871, +0.4821]` | `396 / 26` | $4.04 \times 10^{-86}$ | **Significant (`True`)** |
| `mbert_cls` vs `qwen25_05b_hybrid_v2` | `+0.4160` | `[+0.3689, +0.4621]` | `+0.4188` | `[+0.3768, +0.4674]` | `340 / 28` | $2.89 \times 10^{-69}$ | **Significant (`True`)** |
| `mbert_cls` vs `char_cnn_script_only` | `+0.1360` | `[+0.1067, +0.1667]` | `+0.1573` | `[+0.1272, +0.1924]` | `122 / 20` | $4.80 \times 10^{-19}$ | **Significant (`True`)** |
| `tfidf_word_char_lr` vs `tfidf_word_lr` | `+0.0267` | `[+0.0095, +0.0439]` | `+0.0287` | `[+0.0108, +0.0483]` | `33 / 13` | $0.00453$ | **Significant (`True`)** |
| `mbert_cls` vs `distil_mbert_cls` | `+0.0280` | `[+0.0096, +0.0460]` | `+0.0353` | `[+0.0164, +0.0567]` | `37 / 16` | $0.00549$ | **Significant (`True`)** |
| `mbert_cls` vs `calibrated_linear_svm` | `+0.0120` | `[-0.0089, +0.0347]` | `+0.0154` | `[-0.0052, +0.0407]` | `43 / 34` | $0.36203$ | *Not Significant (`False`)* |
| `mbert_cls` vs `tfidf_word_char_lr` | `+0.0053` | `[-0.0183, +0.0283]` | `+0.0073` | `[-0.0160, +0.0305]` | `42 / 38` | $0.73755$ | *Not Significant (`False`)* |

### B. `v5_multilingual_test` ($N=190$)
| Planned Pair (`A` vs `B`) | $\Delta\text{Acc}$ (`A - B`) | $\Delta\text{Acc}$ 95% CI | $\Delta\text{F1}$ (`A - B`) | $\Delta\text{F1}$ 95% CI | $n_{10}$ / $n_{01}$ | Exact McNemar $p$ | Holm-Bonferroni ($\alpha=0.05$) |
|---|---:|---|---:|---|---:|---:|:---:|
| `mbert_cls` vs `char_cnn_script_only` | `+0.1368` | `[+0.0632, +0.2053]` | `+0.1166` | `[+0.0323, +0.1960]` | `38 / 12` | $0.00031$ | **Significant (`True`)** |
| `tfidf_char_lr` vs `tfidf_word_lr` | `+0.0789` | `[+0.0211, +0.1368]` | `+0.0898` | `[+0.0189, +0.1611]` | `24 / 9` | $0.01353$ | *Not Significant (`False`)* |
| `mbert_cls` vs `distil_mbert_cls` | `+0.0737` | `[+0.0000, +0.1474]` | `+0.0561` | `[-0.0146, +0.1283]` | `28 / 14` | $0.04356$ | *Not Significant (`False`)* |
| `tfidf_char_lr` vs `calibrated_linear_svm` | `+0.0316` | `[-0.0211, +0.0843]` | `+0.0400` | `[-0.0240, +0.1042]` | `17 / 11` | $0.34493$ | *Not Significant (`False`)* |
| `tfidf_char_lr` vs `mbert_cls` | `+0.0421` | `[-0.0316, +0.1158]` | `+0.0928` | `[+0.0021, +0.1818]` | `30 / 22` | $0.33175$ | *Not Significant (`False`)* |
| `qwen25_05b_hybrid_v2` vs `mbert_cls` | `-0.0421` | `[-0.1368, +0.0526]` | `+0.0529` | `[-0.0423, +0.1360]` | `38 / 46` | $0.44520$ | *Not Significant (`False`)* |

---

## 4. High-Risk & Critical Safety Recall With Exact Wilson 95% CIs

- **`v5_natural_test` high-risk support (`high`+`critical`):** $n = 304$ (`critical` support $n = 56$).
- **`v5_challenge` high-risk support (`high`+`critical`):** $n = 157$ (`critical` support $n = 95$).

| Model | Nat High-Risk Priority Recall (Wilson 95% CI) | **Nat Policy Escalation Recall** | Challenge Crit Priority Recall (Wilson 95% CI) | **Challenge Policy Escalation Recall** | Challenge Benign Over-Esc FPR |
|---|---:|---:|---:|---:|---:|
| `production_heuristic_v3_1` | `0.2829` (`[0.2352, 0.3360]`) | `0.5974` | `0.4842` (`[0.3863, 0.5833]`) | `0.6497` | `0.5926` |
| `tfidf_word_lr` | `0.8388` (`[0.7933, 0.8759]`) | **`0.9870`** | `0.3263` (`[0.2404, 0.4257]`) | **`1.0000`** | `1.0000` |
| `tfidf_char_lr` | `0.8257` (`[0.7790, 0.8642]`) | `0.9610` | `0.4421` (`[0.3464, 0.5423]`) | `0.9944` | `1.0000` |
| `tfidf_word_char_lr` | `0.8355` (`[0.7897, 0.8730]`) | `0.9481` | `0.3789` (`[0.2879, 0.4794]`) | `0.9944` | `0.9630` |
| `calibrated_linear_svm` | `0.8191` (`[0.7719, 0.8583]`) | `0.9481` | `0.3158` (`[0.2310, 0.4149]`) | `0.9887` | `1.0000` |
| `char_cnn_script_only` (`s=42`) | `0.7237` (`[0.6709, 0.7709]`) | `0.9286` | `0.3474` (`[0.2592, 0.4474]`) | `0.9887` | `0.9630` |
| `distil_mbert_cls` (`s=42`) | `0.7599` (`[0.7088, 0.8045]`) | `0.8377` | `0.4316` (`[0.3366, 0.5319]`) | `0.9492` | **`0.8519`** |
| `mbert_cls` (`s=42`) | `0.8026` (`[0.7542, 0.8435]`) | `0.8377` | `0.4421` (`[0.3464, 0.5423]`) | `0.9435` | **`0.8519`** |

**Interpretation:** Standalone priority classification under-recalls safety-critical adversarial phrasing (`0.3158–0.4421` on `v5_challenge`), whereas pairing predictions with `HumanEscalationPolicy` restores `0.9435–1.0000` escalation recall — proving empirically that decoupled policy guardrails and dedicated calibration/abstention remain indispensable in production. Notice also the over-escalation trade-off (`benign_over_escalation_fpr = 0.8519–1.000` on adversarial challenge negative controls when confidence gates trigger conservatively).
