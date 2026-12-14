# Phase 5: Technical Model Quality, Baselines, Calibration & Dataset Audit

**Generated (UTC):** `2026-12-14T09:39:59.574105+00:00`

## 1. Comprehensive Model Comparison Across Held-Out V5 Splits

| Model | Family | Nat Acc | Nat Macro F1 | Unseen Org F1 | Future Time F1 | Multilingual F1 | Challenge F1 | Prio F1 | Esc Recall | ECE | CPU P50 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `majority_class_baseline` | trivial_baseline | 0.1480 | 0.0184 | 0.0381 | 0.1583 | 0.0142 | 0.0161 | 0.1515 | 0.0000 | 0.0070 | 0.01 |
| `production_heuristic_v3_1` | classical_or_rules | 0.3453 | 0.4010 | 0.4646 | 0.2058 | 0.4554 | 0.4478 | 0.4263 | 0.5974 | 0.3047 | 0.57 |
| `tfidf_word_lr` | classical_or_rules | 0.8187 | 0.8126 | 0.8124 | 0.2847 | 0.5524 | 0.3513 | 0.8116 | 0.8636 | 0.0283 | 2.90 |
| `tfidf_char_lr` | classical_or_rules | 0.8280 | 0.8243 | 0.7052 | 0.4079 | 0.6423 | 0.3193 | 0.8027 | 0.8636 | 0.0544 | 4.06 |
| `tfidf_word_char_lr` | classical_or_rules | 0.8453 | 0.8413 | 0.7543 | 0.2833 | 0.6310 | 0.3559 | 0.8175 | 0.8506 | 0.0385 | 7.26 |
| `calibrated_linear_svm` | classical_or_rules | 0.8387 | 0.8332 | 0.7977 | 0.2943 | 0.6023 | 0.3304 | 0.8200 | 0.8506 | 0.0330 | 12.14 |
| `dual_stream_frozen_muril` | pretrained_frozen_baseline | 0.5893 | 0.5310 | 0.4668 | 0.1884 | 0.4131 | N/A | 0.6412 | 0.9416 | 0.0471 | N/A |
| `qwen25_05b_hybrid_v2` | generative_slm_lora | 0.4347 | 0.4298 | 0.4070 | 0.1618 | 0.6024 | 0.3715 | 0.2945 | 0.9091 | 0.3437 | 311.63 |
| `char_cnn_script_only` | pretrained_transformer_cls | 0.7560 | 0.7412 | 0.6452 | 0.3420 | 0.4616 | 0.2034 | 0.7369 | 0.9091 | 0.0399 | 56.91 |
| `distil_mbert_cls` | pretrained_transformer_cls | 0.8053 | 0.7914 | 0.7883 | 0.3242 | 0.5060 | 0.2826 | 0.7821 | 0.8247 | 0.0254 | 33.73 |
| `mbert_cls` | pretrained_transformer_cls | 0.8400 | 0.8307 | 0.7401 | 0.3728 | 0.5316 | 0.3259 | 0.8048 | 0.8117 | 0.0397 | 66.35 |
| `xlmr_cls` | pretrained_transformer_cls | 0.8680 | 0.8642 | 0.8308 | 0.4388 | 0.6805 | 0.4129 | 0.8257 | 0.7987 | 0.0366 | 67.92 |
| `indicbert_v2_cls` | pretrained_transformer_cls | 0.8680 | 0.8647 | 0.7364 | 0.4243 | 0.6889 | 0.3936 | 0.8481 | 0.8052 | 0.0328 | 68.34 |
| `hing_roberta_cls` | pretrained_transformer_cls | 0.8707 | 0.8680 | 0.8397 | 0.3580 | 0.7242 | 0.4339 | 0.8217 | 0.8182 | 0.0348 | 67.12 |
| `muril_cls` | pretrained_transformer_cls | 0.8533 | 0.8443 | 0.7307 | 0.3899 | 0.7028 | 0.4349 | 0.8296 | 0.8182 | 0.0303 | 68.97 |
| `dual_stream_concat_muril` | nexus_slm_neural | 0.8493 | 0.8403 | 0.7411 | 0.3214 | 0.7059 | 0.4531 | 0.8132 | 0.8182 | 0.0494 | 130.51 |
| `dual_stream_gated_muril` | nexus_slm_neural | 0.8507 | 0.8438 | 0.7401 | 0.3704 | 0.7162 | 0.4322 | 0.8320 | 0.8182 | 0.0363 | 132.84 |

## 2. Dataset Quality, Leakage, Class Imbalance & Label Provenance Audit (V5)

- **Combined Train Size:** `1901` (`natural_train=1624`, `ml_train=277`)
- **Within-Split Normalized Exact Duplicates:** `{'natural_train': 0, 'natural_val': 0, 'natural_cal': 0, 'natural_test': 0, 'natural_test_unseen_org': 0, 'natural_test_future_time': 0, 'ml_train': 0, 'ml_val': 0, 'ml_cal': 0, 'ml_test': 0, 'challenge_v5': 0}`
- **Cross-Split Train -> Heldout Leakage Overlaps:** `0` across all 9 held-out splits
- **Class Balance (`comb_train`, 14 classes):** min=`50`, max=`268`, imbalance ratio=`5.36:1`
- **Label Provenance:** `{'deterministic_mapped_source_rubric_v5': 2579, 'author_curated_rubric_v5': 262}`
- **Independent Human Evaluation:** `PENDING (0 / 300)`

## 3. Honest Strengths, Weaknesses & Architectural Trade-offs

### Strengths
- Zero train-to-heldout normalized text leakage across all 1611 held-out V5 evaluation rows (within-cohort group overlap=0; 8 cross-cohort Flipkart product IDs span independent natural/multilingual splits with 0 shared text).
- Fine-tuned `dual_stream_gated_muril` (seed=42) reaches 0.8438 Macro-F1 on `v5_natural_test` and 0.7162 on `v5_multilingual_test`, substantially outperforming Majority Class (0.0184 / 0.0142), Heuristic V3.1 (0.4010 / 0.4554), Frozen Pretrained MuRIL (0.5310 / 0.4131), and un-retrained historical Qwen2.5-0.5B Hybrid V2 (0.4298 / 0.6024).
- Single-stream `hing_roberta_cls` leads V5 Natural (0.8680), Unseen-Org (0.8397), and Multilingual (0.7242) at seed=42; `dual_stream_gated_muril` achieves strong post-calibration ECE (0.0363) and AURC (0.0399).
- Classical CPU baselines (`tfidf_word_char_lr`: 0.8413 Nat F1 @ 7.2580 ms P50; `calibrated_linear_svm`: 0.8332 Nat F1, 0.7977 Unseen-Org F1 @ 12.1440 ms P50) deliver competitive English accuracy at >10x lower CPU latency.

### Weaknesses & Limitations
- On `v5_natural_test` (seed=42), `dual_stream_gated_muril` (0.8438) does NOT beat single-stream `muril_cls` (0.8443) or `hing_roberta_cls` (0.8680), and on `v5_unseen_org` it trails `calibrated_linear_svm` (0.7401 vs 0.7977), failing Promotion Gate G2.
- On temporal shift `v5_future_time` (n=197, 5 of 14 categories), all models degrade: `xlmr_cls` (0.4388) and `tfidf_char_lr` lead `dual_stream_gated_muril` (0.3704) and `calibrated_linear_svm` (0.2943).
- No sentiment classification head is trained in NEXUS-SLM (models predict category, priority, and risk/requires_human; language uses deterministic script/lexicon detection).
- `qwen25_05b_hybrid_v2` was trained on historical V2/V4 data (not retrained on V5), and `dual_stream_frozen_muril` was not evaluated on `v5_challenge` in `ablations_and_curves.json`.
- Independent human evaluation remains 0/300 (PENDING), and neural seeds [7, 99] remain pending cloud GPU execution.
- CPU transformer latency (`dual_stream_gated_muril`: 132.8400 ms P50) is ~11x slower than `calibrated_linear_svm` (12.1440 ms P50) and fails the <= 150 ms CPU P95 real-time gate (G6).
