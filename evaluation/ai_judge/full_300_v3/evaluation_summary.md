# NEXUS-SLM GAP-02A — Full 300-Sample AI Evaluation Summary

- **Generated At (UTC):** `2026-12-16T17:24:03.449262+00:00`
- **Kaggle Private Notebook:** `aviralsangal12/nexus-gap02a-synthetic-qual` (batch versions `{'judge_a': 6, 'judge_b': 7, 'judge_c': 8}`; historical qualification versions `3, 4, 5` preserved)
- **Dataset:** `evaluation/ai_judge/clean_full_v1/pilot_dataset.csv` (`sha256: 6400676f019f200fdbd16204520e1d7776fe4d7241e35d5ac5b4ec41b3528385`)
- **Dataset Composition Disclosure:** `98` natural public queries (`PolyAI/banking77`, `CC-BY-4.0`, English-only) + `202` repository-authored curated/synthetic tickets (`Apache-2.0`, EN/HI/HG stress); cohort balance `100` English / `100` Hindi / `100` Hinglish.
- **Governance Status:** `GAP-02 = NOT_COMPLETED (0/300 human pairs)` | `GAP-02A = FULL_300_EXECUTED` | `hing_roberta_cls = EXPERIMENTAL_NOT_PROMOTED`
- **Evaluations Recorded:** `900 / 900` (`VALID=834`, `ABSTAINED=65`, `FAILED=1`, commercial API cost `$0.00`)
- **Required Model Attribution:** Built with glm-4 (`zai-org/glm-4-9b-chat-hf`, `glm-4-9b-license`).

## Per-Judge Reliability & Performance (Kaggle Tesla T4, 4-bit NF4 FP16)

| Judge | Model | Version | Valid | Abstained | Failed | Mean Latency (ms) | Peak VRAM (GB) | Cat Acc vs Upstream* |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `judge_a` | `Qwen/Qwen2.5-7B-Instruct` | v6 | 236 | 64 | 0 | 6398.97 | 6.586 | 0.6229 |
| `judge_b` | `arcee-ai/AFM-4.5B` | v7 | 298 | 1 | 1 | 6251.67 | 3.997 | 0.4631 |
| `judge_c` | `zai-org/glm-4-9b-chat-hf` | v8 | 300 | 0 | 0 | 8181.44 | 6.727 | 0.5233 |

*`Upstream` refers to `clean_full_v1` deterministic/curated labels, NOT verified external human gold truth.

## Three-Judge Consensus & Inter-Judge Agreement (Strict Complete-Triple Denominators)

### Vote Completeness Decomposition (Summing to `300` Samples per Task)

| Task | Complete 3-Judge | One Abstention (2 Valid) | One Failure (2 Valid) | Multiple Missing (<=1 Valid) | Total |
|---|---:|---:|---:|---:|---:|
| `category` | 235 | 63 | 1 | 1 | 300 |
| `priority` | 235 | 63 | 1 | 1 | 300 |
| `requires_human` | 235 | 63 | 1 | 1 | 300 |

### Complete 3-Judge Outcomes (`n = Complete 3-Judge` ONLY) & Partial 2-Judge Splits Separated

| Task | Complete n | Unanimous 3/3 | Exact 2/3 Maj | 3-Way Disagree | Partial 2/2 Agree | Partial 2-Judge Split | Insuff | Fleiss' kappa (95% CI) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `category` | 235 | 111 | 92 | 32 | 33 | 31 | 1 | 0.5539 [0.4934, 0.6098] |
| `priority` | 235 | 78 | 143 | 14 | 36 | 28 | 1 | 0.2596 [0.1919, 0.3301] |
| `requires_human` | 235 | 125 | 110 | 0 | 47 | 17 | 1 | 0.3612 [0.2728, 0.4417] |

## Finalist Models vs AI Consensus Surrogate (`MODEL_VS_LLM_JUDGE_AGREEMENT`) & Unverified Upstream*

| Finalist Model | vs AI Maj Cat Acc | vs AI Maj Macro-F1 | vs Upstream Cat Acc (All 300) | Natural Banking77 (n=98) Cat Acc vs Upstream | Curated/Synthetic (n=202) Cat Acc vs Upstream |
|---|---:|---:|---:|---:|---:|
| `hing_roberta_cls` | 0.589 | 0.579 | 0.7233 | 0.8673 | 0.6535 |
| `muril_cls` | 0.5932 | 0.5736 | 0.71 | 0.8061 | 0.6634 |
| `dual_stream_gated_muril` | 0.5636 | 0.5376 | 0.7367 | 0.8571 | 0.6782 |
| `dual_stream_concat_muril` | 0.5805 | 0.5587 | 0.7233 | 0.8367 | 0.6683 |

## Paired Statistical Tests (`hing_roberta_cls` vs Alternatives, Category Accuracy)

| Comparison | vs AI Maj McNemar p | vs Upstream McNemar p |
|---|---:|---:|
| `hing_roberta_cls_vs_muril_cls` | 1.0 | 0.68888 |
| `hing_roberta_cls_vs_dual_stream_gated_muril` | 0.361595 | 0.651588 |
| `hing_roberta_cls_vs_dual_stream_concat_muril` | 0.867939 | 1.0 |

## Failed & Unresolved Counts

- Failed schema/runtime evaluations: `1`
- Judge abstentions: `65`
- Non-unanimous / partial samples in `disagreements.csv`: `273`
- Unresolved disagreements (3-way complete triples + 2-judge 1-1 splits, excl. <=1-vote insufficient): `91`
