# NEXUS-SLM GAP-02A — Full 300-Sample AI Evaluation Summary

- **Generated At (UTC):** `2026-12-16T16:48:50.822819+00:00`
- **Kaggle Private Notebook:** `aviralsangal12/nexus-gap02a-synthetic-qual` (batch versions `{'judge_a': 6, 'judge_b': 7, 'judge_c': 8}`; historical qualification versions `3, 4, 5` preserved)
- **Dataset:** `evaluation/ai_judge/clean_full_v1/pilot_dataset.csv` (`sha256: 6400676f019f200fdbd16204520e1d7776fe4d7241e35d5ac5b4ec41b3528385`)
- **Dataset Composition Disclosure:** `98` natural public queries (`PolyAI/banking77`, `CC-BY-4.0`, English-only) + `202` repository-authored curated/synthetic tickets (`Apache-2.0`, EN/HI/HG stress); cohort balance `100` English / `100` Hindi / `100` Hinglish.
- **Governance Status:** `GAP-02 = NOT_COMPLETED (0/300 human pairs)` | `GAP-02A = FULL_300_EXECUTED` | `hing_roberta_cls = EXPERIMENTAL_NOT_PROMOTED`
- **Evaluations Recorded:** `900 / 900` (`VALID=823`, `ABSTAINED=63`, `FAILED=14`, commercial API cost `$0.00`)
- **Required Model Attribution:** Built with glm-4 (`zai-org/glm-4-9b-chat-hf`, `glm-4-9b-license`).

## Per-Judge Reliability & Performance (Kaggle Tesla T4, 4-bit NF4 FP16)

| Judge | Model | Version | Valid | Abstained | Failed | Mean Latency (ms) | Peak VRAM (GB) | Cat Acc vs Upstream* |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `judge_a` | `Qwen/Qwen2.5-7B-Instruct` | v6 | 233 | 63 | 4 | 6545.44 | 6.586 | 0.6309 |
| `judge_b` | `arcee-ai/AFM-4.5B` | v7 | 290 | 0 | 10 | 6594.85 | 3.347 | 0.4759 |
| `judge_c` | `zai-org/glm-4-9b-chat-hf` | v8 | 300 | 0 | 0 | 8181.44 | 6.727 | 0.5233 |

*`Upstream` refers to `clean_full_v1` deterministic/curated labels, NOT verified external human gold truth.

## Retry & Accounting Reconciliation (v1 -> v2)

- **Original v1 (`900` attempts):** `VALID=823`, `ABSTAINED=63`, `FAILED=14`
- **Targeted Failed-Only Retry (`14` slots, Kaggle v9):** recovered `VALID=0`, recovered `ABSTAINED=0`, remaining `FAILED=14`
- **Final Reconciled v2 (`900` slots):** `VALID=823`, `ABSTAINED=63` (unchanged `63` Qwen abstentions + `0` retry abstentions), `FAILED=14`

## Three-Judge Consensus & Inter-Judge Agreement (Strict Complete-Triple Denominators)

### Vote Completeness Decomposition (Summing to `300` Samples per Task)

| Task | Complete 3-Judge | One Abstention (2 Valid) | One Failure (2 Valid) | Multiple Missing (<=1 Valid) | Total |
|---|---:|---:|---:|---:|---:|
| `category` | 226 | 60 | 11 | 3 | 300 |
| `priority` | 226 | 60 | 11 | 3 | 300 |
| `requires_human` | 226 | 60 | 11 | 3 | 300 |

### Complete 3-Judge Outcomes (`n = Complete 3-Judge` ONLY) & Partial 2-Judge Splits Separated

| Task | Complete n | Unanimous 3/3 | Exact 2/3 Maj | 3-Way Disagree | Partial 2/2 Agree | Partial 2-Judge Split | Insuff | Fleiss' kappa (95% CI) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `category` | 226 | 109 | 90 | 27 | 35 | 36 | 3 | 0.5668 [0.5118, 0.6249] |
| `priority` | 226 | 75 | 137 | 14 | 38 | 33 | 3 | 0.2519 [0.1815, 0.3213] |
| `requires_human` | 226 | 118 | 108 | 0 | 53 | 18 | 3 | 0.3514 [0.2663, 0.4355] |

## Finalist Models vs AI Consensus Surrogate (`MODEL_VS_LLM_JUDGE_AGREEMENT`) & Unverified Upstream*

| Finalist Model | vs AI Maj Cat Acc | vs AI Maj Macro-F1 | vs Upstream Cat Acc (All 300) | Natural Banking77 (n=98) Cat Acc vs Upstream | Curated/Synthetic (n=202) Cat Acc vs Upstream |
|---|---:|---:|---:|---:|---:|
| `hing_roberta_cls` | 0.5897 | 0.581 | 0.7233 | 0.8673 | 0.6535 |
| `muril_cls` | 0.5983 | 0.5771 | 0.71 | 0.8061 | 0.6634 |
| `dual_stream_gated_muril` | 0.5684 | 0.542 | 0.7367 | 0.8571 | 0.6782 |
| `dual_stream_concat_muril` | 0.5855 | 0.5626 | 0.7233 | 0.8367 | 0.6683 |

## Paired Statistical Tests (`hing_roberta_cls` vs Alternatives, Category Accuracy)

| Comparison | vs AI Maj McNemar p | vs Upstream McNemar p |
|---|---:|---:|
| `hing_roberta_cls_vs_muril_cls` | 0.871415 | 0.68888 |
| `hing_roberta_cls_vs_dual_stream_gated_muril` | 0.458258 | 0.651588 |
| `hing_roberta_cls_vs_dual_stream_concat_muril` | 1.0 | 1.0 |

## Failed & Unresolved Counts

- Failed schema/runtime evaluations: `14`
- Judge abstentions: `63`
- Non-unanimous / partial samples in `disagreements.csv`: `275`
- Unresolved disagreements (3-way complete triples + 2-judge 1-1 splits, excl. <=1-vote insufficient): `92`
