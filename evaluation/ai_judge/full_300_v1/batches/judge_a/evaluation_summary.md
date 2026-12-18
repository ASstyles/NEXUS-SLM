# NEXUS-SLM GAP-02A Multi-Judge AI Evaluation Summary

- **Run Status:** `PARTIAL_CHECKPOINTED_STOPPED`
- **Backend Mode:** `kaggle_open_weight_hf`
- **Human Evaluation Track:** `GAP-02: NOT_COMPLETED (0/300)` (AI judges do not count as human reviewers)
- **Primary Candidate Governance:** `hing_roberta_cls: EXPERIMENTAL_NOT_PROMOTED`
- **Selected Samples:** `300` / `300`
- **Evaluations This Run / Persisted:** `300` / `300`
- **Successful (VALID + ABSTAINED) / Failed:** `296` / `4`
- **Commercial API Spend (USD):** `$0.0000`

## Per-Judge Summary

| Judge | Valid | Abstained | Failed | Mean Latency (ms) | Input Tok | Output Tok |
|---|---:|---:|---:|---:|---:|---:|
| `judge_a` | 233 | 63 | 4 | 6536.81 | 239778 | 29786 |
| `judge_b` | 0 | 0 | 0 | N/A | 0 | 0 |
| `judge_c` | 0 | 0 | 0 | N/A | 0 | 0 |

## Three-Judge Agreement

| Task | Unanimous 3/3 | Majority 2/3 | Unresolved 3-Way | Fleiss' kappa |
|---|---:|---:|---:|---:|
| `category` | 0 | 0 | 0 | null |
| `priority` | 0 | 0 | 0 | null |
| `requires_human` | 0 | 0 | 0 | null |

## Model-vs-LLM Consensus (`MODEL_VS_LLM_JUDGE_AGREEMENT`)

| Finalist Model | Status | Category Acc | Category Macro-F1 | Priority Acc | Escalation Acc |
|---|---|---:|---:|---:|---:|
| `hing_roberta_cls` | `PENDING_LIVE_AI_JUDGE_EXECUTION` | N/A | N/A | N/A | N/A |
| `muril_cls` | `PENDING_LIVE_AI_JUDGE_EXECUTION` | N/A | N/A | N/A | N/A |
| `dual_stream_gated_muril` | `PENDING_LIVE_AI_JUDGE_EXECUTION` | N/A | N/A | N/A | N/A |
| `dual_stream_concat_muril` | `PENDING_LIVE_AI_JUDGE_EXECUTION` | N/A | N/A | N/A | N/A |

## Reference Provenance, Governance & Attribution

- `vs_verified_original_reference`: `BLOCKED_REFERENCE_LABEL_PROVENANCE` (`0/300` GAP-02 human gold labels).
- `failed_evaluations`: `4`, `unresolved_disagreement_samples`: `0`.
- `total_run_wall_time_s`: `2112.3778`
- **License Attribution (Judge C):** Built with glm-4 (`zai-org/glm-4-9b-chat-hf`, `glm-4-9b-license` — academic research permitted; commercial use requires registration).
