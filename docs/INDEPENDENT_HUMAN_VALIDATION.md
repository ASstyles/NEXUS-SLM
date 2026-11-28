# Independent Human Validation Status (`Human Eval V2`)

**Audit Date:** 2026-11-25  
**Guideline Version:** `2.0.0`  
**Status Artifact:** [`experiments/artifacts/human_eval_v2_validation_status.json`](../experiments/artifacts/human_eval_v2_validation_status.json)  
**Manager Script:** [`scripts/data/human_eval_v2_manager.py`](../scripts/data/human_eval_v2_manager.py)

---

## 1. Clear Separation Between Historical V1 (Dev-Exposed) and Independent V2

| Dataset Split | Record Count | Exposure Status | Valid for Final Unbiased Claims? |
|---|---:|---|---|
| **Human Eval V1** (`data/human_eval/annotation_template.jsonl`) | `184` adjudicated + `16` `PENDING` | **Exposed during rule & policy refinement** | **NO** — development-exposed audit set only |
| **Human Eval V2** (`data/human_eval_v2/*`) | `0` authored / `400` blank intake slots | **Sealed / Independent** (`target >= 300`) | **PENDING** external human authoring & blind paired annotation |

---

## 2. Current Honest Counts (`human_eval_v2_validation_status.json`)

- **`status`:** `PENDING`
- **`authored_scenarios`:** `0` / `400` intake slots
- **`paired_blind_annotations`:** `0`
- **`sealed_final_eval_ready`:** `0` (required minimum: `300`)
- **`inter_annotator_agreement` (Cohen's Kappa):** `null` (`INSUFFICIENT_DATA` across category, unweighted priority, weighted priority, language, and requires_human)
- **Blocking Reasons Recorded Automatically by Validator:**
  1. `"No authored scenarios present; independent collection is PENDING."`
  2. `"Sealed ready count 0 < required 300"`

---

## 3. Enforced Integrity Controls Inside `human_eval_v2_manager.py`

1. **Zero Synthetic Fabrication Rule:** Human annotations and Cohen's Kappa scores are NEVER simulated, backfilled, or LLM-generated in place of independent human annotators.
2. **Paired Blind Protocol:** `blind_annotator_a_packet.jsonl` and `blind_annotator_b_packet.jsonl` enforce distinct annotator IDs (`annotator_a_id != annotator_b_id`), blocking self-review (`adjudication_log_v2.jsonl`).
3. **Deduplication & Cross-Dataset Leak Gate:** Any incoming human-authored scenario undergoes exact, normalized, and fuzzy Jaccard duplicate checking against V1, V2, V3, and Human Eval V1 before entering `sealed_final_eval_ready`.
4. **Blinded Model Evaluation Pending:** Final evaluation reports explicitly mark Human Eval V2 metrics and real-world pilot metrics as `PENDING` until at least `300` independently annotated and adjudicated records exist.
