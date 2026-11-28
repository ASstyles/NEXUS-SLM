# Final Independent Evaluation Report — `human_eval_v2` (Workstream 8)

> **Status:** **PENDING — `0 / 300` SEALED COHORT READY** | **Infrastructure:** Verified Ready (`scripts/data/human_eval_v2_manager.py`, `tests/test_human_eval_v2.py`)

---

## 1. Honest Governance Statement

Independent external human annotations for `human_eval_v2` have **not yet been collected**. Consistent with non-negotiable engineering rules:
- Zero human labels, annotator identities, or Cohen's kappa scores were fabricated.
- The historical `184`-sample dataset (`data/human_eval/annotation_template.jsonl`) is strictly classified as **`dev_exposed`** because earlier prompt/rule tuning touched it (`87.50%` heuristic accuracy) and must **never** substitute for an independent sealed human benchmark.
- All promotion gates requiring `human_eval_v2` remain **`PENDING`** (`failed/pending` blockers visible across CI, API `/evaluation/summary`, dashboard, and documentation).

---

## 2. `human_eval_v2` Cohort Architecture & Validation Output

Verified live via `.venv\Scripts\python.exe scripts/data/human_eval_v2_manager.py validate` (logged in [`experiments/artifacts/human_eval_v2_validation_status.json`](file:///C:/Users/avira/Desktop/NEXUS-SLM/experiments/artifacts/human_eval_v2_validation_status.json)):

```json
{
  "guideline_version": "2.0.0",
  "status": "PENDING",
  "counts": {
    "total_intake_slots": 400,
    "authored_scenarios": 0,
    "paired_blind_annotations": 0,
    "adjudicated_total": 0,
    "sealed_final_eval_ready": 0,
    "dev_calibration_ready": 0,
    "target_minimum_sealed": 300
  },
  "data_quality": {
    "exact_duplicate_pairs": [],
    "near_duplicate_pairs": [],
    "cross_dataset_leakage_hits": [],
    "pii_violations": [],
    "provenance_errors": [],
    "disagreements_total": 0,
    "disagreements_unresolved": 0
  },
  "blocking_reasons": [
    "No authored scenarios present; independent collection is PENDING.",
    "Sealed ready count 0 < required 300"
  ]
}
```

### Cohort Slot Allocation
- **Total Intake Capacity (`data/human_eval_v2/intake_collection_template.jsonl`):** `400` slots.
- **Sealed Independent Test Partition (`sealed_final_eval`):** `320` reserved target slots (minimum `300` paired, adjudicated, leak-free rows required to clear gate).
- **Development Calibration Slice (`dev_calibration`):** `80` slots for calibration checks without contaminating the sealed `320` test cohort.

---

## 3. Protocol Safeguards Implemented & Tested (`tests/test_human_eval_v2.py`)

`scripts/data/human_eval_v2_manager.py` enforces six automated quality controls before any `human_eval_v2` cohort can transition from `PENDING` to `READY`:
1. **Cross-Dataset Leakage Blocking (`EXISTING_EXPOSED_DATASETS`):** Fixed during hardening to scan **all** historical and V4 datasets including `data/validation/validation.jsonl`, `data/human_eval/annotation_template.jsonl` (properly parsing both `raw_text` and `redacted_text`), `data/v2_clean_template_grouped/*`, `data/v3_diverse/*`, `data/v3/*`, and `data/v4/*` — blocking exact and character 3-gram Jaccard `>= 0.85` near-duplicates.
2. **Automated PII Gate (`pii_violations`):** Runs `sanitize_pii` over every incoming scenario text and rejects unredacted emails, cards, OTPs, phones, or credentials.
3. **Blind Dual-Annotator Packet Isolation (`init-blind-packets`):** Strips ground truth, provenance hints, and model predictions when generating `blind_annotator_a_packet.jsonl` and `blind_annotator_b_packet.jsonl`.
4. **Cohen's Kappa & Weighted Priority Agreement (`merge-annotations`):** Computes exact Cohen's $\kappa$ for `category`, `language`, `requires_human`, and unweighted + linear-weighted $\kappa$ for ordinal `priority`.
5. **Mandatory Disagreement Adjudication (`adjudicate`):** Any pair where Annotator A $\ne$ Annotator B is queued in `adjudication_log_v2.jsonl` and must be resolved by an independent adjudicator before entering `sealed_final_eval_ready`.
6. **Verified Regression Suite:** `pytest tests/test_human_eval_v2.py` (`3` passing tests verifying cohort validation, blind A/B split, disagreement queuing, adjudication, and leak rejection).
