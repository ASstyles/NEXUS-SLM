# NEXUS-SLM Dataset Version 3 (`data/v3/`) Specification

**Version:** `v3.0.0`  
**Rubric Version:** `rubric_v3.0.0`  
**Builder Module:** [`nexus/v3_builder.py`](../nexus/v3_builder.py) (`python -m nexus build-v3`)  
**Machine-Readable Manifest:** [`data/v3/dataset_v3_manifest.json`](../data/v3/dataset_v3_manifest.json)

---

## 1. Design Principles & Historical Preservation

Dataset V3 addresses all four failure modes uncovered in the forensic audit of V2 while keeping `data/v2_clean_template_grouped/` untouched:

1. **Zero duplicate records:** Every normalized text (`normalize_text_for_dedup`) appears at most once across the entire V3 corpus (`1,289` records total -> `1,289` unique normalized texts and `1,289` unique template skeletons).
2. **Zero label contradictions:** Identical or normalized-equivalent texts always map deterministically under `rubric_v3.0.0`. All `347` historical conflicting raw text groups (`337` priority conflicts, `264` escalation conflicts) are recorded in [`data/v3/conflict_adjudication_log.jsonl`](../data/v3/conflict_adjudication_log.jsonl).
3. **Zero cross-split template leakage:** Records are strictly partitioned by normalized template skeleton (`group_id`) across `train`, `val`, `cal`, and `test`. Neither raw strings, normalized strings, nor template skeletons cross split boundaries (`norm_overlap=0`, `group_overlap=0` across all 6 partition pairs).
4. **Separation of Operational Urgency vs. Safety Risk:** Every record carries both an operational `priority` (`low`, `medium`, `high`, `critical`) and a 5-tier safety taxonomy label (`safety_risk_tier`, `is_safety_risk`). Angry tone without financial loss, safety hazard, or outage does not inflate critical/fraud labels.

---

## 2. Partition Statistics & Cross-Platform SHA-256 Digests

| Split | File | Rows | Unique Groups | Vocab Size | Word TTR | Canonical LF SHA-256 | Canonical Logical SHA-256 |
|---|---|---:|---:|---:|---:|---|---|
| **Train** | `data/v3/train.jsonl` | 829 | 829 | 1,941 | 0.1527 | `8569f1c24eeb1a0c...` (`8569f1c24eeb1a0cfd73a04e403c701d215fbe546214b8391259e9cb6902e472`) | `a935b0ad9d1cce4d...` |
| **Validation** | `data/v3/val.jsonl` | 242 | 242 | 942 | 0.2549 | `ab1ddf00f26465f8...` (`ab1ddf00f26465f83850f57cbdf05d2454eaaf5528451272d6f4486d5672390f`) | `cfe28432059d720d...` |
| **Calibration** | `data/v3/cal.jsonl` | 68 | 68 | 430 | 0.4415 | `0a12eece7366c9b3...` (`0a12eece7366c9b3f41b5f26ba4f1ecaad38a259e066a0db7dfe17f273368517`) | `6a1cd2779e3feb9b...` |
| **Test** | `data/v3/test.jsonl` | 150 | 150 | 687 | 0.3608 | `7c39ee5cdb4fabaac...` (`7c39ee5cdb4fabaac817ddd47c7031af40259dd8088f4f69d481b3f3da9e4932`) | `0c50ad989b61f1ea...` |

*(Full 64-char SHA-256 digests are stored and CI-verified in `data/v3/dataset_v3_manifest.json`.)*

---

## 3. Record Schema & Provenance Fields

Each JSONL object in `data/v3/*.jsonl` follows a unified structured schema:

- `id`: Deterministic stable record identifier.
- `scenario_id`: Scenario group hash for paired provenance tracking.
- `group_id`: Template skeleton identifier used for leak-free split assignment.
- `text`: UTF-8 NFC-normalized customer ticket string.
- `category`: One of 14 canonical NEXUS support categories.
- `priority`: Adjudicated operational priority (`low`, `medium`, `high`, `critical`) under `rubric_v3.0.0`.
- `language`: Normalized language label (`english`, `hindi`, `hinglish`).
- `requires_human`: Boolean escalation ground truth under deterministic policy + rubric adjudication.
- `safety_risk_tier`: One of `none`, `tier_1_account_fraud`, `tier_2_privacy_legal`, `tier_3_physical_outage`, `tier_4_prompt_injection`, `tier_5_ambiguity_sparsity`.
- `is_safety_risk`: Boolean indicator (`safety_risk_tier != "none"`).
- `rubric_version`: `"rubric_v3.0.0"`.
- `provenance`: Source dataset (`v2_clean_template_grouped`, `v3_diverse`, etc.), original IDs merged, and conflict resolution flag.

---

## 4. Class, Language, and Safety Distributions

| Split | English | Hindi | Hinglish | Critical | High | Medium | Low | Safety Risk (`is_safety_risk=true`) | `requires_human=true` | Cat Entropy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `train` (829) | 277 | 232 | 320 | 73 | 288 | 379 | 89 | 321 (`38.7%`) | 404 (`48.7%`) | 0.9971 |
| `val` (242) | 70 | 69 | 103 | 18 | 90 | 111 | 23 | 91 (`37.6%`) | 120 (`49.6%`) | 0.9988 |
| `cal` (68) | 26 | 14 | 28 | 6 | 22 | 33 | 7 | 20 (`29.4%`) | 28 (`41.2%`) | 0.9990 |
| `test` (150) | 45 | 41 | 64 | 9 | 69 | 59 | 13 | 56 (`37.3%`) | 85 (`56.7%`) | 0.9930 |

All 14 categories have near-uniform representation across splits (entropy `0.9930 - 0.9990`; e.g., `test` support per class ranges from `8` (`subscription`) to `16` (`order_cancel`)).

---

## 5. Known Limitations of Dataset V3

1. **Test set scale (`N=150`):** Removing `91%` template inflation leaves 150 genuinely distinct test groups (cluster CI widths of ~`±6%` for accuracy). Collecting larger naturally diverse production tickets remains an operational priority.
2. **Priority label concentration in `medium`/`high`:** Under operational rubric V3, genuine low-urgency informational FAQs account for ~`8.7%–10.7%` of splits while `medium`/`high` represent `~80%`.
3. **Human validation separation:** `data/human_eval_v2/` external blind human annotation (`N=300` target) remains completely separated (`PENDING` external reviewers) and excluded from V3 training/tuning.
