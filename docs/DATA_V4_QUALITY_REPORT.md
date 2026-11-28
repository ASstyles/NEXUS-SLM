# Dataset V4 Quality & Forensic Audit Report (Workstream 2)

> **Status:** Complete | **Dataset Version:** `dataset_v4` (`Rubric 4.0.0`) | **Builder:** [`nexus/v4_builder.py`](file:///C:/Users/avira/Desktop/NEXUS-SLM/nexus/v4_builder.py) | **Manifest:** [`data/v4/dataset_v4_manifest.json`](file:///C:/Users/avira/Desktop/NEXUS-SLM/data/v4/dataset_v4_manifest.json)

---

## 1. Root-Cause Forensic Audit Across All Datasets

An exhaustive audit (`python -m nexus audit-data`, `28` JSONL files audited; [`experiments/artifacts/forensic_dataset_audit.json`](file:///C:/Users/avira/Desktop/NEXUS-SLM/experiments/artifacts/forensic_dataset_audit.json)) exposed why legacy synthetic V1/V2 splits suffered severe label instability and duplication:

| Dataset Split | Total Rows | Unique Raw | Uniqueness Ratio | Unique Norm | Exact Dups | Template Groups | Raw Priority Conflicts | Raw Escalation Conflicts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `data/raw/raw_synthetic_dataset_v1.jsonl` | 1,200 | 706 | 0.5883 | 555 | 494 | 564 | 170 | 131 |
| `data/v2/train.jsonl` | 5,000 | 1,700 | 0.3400 | 1,510 | 3,300 | 471 | 342 | 249 |
| `data/v2/val.jsonl` | 500 | 358 | 0.7160 | 341 | 142 | 292 | 61 | 27 |
| `data/v2/test_v2.jsonl` | 492 | 347 | 0.7053 | 333 | 145 | 292 | 65 | 31 |
| `data/v2_clean_template_grouped/train_clean.jsonl` | 4,797 | 1,506 | 0.3139 | 1,324 | 3,291 | 405 | 292 | 219 |
| `data/v2_clean_template_grouped/val_clean.jsonl` | 449 | 163 | 0.3630 | 144 | 286 | 53 | 24 | 19 |
| `data/v2_clean_template_grouped/test_clean.jsonl` | 746 | 291 | 0.3901 | 266 | 455 | 66 | **41** | 30 |
| `data/v3_diverse/train_v3.jsonl` | 680 | 680 | 1.0000 | 680 | 0 | 680 | 0 | 0 |
| `data/v3/{train,val,cal,test}` | 829/242/68/150 | 829/242/68/150 | 1.0000 | 100% | 0 | 100% | 0 | 0 |
| `data/validation/validation.jsonl` | 44 | 44 | 1.0000 | 44 | 0 | 44 | 0 | 0 |
| `data/evaluation/high_risk_challenge_set.jsonl` | 70 | 70 | 1.0000 | 70 | 0 | 70 | 0 | 0 |
| **`data/v4/train.jsonl`** | **679** | **679** | **1.0000** | **679** | **0** | **492 merged / 504 tpl** | **0** | **0** |
| **`data/v4/val.jsonl`** | **94** | **94** | **1.0000** | **94** | **0** | **94** | **0** | **0** |
| **`data/v4/cal.jsonl`** | **62** | **62** | **1.0000** | **62** | **0** | **62** | **0** | **0** |
| **`data/v4/test.jsonl`** | **144** | **144** | **1.0000** | **144** | **0** | **144** | **0** | **0** |

### 1.1 Reproduction of the `41` Conflicting Priority Labels in `test_clean.jsonl`

Recorded verbatim in [`data/v4/test_clean_41_conflicts_audit.json`](file:///C:/Users/avira/Desktop/NEXUS-SLM/data/v4/test_clean_41_conflicts_audit.json):
- **Root Cause:** `scripts/data/generate_dataset_v2.py` lines 693–703 drew priorities via stochastic `random.choices()` conditioned only on category, assigning conflicting priorities to byte-identical strings and emotionally punctuated clones (`"!!!"`, `"???"`, `"yaar ..."`).
- **Exact Count:** `746` rows -> `291` unique raw texts -> **41 unique texts carry conflicting priority labels** (`37` at normalized text level).
- **Representative Audited Conflicts:**
  - `"Sampark soochana"` (`24` rows, `general_query`): `{"medium": 12, "high": 6, "low": 6}` -> V4 adjudicated **`low`** (`rubric_v4_tier4_low_informational_or_general_faq`).
  - `"तकनीकी समस्या है"` (`21` rows, `technical_issue`): `{"low": 5, "medium": 14, "high": 2}` -> V4 adjudicated **`medium`** (`underspecified_requires_context`, missing: `checkout_blocking_outage_vs_ui_bug`, `affected_user_scope`).
  - `"Close my account"` (`19` rows, `account_closure`): `{"high": 12, "medium": 6, "low": 1}` -> V4 adjudicated **`medium`** (`underspecified_requires_context`, missing: `fraud_or_gdpr_legal_urgency`, `pending_balance_or_orders`).
  - `"Phishing attempt reported"` (`17` rows, `fraud_report`): `{"high": 11, "critical": 5, "medium": 1}` -> V4 adjudicated **`critical`** (`rubric_v4_tier1_critical_compromise_fraud_or_safety_hazard`).
  - `"वेबसाइट पर एरर 500 आ रहा है और ऑर्डर सबमिट नहीं हो पा रहा।"` (`17` rows, `technical_issue`): `{"low": 5, "medium": 9, "high": 3}` -> V4 adjudicated **`high`** (`rubric_v4_tier2_high_lockout_debit_outage_tampering_or_urgent_sla`).

---

## 2. Dataset V4 Construction & Rubric `4.0.0` Policy

Dataset V4 preserves `data/v2_clean_template_grouped/` untouched and constructs a strictly adjudicated, zero-leakage corpus in `data/v4/` from the unified `7,092`-row source pool:

1. **Boilerplate & Emotional Punctuation Stripping:** Collapsed `7,092` raw rows into `2,072` unique core strings (`strip_v3_boilerplate`).
2. **Union-Find Near-Duplicate Clustering:** Merged character 3-gram Jaccard `>= 0.85` neighbors and normalized skeletons into `792` independent semantic groups (`seed=42`, max cross-split test 3-gram Jaccard: `0.8118`).
3. **Deterministic 4-Tier Operational Rubric (`rubric_version: 4.0.0`):**
   - **Tier 1 (`critical`):** Verified fraud, unauthorized card/UPI charges, phishing, SIM-swap/ATO, legal/GDPR compliance notice, or electrical/thermal/physical safety hazard (e.g., sparks, smoke, electric shock).
   - **Tier 2 (`high`):** Active payment debit with failed order, server-500/checkout crash outage, account suspension/lockout blocking user access, missing/tampered package marked delivered, or breached cancellation SLA.
   - **Tier 3 (`medium`):** Routine billing/plan/refund/replacement requests **and** underspecified complaints (`200` unique texts tagged `underspecified_requires_context` with explicit `missing_operational_context` fields — emotional tone alone never promotes priority).
   - **Tier 4 (`low`):** General FAQs, store hours/addresses, non-urgent invoices, and how-to queries.
4. **Language & Script Profiles:** Added explicit `script_profile` (`latin_english`, `devanagari_hindi`, `roman_hinglish`, `mixed_script`), logging `1,110` label adjudications in `conflict_adjudication_log.json`.

---

## 3. Split Summary, Zero-Leakage Audit & Dual Hashes

- **Zero Conflicts Within Every Split:** `category_conflicts=0`, `priority_conflicts=0`, `language_conflicts=0`, `escalation_conflicts=0` across `train`, `val`, `cal`, `test`.
- **Zero Cross-Split Overlap Across All 6 Split Pairs:**
  - In V2 clean (`test_clean`), cross-split `template_skeleton_overlap` remained nonzero (`train_clean_vs_val_clean: 24`, `train_clean_vs_test_clean: 18`, `val_clean_vs_test_clean: 2`).
  - In V4 (`train` vs `val` vs `cal` vs `test`), `group_overlap = 0` and `norm_overlap = 0` across all `6` pairs (`raw_exact_overlap = 0`, `normalized_exact_overlap = 0`, `template_skeleton_overlap = 0`).

| V4 Split | Rows | Unique Groups | Effective Group Ratio | English / Hindi / Hinglish | High-Risk / Req Human | Canonical LF SHA-256 | Logical JSONL SHA-256 |
|---|---:|---:|---:|---|---:|---|---|
| `data/v4/train.jsonl` | 679 | 492 | 0.7246 | 217 / 162 / 300 | 121 / 185 | `eed51cae4b23ed74...4bddc68` | `398a124d129688ba...9dfeac22` |
| `data/v4/val.jsonl` | 94 | 94 | 1.0000 | 33 / 22 / 39 | 16 / 30 | `dae46e7db4b5a850...6d07d3b` | `021769c519a005df...b154d09` |
| `data/v4/cal.jsonl` | 62 | 62 | 1.0000 | 18 / 15 / 29 | 10 / 17 | `ced63e684f66c6cc...6c03419` | `3162a92ea34cda68...9bd33c5` |
| `data/v4/test.jsonl` | 144 | 144 | 1.0000 | 47 / 39 / 58 | 26 / 49 | `8fe9d30d76614e0c...f9562411` | `913e4cf74c1af3b3...a692e93` |

---

## 4. Row-Level vs. Group-Level Uncertainty (`test_clean` vs. `v4/test`)

- Treating `746` rows in `test_clean` as independent understates uncertainty: row-level Wilson 95% CI on `canon_synthetic_test_heuristic` is `[90.53%, 94.29%]`, whereas `66`-cluster bootstrap CI spans **`[83.92%, 99.86%]`** (`Macro-F1` CI `[0.7840, 0.9857]`).
- On `data/v4/test.jsonl`, every row corresponds 1:1 to an isolated cluster (`N = 144 = 144 groups`, `effective_group_ratio = 1.0000`): heuristic V3.1 scores `77.08%` Category Accuracy (`cluster bootstrap 95% CI: [69.44%, 84.03%]` vs. Wilson `[69.57%, 83.19%]`), `0.7900` Macro-F1 (`[0.7203, 0.8449]`), and `144` genuinely distinct linguistic test scenarios (`9–13` support per category).
