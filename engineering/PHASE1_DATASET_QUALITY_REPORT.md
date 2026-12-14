# NEXUS-SLM Phase 1: Dataset Quality & Integrity Report

**Audit Date (UTC):** `2026-12-14`  
**Method:** Streaming line-by-line inspection over all 11 Dataset V5 JSONL splits (`data/v5/dataset_v5_manifest.json`) without modifying, deleting, or relabeling any samples.

---

## 1. Split-by-Split Streaming Integrity Summary

| Split | Rows / Manifest | SHA-256 Match | Within-Split Text Dups | ID Dups | Invalid Fields / Repl Chars | Lang-Script Mismatch | Categories (Min / Max) | Languages |
|---|---:|:---:|---:|---:|---:|---:|---:|---|
| `natural_train` | 1,624 / 1,624 | `PASS` | 0 | 0 | 0 / 0 | 0 | 14 (32 / 249) | EN: 1,624 |
| `natural_val` | 290 / 290 | `PASS` | 0 | 0 | 0 / 0 | 0 | 14 (2 / 55) | EN: 290 |
| `natural_cal` | 232 / 232 | `PASS` | 0 | 0 | 0 / 0 | 0 | 14 (1 / 45) | EN: 232 |
| `natural_test` | 750 / 750 | `PASS` | 0 | 0 | 0 / 0 | 0 | 14 (35 / 111) | EN: 750 |
| `natural_test_unseen_org` | 270 / 270 | `PASS` | 0 | 0 | 0 / 0 | 0 | 12 (1 / 80) | EN: 270 |
| `natural_test_future_time` | 197 / 197 | `PASS` | 0 | 0 | 0 / 0 | 0 | 5 (3 / 129) | EN: 197 |
| `ml_train` | 277 / 277 | `PASS` | 0 | 0 | 0 / 0 | 0 | 14 (7 / 45) | HI: 132, HG: 118, EN: 27 |
| `ml_val` | 64 / 64 | `PASS` | 0 | 0 | 0 / 0 | 0 | 14 (1 / 11) | HI: 30, HG: 31, EN: 3 |
| `ml_cal` | 46 / 46 | `PASS` | 0 | 0 | 0 / 0 | 0 | 14 (1 / 10) | HG: 21, HI: 13, EN: 12 |
| `ml_test` | 190 / 190 | `PASS` | 0 | 0 | 0 / 0 | 0 | 14 (7 / 30) | HI: 93, HG: 77, EN: 20 |
| `challenge` | 204 / 204 | `PASS` | 0 | 0 | 0 / 0 | 0 | 14 (1 / 43) | EN: 75, HI: 67, HG: 62 |

**Grand Total Verified:** `4,144` unique records (`3,363` Natural + `577` Multilingual + `204` Challenge), `0` encoding errors (`\ufffd`, `\x00`), `0` schema violations, and `0` language-script mismatches (`hindi` without Devanagari or `english` with Devanagari).

---

## 2. Cross-Split Leakage & Subtle `group_id` Discovery

1. **Normalized & Punctuation-Stripped Text Overlap:**
   - Combined train (`natural_train` + `ml_train`, `n=1,901`) vs all 9 held-out splits (`val`, `cal`, `test`, `test_unseen_org`, `test_future_time`, `ml_val`, `ml_cal`, `ml_test`, `challenge`): **`0` overlaps**.
   - `val` vs `cal`, `val` vs `test`, `cal` vs `test`, and pairwise intersections among `natural_test`, `test_unseen_org`, and `test_future_time`: **`0` overlaps**.
2. **Organization Overlap (`natural_test_unseen_org`):** **`0`** organizations shared with combined training.
3. **Subtle Cross-Cohort `group_id` Overlap Discovered (`8` Flipkart Product IDs):**
   - Within the `natural` cohort (`natural_train` vs `natural_*`), `group_id` overlap is **`0`**.
   - Within the `multilingual` cohort (`ml_train` vs `ml_*`), `group_id` overlap is **`0`**.
   - However, because `natural` and `multilingual` splits were constructed independently, **`8` Flipkart product `group_id` hashes (`fk_*`)** appear in both cohorts (`natural_val`: `1`, `natural_test`: `2`, `ml_val`: `4`, `ml_test`: `1`) — e.g. `fk_2c00a331` has an English complaint in `natural_train` (`v5_nat_fk_07237`) and a distinct product review in `ml_test` (`v5_ml_fk_hg_15505`). Text overlap across these records is `0`, so there is no text leakage, but future `V6` dataset builders should enforce `group_id` partitioning globally across `natural` + `multilingual`.

---

## 3. Class Imbalance, Provenance & Limitations

- **Combined Train Class Distribution (`n=1,901`, 14 classes):** Min=`50` (`payment_failure`), Max=`268` (`billing`), ratio=`5.36:1`. Priority counts: `medium=882`, `high=631`, `low=249`, `critical=139`. Escalation (`requires_human`): `False=1,411`, `True=490`.
- **Calibration Tail Sparsity:** `natural_cal` (`n=232`) and `ml_cal` (`n=46`) contain single-row (`min=1`) tail categories, limiting per-class temperature stability (hence global scalar temperature scaling per head is appropriate).
- **Temporal Shift Distribution Skew (`natural_test_future_time`, `n=197`):** 100% post-`2023-07-01` CFPB complaints spanning only **5 of 14 categories** (`min=3`, `max=129`), making unweighted Macro-F1 highly sensitive to rare 3–4 sample classes.
- **Multilingual Test Composition (`ml_test`, `n=190`):** `73` real public rows (`38.4%`) vs `117` author-curated stress rows (`61.6%`). Both must remain disaggregated in reports.
- **Licensing Constraint:** `1,476 / 4,144` records originate from `mo-customer-support-tweets-945k` (`CC-BY-NC-SA-4.0`, non-commercial).
- **Sentiment Unannotated:** Upstream V5 has no ground-truth sentiment labels (`UNANNOTATED_IN_UPSTREAM_V5`).
