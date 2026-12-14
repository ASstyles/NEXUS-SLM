# NEXUS-SLM Dataset Versioning & Integrity Guide

**Dataset Release:** `dataset_v5.0.0`  
**Manifest File:** `data/v5/dataset_v5_manifest.json`  
**Verification Module:** `nexus/mlops.py::verify_v5_dataset_integrity`

---

## 1. Design Principles

1. **Streaming Verification:** Large JSONL files are hashed in fixed binary chunks (`sha256_raw`) and parsed line-by-line rather than holding entire split collections in memory unnecessarily.
2. **Immutability:** Verification scripts are strictly read-only on `data/v5/*`. Split contents are never silently modified, deduplicated in-place, or regenerated during validation.
3. **Fail-Closed Tamper Reporting:** Any mismatch between `data/v5/dataset_v5_manifest.json` SHA-256 digests, expected sample counts, required fields (`text`, `category`, `priority`), or zero train/held-out overlap triggers an explicit per-file error and non-zero exit code.

---

## 2. Reproducible Verification Command

Run locally or in CPU-only CI:
```bash
python -m nexus.mlops verify-data
```
Full evidence generation (writes `evidence/reproducibility/dataset_v5_verification.json`):
```bash
python -m nexus.mlops verify-all --generate-evidence
```

---

## 3. Latest Verified Audit Snapshot (`dataset_v5.0.0`)

- **Manifest SHA-256:** `955436759b2b570689d0b2bb862c57210dbae53448fc9df9083ee8fe795d5d5c`
- **Verified Splits (`11 / 11` passed):**
  - Natural: `natural_train` (`1624`), `natural_val` (`290`), `natural_cal` (`232`), `natural_test` (`750`), `natural_test_unseen_org` (`270`), `natural_test_future_time` (`197`)
  - Multilingual: `ml_train` (`277`), `ml_val` (`64`), `ml_cal` (`46`), `ml_test` (`190`)
  - Safety Challenge: `challenge` (`204`)
- **Missing Required Fields:** `0` across all 11 splits (`4,144` rows checked)
- **Train vs. Held-Out Normalized Text Overlap:** `0` across all validation/calibration/test/challenge splits
