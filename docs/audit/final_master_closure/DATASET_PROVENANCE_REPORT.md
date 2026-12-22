# Dataset Provenance Report

See canonical detailed register: [`docs/data/DATASET_PROVENANCE.md`](../../data/DATASET_PROVENANCE.md).

- **Frozen `data/v5/`:** `4,144` rows (`natural=3,363`, `multilingual=577`, `challenge=204`), untouched, zero cross-split leakage, zero missing required fields.
- **Commercial-Isolated Subset (`data/v5_commercial_subset/`):** `2,383` rows (`1,856` permissive real public English + `527` Apache-2.0 repo-authored curated stress/challenge).
- **Excluded `CC-BY-NC-SA-4.0`:** `1,476` rows (`1,319` EN + `157` Indic).
- **Isolated `LICENSE_UNVERIFIED`:** `285` rows (`198` EN Flipkart + `40` HG Flipkart + `47` HI IndicSentiment).
- **Verification Test:** `tests/test_dataset_licensing_isolation.py` (`2/2 PASS`).
- **Machine-Readable Manifest:** `data/v5_commercial_subset/manifest.json`.
