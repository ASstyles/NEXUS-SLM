# Dataset Provenance Report

See canonical registers: [`docs/data/DATASET_PROVENANCE.md`](../../data/DATASET_PROVENANCE.md) and [`docs/data/DATASET_LICENSE_REGISTER.md`](../../data/DATASET_LICENSE_REGISTER.md).

- **Frozen `data/v5/`:** `4,144` rows (`natural=3,363`, `multilingual=577`, `challenge=204`), untouched, zero leakage, zero missing required fields.
- **Online HuggingFace License Verification (2026-12-22):**
  - `PolyAI/banking77` (`1,173` rows): **`CC-BY-4.0`** (verified).
  - `MohammadOthman/mo-customer-support-tweets-945k` (`1,476` rows): **`CC-BY-NC-SA-4.0`** (verified — **excluded**).
  - `ai4bharat/IndicSentiment` (`47` HI rows): **no explicit HF license tag** (kept **`LICENSE_UNVERIFIED`**).
  - `ml-hub/flipkart-reviews` (`238` EN/HG rows): **no explicit HF license tag** (kept **`LICENSE_UNVERIFIED`**).
  - `hpe-ai/customer-complaints` (`683` EN rows): underlying US CFPB narratives are public domain (`17 U.S.C. § 105`), **HF wrapper tag unspecified** (prefer direct official CFPB export in future rebuilds).
- **Isolated Commercial Subset (`data/v5_commercial_subset/`):** `2,383` rows (`0` NC-SA, `0` `LICENSE_UNVERIFIED`, **`0` real public HI/HG**); verified by `tests/test_dataset_licensing_isolation.py` (`2/2 PASS`).
- **Verified `CC-BY-4.0` Future Acquisition Candidates:** `AmazonScience/massive` (`hi-IN`) and `HumynLabs/banking-customersupport-hinglish-audio`.
