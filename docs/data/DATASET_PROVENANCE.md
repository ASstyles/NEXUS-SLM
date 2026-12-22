# Dataset Provenance Manifest & Audit (`Dataset V5` vs Commercial Subset)

**Audit Date (UTC):** `2026-12-22`  
**Generator Script:** [`scripts/data/audit_dataset_licensing.py`](../../scripts/data/audit_dataset_licensing.py)  
**Machine-Readable Manifests:** [`data/v5_commercial_subset/manifest.json`](../../data/v5_commercial_subset/manifest.json), [`evidence/data_governance/dataset_v5_license_audit.json`](../../evidence/data_governance/dataset_v5_license_audit.json)  
**Isolated Restricted Index (IDs/metadata only, zero copied tweet text):** [`data/v5_commercial_subset/isolated_restricted_records_index.json`](../../data/v5_commercial_subset/isolated_restricted_records_index.json)

---

## 1. Frozen `data/v5/` Integrity & Source Breakdown (`N = 4,144`)

Frozen `data/v5/` was **never modified**. Every record maps to one of 9 provenance tags across 3 usage classifications:

| Provenance Tag | Total Rows | Languages | Upstream Source | License ID | Usage Class | Included in Commercial Subset? |
|---|---:|---|---|---|---|---|
| `real_public_polyai_banking77` | `1,173` | EN (`1,173`) | `PolyAI/banking77` | `CC-BY-4.0` | `PERMISSIVE_COMMERCIAL` | **Yes** (attribution required) |
| `real_public_cfpb_complaints` | `683` | EN (`683`) | `hpe-ai/customer-complaints` (US CFPB) | `US-Public-Domain (HF wrapper tag unspecified)` | `PERMISSIVE_COMMERCIAL` | **Yes** *(prefer direct CFPB export)* |
| `curated_multilingual_stress_v5` | `323` | HI (`150`), HG (`121`), EN (`52`) | NEXUS-SLM repository-authored | `Apache-2.0` | `REPO_APACHE_2_0_CURATED` | **Yes** (`natural_distribution=false`) |
| `curated_enriched_challenge_v5` | `204` | EN (`75`), HI (`67`), HG (`62`) | NEXUS-SLM repository-authored | `Apache-2.0` | `REPO_APACHE_2_0_CURATED` | **Yes** (isolated challenge set) |
| `real_public_support_tweets` | `1,319` | EN (`1,319`) | `MohammadOthman/mo-customer-support-tweets-945k` | `CC-BY-NC-SA-4.0` | `NON_COMMERCIAL_SHAREALIKE` | **No — Excluded** |
| `real_public_support_tweets_indic` | `157` | HG (`86`), HI (`71`) | `MohammadOthman/mo-customer-support-tweets-945k` | `CC-BY-NC-SA-4.0` | `NON_COMMERCIAL_SHAREALIKE` | **No — Excluded** |
| `real_public_flipkart_complaints` | `198` | EN (`198`) | `ml-hub/flipkart-reviews` | `LICENSE_UNVERIFIED` | `LICENSE_UNVERIFIED` | **No — Isolated** |
| `real_public_flipkart_hinglish` | `40` | HG (`40`) | `ml-hub/flipkart-reviews` | `LICENSE_UNVERIFIED` | `LICENSE_UNVERIFIED` | **No — Isolated** |
| `real_public_ai4bharat_indicsentiment_hi` | `47` | HI (`47`) | `ai4bharat/IndicSentiment` | `LICENSE_UNVERIFIED` | `LICENSE_UNVERIFIED` | **No — Isolated** |

- **Exact Totals:** `4,144` original V5 = **`2,383`** commercial-permitted/repo-authored + **`1,476`** `CC-BY-NC-SA-4.0` excluded + **`285`** `LICENSE_UNVERIFIED` isolated.
- **Verification Test:** [`tests/test_dataset_licensing_isolation.py`](../../tests/test_dataset_licensing_isolation.py) asserts zero forbidden provenance tags exist anywhere in `data/v5_commercial_subset/`.

---

## 2. Historical Datasets Status

- **V1 / V2 / V3 / V4 (`data/raw/`, `data/v2*`, `data/v3*`, `data/v4/`):** Preserved immutably for historical auditability only.
- **GAP-02 Frozen Blind Cohort (`evaluation/annotation_dataset_template.csv`):** `300` rows (`100` EN / `100` HI / `100` HG). **Not** modified.
- **GAP-02A AI Judge V4 (`clean_full_v1`):** Already replaced `105` `v5_ml_fk_hg_*` licence-restricted rows prior to Kaggle evaluation (`98` `PolyAI/banking77` `CC-BY-4.0` + `202` `Apache-2.0` repo-authored).
