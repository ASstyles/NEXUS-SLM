# Licensing Readiness Report

See canonical detailed assessments: [`docs/data/DATASET_LICENSE_REGISTER.md`](../../data/DATASET_LICENSE_REGISTER.md) and [`docs/data/COMMERCIAL_USE_READINESS.md`](../../data/COMMERCIAL_USE_READINESS.md).

- **Verdict:** **`NOT_READY — RESEARCH_ONLY`**
- **Reason:** Full V5 training sets include `1,476` `CC-BY-NC-SA-4.0` records (`mo-customer-support-tweets-945k`) and `285` `LICENSE_UNVERIFIED` records (`ml-hub/flipkart-reviews`, `ai4bharat/IndicSentiment`).
- **Commercial Subset Impact (`evidence/data_governance/commercial_subset_benchmark.json`):** `0` real public Hindi/Hinglish rows remain; classical `tfidf_word_char_lr` drops `0.5667 -> 0.4571` on `comm_ml_test` (`N=119`).
- **Legal Review Required:** Counsel must assess whether weights trained on `CC-BY-NC-SA-4.0` text are adapted material and verify upstream commercial rights for `IndicSentiment` and `flipkart-reviews`.
- **GAP-02A Model Attribution:** `zai-org/glm-4-9b-chat-hf` is governed by `glm-4-9b-license` (**Built with glm-4**).
