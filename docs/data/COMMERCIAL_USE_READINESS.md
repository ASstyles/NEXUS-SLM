# Commercial-Use Readiness Assessment

**Audit Date (UTC):** `2026-12-27` *(reconciled with live `2026-12-26` HF verification in [`evidence/data_quality/commercial_rights_ledger.json`](../../evidence/data_quality/commercial_rights_ledger.json))*  
**Overall Commercial-Use Verdict:** **`NOT_READY — RESEARCH_ONLY`** (`legal_review_completed=false`, `publication_enabled=false`)

---

## 1. Why Current Full V5 Models Are Research-Only

1. **`1,476 / 4,144` records (`35.6%`)** in frozen `data/v5/` derive from `MohammadOthman/mo-customer-support-tweets-945k` under **`CC-BY-NC-SA-4.0`** (non-commercial, share-alike).
2. All 20 baseline five-seed checkpoints and V1/V2/V3 `hing_roberta_cls` closure models were trained on full V5 (`nat_train` includes `935` NC-SA tweets; `ml_train` includes `80` NC-SA Indic tweets).
3. An additional **`285 / 4,144` records (`6.9%`)** (`ml-hub/flipkart-reviews` `238` rows, `ai4bharat/IndicSentiment` `47` rows) are isolated as **`LICENSE_UNVERIFIED`** because their commercial license texts are not archived/verified offline.

## 2. Clean Commercial Subset (`data/v5_commercial_subset/`, `N = 2,383`)

- Contains **`0` `CC-BY-NC-SA-4.0`** rows and **`0` `LICENSE_UNVERIFIED`** rows (`ml-hub/flipkart-reviews` and `ai4bharat/IndicSentiment` both confirmed online to lack explicit HuggingFace license metadata tags).
- Composed of `1,173` `PolyAI/banking77` (`CC-BY-4.0`, verified live `2026-12-26`) + `683` `hpe-ai/customer-complaints` (`README.md` explicitly declares `apache-2.0`, underlying US CFPB narratives public domain under `17 U.S.C. § 105`; direct official CFPB download still preferred in future rebuilds to remove wrapper ambiguity) + `527` repository-authored `Apache-2.0` curated stress/challenge rows.
- **Critical Gap:** After removing NC-SA and `LICENSE_UNVERIFIED` sources, **`0` real public Hindi or Hinglish records remain** in `data/v5_commercial_subset/`. Prior candidate listings (`AmazonScience/massive` `hi-IN` and `HumynLabs/banking-customersupport-hinglish-audio`) were **rejected** in [`evidence/data_quality/commercial_rights_ledger.json`](../../evidence/data_quality/commercial_rights_ledger.json) and [`evidence/data_quality/multilingual_candidate_sources.json`](../../evidence/data_quality/multilingual_candidate_sources.json) due to voice-assistant domain mismatch and ~20 repeated ASR rows respectively. See [`docs/legal/COMMERCIAL_REVIEW_PACKAGE.md`](../legal/COMMERCIAL_REVIEW_PACKAGE.md).

## 3. Empirical Impact Benchmark (`evidence/data_governance/commercial_subset_benchmark.json`)

Deterministic classical baselines (`seed=42`, zero neural training) quantify the exact impact of isolating restricted data:

| Training Set | Model | `comm_natural_test` (`N=522`) | `comm_natural_unseen_org` (`N=128`) | `comm_natural_future_time` (`N=197`) | `comm_ml_test` (`N=119`, curated+b77) |
|---|---|---:|---:|---:|---:|
| Full V5 (`1,901` train, **research-only**) | `tfidf_word_char_lr` | `0.7808` | `0.3052` | `0.2890` | `0.5667` |
| Full V5 (`1,901` train, **research-only**) | `calibrated_linear_svm` | `0.7719` | `0.3155` | `0.3032` | `0.5680` |
| Commercial Subset (`756` train, **0 NC/unverified**) | `tfidf_word_char_lr` | `0.8091` | `0.2458` | `0.2784` | `0.4571` |
| Commercial Subset (`756` train, **0 NC/unverified**) | `calibrated_linear_svm` | `0.8144` | `0.2375` | `0.2720` | `0.4467` |

## 4. Legal Questions Requiring Qualified Counsel

1. Whether `model weights` trained on `CC-BY-NC-SA-4.0` text constitute Derivative/Adapted Material under the license terms.
2. Whether the `hpe-ai/customer-complaints` HF wrapper (no explicit HF license tag) introduces any obligations beyond underlying US CFPB Public Domain (`17 U.S.C. § 105`) narratives.
3. Exact commercial permissions and attribution terms for `ai4bharat/IndicSentiment` and `ml-hub/flipkart-reviews` (confirmed online to have no explicit HF license tag; prefer replacement).

## 5. Required Actions to Reach Commercial Readiness

1. Acquire permissively licensed or partner-authorized real English, Devanagari Hindi, and Romanized Hinglish customer support tickets.
2. Verify upstream license text of `ai4bharat/IndicSentiment` online or replace it.
3. Retrain and re-run the full 5-seed `G1`–`G8` evaluation exclusively on the clean commercial corpus.
4. Keep `HumanEscalationPolicy V3.1` deterministic fallback as the active runtime default until a commercially licensed model clears all promotion gates.
