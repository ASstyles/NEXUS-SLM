# Commercial & Licensing Readiness Report

**Generated (UTC):** `2026-12-27`  
**Gate Status:** **`BLOCKED_EXTERNAL`** (`RESEARCH_ONLY`)  
**Authoritative Evidence:** [`evidence/data_quality/commercial_rights_ledger.json`](../../evidence/data_quality/commercial_rights_ledger.json), [`models/commercial_artifact_manifest.json`](../../models/commercial_artifact_manifest.json), [`docs/legal/MODEL_WEIGHT_REDISTRIBUTION_MATRIX.csv`](../../docs/legal/MODEL_WEIGHT_REDISTRIBUTION_MATRIX.csv), [`data/NOTICE.md`](../../data/NOTICE.md)

---

## 1. Current Governance State

- `overall_commercial_status`: **`RESEARCH_ONLY`**
- `legal_review_completed`: **`false`**
- `publication_enabled`: **`false`** (`scripts/deployment/artifact_publisher.py --verify-only` confirms hard block)
- **Top-level `Apache-2.0` (`LICENSE`) covers source code ONLY**, never third-party datasets or trained weights containing restricted data.
- **Technical enforcement:** `validate_commercial_corpus()` in `src/data/commercial_guard.py` is wired fail-closed into [`scripts/training/train_classical_baseline.py`](../../scripts/training/train_classical_baseline.py) and tested by `tests/test_commercial_pipeline_and_publisher.py` and `tests/test_commercial_subset_license_guard.py`.

## 2. Dataset Licensing Matrix (Dataset V5: `4,144` Rows)

| Source Key | Upstream Source & SHA | License | Rows | Commercial Use | Share-Alike / NC | Status |
|---|---|---|---:|---|---|---|
| `real_public_polyai_banking77` | `PolyAI/banking77` (`18469841`) | `CC-BY-4.0` | `1,173` | Permitted w/ attribution | No / No | Pending counsel sign-off |
| `real_public_cfpb_complaints` | `hpe-ai/customer-complaints` (`e5fec64e`) | `Apache-2.0` / US Public Domain | `683` | Permitted | No / No | Pending counsel sign-off |
| `curated_multilingual_stress_v5` | Repo-authored stress suite | `Apache-2.0` | `323` | Repo code/data (not real traffic) | No / No | Pending counsel sign-off |
| `curated_enriched_challenge_v5` | Repo-authored safety suite | `Apache-2.0` | `204` | Repo code/data (not real traffic) | No / No | Pending counsel sign-off |
| `real_public_support_tweets` | `MohammadOthman/...-945k` (`edd299bb`) | **`CC-BY-NC-SA-4.0`** | `1,319` | **NO (Excluded)** | **Yes / Yes** | `RESEARCH_ONLY` |
| `real_public_support_tweets_indic` | `MohammadOthman/...-945k` (`edd299bb`) | **`CC-BY-NC-SA-4.0`** | `157` | **NO (Excluded)** | **Yes / Yes** | `RESEARCH_ONLY` |
| `real_public_flipkart_complaints` | `ml-hub/flipkart-reviews` (`2b7bf77a`) | **`LICENSE_UNVERIFIED`** | `198` | **NO (Excluded)** | Unknown | `BLOCKED` |
| `real_public_flipkart_hinglish` | `ml-hub/flipkart-reviews` (`2b7bf77a`) | **`LICENSE_UNVERIFIED`** | `40` | **NO (Excluded)** | Unknown | `BLOCKED` |
| `real_public_ai4bharat_indicsentiment_hi` | `ai4bharat/IndicSentiment` (`dc8f3f66`) | **`LICENSE_UNVERIFIED`** | `47` | **NO (Excluded)** | Unknown | `BLOCKED` |

**Commercial subset total:** `2,383` rows (`1,856` permissive real public English + `527` repo-authored curated). **`1,476` NC-SA** + **`285` unverified** rows strictly excluded. **`0` real public Hindi/Hinglish rows exist in `data/v5_commercial_subset/`.**

*Rejected candidate datasets (do not count as real public support data):* `Sachin-099/hinglish-support-intents-india` (synthetic), `Hari5115/hinglish-retail-intent-dataset` (LLM-synthetic), `Ghanashyaam/CallAgentAI-Hinglish-Customer-Service` (synthetic), `mohddanish305/voice-command-intents-...` (voice commands), `facebook/nllb-200-distilled-600M` (`CC-BY-NC-4.0`), `MASSIVE hi-IN` (domain mismatch), HumynLabs audio (~20 repeated rows).

## 3. Pretrained Model & Tokenizer Licensing Matrix

| Artifact / Backbone | Pinned Revision | Base License | Attribution | Weight Redistribution |
|---|---|---|---|---|
| `heuristic_fallback_v3` | `src-v3.1` | `Apache-2.0` | `Apache-2.0 NOTICE` | Code only; no binary weights |
| `google/muril-base-cased` | `afd9f36c7923d54e97903922ff1b260d091d202f` | `Apache-2.0` | Apache-2.0 | V5 fine-tuned weights **`BLOCKED`** (NC-SA/unverified train data) |
| `l3cube-pune/hing-roberta` | `f714c4bdce6b008a2fbb84193eee99e651c59e15` | `CC-BY-4.0` (verified HF 2026-12-27) | L3Cube HingRoBERTa credit | V5 fine-tuned weights **`BLOCKED`** |
| `ai4bharat/IndicBERTv2-MLM-only` | `8598f13fe52443bc3fc054fcd665` | `MIT` (verified HF 2026-12-27) | MIT AI4Bharat | V5 research only |
| `FacebookAI/xlm-roberta-base` | `e73636d4f797dec63c3081bb6ed5c7b` | `MIT` | MIT | V5 research only |
| `Qwen/Qwen2.5-0.5B-Instruct` | `7ae557604adf67be50417f59c2c2f167def9a775` | `Apache-2.0` | Qwen notice | Legacy research only |
| `Qwen/Qwen2.5-7B-Instruct` (judge) | `pinned_in_ai_judge_cfg` | `Apache-2.0` | Qwen notice | Upstream judge surrogate only |
| `arcee-ai/AFM-4.5B` (judge) | `pinned_in_ai_judge_cfg` | `Apache-2.0` (verified HF 2026-12-27) | Arcee notice | Upstream judge surrogate only |
| `zai-org/glm-4-9b-chat-hf` (judge) | `pinned_in_ai_judge_cfg` | `glm-4-9b-license` | **"Built with glm-4"** (mandatory) | Upstream judge surrogate only |

## 4. First-Party Data Alternative & Legal Handoff

[`docs/data/FIRST_PARTY_COLLECTION_PROTOCOL.md`](../../docs/data/FIRST_PARTY_COLLECTION_PROTOCOL.md) defines the compliant EN/HI/HG collection design (consent, minimization, de-identification, annotation, licensing, retention, evaluation isolation, provenance) plus dataset-provider license-clarification & commercial vendor outreach drafts (`0` sent). [`docs/legal/COMMERCIAL_REVIEW_PACKAGE.md`](../../docs/legal/COMMERCIAL_REVIEW_PACKAGE.md) holds counsel review questions and `LEGAL_SIGNOFF_TEMPLATE.md`.

**Required to lift `RESEARCH_ONLY`:** Written counsel sign-off + DPO DPDP/GDPR review + permissively licensed or partner-consented real HI/HG data + clean retraining & re-validation on the cleared commercial corpus.
