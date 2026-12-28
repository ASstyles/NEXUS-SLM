# Commercial & Licensing Report — Ultimate Final Mission (Phase Nine)

**Generated (UTC):** `2026-12-27T19:27:00Z`  
**Overall Commercial Status:** **`RESEARCH_ONLY`** (`BLOCKED_EXTERNAL`)  
**`legal_review_completed`:** **`false`** · **`publication_enabled`:** **`false`**  
**Authoritative Evidence:** [`evidence/data_quality/commercial_rights_ledger.json`](../../evidence/data_quality/commercial_rights_ledger.json), [`models/commercial_artifact_manifest.json`](../../models/commercial_artifact_manifest.json), [`data/NOTICE.md`](../../data/NOTICE.md)

---

## 1. Separation of Research vs Commercial Use

- Top-level `Apache-2.0` (`LICENSE`) covers **source code only**, NOT third-party datasets or checkpoints trained on non-commercial / unverified data.
- `src/data/commercial_guard.py` (`validate_commercial_corpus`) enforces fail-closed blocking of `CC-BY-NC-*`, `LICENSE_UNVERIFIED`, and provenance-free rows inside `scripts/training/train_classical_baseline.py`.
- `scripts/deployment/artifact_publisher.py --verify-only` hard-blocks publication while `legal_review_completed=false`.

## 2. Dataset Rights Audit (`data/v5/`: `4,144` Rows)

| Source Key | Upstream Source | License | V5 Rows | Commercial Use | Status |
|---|---|---|---:|---|---|
| `real_public_polyai_banking77` | `PolyAI/banking77` (`18469841`) | `CC-BY-4.0` | `1,173` | Permitted w/ attribution | Pending counsel sign-off |
| `real_public_cfpb_complaints` | `hpe-ai/customer-complaints` (`e5fec64e`) | `Apache-2.0` / US Public Domain | `683` | Permitted | Pending counsel sign-off (prefer direct CFPB download on rebuild) |
| `curated_multilingual_stress_v5` | Repo-authored stress suite | `Apache-2.0` | `323` | Curated stress only (NOT real customer traffic) | Pending counsel sign-off |
| `curated_enriched_challenge_v5` | Repo-authored safety suite | `Apache-2.0` | `204` | Safety challenge only | Pending counsel sign-off |
| `real_public_support_tweets` | `MohammadOthman/...-945k` (`edd299bb`) | **`CC-BY-NC-SA-4.0`** | `1,319` | **NO (Excluded)** | `RESEARCH_ONLY` |
| `real_public_support_tweets_indic` | `MohammadOthman/...-945k` (`edd299bb`) | **`CC-BY-NC-SA-4.0`** | `157` | **NO (Excluded)** | `RESEARCH_ONLY` |
| `real_public_flipkart_complaints` | `ml-hub/flipkart-reviews` (`2b7bf77a`) | **`LICENSE_UNVERIFIED`** | `198` | **NO (Excluded)** | `BLOCKED` |
| `real_public_flipkart_hinglish` | `ml-hub/flipkart-reviews` (`2b7bf77a`) | **`LICENSE_UNVERIFIED`** | `40` | **NO (Excluded)** | `BLOCKED` |
| `real_public_ai4bharat_indicsentiment_hi` | `ai4bharat/IndicSentiment` (`dc8f3f66`) | **`LICENSE_UNVERIFIED`** | `47` | **NO (Excluded)** | `BLOCKED` |

**Commercial subset (`data/v5_commercial_subset/`):** `2,383` rows (`1,856` permissive real public English + `527` repo-authored curated). **`1,476` NC-SA** + **`285` unverified** rows strictly excluded. **`0` real public Hindi/Hinglish rows exist in the commercial subset.** Synthetic datasets (`Sachin-099`, `Hari5115`, `Ghanashyaam`) are explicitly rejected and never substituted as genuine public customer data.

## 3. Model, Checkpoint & Tokenizer Rights Audit

| Component | Base License | Attribution | Trained Data Cleared? | Commercial Redistribution? |
|---|---|---|---|---|
| `heuristic_fallback_v3` (`Policy V3.1` + synthetic Layer B) | `Apache-2.0` | Apache-2.0 NOTICE | No (pending legal review) | **`false`** (safe active default pending review) |
| `google/muril-base-cased` (`afd9f36c`) | `Apache-2.0` | Apache-2.0 | **`false`** (V5 fine-tune saw NC-SA/unverified) | **`false`** |
| `l3cube-pune/hing-roberta` (`f714c4bd`) | `CC-BY-4.0` | L3Cube HingRoBERTa credit | **`false`** (V5 fine-tune saw NC-SA/unverified) | **`false`** |
| `ai4bharat/IndicBERTv2-MLM-only` (`8598f13f`) | `MIT` | MIT AI4Bharat | **`false`** | **`false`** |
| `FacebookAI/xlm-roberta-base` (`e73636d4`) | `MIT` | MIT | **`false`** | **`false`** |
| `Qwen/Qwen2.5-0.5B-Instruct` (`7ae55760`) | `Apache-2.0` | Qwen notice | Legacy research only | **`false`** |
| `zai-org/glm-4-9b-chat-hf` (GAP-02A judge surrogate only) | `glm-4-9b-license` | **"Built with glm-4"** | N/A (not deployed) | **`false`** |

## 4. Path to Commercial Clearance (Lawful Collection + Counsel)

1. Execute [`docs/data/FIRST_PARTY_COLLECTION_PROTOCOL.md`](../../docs/data/FIRST_PARTY_COLLECTION_PROTOCOL.md) with explicit partner consent, DPDP/GDPR minimization, PII redaction, and independent human annotation to collect genuine Hindi & Hinglish commercial support tickets.
2. Submit [`docs/legal/COMMERCIAL_REVIEW_PACKAGE.md`](../../docs/legal/COMMERCIAL_REVIEW_PACKAGE.md) and [`data/NOTICE.md`](../../data/NOTICE.md) to qualified legal counsel and DPO.
3. Retrain and re-validate all commercial model candidates strictly on the cleared corpus via `validate_commercial_corpus()` before lifting `RESEARCH_ONLY` or setting `publication_enabled=true`.
