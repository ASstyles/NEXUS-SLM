# Dataset Sources, Licenses, and Attributions (`NOTICE`)

This notice records dataset sources, license identifiers, attribution obligations, and redistribution constraints for the data under `data/`. All entries are taken directly from [`docs/data/DATASET_LICENSE_REGISTER.md`](../docs/data/DATASET_LICENSE_REGISTER.md) (audit date `2026-12-27`, reconciled with live `2026-12-26` HF verification in [`evidence/data_quality/commercial_rights_ledger.json`](../evidence/data_quality/commercial_rights_ledger.json)). No license is guessed for unverified sources.

The repository's top-level **`Apache-2.0` [`LICENSE`](../LICENSE) covers source code only**, not third-party datasets or weights trained on non-commercial / unverified data.

## Active Dataset V5 Sources

| Source Name | URL | License Identifier | Attribution | Share-Alike | Non-Commercial | Redistribution | Affected V5 Rows | Notes |
|---|---|---|---|---|---|---|---|---|
| `PolyAI/banking77` | https://huggingface.co/datasets/PolyAI/banking77 | `CC-BY-4.0` *(verified online)* | **Yes** | No | No | Permitted w/ attribution | `1,173` | Full V5 & Commercial Subset |
| `hpe-ai/customer-complaints` (US CFPB) | https://huggingface.co/datasets/hpe-ai/customer-complaints | `Apache-2.0 (declared in HF README e5fec64e1f06) / US-Public-Domain (17 U.S.C. § 105)` *(verified live `2026-12-26`)* | Retain notices | No | No | Verify wrapper terms | `683` | Full V5 & Commercial Subset; prefer direct official CFPB download in future rebuilds |
| NEXUS-SLM Curated Stress (`v5`) | https://github.com/ASstyles/NEXUS-SLM | `Apache-2.0` | Yes | No | No | Permitted | `323` | Full V5 & Commercial Subset; repo-authored, stress-only |
| NEXUS-SLM Challenge Suite (`v5`) | https://github.com/ASstyles/NEXUS-SLM | `Apache-2.0` | Yes | No | No | Permitted | `204` | Full V5 & Commercial Subset; repo-authored, challenge-only |
| `MohammadOthman/mo-customer-support-tweets-945k` | https://huggingface.co/datasets/MohammadOthman/mo-customer-support-tweets-945k | `CC-BY-NC-SA-4.0` *(verified online)* | **Yes** | **Yes** | **Yes** | **NC/SA restricted** | `1,476` (`1,319` EN + `157` Indic) | **Research-only.** Commercial use prohibited without separate license; affects all trained V5 models (`hing_roberta_cls`, `muril_cls`, V1–V3) |
| `ml-hub/flipkart-reviews` | https://huggingface.co/datasets/ml-hub/flipkart-reviews | **`LICENSE_UNVERIFIED`** *(confirmed online: no HF license tag)* | Unknown | Unknown | Unknown | Unverified | `238` (`198` EN + `40` HG) | **Isolated.** Scraped e-commerce ToS/copyright risk; replace rather than deploy |
| `ai4bharat/IndicSentiment` | https://huggingface.co/datasets/ai4bharat/IndicSentiment | **`LICENSE_UNVERIFIED`** *(confirmed online: no HF license tag)* | Unknown | Unknown | Unknown | Unverified | `47` (`47` HI) | **Isolated.** Lacks explicit license declaration in HF card; request clarification from AI4Bharat or replace |

## Attribution Reminders

- **`PolyAI/banking77` (`CC-BY-4.0`)**: Provide appropriate attribution, a link to the license, and indicate if changes were made.
- **`MohammadOthman/mo-customer-support-tweets-945k` (`CC-BY-NC-SA-4.0`)**: Non-commercial use only with attribution and share-alike terms; do not redistribute for commercial use without separate authorization.
- **US CFPB narratives via `hpe-ai/customer-complaints`**: Retain source notices; confirm Hugging Face wrapper terms before redistribution (HF README `e5fec64e1f06` declares `Apache-2.0`; underlying US government work is 17 U.S.C. § 105 public domain; prefer direct official CFPB download in future rebuilds).
- **`ml-hub/flipkart-reviews` and `ai4bharat/IndicSentiment`**: License unverified (`LICENSE_UNVERIFIED`); no license is asserted or assumed here.
- **Pretrained model licenses** (verified via live Hugging Face model cards `2026-12-27`; see [`docs/legal/MODEL_WEIGHT_REDISTRIBUTION_MATRIX.csv`](../docs/legal/MODEL_WEIGHT_REDISTRIBUTION_MATRIX.csv)): `google/muril-base-cased` (`Apache-2.0`), `l3cube-pune/hing-roberta` (`CC-BY-4.0`, attribution required), `ai4bharat/IndicBERTv2-MLM-only` (`MIT`), `FacebookAI/xlm-roberta-base` (`MIT`), `Qwen/Qwen2.5-0.5B-Instruct` & `Qwen/Qwen2.5-7B-Instruct` (`Apache-2.0`), `arcee-ai/AFM-4.5B` (`Apache-2.0`), and `zai-org/glm-4-9b-chat-hf` (used only for the `GAP-02A` surrogate judge track; **`glm-4-9b-license`**, mandatory attribution: **`Built with glm-4`**). Fine-tuned V5 checkpoints still inherit restricted training-data exposure and remain blocked from commercial redistribution.

See [`docs/data/DATASET_LICENSE_REGISTER.md`](../docs/data/DATASET_LICENSE_REGISTER.md) and [`docs/data/COMMERCIAL_USE_READINESS.md`](../docs/data/COMMERCIAL_USE_READINESS.md) for full details.
