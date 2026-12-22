# Dataset License Register

**Audit Date (UTC):** `2026-12-22`  
**Status:** Machine-enforced for `data/v5_commercial_subset/` via [`scripts/data/audit_dataset_licensing.py`](../../scripts/data/audit_dataset_licensing.py)

| Source Name | URL | License Identifier | Attribution | Share-Alike | Non-Commercial | Redistribution | Affected V5 Rows | Downstream Impact | Legal Review Needed? |
|---|---|---|---|---|---|---|---|---|---|
| `PolyAI/banking77` | https://huggingface.co/datasets/PolyAI/banking77 | `CC-BY-4.0` *(verified online)* | **Yes** | No | No | Permitted w/ attribution | `1,173` | Full V5 & Commercial Subset | Low (standard attribution) |
| `hpe-ai/customer-complaints` (US CFPB) | https://huggingface.co/datasets/hpe-ai/customer-complaints | `US-Public-Domain (underlying CFPB); HF wrapper tag UNSPECIFIED` *(verified online)* | Retain notices | No | No | Verify wrapper terms | `683` | Full V5 & Commercial Subset | **Medium** (underlying US gov work is 17 U.S.C. § 105 public domain; HF repo lacks license metadata tag) |
| NEXUS-SLM Curated Stress (`v5`) | https://github.com/ASstyles/NEXUS-SLM | `Apache-2.0` | Yes | No | No | Permitted | `323` | Full V5 & Commercial Subset | None (repo-authored; stress-only) |
| NEXUS-SLM Challenge Suite (`v5`) | https://github.com/ASstyles/NEXUS-SLM | `Apache-2.0` | Yes | No | No | Permitted | `204` | Full V5 & Commercial Subset | None (repo-authored; challenge-only) |
| `MohammadOthman/mo-customer-support-tweets-945k` | https://huggingface.co/datasets/MohammadOthman/mo-customer-support-tweets-945k | `CC-BY-NC-SA-4.0` *(verified online)* | **Yes** | **Yes** | **Yes** | **NC/SA restricted** | **`1,476`** (`1,319` EN + `157` Indic) | **Research-only.** Affects all trained V5 models (`hing_roberta_cls`, `muril_cls`, V1–V3) | **YES — Commercial use prohibited without separate license** |
| `ml-hub/flipkart-reviews` | https://huggingface.co/datasets/ml-hub/flipkart-reviews | **`LICENSE_UNVERIFIED`** *(confirmed online: no HF license tag)* | Unknown | Unknown | Unknown | Unverified | `238` (`198` EN + `40` HG) | **Isolated.** Scraped e-commerce ToS/copyright risk | **YES — Replace rather than deploy** |
| `ai4bharat/IndicSentiment` | https://huggingface.co/datasets/ai4bharat/IndicSentiment | **`LICENSE_UNVERIFIED`** *(confirmed online: no HF license tag)* | Unknown | Unknown | Unknown | Unverified | `47` (`47` HI) | **Isolated.** Lacks explicit license declaration in HF card | **YES — Request clarification from AI4Bharat or replace** |

## Verified Permissive Alternative Sources (Online Check, Not Yet Ingested)

| Source | URL | Verified License | Language / Domain | Suitability Note |
|---|---|---|---|---|
| `AmazonScience/massive` (`hi-IN`) | https://huggingface.co/datasets/AmazonScience/massive | `CC-BY-4.0` | Devanagari Hindi (`hi-IN`) parallel intent NLU | High-quality commercial-compatible Hindi intent corpus (voice-assistant domain; requires cross-walk mapping) |
| `HumynLabs/banking-customersupport-hinglish-audio` | https://huggingface.co/datasets/HumynLabs/banking-customersupport-hinglish-audio | `CC-BY-4.0` | Banking customer support Hinglish (audio/ASR transcripts) | Domain-matched Hinglish support candidate; requires transcript extraction & PII audit |
| `bitext/Bitext-customer-support-llm-chatbot-training-dataset` | https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset | `CDLA-Sharing-1.0` | English customer support intents | Sharing obligations apply — review with counsel before commercial bundling |
| Official CFPB Consumer Complaint Database | https://www.consumerfinance.gov/data-research/consumer-complaints/ | US Public Domain (`17 U.S.C. § 105`) | English dated consumer complaints | Prefer direct official CFPB download over unlabeled third-party HF wrapper |

## Pretrained Model Licenses (Relevant to `GAP-02A` & Research Checkpoints)

- `zai-org/glm-4-9b-chat-hf` (`GAP-02A` surrogate judge only): **`glm-4-9b-license`** — required attribution: **`Built with glm-4`**.
- `google/muril-base-cased`, `l3cube-pune/hing-roberta`, `FacebookAI/xlm-roberta-base`, `ai4bharat/IndicBERTv2-MLM-only`, `Qwen/Qwen2.5-7B-Instruct`: Verify individual HuggingFace model card licenses before any commercial redistribution.
