# Dataset License Register

**Audit Date (UTC):** `2026-12-27` *(reconciled with live `2026-12-26` HF verification in [`evidence/data_quality/commercial_rights_ledger.json`](../../evidence/data_quality/commercial_rights_ledger.json))*  
**Status:** Machine-enforced for `data/v5_commercial_subset/` via [`scripts/data/audit_dataset_licensing.py`](../../scripts/data/audit_dataset_licensing.py) and [`src/data/commercial_guard.py`](../../src/data/commercial_guard.py)

| Source Name | URL | License Identifier | Attribution | Share-Alike | Non-Commercial | Redistribution | Affected V5 Rows | Downstream Impact | Legal Review Needed? |
|---|---|---|---|---|---|---|---|---|---|
| `PolyAI/banking77` | https://huggingface.co/datasets/PolyAI/banking77 | `CC-BY-4.0` *(verified online)* | **Yes** | No | No | Permitted w/ attribution | `1,173` | Full V5 & Commercial Subset | Low (standard attribution) |
| `hpe-ai/customer-complaints` (US CFPB) | https://huggingface.co/datasets/hpe-ai/customer-complaints | `Apache-2.0 (declared in HF README e5fec64e1f06) / US-Public-Domain (17 U.S.C. § 105)` *(verified live `2026-12-26`)* | Retain notices | No | No | Verify wrapper terms | `683` | Full V5 & Commercial Subset | **Low–Medium** (prefer direct official CFPB download in future rebuilds) |
| NEXUS-SLM Curated Stress (`v5`) | https://github.com/ASstyles/NEXUS-SLM | `Apache-2.0` | Yes | No | No | Permitted | `323` | Full V5 & Commercial Subset | None (repo-authored; stress-only) |
| NEXUS-SLM Challenge Suite (`v5`) | https://github.com/ASstyles/NEXUS-SLM | `Apache-2.0` | Yes | No | No | Permitted | `204` | Full V5 & Commercial Subset | None (repo-authored; challenge-only) |
| `MohammadOthman/mo-customer-support-tweets-945k` | https://huggingface.co/datasets/MohammadOthman/mo-customer-support-tweets-945k | `CC-BY-NC-SA-4.0` *(verified online)* | **Yes** | **Yes** | **Yes** | **NC/SA restricted** | **`1,476`** (`1,319` EN + `157` Indic) | **Research-only.** Affects all trained V5 models (`hing_roberta_cls`, `muril_cls`, V1–V3) | **YES — Commercial use prohibited without separate license** |
| `ml-hub/flipkart-reviews` | https://huggingface.co/datasets/ml-hub/flipkart-reviews | **`LICENSE_UNVERIFIED`** *(confirmed online: no HF license tag)* | Unknown | Unknown | Unknown | Unverified | `238` (`198` EN + `40` HG) | **Isolated.** Scraped e-commerce ToS/copyright risk | **YES — Replace rather than deploy** |
| `ai4bharat/IndicSentiment` | https://huggingface.co/datasets/ai4bharat/IndicSentiment | **`LICENSE_UNVERIFIED`** *(confirmed online: no HF license tag)* | Unknown | Unknown | Unknown | Unverified | `47` (`47` HI) | **Isolated.** Lacks explicit license declaration in HF card | **YES — Request clarification from AI4Bharat or replace** |

## Evaluated & Rejected / Deferred Alternative Sources (`2026-12-26` Live Check)

See [`evidence/data_quality/multilingual_candidate_sources.json`](../../evidence/data_quality/multilingual_candidate_sources.json) for full publisher, URL, PII risk, consent, and decision metadata:
- `AmazonScience/massive` (`hi-IN`, `CC-BY-4.0`) — **Rejected** for primary training (voice-assistant domain mismatch).
- `HumynLabs/banking-customersupport-hinglish-audio` (`CC-BY-4.0`) — **Rejected** (~20 repeated ASR-transcribed rows; insufficient volume/quality).
- `Sachin-099/hinglish-support-intents-india` (`CC-BY-4.0`), `Hari5115/hinglish-retail-intent-dataset` (`MIT`), `Ghanashyaam/CallAgentAI-Hinglish-Customer-Service` (`MIT`) — **Rejected as real public data** (explicitly synthetic).
- `ashish-soni08/hinglish-banking-safety-eval` (`CC-BY-4.0`) — **Safety-eval only** (270 hand-written prompts; NOT intent training data).
- Official CFPB Consumer Complaint Database (`https://www.consumerfinance.gov/data-research/consumer-complaints/`, US Public Domain `17 U.S.C. § 105`) — preferred direct English source for future rebuilds.

## Pretrained Model Licenses (Relevant to `GAP-02A` & Research Checkpoints)

- `zai-org/glm-4-9b-chat-hf` (`GAP-02A` surrogate judge only): **`glm-4-9b-license`** — required attribution: **`Built with glm-4`**.
- `google/muril-base-cased`, `l3cube-pune/hing-roberta`, `FacebookAI/xlm-roberta-base`, `ai4bharat/IndicBERTv2-MLM-only`, `Qwen/Qwen2.5-7B-Instruct`: Verify individual HuggingFace model card licenses before any commercial redistribution.
