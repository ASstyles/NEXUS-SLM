# Dataset License Register

**Audit Date (UTC):** `2026-12-22`  
**Status:** Machine-enforced for `data/v5_commercial_subset/` via [`scripts/data/audit_dataset_licensing.py`](../../scripts/data/audit_dataset_licensing.py)

| Source Name | URL | License Identifier | Attribution | Share-Alike | Non-Commercial | Redistribution | Affected V5 Rows | Downstream Impact | Legal Review Needed? |
|---|---|---|---|---|---|---|---|---|---|
| `PolyAI/banking77` | https://huggingface.co/datasets/PolyAI/banking77 | `CC-BY-4.0` | **Yes** | No | No | Permitted w/ attribution | `1,173` | Full V5 & Commercial Subset | Low (standard attribution) |
| `hpe-ai/customer-complaints` (US CFPB) | https://huggingface.co/datasets/hpe-ai/customer-complaints | `Apache-2.0 / US-Public-Domain` | Retain notices | No | No | Permitted | `683` | Full V5 & Commercial Subset | Low (verify upstream wrapper terms) |
| NEXUS-SLM Curated Stress (`v5`) | https://github.com/ASstyles/NEXUS-SLM | `Apache-2.0` | Yes | No | No | Permitted | `323` | Full V5 & Commercial Subset | None (repo-authored; stress-only) |
| NEXUS-SLM Challenge Suite (`v5`) | https://github.com/ASstyles/NEXUS-SLM | `Apache-2.0` | Yes | No | No | Permitted | `204` | Full V5 & Commercial Subset | None (repo-authored; challenge-only) |
| `MohammadOthman/mo-customer-support-tweets-945k` | https://huggingface.co/datasets/MohammadOthman/mo-customer-support-tweets-945k | `CC-BY-NC-SA-4.0` | **Yes** | **Yes** | **Yes** | **NC/SA restricted** | **`1,476`** (`1,319` EN + `157` Indic) | **Research-only.** Affects all trained V5 models (`hing_roberta_cls`, `muril_cls`, V1–V3) | **YES — Commercial use prohibited without separate license** |
| `ml-hub/flipkart-reviews` | https://huggingface.co/datasets/ml-hub/flipkart-reviews | **`LICENSE_UNVERIFIED`** | Unknown | Unknown | Unknown | Unverified | `238` (`198` EN + `40` HG) | **Isolated.** Do not deploy commercially | **YES — Confirm upstream license or replace** |
| `ai4bharat/IndicSentiment` | https://huggingface.co/datasets/ai4bharat/IndicSentiment | **`LICENSE_UNVERIFIED`** | Unknown | Unknown | Unknown | Unverified | `47` (`47` HI) | **Isolated.** License card not archived offline | **YES — Verify upstream HuggingFace license card** |

## Pretrained Model Licenses (Relevant to `GAP-02A` & Research Checkpoints)

- `zai-org/glm-4-9b-chat-hf` (`GAP-02A` surrogate judge only): **`glm-4-9b-license`** — required attribution: **`Built with glm-4`**.
- `google/muril-base-cased`, `l3cube-pune/hing-roberta`, `FacebookAI/xlm-roberta-base`, `ai4bharat/IndicBERTv2-MLM-only`, `Qwen/Qwen2.5-7B-Instruct`: Verify individual HuggingFace model card licenses before any commercial redistribution.
