# Commercial Data Readiness
**Generated (UTC):** `2026-12-26T14:17:51.745069+00:00`  
**Execution Environment:** `LOCAL_WORKSTATION` (is_kaggle=False)  
**Commit SHA:** `07406a2de3d7341a9ce9e0ee600526abce3c91ab`  
**Branch:** `feat/nexus-slm-ultimate-closure`

```json
{
  "schema_version": "commercial_rights_ledger_v1",
  "generated_at_utc": "2026-12-26T14:10:33.498876+00:00",
  "overall_commercial_status": "RESEARCH_ONLY",
  "legal_review_completed": false,
  "totals": {
    "original_v5_total": 4144,
    "commercial_permitted_total": 2383,
    "excluded_non_commercial_sharealike": 1476,
    "excluded_license_unverified": 285,
    "real_public_permissive_only": 1856,
    "repo_apache_2_0_curated_only": 527
  },
  "real_public_hi_hg_in_commercial_subset": 0,
  "classification_buckets": {
    "research_only_nc_sa": [
      "real_public_support_tweets",
      "real_public_support_tweets_indic"
    ],
    "commercially_eligible_real_public": [
      "real_public_cfpb_complaints",
      "real_public_polyai_banking77"
    ],
    "license_unverified": [
      "real_public_ai4bharat_indicsentiment_hi",
      "real_public_flipkart_complaints",
      "real_public_flipkart_hinglish"
    ],
    "first_party_consented": [],
    "curated_or_synthetic_repo_apache_2_0": [
      "curated_enriched_challenge_v5",
      "curated_multilingual_stress_v5"
    ]
  },
  "sources": [
    {
      "provenance_key": "curated_enriched_challenge_v5",
      "source_name": "NEXUS-SLM repository-authored safety/adversarial challenge suite",
      "source_url": "https://github.com/ASstyles/NEXUS-SLM",
      "license_id": "Apache-2.0",
      "usage_class": "REPO_APACHE_2_0_CURATED",
      "commercial_use_permitted": true,
      "attribution_required": true,
      "share_alike_required": false,
      "non_commercial_restricted": false,
      "record_count_v5": 204,
      "is_real_public": false,
      "is_synthetic_or_curated": true,
      "legal_counsel_signoff": "PENDING_EXTERNAL_LEGAL_REVIEW",
      "notes": "Isolated safety/adversarial stress suite; exclude from natural accuracy metrics."
    },
    {
      "provenance_key": "curated_multilingual_stress_v5",
      "source_name": "NEXUS-SLM repository-authored multilingual stress suite",
      "source_url": "https://github.com/ASstyles/NEXUS-SLM",
      "license_id": "Apache-2.0",
      "usage_class": "REPO_APACHE_2_0_CURATED",
      "commercial_use_permitted": true,
      "attribution_required": true,
      "share_alike_required": false,
      "non_commercial_restricted": false,
      "record_count_v5": 323,
      "is_real_public": false,
      "is_synthetic_or_curated": true,
      "legal_counsel_signoff": "PENDING_EXTERNAL_LEGAL_REVIEW",
      "notes": "Curated cross-script stress rows (natural_distribution=false); NOT real customer traffic."
    },
    {
      "provenance_key": "real_public_ai4bharat_indicsentiment_hi",
      "source_name": "ai4bharat/IndicSentiment (hi.json)",
      "source_url": "https://huggingface.co/datasets/ai4bharat/IndicSentiment",
      "license_id": "LICENSE_UNVERIFIED",
      "usage_class": "LICENSE_UNVERIFIED",
      "commercial_use_permitted": false,
      "attribution_required": true,
      "share_alike_required": false,
      "non_commercial_restricted": false,
      "record_count_v5": 47,
      "is_real_public": true,
      "is_synthetic_or_curated": false,
      "legal_counsel_signoff": "PENDING_EXTERNAL_LEGAL_REVIEW",
      "notes": "Exact license card not archived offline in repository/local cache; isolated pending upstream verification."
    },
    {
      "provenance_key": "real_public_cfpb_complaints",
      "source_name": "hpe-ai/customer-complaints (US CFPB)",
      "source_url": "https://huggingface.co/datasets/hpe-ai/customer-complaints",
      "license_id": "Apache-2.0 / US-Public-Domain",
      "usage_class": "PERMISSIVE_COMMERCIAL",
      "commercial_use_permitted": true,
      "attribution_required": false,
      "share_alike_required": false,
      "non_commercial_restricted": false,
      "record_count_v5": 683,
      "is_real_public": true,
      "is_synthetic_or_curated": false,
      "legal_counsel_signoff": "PENDING_EXTERNAL_LEGAL_REVIEW",
      "notes": "US Consumer Financial Protection Bureau public complaints packaged via hpe-ai/customer-complaints."
    },
    {
      "provenance_key": "real_public_flipkart_complaints",
      "source_name": "ml-hub/flipkart-reviews",
      "source_url": "https://huggingface.co/datasets/ml-hub/flipkart-reviews",
      "license_id": "LICENSE_UNVERIFIED",
      "usage_class": "LICENSE_UNVERIFIED",
      "commercial_use_permitted": false,
      "attribution_required": true,
      "share_alike_required": false,
      "non_commercial_restricted": false,
      "record_count_v5": 198,
      "is_real_public": true,
      "is_synthetic_or_curated": false,
      "legal_counsel_signoff": "PENDING_EXTERNAL_LEGAL_REVIEW",
      "notes": "No explicit commercial license text verified in repository/local cache; isolated pending legal review."
    },
    {
      "provenance_key": "real_public_flipkart_hinglish",
      "source_name": "ml-hub/flipkart-reviews (Hinglish subset)",
      "source_url": "https://huggingface.co/datasets/ml-hub/flipkart-reviews",
      "license_id": "LICENSE_UNVERIFIED",
      "usage_class": "LICENSE_UNVERIFIED",
      "commercial_use_permitted": false,
      "attribution_required": true,
      "share_alike_required": false,
      "non_commercial_restricted": false,
      "record_count_v5": 40,
      "is_real_public": true,
      "is_synthetic_or_curated": false,
      "legal_counsel_signoff": "PENDING_EXTERNAL_LEGAL_REVIEW",
      "notes": "No explicit commercial license text verified in repository/local cache; isolated pending legal review."
    },
    {
      "provenance_key": "real_public_polyai_banking77",
      "source_name": "PolyAI/banking77",
      "source_url": "https://huggingface.co/datasets/PolyAI/banking77",
      "license_id": "CC-BY-4.0",
      "usage_class": "PERMISSIVE_COMMERCIAL",
      "commercial_use_permitted": true,
      "attribution_required": true,
      "share_alike_required": false,
      "non_commercial_restricted": false,
      "record_count_v5": 1173,
      "is_real_public": true,
      "is_synthetic_or
```