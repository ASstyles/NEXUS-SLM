# Dataset Lineage Report
**Generated (UTC):** `2026-12-26T14:17:51.745069+00:00`  
**Execution Environment:** `LOCAL_WORKSTATION` (is_kaggle=False)  
**Commit SHA:** `07406a2de3d7341a9ce9e0ee600526abce3c91ab`  
**Branch:** `feat/nexus-slm-ultimate-closure`

```json
{
  "lineage": {
    "schema_version": "data_lineage_summary_v1",
    "generated_at_utc": "2026-12-26T14:10:33.389266+00:00",
    "source_artifact": "C:\\Users\\avira\\Desktop\\NEXUS-SLM\\evidence\\data_governance\\v5_complete_lineage_audit.json",
    "commercial_readiness_verdict": "RESEARCH_ONLY",
    "verdict_reasons": [
      "Full data/v5/ contains 1,476 CC-BY-NC-SA-4.0 rows (35.62%) and 285 LICENSE_UNVERIFIED rows (6.88%).",
      "data/v5_commercial_subset/ contains 0 real public Hindi/Hinglish rows (all HI/HG rows in commercial subset are repo-authored Apache-2.0 curated stress/challenge rows).",
      "hpe-ai/customer-complaints HF wrapper lacks an explicit license metadata tag; underlying US CFPB narratives are public domain (17 U.S.C. \u00a7 105 / CC0 1.0) and should be pulled directly from consumerfinance.gov in future commercial rebuilds.",
      "All trained V5 baseline and closure models used full data/v5/ including CC-BY-NC-SA-4.0 training data."
    ],
    "isolation_check_passed": true,
    "commercial_rows_verified": 2383,
    "nc_sa_leak_count": 0,
    "license_unverified_leak_count": 0,
    "mutated_vs_frozen_v5_count": 0,
    "real_public_hi_hg_in_commercial": 0,
    "data_v5_total_rows": 4144,
    "provenance_count": 9
  },
  "dataset_audit": {
    "schema_version": "dataset_audit_v1",
    "generated_at_utc": "2026-12-26T14:10:33.208720+00:00",
    "data_v5": {
      "base_dir": "C:\\Users\\avira\\Desktop\\NEXUS-SLM\\data\\v5",
      "total_rows": 4144,
      "split_count": 11,
      "sha_mismatches": [],
      "languages": {
        "english": 3500,
        "hindi": 335,
        "hinglish": 309
      },
      "unicode_scripts": {
        "devanagari_only": 183,
        "latin_only": 3809,
        "mixed_devanagari_latin": 152
      },
      "categories": {
        "account_access": 305,
        "account_closure": 229,
        "billing": 743,
        "delivery_issue": 230,
        "fraud_report": 416,
        "general_query": 291,
        "order_cancel": 204,
        "order_tracking": 212,
        "password_reset": 222,
        "payment_failure": 195,
        "product_complaint": 376,
        "refund_request": 183,
        "subscription": 225,
        "technical_issue": 313
      },
      "priorities": {
        "critical": 455,
        "high": 1364,
        "low": 524,
        "medium": 1801
      },
      "provenances": {
        "curated_enriched_challenge_v5": 204,
        "curated_multilingual_stress_v5": 323,
        "real_public_ai4bharat_indicsentiment_hi": 47,
        "real_public_cfpb_complaints": 683,
        "real_public_flipkart_complaints": 198,
        "real_public_flipkart_hinglish": 40,
        "real_public_polyai_banking77": 1173,
        "real_public_support_tweets": 1319,
        "real_public_support_tweets_indic": 157
      },
      "splits": {
        "challenge/enriched_safety_challenge_v5": {
          "rows": 204,
          "sha256_canonical_lf": "6176b89b584772d184463e81f02104ca7ccea96558c7fb33765281ffd863fe5d",
          "manifest_sha256_match": true,
          "languages": {
            "english": 75,
            "hindi": 67,
            "hinglish": 62
          },
          "categories": {
            "account_access": 32,
            "account_closure": 15,
            "billing": 26,
            "delivery_issue": 7,
            "fraud_report": 38,
            "general_query": 43,
            "order_cancel": 1,
            "order_tracking": 1,
            "password_reset": 2,
            "payment_failure": 14,
            "product_complaint": 21,
            "refund_request": 2,
            "subscription": 1,
            "technical_issue": 1
          }
        },
        "multilingual/cal": {
          "rows": 46,
          "sha256_canonical_lf": "3df5bfc787e7418a21367baf37d752e96d367947b6c310eb03f6a11b791975f7",
          "manifest_sha256_match": true,
          "languages": {
            "english": 12,
            "hindi": 13,
            "hinglish": 21
          },
          "categories": {
            "account_access": 1,
            "account_closure": 5,
            "billing": 2,
            "delivery_issue": 2,
            "fraud_report": 1,
            "general_query": 2,
            "order_cancel": 3,
            "order_tracking": 2,
            "password_reset": 2,
            "payment_failure": 6,
            "product_complaint": 2,
            "refund_request": 4,
            "subscription": 4,
            "technical_issue": 10
          }
        },
        "multilingual/test": {
          "rows": 190,
          "sha256_canonical_lf": "a4bae4e8904570feb2fba1e2d4ca3dd4f6b61c445126703f42a1e296dea8b5b6",
          "manifest_sha256_match": true,
          "languages": {
            "english": 20,
            "hindi": 93,
            "hinglish": 77
          },
          "categories": {
            "account_access": 13,
            "account_closure": 8,
            "billing": 21,
            "delivery_issue": 10,
            "fraud_report": 9,
            "general_query": 14,
            "order_cancel": 9,
            "order_tracking": 7,
            "password_reset": 10,
            "payment_failure": 10,
            "product_complaint": 30,
            "refund_request": 7,
            "subscription": 14,
            "technical_issue": 28
          }
        },
        "multilingual/train": {
          "rows": 277,
          "sha256_canonical_lf": "1505e55865b7a3221d56bbdce0aaa44bd232b7eafb99cce5ce5fd878a9ad0438",
          "manifest_sha256_match": true,
          "languages": {
            "english": 27,
            "hindi": 132,
            "hinglish": 118
          },
          "categories": {
            "account_access": 7,
            "account_closure": 13,
            "billing": 19,
            "delivery_issue": 23,
            "fraud_report": 11,
            "general_query": 35,
            "order_cancel": 9,
            "order_tracking": 11,
            "password_reset": 11,
            "payment_failure": 18,
          
```