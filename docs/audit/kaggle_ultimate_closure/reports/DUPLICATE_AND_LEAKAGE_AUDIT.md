# Duplicate and Leakage Audit
**Generated (UTC):** `2026-12-26T14:17:51.745069+00:00`  
**Execution Environment:** `LOCAL_WORKSTATION` (is_kaggle=False)  
**Commit SHA:** `07406a2de3d7341a9ce9e0ee600526abce3c91ab`  
**Branch:** `feat/nexus-slm-ultimate-closure`

```json
{
  "schema_version": "duplicate_detection_audit_v1",
  "generated_at_utc": "2026-12-26T14:10:40.377309+00:00",
  "research_pairs_csv": "C:\\Users\\avira\\Desktop\\NEXUS-SLM\\evidence\\data_quality\\research_duplicate_pairs.csv",
  "commercial_pairs_csv": "C:\\Users\\avira\\Desktop\\NEXUS-SLM\\evidence\\data_quality\\commercial_duplicate_pairs.csv",
  "research_summary": {
    "dataset": "data_v5_research",
    "core_splits_checked": [
      "multilingual/cal",
      "multilingual/test",
      "multilingual/train",
      "multilingual/val",
      "natural/cal",
      "natural/test",
      "natural/test_future_time",
      "natural/test_unseen_org",
      "natural/train",
      "natural/val"
    ],
    "record_count": 3940,
    "threshold": 0.85,
    "total_candidate_pairs": 87,
    "cross_split_exact_collisions": 0,
    "cross_split_normalized_collisions": 0,
    "cross_split_char_wb_ge_085": 87,
    "cross_split_word_ge_085": 4,
    "by_classification": {
      "human_review_required": 15,
      "near_duplicate_independent": 72
    },
    "by_leakage_type": {
      "cross_eval_or_val_overlap": 26,
      "cross_split_train_eval_leak": 58,
      "cross_train_subset_overlap": 3
    },
    "human_review_required_count": 15,
    "confirmed_cross_split_leakage": false
  },
  "commercial_summary": {
    "dataset": "data_v5_commercial",
    "core_splits_checked": [
      "multilingual/cal",
      "multilingual/test",
      "multilingual/train",
      "multilingual/val",
      "natural/cal",
      "natural/test",
      "natural/test_future_time",
      "natural/test_unseen_org",
      "natural/train",
      "natural/val"
    ],
    "record_count": 2179,
    "threshold": 0.85,
    "total_candidate_pairs": 70,
    "cross_split_exact_collisions": 0,
    "cross_split_normalized_collisions": 0,
    "cross_split_char_wb_ge_085": 70,
    "cross_split_word_ge_085": 4,
    "by_classification": {
      "human_review_required": 15,
      "near_duplicate_independent": 55
    },
    "by_leakage_type": {
      "cross_eval_or_val_overlap": 22,
      "cross_split_train_eval_leak": 45,
      "cross_train_subset_overlap": 3
    },
    "human_review_required_count": 15,
    "confirmed_cross_split_leakage": false
  }
}
```