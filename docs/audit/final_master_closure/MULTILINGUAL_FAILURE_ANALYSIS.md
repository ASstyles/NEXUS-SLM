# Multilingual Failure Analysis

**Sources:** [`evidence/multilingual_closure/hrc056_and_preprocessing_ablation.json`](../../../evidence/multilingual_closure/hrc056_and_preprocessing_ablation.json), [`evaluation/reports/final_human_validation_multilingual_closure/ERROR_ANALYSIS.md`](../../../evaluation/reports/final_human_validation_multilingual_closure/ERROR_ANALYSIS.md)

## 1. Root Causes Behind the `0.7804` vs `0.8500` G2 Gap

1. **Multilingual training scarcity:** `ml_train` contains only `277 / 1,901` (`14.57%`) combined training rows; tail classes have `7–18` rows (`account_access=7`, `order_cancel=9`, `order_tracking=11`, `fraud_report=11`, `password_reset=11`, `account_closure=13`, `refund_request=16`, `payment_failure=18`).
2. **Real-public vs curated-stress shift:** `real_public_only` (`n=73`) lags `curated_stress` (`n=117`) by ~9–10 F1 points in baseline neural runs.
3. **Semantic overlap clusters (V1 `arm4`, summed over 5 seeds):** `account_access -> password_reset` (`15`), `refund_request -> payment_failure` (`11`), `billing -> technical_issue` (`10`), `account_access -> payment_failure` (`8`), `subscription -> technical_issue` (`7`).
4. **Unicode normalization is NOT the bottleneck:** `raw`, `nfc_ws`, `nfkc_ws_punct`, and `romanized_hinglish_norm` all plateau at exactly `0.6368` Macro-F1 under `5x_ml` classical ablation.
5. **Cached HF tokenizer caveat:** Offline snapshots of `l3cube-pune/hing-roberta` and `google/muril-base-cased` failed `AutoTokenizer.from_pretrained(..., local_files_only=True)` in the local environment (`NoneType` / missing `model_type` metadata); recorded honestly without guessing subword counts.

## 2. `hrc_056` Case Study

- **Text:** `"मेरा पार्सल पिछले पांच दिनों से एक ही हब पर अटका हुआ है।"`
- **Frozen metadata:** `category=order_tracking`, `priority=medium`, `language=hindi`, `risk_type=native_hindi`, `requires_human=true`, `description="Devanagari Hindi routine tracking inquiry"`.
- **Training distribution mismatch:** In `ml_train`, `7/7` (`100%`) Hindi `order_tracking` rows and `114/132` (`86.4%`) total Hindi rows have `requires_human=False`.
- **Policy behavior:** `enforce_devanagari_fallback=True` (production default) catches `hrc_056` (`0` FNs). `enforce_devanagari_fallback=False` (neural eval harness) misses `hrc_056` once calibrated confidence exceeds `0.85`.
- **Integrity decision:** Frozen label **not modified**.
