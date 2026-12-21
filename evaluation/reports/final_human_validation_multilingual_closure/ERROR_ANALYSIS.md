# Multilingual G2 Error Analysis (`v5_multilingual_test`, `N=190`)

## 1. Root Causes of Multilingual Error

1. **Severe Training Scarcity:** `ml_train` has `277` rows (`14.57%` of `1,901` combined training tickets) vs `1,624` English-only `nat_train` rows. Tail categories in `ml_train` have only `7–18` examples (`account_access=7`, `order_cancel=9`, `order_tracking=11`, `fraud_report=11`, `password_reset=11`, `account_closure=13`, `refund_request=16`, `payment_failure=18`).
2. **Real-Public vs Curated-Stress Gap:** On `v5_multilingual_test`, `real_public_only` (`n=73`) lags `curated_stress` (`n=117`) by `~9–10` F1 points (`0.6461` vs `0.7517` in baseline) due to noisy colloquial Indian customer tweets (`real_public_support_tweets_indic`, `real_public_ai4bharat_indicsentiment_hi`).
3. **Lexical Overlap & Semantic Ambiguity:** Hinglish/Hindi tickets frequently mix payment/refund/cancellation vocabulary (*"paise kat gaye refund kab aayega"*, *"order cancel krke wapas paisa chahiye"*), driving persistent confusion between `refund_request`, `payment_failure`, `order_cancel`, and `billing`, as well as `account_access` vs `password_reset` (OTP/login).
4. **No Truncation Loss:** Maximum ticket length in `ml_train`/`ml_val`/`ml_test` is `60` words (`313` chars), fully covered by `max_len=160`.

## 2. Per-Class 5-Seed Mean F1 Across All Candidates

| Category | `ml_train` | `ml_test` | Baseline F1 | V1 `arm4` F1 | V2 `v2_arm4` F1 | V3 `v3_arm3` F1 |
|---|---:|---:|---:|---:|---:|---:|
| `payment_failure` | 18 | 10 | 0.6665 | 0.6059 | 0.5839 | 0.6332 |
| `refund_request` | 16 | 7 | 0.4780 | 0.4603 | 0.4447 | 0.4503 |
| `account_access` | 7 | 13 | 0.6200 | 0.6865 | 0.6848 | 0.7213 |
| `password_reset` | 11 | 10 | 0.8415 | 0.8195 | 0.8025 | 0.8117 |
| `order_cancel` | 9 | 9 | 0.5926 | 0.7010 | 0.6469 | 0.6677 |
| `order_tracking` | 11 | 7 | 0.6469 | 0.6769 | 0.6630 | 0.7140 |
| `subscription` | 22 | 14 | 0.7707 | 0.8712 | 0.7869 | 0.8740 |
| `billing` | 19 | 21 | 0.7652 | 0.8217 | 0.7959 | 0.8073 |
| `technical_issue` | 45 | 28 | 0.7873 | 0.8628 | 0.8437 | 0.8670 |
| `fraud_report` | 11 | 9 | 0.7785 | 0.9070 | 0.8618 | 0.8205 |
| `delivery_issue` | 23 | 10 | 0.7381 | 0.8040 | 0.8031 | 0.7358 |
| `account_closure` | 13 | 8 | 0.8611 | 0.9216 | 0.8681 | 0.9100 |
| `product_complaint` | 37 | 30 | 0.8755 | 0.9084 | 0.8869 | 0.8932 |
| `general_query` | 35 | 14 | 0.8636 | 0.8786 | 0.8026 | 0.8360 |

## 3. Top Confusions in V1 `arm4_ml5x_full_ft_ep8` (Summed Over 5 Seeds)

| Confusion (`True -> Predicted`) | 5-Seed Count |
|---|---:|
| `account_access -> password_reset` | 15 |
| `refund_request -> payment_failure` | 11 |
| `billing -> technical_issue` | 10 |
| `account_access -> payment_failure` | 8 |
| `subscription -> technical_issue` | 7 |
| `order_cancel -> refund_request` | 6 |
| `payment_failure -> refund_request` | 6 |
| `fraud_report -> account_access` | 5 |
| `password_reset -> general_query` | 5 |
| `order_cancel -> order_tracking` | 5 |
| `billing -> product_complaint` | 5 |
| `order_tracking -> general_query` | 5 |
