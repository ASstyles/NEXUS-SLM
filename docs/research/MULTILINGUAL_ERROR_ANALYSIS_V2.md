# Multilingual Forensic Error Analysis V2 (`Dataset V5`)

**Generated (UTC):** `2026-12-27T09:20:08.053834+00:00`  
**Locked V5 Checksums Match (`11/11`):** `True`  
**Organization Overlap (`nat_train` ∩ `unseen_org`):** `0`  
**Future-Time Window:** `2023-07-01T00:00:00Z` to `2023-10-28T00:00:00Z`  
**Exposure Disclosure:** **`EXPOSED_TO_MULTI_STUDY_REPORTING`** — Frozen data/v5/multilingual/test.jsonl (N=190) has verified SHA-256 integrity and was NOT used for checkpoint selection in V1-V3 (val-only early stopping), but aggregate error reports and class confusion matrices have been inspected across V1-V3 research iterations. Therefore it must be labeled BENCHMARK_REPORTED_NOT_BLIND, not a freshly blind test. True blind confirmation requires an independent external cohort (GAP-02 / V6).

## 1. Per-Split Composition & Provenance Separation

| Split | Rows | Languages | Script Types | Imbalance Ratio (max/min) | Code-Switched | Short (≤5w) |
|---|---:|---|---|---:|---:|---:|
| `natural_train` | `1624` | `{'english': 1624}` | `{'latin': 1624}` | `7.78` | `0` | `43` |
| `natural_test` | `750` | `{'english': 750}` | `{'latin': 750}` | `3.17` | `0` | `40` |
| `ml_train` | `277` | `{'hinglish': 118, 'hindi': 132, 'english': 27}` | `{'romanized_hinglish': 118, 'devanagari': 65, 'mixed_script': 67, 'latin': 27}` | `6.43` | `68` | `1` |
| `ml_val` | `64` | `{'hindi': 30, 'hinglish': 31, 'english': 3}` | `{'mixed_script': 12, 'romanized_hinglish': 31, 'devanagari': 18, 'latin': 3}` | `11.0` | `12` | `0` |
| `ml_cal` | `46` | `{'hinglish': 21, 'hindi': 13, 'english': 12}` | `{'romanized_hinglish': 21, 'devanagari': 6, 'mixed_script': 7, 'latin': 12}` | `10.0` | `7` | `1` |
| `ml_test` | `190` | `{'hinglish': 77, 'english': 20, 'hindi': 93}` | `{'romanized_hinglish': 77, 'latin': 20, 'devanagari': 53, 'mixed_script': 40}` | `4.29` | `40` | `2` |
| `challenge` | `204` | `{'english': 75, 'hinglish': 62, 'hindi': 67}` | `{'latin': 75, 'romanized_hinglish': 62, 'devanagari': 41, 'mixed_script': 26}` | `43.0` | `25` | `0` |

### `ml_train` (`N=277`) vs `ml_test` (`N=190`) Exact Provenance
- **`ml_train`:** `{'real_public_flipkart_hinglish': 24, 'real_public_support_tweets_indic': 80, 'curated_multilingual_stress_v5': 145, 'real_public_ai4bharat_indicsentiment_hi': 23, 'real_public_polyai_banking77': 5}`
- **`ml_test`:** `{'real_public_support_tweets_indic': 42, 'curated_multilingual_stress_v5': 117, 'real_public_flipkart_hinglish': 8, 'real_public_ai4bharat_indicsentiment_hi': 21, 'real_public_polyai_banking77': 2}`
- **`ml_train` category counts (min=`7`, max=`45`):** `{'account_access': 7, 'account_closure': 13, 'billing': 19, 'delivery_issue': 23, 'fraud_report': 11, 'general_query': 35, 'order_cancel': 9, 'order_tracking': 11, 'password_reset': 11, 'payment_failure': 18, 'product_complaint': 37, 'refund_request': 16, 'subscription': 22, 'technical_issue': 45}`

## 2. Script Normalization & Transliteration Variation

| Split | `nfkc_diff` | `nfc_diff` | `has_cf` | `has_nukta` | `has_zwj_zwnj` | `has_deva_digits` | `elongated` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `natural_train` | 5 | 0 | 3 | 0 | 3 | 0 | 160 |
| `natural_test` | 0 | 0 | 5 | 0 | 5 | 0 | 68 |
| `ml_train` | 7 | 7 | 1 | 22 | 0 | 1 | 16 |
| `ml_val` | 1 | 1 | 0 | 2 | 0 | 1 | 6 |
| `ml_cal` | 0 | 0 | 0 | 3 | 0 | 0 | 1 |
| `ml_test` | 7 | 7 | 0 | 10 | 0 | 0 | 11 |
| `challenge` | 0 | 0 | 0 | 3 | 0 | 0 | 18 |

### Transliteration Variant Counts (`ml_train` vs `ml_test`)

- `ml_test:account_word`: `{'account': 6, 'khata': 1}`
- `ml_test:deduct`: `{'kat': 3, 'kata': 1}`
- `ml_test:do_verb`: `{'krdo': 7, 'kr': 7, 'karna': 2, 'kar': 1, 'krna': 1, 'karo': 1, 'kro': 1}`
- `ml_test:money`: `{'paise': 3, 'inr': 1, 'rupay': 1, 'paisa': 1, 'rs': 1}`
- `ml_test:my`: `{'mera': 8, 'mere': 4}`
- `ml_test:negation`: `{'nhi': 14, 'nahi': 5}`
- `ml_test:not_working`: `{'chl': 1, 'kaam': 1, 'work': 1}`
- `ml_test:order_word`: `{'order': 5}`
- `ml_test:password_word`: `{'password': 4}`
- `ml_test:please`: `{'please': 4, 'pls': 1, 'plz': 1}`
- `ml_test:refund_word`: `{'refund': 4, 'wapas': 1}`
- `ml_test:when`: `{'when': 2, 'kab': 1}`
- `ml_train:account_word`: `{'account': 14}`
- `ml_train:deduct`: `{'cut': 1, 'kata': 1, 'deduct': 1}`
- `ml_train:do_verb`: `{'kar': 5, 'kr': 3, 'karo': 3, 'krna': 3, 'kro': 3, 'krdo': 3}`
- `ml_train:money`: `{'rs': 5, 'paise': 2, 'paisa': 1}`
- `ml_train:my`: `{'mera': 10, 'mere': 3}`
- `ml_train:negation`: `{'nahi': 13, 'nhi': 11}`
- `ml_train:not_working`: `{'work': 3, 'chal': 1}`
- `ml_train:order_word`: `{'order': 6}`
- `ml_train:password_word`: `{'password': 3, 'pwd': 1}`
- `ml_train:please`: `{'please': 9, 'plz': 6}`
- `ml_train:refund_word`: `{'refund': 6, 'refnd': 1}`
- `ml_train:when`: `{'when': 4, 'kab': 2}`

## 3. Tokenizer Fertility, `[UNK]` Rate & Truncation Audit (`ml_test`)

| Backbone | `english:latin` fert / unk | `hindi:devanagari` fert / unk | `hindi:mixed_script` fert / unk | `hinglish:romanized_hinglish` fert / unk | Max Len / Trunc@128 |
|---|---|---|---|---|---|
| `hing_roberta` | 1.529 / 0.0 | 1.417 / 0.0 | 1.299 / 0.0 | 1.382 / 0.0 | `87` / `0` |
| `muril` | 1.369 / 0.0 | 1.191 / 0.0 | 1.18 / 0.0 | 1.32 / 0.0 | `79` / `0` |
| `indicbert_v2` | 1.314 / 0.0 | 1.159 / 0.0 | 1.124 / 0.0 | 1.368 / 0.0 | `82` / `0` |
| `xlmr` | 1.529 / 0.0 | 1.417 / 0.0 | 1.299 / 0.0 | 1.382 / 0.0 | `87` / `0` |

## 4. Duplicate, Near-Duplicate & Contamination Audit

- **`ml_train` intra-split char-ngram `>= 0.85`:** `0` | `>= 0.70`: `1`
- **Normalized train label conflicts:** `0`

| Split vs Combined Train | `N` | Exact/Norm Collisions | Char-ngram `>=0.85` | Char-ngram `>=0.70` | Max Sim |
|---|---:|---:|---:|---:|---:|
| `nat_val` | `290` | `0` | `7` | `36` | `0.9438` |
| `nat_cal` | `232` | `0` | `3` | `16` | `0.9036` |
| `nat_test` | `750` | `0` | `18` | `107` | `0.9634` |
| `nat_unseen_org` | `270` | `0` | `2` | `9` | `0.9062` |
| `nat_future_time` | `197` | `0` | `3` | `12` | `0.9867` |
| `ml_val` | `64` | `0` | `0` | `1` | `0.8211` |
| `ml_cal` | `46` | `0` | `1` | `2` | `1.0` |
| `ml_test` | `190` | `0` | `0` | `2` | `0.8256` |

## 5. Baseline `hing_roberta_cls` 5-Seed Error Slice Analysis (`ml_test`)

### Per-Language & Per-Script Macro-F1
| Slice | Mean ± Std (5 seeds) |
|---|---:|
| Language: `english` | `0.7285 ± 0.0910` |
| Language: `hindi` | `0.7370 ± 0.0435` |
| Language: `hinglish` | `0.6932 ± 0.0160` |
| Script: `devanagari` | `0.6856 ± 0.0127` |
| Script: `latin` | `0.7285 ± 0.0910` |
| Script: `mixed_script` | `0.7908 ± 0.0685` |
| Script: `romanized_hinglish` | `0.6932 ± 0.0160` |
| Provenance: `curated_stress` | `0.7517 ± 0.0211` |
| Provenance: `real_public` | `0.6462 ± 0.0253` |
| Source: `curated_multilingual_stress_v5` | `0.7517 ± 0.0211` |
| Source: `real_public_ai4bharat_indicsentiment_hi` | `0.9282 ± 0.0206` |
| Source: `real_public_flipkart_hinglish` | `0.8933 ± 0.2133` |
| Source: `real_public_polyai_banking77` | `1.0000 ± 0.0000` |
| Source: `real_public_support_tweets_indic` | `0.5168 ± 0.0599` |

### Accuracy by Ticket Length
- `long_gt_15w`: `0.7423 ± 0.0128`
- `medium_6_15w`: `0.7929 ± 0.0233`
- `short_le_5w`: `0.9000 ± 0.2000`

### Persistent Hard Errors (`>= 4/5` seeds wrong): `33` items
- Top confusions (5-seed sum): `[('account_access->password_reset', 11), ('subscription->technical_issue', 11), ('billing->technical_issue', 10), ('refund_request->payment_failure', 9), ('product_complaint->technical_issue', 8), ('account_access->payment_failure', 8), ('billing->product_complaint', 7), ('account_access->subscription', 7), ('refund_request->order_cancel', 7), ('technical_issue->billing', 7)]`

| ID | Wrong/5 | True Category | Lang / Script | Provenance | Words |
|---|---:|---|---|---|---:|
| `v5_ml_twcs_466322` | `5` | `delivery_issue` | `hinglish/romanized_hinglish` | `real_public_support_tweets_indic` | `20` |
| `v5_ml_cur_0142` | `5` | `fraud_report` | `hindi/devanagari` | `curated_multilingual_stress_v5` | `19` |
| `v5_ml_cur_0071` | `5` | `password_reset` | `hindi/devanagari` | `curated_multilingual_stress_v5` | `14` |
| `v5_ml_cur_0079` | `5` | `order_cancel` | `hinglish/romanized_hinglish` | `curated_multilingual_stress_v5` | `15` |
| `v5_ml_indicsent_0899` | `5` | `product_complaint` | `hindi/devanagari` | `real_public_ai4bharat_indicsentiment_hi` | `37` |
| `v5_ml_twcs_058000` | `5` | `payment_failure` | `hinglish/romanized_hinglish` | `real_public_support_tweets_indic` | `14` |
| `v5_ml_twcs_594901` | `5` | `subscription` | `hindi/mixed_script` | `real_public_support_tweets_indic` | `19` |
| `v5_ml_twcs_020680` | `5` | `billing` | `hindi/mixed_script` | `real_public_support_tweets_indic` | `40` |
| `v5_ml_indicsent_0232` | `5` | `product_complaint` | `hindi/devanagari` | `real_public_ai4bharat_indicsentiment_hi` | `22` |
| `v5_ml_cur_0043` | `5` | `billing` | `hindi/devanagari` | `curated_multilingual_stress_v5` | `16` |
| `v5_ml_twcs_871806` | `5` | `technical_issue` | `hinglish/romanized_hinglish` | `real_public_support_tweets_indic` | `20` |
| `v5_ml_twcs_331163` | `5` | `billing` | `hinglish/romanized_hinglish` | `real_public_support_tweets_indic` | `24` |

## 6. Evidence-Linked Candidate Interventions

1. **Cross-Backbone Diversity & Ensemble (MuRIL + HingRoBERTa + IndicBERTv2 + XLM-R):** Each backbone exhibits different tokenization fertility and inductive bias on Devanagari vs Romanized Hinglish; test whether calibrated probability averaging outperforms any single backbone (`encoder_only` keeps CPU latency competitive / async tier noted).
2. **Unicode / Transliteration Normalization Ablation:** Measure directly whether canonical NFKC + zero-width stripping + elongation collapsing + safe Hinglish spelling folding helps lightweight/classical and neural models — without damaging Devanagari matras or homoglyph safety detection.
3. **Mild Class Balancing & Source-Aware Multilingual Upsampling:** `ml_train` tail classes have only `7–11` examples vs `45` for `technical_issue` (`6.4×` imbalance) and `1,624` English rows (`5.9×` language imbalance).
4. **Post-`cal` Per-Language Temperature Scaling & Selective Abstention:** Measure ECE, AURC, and selective risk-coverage curves per language (`english`, `hindi`, `hinglish`).
5. **Honest Ceiling Assessment:** With `ml_train = 277` rows and `ml_test` containing `73` real public rows (including noisy `support_tweets_indic`, `IndicSentiment`, and `flipkart_hinglish`), algorithmic gains without new authentic Hindi/Hinglish customer-support data face a severe sample-size ceiling.

---

## 7. Deep Hinglish Forensic Audit Addendum (`2026-12-27`, `ml_test` `N=77`)

> **Integrity Notice:** Per-item inspection below documents root causes *without* altering or removing any frozen V5 test row. `v5_multilingual_test` remains strictly labeled **`BENCHMARK_REPORTED_NOT_BLIND`**.

- **5-Seed Hinglish Accuracy Breakdown (`hing_roberta_cls` vs `muril_cls`):**
  - `hing_roberta_cls`: `280/385 (0.7273)` — `curated_multilingual_stress_v5`: `176/235 (0.749)`, `real_public_flipkart_hinglish`: `39/40 (0.975)`, `real_public_support_tweets_indic`: `65/110 (0.591)`
  - `muril_cls`: `260/385 (0.6753)` — `curated`: `158/235 (0.672)`, `flipkart`: `37/40 (0.925)`, `twcs_indic`: `65/110 (0.591)`
  - `dual_stream_gated_muril`: `257/385 (0.6675)` — `twcs_indic`: `70/110 (0.636)` *(slightly stronger on noisy real-public Hinglish tweets despite lower overall score)*
  - `dual_stream_concat_muril`: `264/385 (0.6857)` — `curated`: `161/235 (0.685)`, `twcs_indic`: `68/110 (0.618)`
- **Critical Zero-Shot Class Gap inside Hinglish `ml_train` (`N=118`):**
  - **`account_access`: `train=0`, `test=5`** *(causes the #1 Hinglish confusion pair `account_access -> password_reset`: `16/100+` errors across 10 runs!)*
  - Sparse tail: `order_cancel` (`train=2`, `test=5`), `fraud_report` (`train=3`, `test=3`), `order_tracking` (`train=3`, `test=4`), `account_closure` (`train=4`, `test=3`), `password_reset` (`train=5`, `test=3`) vs `general_query` (`26`) and `technical_issue` (`22`) — **`13×` imbalance inside Hinglish** (plus `0` training examples for `account_access`).
- **Four Verified Failure Modes:**
  1. **Language Mis-Tagging & Upstream Label Noise in `real_public_support_tweets_indic`:** Multiple `10/10`-wrong rows tagged `hinglish` are actually pure English tweets (`v5_ml_twcs_061601`, `v5_ml_twcs_179749`, `v5_ml_twcs_331163`, `v5_ml_twcs_746308`), a resolved positive thank-you tweet (`v5_ml_twcs_202196` tagged `billing`), or payment-topic text tagged `delivery_issue` (`v5_ml_twcs_466322` — predicted `payment_failure` `10/10` times).
  2. **Aggressive SMS/Consonant-Skeleton Spelling Variation:** Unseen vowel-dropped tokens and 1-letter postpositions (`s`=se, `m`=mein, `p`=par, `h`=hai, `k`=ke, `b`=bhi, `br br`=baar baar, `chk`, `glti`, `cncl`, `dl`, `bta`, `prblm`, `tk`).
  3. **Multi-Intent Boundary Overlap:** Tickets combining `order_cancel + refund_request` (`v5_ml_cur_0025`, `v5_ml_cur_0217`) or wrong-item delivery vs product defect (`v5_ml_cur_0154`).
  4. **Top Hinglish Confusion Pairs (10 runs, HingRoBERTa + MuRIL):** `account_access→password_reset (16)`, `refund_request→payment_failure (16)`, `delivery_issue→payment_failure (11)`, `refund_request→order_cancel (10)`, `subscription→technical_issue (10)`, `order_tracking→delivery_issue (9)`.
- **Why V6 Protocol Is Required:** True neural promotion requires genuine double-annotated Hindi/Hinglish customer-support data filling the `account_access`/tail-class gap and fixing upstream mis-tagged language labels in a brand-new blind holdout ([`INDEPENDENT_EVALUATION_PROTOCOL_V6.md`](INDEPENDENT_EVALUATION_PROTOCOL_V6.md)).
