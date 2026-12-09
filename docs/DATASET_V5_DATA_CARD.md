# Dataset Card — NEXUS-SLM Dataset V5 (`data/v5/`)

## 1. Dataset Summary

Dataset V5 expands NEXUS-SLM evaluation from small V3 (`N=150`) and V4 (`N=144`) benchmarks to **`4,144` deduplicated, multi-source customer-support and consumer-complaint records** organized into three strictly separated populations (`natural`, `multilingual`, `challenge`) with full cryptographic SHA-256 provenance verification ([dataset_v5_manifest.json](../data/v5/dataset_v5_manifest.json)).

## 2. Intended Use & Separation Rules

- **Allowed:** Benchmarking English & multilingual customer-support intent classification, priority prediction, calibration, out-of-organization transfer, temporal stability, and targeted safety escalation guardrails.
- **Prohibited:** Merging `data/v5/challenge/` into natural accuracy metrics; claiming curated stress examples in `data/v5/multilingual/` as independent real-world operational frequency; claiming deterministic rubric mappings as external human blind adjudication.

## 3. Source Datasets, Licenses & Realized Counts

| Population | Split | Rows | Orgs | Languages / Scripts | Real Public Rows | Curated Stress Rows |
|---|---|---:|---:|---|---:|---:|
| **Natural** | `natural/train.jsonl` | 1,624 | 145 | EN (Latin 1,624) | 1,624 | 0 |
| **Natural** | `natural/val.jsonl` | 290 | 132 | EN (Latin 290) | 290 | 0 |
| **Natural** | `natural/cal.jsonl` | 232 | 125 | EN (Latin 232) | 232 | 0 |
| **Natural** | `natural/test.jsonl` | 750 | 136 | EN (Latin 750) | 750 | 0 |
| **Natural** | `natural/test_unseen_org.jsonl` | 270 | 9 | EN (Latin 270) | 270 | 0 |
| **Natural** | `natural/test_future_time.jsonl` | 197 | 33 | EN (Latin 197) | 197 | 0 |
| **Multilingual** | `multilingual/train.jsonl` | 277 | 38 | HG 118, Dev 65, Mix 67, EN 27 | 132 | 145 |
| **Multilingual** | `multilingual/val.jsonl` | 64 | 23 | HG 31, Dev 18, Mix 12, EN 3 | 31 | 33 |
| **Multilingual** | `multilingual/cal.jsonl` | 46 | 18 | HG 21, Dev 6, Mix 7, EN 12 | 18 | 28 |
| **Multilingual** | `multilingual/test.jsonl` | 190 | 26 | HG 77, Dev 53, Mix 40, EN 20 | 73 | 117 |
| **Challenge** | `challenge/enriched_safety_challenge_v5.jsonl` | 204 | 9 | EN 75, HG 62, Dev 41, Mix 26 | 0 | 204 |
| **Total** | **All V5 Splits** | **4,144** | **—** | **EN, Devanagari HI, Hinglish, Mixed** | **3,617** | **527** |

## 4. Upstream Licensing, Exact Provenance Tags & Cross-Walk Attribution

| Provenance Tag | Total Rows | Upstream Source & License / Origin | Label Cross-Walk |
|---|---:|---|---|
| `real_public_support_tweets` | 1,319 | `MohammadOthman/mo-customer-support-tweets-945k` (`CC-BY-NC-SA-4.0`) | Deterministic rubric v5 (`nexus/v5_source_mappings.py`) |
| `real_public_polyai_banking77` | 1,173 | `PolyAI/banking77` (`CC-BY-4.0`, ACL 2020 ConvAI; `1,163` natural + `10` ML) | 77-intent deterministic map -> 14 categories |
| `real_public_cfpb_complaints` | 683 | `hpe-ai/customer-complaints` (`Apache-2.0` / US CFPB Public Domain) | Product/Issue deterministic cross-walk + intake date (`>=2023-07-01` future holdout) |
| `real_public_flipkart_complaints` | 198 | `ml-hub/flipkart-reviews` (Public Indian e-commerce corpus) | Negative complaint/defect keyword cross-walk |
| `real_public_support_tweets_indic` | 157 | `MohammadOthman/mo-customer-support-tweets-945k` (`CC-BY-NC-SA-4.0`, Indian carriers/brands) | Deterministic rubric v5 (`hinglish`/`hindi`) |
| `real_public_ai4bharat_indicsentiment_hi` | 47 | `ai4bharat/IndicSentiment` (`hi.json`, AI4Bharat release) | Native Devanagari consumer complaint cross-walk |
| `real_public_flipkart_hinglish` | 40 | `ml-hub/flipkart-reviews` (Public Indian e-commerce corpus, Hinglish subset) | Hinglish defect/refund/delivery cross-walk |
| `curated_multilingual_stress_v5` | 323 | Curated cross-script code-mixing & regional stress suite (repo Apache-2.0) | Author-tagged multi-script rubric v5 (`natural_distribution=false`) |
| `curated_enriched_challenge_v5` | 204 | Isolated adversarial/safety/negative-control challenge suite (repo Apache-2.0) | 5-tier safety taxonomy + benign negative controls |

### 4.1 Permissible-Use & Commercial Licensing Constraints

- **Academic / Non-Commercial Research & Benchmarking (`Permitted`):** All `4,144` records may be used for non-commercial academic evaluation, reproducibility verification, and research benchmarking with source attribution.
- **ShareAlike & Non-Commercial Upstream Scope (`1,476` rows):** Records tagged `real_public_support_tweets` (`1,319`) and `real_public_support_tweets_indic` (`157`) originate from `MohammadOthman/mo-customer-support-tweets-945k` under **`CC-BY-NC-SA-4.0`**. Any derivative datasets or models trained/distributed strictly under commercial terms must **exclude or replace** those `1,476` NC-licensed rows (keeping permissive `CC-BY-4.0` / `Apache-2.0` subsets such as `banking77` and `cfpb_complaints`, or newly licensed enterprise data).
- **Zero Unauthorized Production Data:** Zero internal company CRM logs or unredacted customer PII exist in V5.

## 5. Known Limitations & Honest Gaps

1. **Public Natural Multilingual Scarcity:** While `254` genuine real Indian Devanagari, Hinglish, and e-commerce/banking entries (`157` tweets + `47` IndicSentiment + `40` Flipkart Hinglish + `10` Banking77 EN in `multilingual/`) were extracted across public corpora (`244` Indic/Hinglish + `10` EN), no single permissive public multi-thousand-row Hinglish enterprise ticket dump exists openly with 14-class triage labels. To evaluate all 14 categories across Romanized Hinglish, Devanagari, and Mixed-Script without faking real enterprise logs, `data/v5/multilingual/` augments those `254` real public records with `323` explicitly tagged curated stress examples (`natural_distribution = false`), keeping `data/v5/natural/` (`3,363` rows) 100% pure public data.
2. **Deterministic Priority Cross-Walk:** Operational priority (`low`/`medium`/`high`/`critical`) across Banking77/CFPB/Tweets is deterministically derived from source `Issue`/`Intent` fields and explicit safety indicators under Rubric `v5.0.0` (`annotation_status = "deterministic_mapped_source_rubric_v5"`); independent human blind adjudication awaits external Human Eval V2 completion.
3. **Calibration & Validation Tail-Class Sparsity:** Because `data/v5/` (`V5.0.0`) hashes are locked prior to rarity-aware group stratification refinements, `natural/cal.jsonl` (`account_closure=1`, `order_cancel=2`, `subscription=3`), `multilingual/cal.jsonl` (`fraud_report=1`, `account_access=1`, `order_cancel=1`), and `multilingual/val.jsonl` (`password_reset=1`) contain single-digit rare classes. Per-split temperature scaling uses combined `cal` log-likelihood and reports per-class uncertainty honestly rather than smoothing over sparse counts.
