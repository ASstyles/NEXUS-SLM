# Dataset Card — NEXUS-SLM Dataset V5 (`data/v5/`)

## 1. Dataset Summary

Dataset V5 expands NEXUS-SLM evaluation from small V3 (`N=150`) and V4 (`N=144`) benchmarks to **`4,144` deduplicated, multi-source customer-support and consumer-complaint records** organized into three strictly separated populations (`natural`, `multilingual`, `challenge`) with full cryptographic SHA-256 provenance verification ([dataset_v5_manifest.json](file:///c:/Users/avira/Desktop/NEXUS-SLM/data/v5/dataset_v5_manifest.json)).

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

## 4. Upstream Licensing & Attribution

1. `PolyAI/banking77` — CC-BY-4.0 (Casanueva et al., ACL 2020 NLP4ConvAI).
2. `hpe-ai/customer-complaints` — Apache-2.0 wrapper over US CFPB Public Consumer Complaint Database.
3. `MohammadOthman/mo-customer-support-tweets-945k` — CC-BY-NC-SA-4.0 (Twitter Customer Support Corpus).
4. `ml-hub/flipkart-reviews` — Public Flipkart Indian e-commerce consumer reviews archive.
5. `ai4bharat/IndicSentiment` — AI4Bharat Indic consumer sentiment/complaint benchmark (`hi.json`).

## 5. Known Limitations & Honest Gaps

1. **Public Natural Multilingual Scarcity:** While `254` genuine real Indian Devanagari, Hinglish, and Flipkart e-commerce support/complaint entries were extracted from `mo-customer-support-tweets-945k`, `ai4bharat/IndicSentiment`, and `ml-hub/flipkart-reviews`, no single permissive public multi-thousand-row Hinglish enterprise ticket dump exists openly with 14-class triage labels. To evaluate all 14 categories across Romanized Hinglish, Devanagari, and Mixed-Script without faking real enterprise logs, `data/v5/multilingual/` augments those `254` real public records with `323` explicitly tagged curated stress examples (`natural_distribution = false`), keeping `data/v5/natural/` 100% pure public data.
2. **Deterministic Priority Cross-Walk:** Operational priority (`low`/`medium`/`high`/`critical`) across Banking77/CFPB/Tweets is deterministically derived from source `Issue`/`Intent` fields and explicit safety indicators under Rubric `v5.0.0`; independent human blind adjudication awaits external Human Eval V2 completion.
