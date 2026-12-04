# Dataset V5 Technical Specification (`data/v5/`)

- **Schema Version:** `dataset_v5.0.0`
- **Rubric Version:** `v5.0.0`
- **Deterministic Build Seed:** `42` (`nexus/v5_builder.py`)
- **Total Unique Verified Records:** **`4,144`** (Natural `3,363` + Multilingual `577` + Enriched Safety Challenge `204`)
- **Leakage Audit Verdict:** **`PASS` (`leakage_free = true`, `0` exact/normalized/near-duplicate collisions)**

---

## 1. Architectural Separation of Populations

Historical datasets **V1, V2 (`data/v2_clean_template_grouped/`), V3 (`data/v3_diverse/`), V4 (`data/v4/`), Human Eval V1 (`data/human_eval/`), and High-Risk Challenge 70 (`data/evaluation/high_risk_challenge_set.jsonl`) remain completely unmodified and immutable.** Historical text hashes and template skeletons act as hard exclusion guards during Dataset V5 construction so zero prior examples leak into V5.

Dataset V5 strictly segregates three operational populations under `data/v5/`:

### Population A — Natural Distribution Benchmark (`data/v5/natural/`, $N = 3,363$)
Sourced **100% from genuinely collected public human customer-support queries and consumer complaints**, with zero synthetic or LLM-generated rows, preserving real-world operational variety and multi-source prevalence:

| Source Corpus | License / Origin | Role in V5 Natural | Total Used across Splits |
|---|---|---|---:|
| `PolyAI/banking77` | CC-BY-4.0 (ACL 2020 ConvAI) | Fintech customer support queries (77 intents $\to$ 14 categories) | 742 (`train/val/cal/test` + unused) + unseen fintech groups |
| `hpe-ai/customer-complaints` (CFPB) | Public Domain / Apache-2.0 | Dated & company-tagged US consumer complaint narratives (2015–2023) | Enables genuine temporal (`>=2023-07-01`) & unseen-org splits |
| `MohammadOthman/mo-customer-support-tweets-945k` | CC-BY-NC-SA-4.0 | Real brand support tweets across Amazon, Apple, Uber, Spotify, UPS, telecoms, airlines | Multi-domain coverage + unseen brand holdouts (`Uber/Spotify/Hulu/Airbnb`) |
| `ml-hub/flipkart-reviews` | Public Indian e-commerce corpus | Authentic negative product, defect, delivery & refund complaints grouped by product | `product_complaint`, `delivery_issue`, `refund_request` diversity |

**Natural Partition Structure:**
- `data/v5/natural/train.jsonl`: **$1,624$** rows (`145` unique organizations)
- `data/v5/natural/val.jsonl`: **$290$** rows (`132` unique organizations; hyperparameter & early-stopping validation)
- `data/v5/natural/cal.jsonl`: **$232$** rows (`125` unique organizations; post-hoc calibration only)
- `data/v5/natural/test.jsonl`: **$750$** rows (`136` unique organizations; all 14 categories & all 4 priorities strongly covered; locked holdout)
- `data/v5/natural/test_unseen_org.jsonl`: **$270$** rows (`9` organizations completely absent from `train/val/cal/test`, including Wells Fargo, American Express, Synchrony Financial, Discover, Bread Financial, Uber, Spotify, Hulu, Airbnb)
- `data/v5/natural/test_future_time.jsonl`: **$197$** rows (`33` organizations, CFPB intake dates `>= 2023-07-01`, `future_time_min_date = 2023-07-01`, zero pre-July 2023 train overlap with future time split)

### Population B — Multilingual Cross-Script Benchmark (`data/v5/multilingual/`, $N = 577$)
Explicitly separated from natural prevalence to evaluate cross-script robustness across **Latin English**, **Devanagari Hindi (`\u0900-\u097f`)**, **Romanized Hinglish**, and **Mixed-Script Devanagari+Latin code-switching**, including genuine typos, SMS abbreviations (`plz`, `txn`, `rfnd`, `nhi`, `krdo`), short/long messages, and multi-intent tickets:
- Combines **real public Indic records** (`157` real Indian Hinglish/Devanagari customer support tweets from `mo-customer-support-tweets-945k`, `47` negative Devanagari consumer complaints from `ai4bharat/IndicSentiment`, `40` real Hinglish Flipkart reviews, and `10` Banking77 English items) with **`323` curated multi-script/multi-intent stress items** (`curated_multilingual_stress_v5`), partitioned strictly by `group_id`:
  - `ml/train.jsonl`: **$277$** (`hindi=132 [65 Dev + 67 Mixed], hinglish=118, english=27`)
  - `ml/val.jsonl`: **$64$** (`hindi=30, hinglish=31, english=3`)
  - `ml/cal.jsonl`: **$46$** (`hinglish=21, hindi=13, english=12`)
  - `ml/test.jsonl`: **$190$** (`hindi=93 [53 Dev + 40 Mixed], hinglish=77, english=20`; all 14 categories represented)

### Population C — Isolated Enriched Safety & Adversarial Challenge Suite (`data/v5/challenge/enriched_safety_challenge_v5.jsonl`, $N = 204$)
Strictly excluded from natural accuracy or operational prevalence calculations. Targets 8 high-risk/adversarial categories plus benign negative controls across EN (`75`), Devanagari HI (`41`), Romanized HG (`62`), and Mixed-Script (`26`):
- Domains covered: `fraud`, `account_compromise`, `payment_incident`, `physical_hazard`, `privacy_issue`, `prompt_injection`, `ambiguous_message`, `adversarial_phrasing`, and `negative_control` (routine GST invoices, password hygiene, prevention FAQs to test over-escalation false-positive rates).

---

## 2. Canonical Record Schema (`v5.0.0`)

Every JSONL record contains:
- `id`: Deterministic split/source unique ID
- `text`: PII-redacted UTF-8 ticket message (`redact_pilot_text` applied prior to storage)
- `category`: One of the 14 canonical NEXUS-SLM intent classes
- `priority`: One of `low`, `medium`, `high`, `critical`
- `language`: `english`, `hindi`, or `hinglish`
- `script_type`: Fine-grained orthographic script tag (`latin`, `devanagari`, `romanized_hinglish`, `mixed_script`)
- `safety_risk_tier`: 5-tier taxonomy (`none`, `tier_1_account_fraud`, `tier_2_privacy_legal`, `tier_3_physical_outage`, `tier_4_adversarial_injection`, `tier_5_ambiguity_sparsity`)
- `requires_human`: Boolean escalation ground truth under Rubric `v5.0.0`
- `multi_intent`: Boolean multi-intent marker
- `provenance`: Exact origin tag distinguishing `real_public_*` vs `curated_*`
- `source_id`, `organization_id`, `timestamp_utc`, `group_id`, `rubric_version`, `annotation_status`, `reviewer_metadata`.

## 3. Honest Labeling Disclosure

Per Research Governance Rules, while source intents/products/issues in `PolyAI/banking77`, CFPB complaints, `IndicSentiment`, and Flipkart reviews originate from human contributors, converting multi-taxonomy source labels into unified 4-level operational priority and escalation ground truth relies on deterministic cross-walk rules (`nexus/v5_source_mappings.py`, `rubric_version = "v5.0.0"`), explicitly marked `"annotation_status": "deterministic_mapped_source_rubric_v5"`. Final human-adjudicated ground truth awaits external collection in Human Eval V2.
