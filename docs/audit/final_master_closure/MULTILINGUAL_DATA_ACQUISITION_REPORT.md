# Multilingual Data Acquisition & Verification Report

**Report Date (UTC):** `2026-12-23`  
**Audit Timestamp (UTC):** `2026-12-23T12:13:06.224368+00:00`  
**Git Branch / HEAD SHA:** `feat/nexus-slm-comprehensive-closure` / `f8ec485a12b8520dda24cca7a9ebcf1ac2a8f66e` (`f8ec485`)  
**Owner:** Agent 1 — Multilingual Dataset Research, Data Engineering & Licensing  
**Acquisition Execution Status:** `BLOCKED_EXTERNAL_DEPENDENCY` *(no unsandboxed network ingestion performed; candidate datasets researched & verified online; `0` real public commercial HI/HG rows currently ingested)*  
**Lineage Audit Status:** `COMPLETED_AND_VERIFIED` ([`evidence/data_governance/v5_complete_lineage_audit.json`](../../../evidence/data_governance/v5_complete_lineage_audit.json))

---

## 1. Command Execution & Verification Log

| Command | Working Dir | Exit Code | Output / Artifact |
|---|---|---:|---|
| `.\.venv\Scripts\python.exe scripts/data/audit_v5_complete_lineage.py` | `c:/Users/avira/Desktop/NEXUS-SLM` | `0` | `AUDIT_COMPLETE: v5_total=4144 comm_total=2383 nc_sa_in_comm=0 unverified_in_comm=0 unknown_in_comm=0 mutated_vs_v5=0 real_hi_hg_in_comm=0 isolation_passed=True v5_hash_mismatches=0 comm_hash_mismatches=0` -> [`evidence/data_governance/v5_complete_lineage_audit.json`](../../../evidence/data_governance/v5_complete_lineage_audit.json) |
| Web license & card verification (`search_web`) | Online | N/A | Verified `AmazonScience/massive`, `HumynLabs/banking-customersupport-hinglish-audio`, `PolyAI/banking77`, US CFPB (`17 U.S.C. § 105`), `hpe-ai/customer-complaints`, `ai4bharat/IndicSentiment`, `ml-hub/flipkart-reviews`, `MohammadOthman/mo-customer-support-tweets-945k`, `tyb343/rounded-off-bank-sft`, `l3cube-pune` code-mixed corpora, `CohereForAI/aya_dataset`, `MultiATIS++`, `SIB-200`, `mTOP`. |

*(Frozen `data/v5/` and `data/v5_commercial_subset/` were strictly read-only; no historical evidence files were overwritten.)*

---

## 2. Candidate Dataset License & Suitability Matrix

### 2.1 Commercially Permissive Candidates (Online Verified, Not Yet Ingested)

| Dataset | URL | Verified License | Languages / Size | Domain & Origin Type | Suitability & Caveats for NEXUS-SLM |
|---|---|---|---|---|---|
| **`AmazonScience/massive` (`hi-IN`)** | https://huggingface.co/datasets/AmazonScience/massive | **`CC-BY-4.0`** | Devanagari Hindi (`hi-IN`): **`16,521`** utterances (`11,514` train / `2,033` val / `2,974` test); 60 intents / 18 domains | Localized voice-assistant NLU (SLURP); human-translated parallel corpus | **High license clarity, low domain overlap.** Best immediate permissive Hindi intent dataset for transfer/robustness testing, **NOT** a replacement for authentic banking/e-commerce complaints (see Section 3 crosswalk). Requires attribution. |
| **`PolyAI/banking77`** *(already partially in V5)* | https://huggingface.co/datasets/PolyAI/banking77 | **`CC-BY-4.0`** | English (`en`): **`13,083`** queries across 77 banking intents | Authentic-style banking support intents (ACL 2020) | **Already ingested (`1,173` rows in V5).** Monolingual English only. Requires `CC-BY-4.0` attribution. |
| **Direct US CFPB Consumer Complaint Database** | https://www.consumerfinance.gov/data-research/consumer-complaints/ (API: `.../search/api/v1/`, bulk `complaints.csv.zip`) | **US Public Domain (`17 U.S.C. § 105` / `CC0 1.0`)** | English (`en`), continuously updated daily | Authentic dated US financial complaints | **Strongly preferred over `hpe-ai/customer-complaints` HF wrapper** (wrapper lacks explicit license metadata tag). Monolingual English; US-centric regulatory domain. |
| **`HumynLabs/banking-customersupport-hinglish-audio`** | https://huggingface.co/datasets/HumynLabs/banking-customersupport-hinglish-audio | **`CC-BY-4.0`** | Hinglish audio + reference transcript; **`n < 1K`** (~`20` rows in public view config) | Controlled/standardized banking password-reset prompt spoken across speakers | **NOT suitable for ticket classification training/eval.** Tiny row count and essentially a single repeated reference prompt (*"Mera online banking password bhool gaya..."*). Designed for ASR/emotion/TTS benchmarking. Dataset card explicitly notes unattributed commercial & real-time production/clinical systems as out-of-scope. Limited PII diversity due to synthetic/controlled prompt, though voice biometrics apply to audio. |
| **`tyb343/rounded-off-bank-sft`** | https://huggingface.co/datasets/tyb343/rounded-off-bank-sft | **`CC-BY-4.0`** | Bilingual EN + HI (`998` Hindi-localized rows out of `2,985` filtered / `2,992` raw snapshot) | Banking77-derived user queries + synthetically generated assistant answers | **Caution — derived/localized + synthetic responses.** Useful strictly as an auxiliary Hindi banking training augmentation experiment (tagged `synthetic_generated` / translated); must **NOT** be reported as authentic Indian customer traffic or primary blind test ground truth. |
| **`CohereForAI/aya_dataset`** | https://huggingface.co/datasets/CohereForAI/aya_dataset | **`Apache-2.0`** | Multilingual human-annotated instruction dataset (includes Hindi) | General instruction-following / QA | Permissive license, **not** customer-support ticket triage; limited utility unless filtering for support-like prompts. |
| **`MultiATIS++`** (Amazon Science) | https://github.com/amazon-science/multiatis | **`Apache-2.0`** | Multilingual including Hindi (`hi`) | Airline travel booking intents/slots | Permissive license, **narrow domain mismatch** (flight booking vs banking/e-commerce support). |
| **`Davlan/sib200`** (SIB-200) | https://huggingface.co/datasets/Davlan/sib200 | **`CC-BY-SA-4.0`** *(ShareAlike!)* | 200 languages including Hindi (`hin_Deva`) | FLORES-200 topic classification (7 news topics) | **Share-alike obligation** + news-topic domain mismatch. Do **not** use without counsel review of `SA` impact. |
| **`mTOP`** (Meta) | https://aclanthology.org/2021.eacl-main.257/ | **`CC-BY-4.0` / `CC-BY-SA-4.0`** *(varies by mirror)* | Multilingual task-oriented semantic parsing | Voice-assistant intents | Secondary mirror tags vary (`SA`); prefer `AmazonScience/massive` (`CC-BY-4.0`) if voice-assistant transfer data is desired. |

### 2.2 Re-Verification of Existing V5 & Restricted Sources

| Dataset | Re-Verified License Status | Finding (2026-12-23) | Disposition |
|---|---|---|---|
| **`MohammadOthman/mo-customer-support-tweets-945k`** | **`CC-BY-NC-SA-4.0`** *(verified online)* | Prohibits commercial use (`NC`) and enforces share-alike (`SA`). Local HF cache contains `preprocessed_data.json` (`222,022,074` bytes) with **0** cached README/license files. | **EXCLUDED** from `data/v5_commercial_subset/` (`1,476` V5 rows). Research-only. |
| **`hpe-ai/customer-complaints`** | **HF wrapper untagged; underlying US CFPB is Public Domain (`17 U.S.C. § 105`)** | Local HF cache contains `customer-complaints.csv` (`38,922,212` bytes) with **0** cached README/license files. | Retained in `v5_commercial_subset` **with governance caveat**; replace with direct `consumerfinance.gov` export in next rebuild. |
| **`ml-hub/flipkart-reviews`** | **`LICENSE_UNVERIFIED`** *(confirmed no explicit license tag)* | Scraped e-commerce user reviews; Flipkart ToS/copyright risk. Local HF cache (`review_flipkart.csv`, `33,357,584` bytes) has **0** README/license files. **Quality issue:** row `v5_ml_fk_hg_13590` is tagged `hinglish`/`romanized_hinglish` despite containing pure English text. | **ISOLATED & RECOMMEND REPLACEMENT** (`238` V5 rows). |
| **`ai4bharat/IndicSentiment`** | **`LICENSE_UNVERIFIED`** *(no explicit HF card license tag)* | Secondary benchmark/repo commentary (IndicXTREME / AI4Bharat) states benchmark datasets are *typically* `CC0`, **but** the official HF card omits an explicit license declaration. Local HF cache (`hi.json`, `1,140,222` bytes) has **0** README/license files. | **KEEP ISOLATED** (`47` V5 rows) pending written/card confirmation from AI4Bharat, or replace. |
| **`l3cube-pune/code-mixed-nlp` (HingCorpus / HingLID)** | **`CC-BY-NC-SA-4.0`** *(verified online)* | Explicitly non-commercial & share-alike. | **DO NOT INGEST** for commercial use. |

---

## 3. `AmazonScience/massive` (`hi-IN`) → NEXUS-SLM Crosswalk Feasibility

MASSIVE covers **18 voice-assistant domains** (`alarm`, `audio`, `calendar`, `cooking`, `datetime`, `email`, `general`, `iot`, `lists`, `music`, `news`, `play`, `qa`, `recommendation`, `social`, `takeaway`, `transport`, `weather`) and **60 intents**.

| NEXUS-SLM Category (14 classes) | MASSIVE Domain / Intent Overlap | Feasibility |
|---|---|---|
| `general_query` | `qa_*`, `general_*`, `datetime_*`, `weather_*`, `news_*`, `recommendation_*` | **Partial** (non-support factual QA) |
| `order_tracking` / `delivery_issue` / `order_cancel` | `takeaway_query` / `takeaway_order` (tangential food-order intents only) | **Very Weak / Domain Mismatch** |
| `billing`, `payment_failure`, `refund_request`, `subscription` | **None** | **Unmappable (0 direct intents)** |
| `account_access`, `account_closure`, `password_reset` | **None** | **Unmappable (0 direct intents)** |
| `fraud_report`, `technical_issue`, `product_complaint` | **None** *(note: no `tier_1_account_fraud`, `tier_2_privacy_legal`, or outage safety escalation tiers)* | **Unmappable (0 direct intents)** |

**Engineering Verdict:** `AmazonScience/massive` (`hi-IN`) is **valuable for Hindi Devanagari tokenization/encoder pre-validation or auxiliary `general_query` / cross-lingual OOD testing**, **NOT** for replacing the 13 domain-specific banking/e-commerce/safety categories in NEXUS-SLM.

---

## 4. Recommended Path Forward for Integration Coordinator

1. **Do NOT ingest `HumynLabs/banking-customersupport-hinglish-audio` for classification** (~20 controlled audio prompts; ASR/TTS only).
2. **Optional low-priority unsandboxed download:** Pulling `AmazonScience/massive` (`hi-IN`) is legally safe (`CC-BY-4.0`) if you want a clean Hindi Devanagari OOD / auxiliary encoder test suite — **but** it will NOT close the commercial Hindi/Hinglish customer-support gap.
3. **High-value legal hygiene action:** Replace the untagged `hpe-ai/customer-complaints` wrapper with a direct official download from `consumerfinance.gov` (`17 U.S.C. § 105` / `CC0 1.0`) in the next clean commercial dataset version (`v6_commercial`).
4. **Only true closure for authentic commercial HI/HG data:** Execute [`docs/data/FIRST_PARTY_COLLECTION_PROTOCOL.md`](../../data/FIRST_PARTY_COLLECTION_PROTOCOL.md) with consenting Indian fintech/e-commerce support partners (`authentic_first_party`) and/or paid native contributor waivers (`elicited_human`), keeping `synthetic_generated` strictly separate.
