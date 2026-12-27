# NEXUS-SLM — External Legal & Commercial Readiness Review Package

**Package Date (UTC):** `2026-12-27`  
**Overall Commercial Verdict:** **`RESEARCH_ONLY`** (`legal_review_completed = false`, `publication_enabled = false`)  
**Authoritative Machine-Readable Ledger:** [`evidence/data_quality/commercial_rights_ledger.json`](../../evidence/data_quality/commercial_rights_ledger.json)  
**Companion Matrices:** [`DATASET_RIGHTS_MATRIX.csv`](DATASET_RIGHTS_MATRIX.csv), [`MODEL_WEIGHT_REDISTRIBUTION_MATRIX.csv`](MODEL_WEIGHT_REDISTRIBUTION_MATRIX.csv), [`THIRD_PARTY_ATTRIBUTION.md`](THIRD_PARTY_ATTRIBUTION.md), [`DPA_REQUIREMENTS.md`](DPA_REQUIREMENTS.md), [`CUSTOMER_DATA_GOVERNANCE.md`](CUSTOMER_DATA_GOVERNANCE.md), [`LEGAL_SIGNOFF_TEMPLATE.md`](LEGAL_SIGNOFF_TEMPLATE.md)

> **Critical Notice:** Engineering changes, software guards, and documentation do **not** constitute legal authorization. Do **not** change `overall_commercial_status` from `RESEARCH_ONLY` or enable model-weight publication without qualified counsel's written sign-off.

---

## 1. Six Strictly Separated Legal Layers

Never assume `Apache-2.0` source code grants commercial rights to trained weights, datasets, or customer submissions:

1. **Source-Code Licensing:** Repository source code (`src/`, `api/`, `nexus/`, `evaluation/`, `dashboard/`) is licensed under **`Apache-2.0`** ([`LICENSE`](../../LICENSE)).
2. **Dataset Licensing:** Full research `Dataset V5` (`4,144` rows) mixes permissive/public-domain English corpora (`1,856` rows), repo-authored curated/challenge rows (`527` rows), **`CC-BY-NC-SA-4.0`** (`1,476` rows), and **`LICENSE_UNVERIFIED`** (`285` rows). See [`DATASET_RIGHTS_MATRIX.csv`](DATASET_RIGHTS_MATRIX.csv).
3. **Pretrained Backbone Licensing (verified live via HF cards `2026-12-27`):** `google/muril-base-cased` (`Apache-2.0`), `l3cube-pune/hing-roberta` (`CC-BY-4.0`, attribution required), `ai4bharat/IndicBERTv2-MLM-only` (`MIT`), `FacebookAI/xlm-roberta-base` (`MIT`), `Qwen/Qwen2.5-0.5B-Instruct` & `Qwen/Qwen2.5-7B-Instruct` (`Apache-2.0`), `arcee-ai/AFM-4.5B` (`Apache-2.0`), and `zai-org/glm-4-9b-chat-hf` (**`glm-4-9b-license`**, mandatory notice: *Built with glm-4*). See [`MODEL_WEIGHT_REDISTRIBUTION_MATRIX.csv`](MODEL_WEIGHT_REDISTRIBUTION_MATRIX.csv).
4. **Fine-Tuned Model & Adapter Rights:** All existing V5 neural checkpoints and V1–V3/local GPU research runs trained on full `data/v5/` inherit potential `CC-BY-NC-SA-4.0` ShareAlike/NonCommercial exposure and `LICENSE_UNVERIFIED` provenance risk; **0 weight files are committed to Git** and public redistribution is blocked.
5. **Third-Party Dependency Licensing:** Verified runtime dependencies in `.venv` (`torch`, `scikit-learn`, `scipy`, `numpy`, `joblib`, `fastapi`, `uvicorn`, `pydantic`, `PyYAML`, `python-dotenv`, `httpx`, `requests`, `psutil`, `redis`, `filelock`, `opentelemetry-api`) use permissive licenses (MIT, BSD-3-Clause, Apache-2.0); **`certifi` is `MPL-2.0`** (weak file-level copyleft; unmodified library use permitted, verify notice inclusion if bundling).
6. **Customer-Provided Data Obligations:** Governed separately by signed Partner DPA + Data License Addendum ([`DPA_REQUIREMENTS.md`](DPA_REQUIREMENTS.md), [`CUSTOMER_DATA_GOVERNANCE.md`](CUSTOMER_DATA_GOVERNANCE.md)).

## 2. Specific Questions Requiring Qualified Legal Counsel

1. **NC-SA Derivative Status of Trained Weights:** Under `CC-BY-NC-SA-4.0` (`MohammadOthman/mo-customer-support-tweets-945k`, `1,476` rows), do statistical model weights or LoRA adapters trained on the text constitute "Adapted Material" restricted from commercial deployment and requiring ShareAlike licensing?
2. **CFPB Wrapper Repo (`hpe-ai/customer-complaints`):** Live `2026-12-26` inspection confirmed `README.md` declares `apache-2.0`, sourcing public-domain US CFPB complaints (`17 U.S.C. § 105`). Does any wrapper curation impose residual obligations, or should commercial rebuilds pull directly from `consumerfinance.gov`?
3. **Unverified Corpora (`IndicSentiment`, `flipkart-reviews`):** Both lacked declared licenses on live HF inspection (`2026-12-26`), and `AI4Bharat/IndicSentiment` GitHub returned `404`. Confirm whether deletion/replacement is mandatory prior to any commercial pilot.
4. **Pretrained Backbone Card Verification:** Confirm exact redistribution and commercial-serving terms for `l3cube-pune/hing-roberta`, `ai4bharat/IndicBERTv2-MLM-only`, `google/muril-base-cased`, and `FacebookAI/xlm-roberta-base` before shipping any fine-tuned weights or SaaS endpoint.
5. **`PolyAI/banking77` Attribution:** Confirm required CC-BY-4.0 notice wording when redistributing fine-tuned commercial models trained on `data/v5_commercial_subset/`.
6. **`GAP-02` External Sharing of Research Subset:** Confirm whether presenting the `300`-row frozen research cohort (which includes `CC-BY-NC-SA-4.0` and `LICENSE_UNVERIFIED` rows) to compensated external blind annotators for non-commercial academic evaluation is permissible under fair use / non-commercial research terms.
7. **DPDP Act 2023 / GDPR Obligations:** Confirm DPA clauses, India/EU localization, retention caps, and withdrawal/erasure timelines before ingesting real customer support tickets.
8. **`certifi` (`MPL-2.0`) & `torch` Composite Notices:** Confirm NOTICE/attribution bundling for container images.

## 3. Automated Enforcement Already Implemented

- `src/data/commercial_guard.py` blocks missing provenance, `LICENSE_UNVERIFIED`, and `CC-BY-NC-*` records from entering commercial pipelines.
- `scripts/deployment/artifact_publisher.py` refuses publication when `publication_enabled=false` or `legal_review_completed=false`, verifies SHA-256 digests, immutable revisions, compatibility versions, and optional HMAC-SHA256 manifest signatures.
- `models/commercial_artifact_manifest.json` keeps `publication_enabled: false`.
