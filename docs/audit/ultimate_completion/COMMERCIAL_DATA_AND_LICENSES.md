# Commercial Data & Live License Verification

- **Generated (UTC):** `2026-12-27T06:23:24.035105+00:00`
- **Source Branch / Commit:** `feat/nexus-slm-final-completion` @ `b4ead4061b9f6c9e5197c00e3b3c9ab4828453a8` (base `origin/main` @ `b4ead4061b9f6c9e5197c00e3b3c9ab4828453a8`)
- **Execution Environment:** `Windows-10-10.0.26300-SP0` | Python `3.10.11`
- **Verification Command:** `cat evidence/data_quality/commercial_rights_ledger.json`
- **Primary Evidence:** `evidence/data_quality/commercial_rights_ledger.json`

---

- **Overall commercial status:** **`RESEARCH_ONLY`** (`legal_review_completed=False`).
- **Live Hugging Face checks (`2026-12-26`):**
  - `PolyAI/banking77`: `cc-by-4.0` verified live (`1846984189f2`).
  - `hpe-ai/customer-complaints`: README explicitly declares `apache-2.0` (US CFPB public domain source `catalog.data.gov`) (`e5fec64e1f06`).
  - `MohammadOthman/mo-customer-support-tweets-945k`: `cc-by-nc-sa-4.0` verified live (`edd299bba12c`) — excluded from commercial subset.
  - `ai4bharat/IndicSentiment`: NO license declared in HF `cardData` or `README.md`; GitHub `AI4Bharat/IndicSentiment` returned `404` — remains `LICENSE_UNVERIFIED`.
  - `ml-hub/flipkart-reviews`: NO license declared in HF `cardData` or `README.md` — remains `LICENSE_UNVERIFIED`.
- **Rejected newly discovered HF Hinglish candidates:** `Sachin-099/hinglish-support-intents-india` (`CC-BY-4.0`, synthetic), `Hari5115/hinglish-retail-intent-dataset` (`MIT`, Claude-synthetic), `Ghanashyaam/CallAgentAI-Hinglish-Customer-Service` (`MIT`, synthetic), `mohddanish305/voice-command-intents-hindi-hinglish-english` (`MIT`, voice commands), `ashish-soni08/hinglish-banking-safety-eval` (`CC-BY-4.0`, 270 banking safety eval prompts, NOT intent training).
