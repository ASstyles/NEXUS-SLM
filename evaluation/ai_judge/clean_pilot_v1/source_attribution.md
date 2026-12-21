# NEXUS-SLM GAP-02A (`clean_pilot_v1`) — Source Attribution & Licence Compliance

- **Pilot Version:** `clean_pilot_v1` (`20` samples: `7` English, `7` Hindi, `6` Hinglish)
- **Pilot Dataset SHA-256:** `d9f1ebd3251dcd1b252b084f790b1fdd85d3e206849c012e64240c7710e8da37`
- **Original 300-Sample Frozen Dataset SHA-256:** `7eecf260d4c758e6c359a5bed0c1d7ab4ed753307cfcf36257e42fb498bdd0bc` (unchanged)
- **Model Attribution Notice:** **Built with glm-4** (`zai-org/glm-4-9b-chat-hf`, `glm-4-9b-license`: academic research permitted; commercial use requires registration).

---

## 1. Source Attributions & Licences Included in `clean_pilot_v1`

1. **`PolyAI/banking77` (`7` English samples — `real_public_polyai_banking77`)**
   - **Repository:** https://huggingface.co/datasets/PolyAI/banking77 (`1846984189f2bc0ac51c6fc3a600fa9e1714e0c6`)
   - **Licence:** Creative Commons Attribution 4.0 International (**`CC-BY-4.0`**)
   - **Attribution Citation (CC-BY-4.0 s3(a)):** Derived from PolyAI Banking77 (Casanueva et al., *Efficient Intent Detection with Dual Sentence Encoders*, ACL 2020 ConvAI workshop), mapped via NEXUS-SLM Rubric `v5.0.0` category cross-walk (`nexus/v5_source_mappings.py`).
   - **Selected IDs:** `v5_nat_b77_train_00132`, `v5_nat_b77_train_00792`, `v5_nat_b77_train_01225`, `v5_nat_b77_test_00067`, `v5_nat_b77_train_02231`, `v5_nat_b77_train_06037`, `v5_nat_b77_train_05774`.

2. **NEXUS-SLM Curated Challenge & Multilingual Stress Suites (`13` samples: `7` Hindi, `6` Hinglish)**
   - **Provenances:** `curated_enriched_challenge_v5` (`7` rows: `4` HI + `3` HG) and `curated_multilingual_stress_v5` (`6` rows: `3` HI + `3` HG)
   - **Repository:** https://github.com/ASstyles/NEXUS-SLM (`data/v5/challenge/enriched_safety_challenge_v5.jsonl`, `data/v5/multilingual/test.jsonl`)
   - **Licence:** **Apache License 2.0** ([LICENSE](file:///c:/Users/avira/Desktop/NEXUS-SLM/LICENSE))
   - **Attribution Citation (Apache-2.0 s4):** Copyright 2026 NEXUS-SLM Contributors, licensed under Apache-2.0; evaluation prompts follow blind rubric `v1.0.0` (`gap02a_blind_v1`) stripping source/target metadata.
   - **Selected IDs (HI `7`):** `v5_chl_0030`, `v5_ml_cur_0168`, `v5_chl_0114`, `v5_chl_0166`, `v5_chl_0106`, `v5_ml_cur_0209`, `v5_ml_cur_0274`.
   - **Selected IDs (HG `6`):** `v5_chl_0098`, `v5_chl_0085`, `v5_ml_cur_0031`, `v5_ml_cur_0156`, `v5_chl_0112`, `v5_ml_cur_0270`.

---

## 2. Excluded Pools Across the Original 300-Sample Dataset (`105` Rows Excluded)

- **`real_public_support_tweets` (`37` EN) + `real_public_support_tweets_indic` (`13` HI + `17` HG) = `67` TWCS rows:** Excluded (`CC-BY-NC-SA-4.0`, unresolved Twitter/X chain-of-title & personality-rights Section 2(b)(1) risk, and mid-sentence/trailing proper-noun triggers requiring manual clearance).
- **`real_public_flipkart_complaints` (`6` EN) + `real_public_flipkart_hinglish` (`5` HG) = `11` Flipkart rows:** Excluded (`ml-hub/flipkart-reviews` `2b7bf77a94b39334fc2fffab7491a3c18ebbf903` declares **no license** and includes no `LICENSE` file).
- **`real_public_cfpb_complaints` (`20` EN rows):** Excluded after local Phase 5 text inspection revealed consumer narratives referencing real financial institutions, exact amounts (`$41.00`, `$280.00`), US state identifiers (`CA`), years (`2010`–`2018`), and legal/identity-theft histories alongside `XXXX` masks.
- **`real_public_ai4bharat_indicsentiment_hi` (`7` HI rows):** Excluded conservatively because Hugging Face repo `ai4bharat/IndicSentiment` (`dc8f3f66886531c6897fedffca1e938a68fc5013`) omits an explicit repo license file/tag despite `0` PII in local inspection (`80` explicit `Apache-2.0` Hindi rows were already available in the 300-sample pool).
