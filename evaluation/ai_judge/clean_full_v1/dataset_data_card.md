# NEXUS-SLM GAP-02A Clean 300-Sample Dataset Card (`clean_full_v1`)

- **Dataset Path:** `evaluation/ai_judge/clean_full_v1/pilot_dataset.csv`
- **SHA-256:** `6400676f019f200fdbd16204520e1d7776fe4d7241e35d5ac5b4ec41b3528385`
- **Original Frozen Dataset (Preserved Untouched):** `evaluation/annotation_dataset_template.csv` (`7eecf260d4c758e6c359a5bed0c1d7ab4ed753307cfcf36257e42fb498bdd0bc`)
- **Total Samples:** `300` unique IDs (`300` unique normalized texts)
- **External Processing Status:** `BLOCKED_PENDING_AUTHORIZATION` (`NEXUS_AI_JUDGE_EXTERNAL_PROCESSING_APPROVED=false`)

---

## 1. Honest Composition: Natural vs. Curated/Synthetic Data

This dataset achieves `300/300` legally clear, privacy-verified samples **without** modifying the original frozen 300-sample file and **without** retaining unverified/unlicensed consumer posts (`TWCS`, `CFPB`, `Flipkart`, `IndicSentiment`).

| Cohort | Total | Retained (Orig 300) | Replacement (Held-Out V5) | Real Public Natural (`PolyAI/banking77`, `CC-BY-4.0`) | Repo-Authored Curated/Synthetic (`Apache-2.0`) |
|---|---:|---:|---:|---:|---:|
| `english` | 100 | 37 | 63 | 98 | 2 |
| `hindi` | 100 | 80 | 20 | 0 | 100 |
| `hinglish` | 100 | 78 | 22 | 0 | 100 |
| **Total** | **300** | **195** | **105** | **98** | **202** |

> [!IMPORTANT]
> **Composition Disclosure:** Because scraped social/e-commerce Hindi/Hinglish rows (`TWCS`, `Flipkart`, `IndicSentiment`) lacked sufficient license or privacy clearance, the **Hindi (`100`) and Hinglish (`100`) cohorts consist 100% of repository-authored curated multilingual and adversarial fixtures** (`Apache-2.0`), whereas the **English (`100`) cohort is `98%` natural banking queries (`PolyAI/banking77`, `CC-BY-4.0`) + `2%` curated challenge fixtures**. Natural vs. curated results MUST be reported separately during Phase F evaluation.

---

## 2. Split & Provenance Breakdown

- **English (`100`):** `splits={'natural_test': 98, 'challenge_v5': 2}`, `provenance={'real_public_polyai_banking77': 98, 'curated_enriched_challenge_v5': 2}`
- **Hindi (`100`):** `splits={'challenge_v5': 54, 'multilingual_test': 46}`, `provenance={'curated_enriched_challenge_v5': 54, 'curated_multilingual_stress_v5': 46}`
- **Hinglish (`100`):** `splits={'challenge_v5': 55, 'multilingual_test': 45}`, `provenance={'curated_enriched_challenge_v5': 55, 'curated_multilingual_stress_v5': 45}`

---

## 3. Leakage & Deduplication Verification

- **Exact & Near-Duplicate (`difflib.SequenceMatcher >= 0.85`) Check vs. All Dataset V5 `train`/`val`/`cal` Splits:** `0` collisions (`v5_nat_b77_test_00716` had `0.853` similarity to `v5_ml_en_0004` and was skipped).
- **Internal Exact & Near-Duplicate (`>= 0.85`) Check Across All 300 Rows:** `0` internal collisions (`v5_nat_b77_train_00212` had `0.930` similarity to retained `v5_nat_b77_train_00240` and was skipped).

---

## 4. Reference Label & Model Coverage Provenance

- **Reference Labels (`ground_truth_*`):** Originate from upstream Dataset V5 deterministic mappings (`Banking77`) or author-curated stress/challenge labels. They are **NOT** independent human gold labels (`GAP-02 = NOT_COMPLETED`, `0/300` human annotations).
- **Frozen Finalist Predictions (`evidence/human_evaluation/gap02/frozen_model_predictions.json`):** Covers the **`195` retained samples** across all four NEXUS-SLM neural finalists (`hing_roberta_cls`, `muril_cls`, `dual_stream_gated_muril`, `dual_stream_concat_muril`). The **`105` held-out replacement samples** are outside the frozen 300-sample baseline JSON (`in_frozen_model_predictions=false`).
- **Required Attributions:**
  - `PolyAI/banking77` (`CC-BY-4.0`) — Casanueva et al., 2020.
  - `NEXUS-SLM` repository (`Apache-2.0`) — https://github.com/ASstyles/NEXUS-SLM
  - Approved Evaluator Attribution: `Built with glm-4` (`zai-org/glm-4-9b-chat-hf`, `glm-4-9b-license`); `Qwen/Qwen2.5-7B-Instruct` (`Apache-2.0`); `arcee-ai/AFM-4.5B` (`Apache-2.0`).

---

## 5. Governance & Promotion Status

- `GAP-02`: `NOT_COMPLETED` (`0/300` human annotations)
- `GAP-02A`: `IMPLEMENTATION_COMPLETE`
- `SYNTHETIC_KAGGLE_QUALIFICATION`: `COMPLETED` (Kaggle v5, `27/27`)
- `hing_roberta_cls`: `EXPERIMENTAL_NOT_PROMOTED` (gates `G1–G8` unchanged)
