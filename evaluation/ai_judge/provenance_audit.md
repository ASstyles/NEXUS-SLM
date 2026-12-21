# NEXUS-SLM GAP-02A Reference Label Provenance Audit

**Audited Dataset:** `evaluation/annotation_dataset_template.csv` (`300` rows: `100` English, `100` Hindi, `100` Hinglish)  
**Verified External Human Gold Labels Found:** **`0 / 300`**  
**Reference Gold Comparison Status:** **`BLOCKED_REFERENCE_LABEL_PROVENANCE`**

---

## 1. Empirical Provenance Breakdown (`300 / 300` Joined to V5 Splits)

Joining all `300` `sample_id` entries back to `data/v5/*/*.jsonl` (`rubric_version = v5.0.0`) established two non-independent label origins and **zero** independent third-party human labels:

| Annotation Status in V5 | Provenance Sources | Sample Count | Origin Classification |
|---|---|---:|---|
| `deterministic_mapped_source_rubric_v5` | `real_public_support_tweets` (`37`), `real_public_polyai_banking77` (`35`), `real_public_support_tweets_indic` (`30`), `real_public_cfpb_complaints` (`20`), `real_public_ai4bharat_indicsentiment_hi` (`7`), `real_public_flipkart_complaints` (`6`), `real_public_flipkart_hinglish` (`5`) | `140` | Deterministic lookup / weak-supervision mapping from public dataset fields (`source_intent`, `cfpb_product`, `rating`, `generic_category`, rule-based priority & escalation) |
| `author_curated_rubric_v5` | `curated_multilingual_stress_v5` (`author = nexus_research_curation_v5`) | `83` | Internal author-curated labels (not independent external human annotation) |
| `author_curated_challenge_v5` | `curated_enriched_challenge_v5` (`author = nexus_safety_challenge_v5`) | `77` | Internal author-curated safety challenge labels (not independent external human annotation) |
| Independent External Dual-Blind Human Annotation (`GAP-02`) | `evaluation/canonical_store.py` | **`0`** | Missing — external annotators not onboarded |

Additional finding:
- `ground_truth_sentiment` is explicitly recorded as `UNANNOTATED_IN_UPSTREAM_V5` on all `300 / 300` rows.

---

## 2. Research Integrity Decision

Because `140 / 300` labels are deterministic upstream heuristic/source mappings and `160 / 300` are author-curated internal stress/challenge items (`0 / 300` independent external human ground truth), treating `ground_truth_*` CSV columns as an authoritative verified gold standard would violate Phase 0 & Phase 5 provenance rules. Accordingly:
- `vs_verified_original_reference` is strictly marked **`BLOCKED_REFERENCE_LABEL_PROVENANCE`** (`evaluated_count = 0`).
- `evaluate_against_reference()` refuses to compute verified-gold claims unless `provenance_verified=True` is backed by genuinely verified external reference records.
