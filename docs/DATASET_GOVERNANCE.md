# Dataset Governance & Lineage Standard — NEXUS-SLM (V1–V5)

**Status:** Enforced by [`nexus/validate.py`](../nexus/validate.py) (`python -m nexus validate-results`)  
**Canonical Manifests:** [`data/v3/dataset_v3_manifest.json`](../data/v3/dataset_v3_manifest.json), [`data/v4/dataset_v4_manifest.json`](../data/v4/dataset_v4_manifest.json), [`data/v5/dataset_v5_manifest.json`](../data/v5/dataset_v5_manifest.json)

---

## 1. Non-Negotiable Governance Principles

1. **Immutability of Historical Snapshots:** Historical datasets (`V1`, `V2 test_clean`, `V3`, `V4`, `V5`) and archived results (`experiments/results/archive_v1/`) are never mutated or overwritten silently. Every committed split is anchored by canonical LF SHA-256 checksums verified in CI.
2. **Strict Separation of Populations:**
   - **Natural Public Population (`data/v5/natural/`):** 100% real public corpora (`real_public_*`), never augmented with curated stress rows or synthetic templates.
   - **Multilingual Mixed-Provenance Population (`data/v5/multilingual/`):** Separates `254` genuine public Indian support/review rows (`real_public_*`) from `323` tagged curated cross-script stress rows (`curated_multilingual_stress_v5`), evaluated with mandatory disaggregated `real_public_only` vs. `curated_stress` slices in [`nexus/statistical_validation.py`](../nexus/statistical_validation.py).
   - **Targeted Challenge Population (`data/v5/challenge/`):** Isolated `204`-row stress/safety/negative-control cohort, never pooled into headline natural accuracy.
3. **Zero Cross-Split Leakage:** Exact, normalized, `group_id`, organization (`unseen_org`), temporal (`future_time >= 2023-07-01`), and SequenceMatcher near-duplicate (`>= 0.85`) guards are verified across all train/val/cal vs. test/challenge splits.

---

## 2. Dataset Lineage (`V1` through `V5`)

| Version | Directory | Total Rows | Strengths / Role | Disclosed Known Defects / Constraints |
|---|---|---:|---|---|
| **V1 (Legacy)** | Historical archive | 42 holdout | Initial proof-of-concept | Tiny sample size; superseded |
| **V2 (`test_clean`)** | [`data/v2_clean_template_grouped/`](../data/v2_clean_template_grouped/) | 746 test | Historical continuity only | `7.31x` template repetition (`291` unique texts, `66` skeletons); `41/291` stochastic priority label conflicts |
| **V3** | [`data/v3/`](../data/v3/) | 1,289 (`829/242/68/150`) | Deterministic rubric, `0` conflicts, `0` leakage | Synthetic/curated phrasing; heuristic rule hardening (`2026-11-28`) exposed `v3/test` keywords |
| **V4** | [`data/v4/`](../data/v4/) | 979 (`679/94/62/144`) | Unseen clean holdout (`0` overlap vs `v4/train`) | Small statistical power (`20.55%` McNemar power for `+3 pp` at $\psi=0.10$) |
| **V5** | [`data/v5/`](../data/v5/) | **4,144** unique | Real public OOD (`unseen_org`, `future_time`) + multilingual/script splits | Natural corpus (`3,363`) is English-only; `ml/test` (`190`) blends `73` real + `117` curated; `cal` has sparse single-row tail classes |

---

## 3. Mandatory Per-Record Schema & Provenance Standard

Every V5 JSONL record carries explicit provenance metadata:
- `id` (stable unique identifier), `text`, `language`, `script_type`
- `category` (14 classes), `priority` (4 levels), `requires_human`, `safety_risk_tier`
- `provenance`: one of `real_public_support_tweets`, `real_public_polyai_banking77`, `real_public_cfpb_complaints`, `real_public_flipkart_complaints`, `real_public_support_tweets_indic`, `real_public_ai4bharat_indicsentiment_hi`, `real_public_flipkart_hinglish`, `curated_multilingual_stress_v5`, or `curated_enriched_challenge_v5`
- `organization_id`, `timestamp_utc`, `group_id`, `rubric_version`, `annotation_status`

**Calibration & Validation Tail-Class Sparsity Disclosure:** Committed Dataset V5.0.0 (`data/v5/`) preserves immutable SHA-256 locks from the initial release, in which held-out `natural/cal.jsonl` (`account_closure=1`, `order_cancel=2`, `subscription=3`), `multilingual/cal.jsonl` (`fraud_report=1`, `account_access=1`, `order_cancel=1`), and `multilingual/val.jsonl` (`password_reset=1`) contain single-digit rare-class strata. Future V5.1+ rebuilds in [`nexus/v5_builder.py`](../nexus/v5_builder.py) use updated rarity-aware multi-label `_assign_group_stratified` (stratifying category, language, and priority across `train`/`val`/`cal`/`test` without splitting any `group_id`), while committed `data/v5/` V5.0.0 files remain frozen and `nexus/audit_data.py` explicitly monitors these sparse strata.

---

## 4. Acceptance Gates (`tests/test_dataset_v5.py` + `nexus validate-results`)

1. SHA-256 verification of every split against its manifest (`V3`, `V4`, `V5`).
2. `0` exact collisions, `0` normalized collisions, and `0` SequenceMatcher near-duplicates (`>= 0.85`) between ALL `train + val + cal` rows (`natural` + `multilingual`) and ALL test/challenge splits.
3. `0` organization overlap on `natural/test_unseen_org.jsonl` and minimum timestamp `>= 2023-07-01` on `natural/test_future_time.jsonl`.
4. See [`docs/DATASET_V5_STATISTICAL_POWER_ANALYSIS.md`](DATASET_V5_STATISTICAL_POWER_ANALYSIS.md) for sample-size precision bounds ($N=750$ natural test achieves $82.9\%$ McNemar power for $+3\text{ pp}$ at $\psi=0.08$, whereas per-script Dev/HG narrowing to $\pm 5\text{ pp}$ requires $+103$ Hindi and $+119$ Hinglish external scenarios).
