# Duplicate & Leakage Audit

- **Generated (UTC):** `2026-12-27T06:23:24.035105+00:00`
- **Source Branch / Commit:** `feat/nexus-slm-final-completion` @ `b4ead4061b9f6c9e5197c00e3b3c9ab4828453a8` (base `origin/main` @ `b4ead4061b9f6c9e5197c00e3b3c9ab4828453a8`)
- **Execution Environment:** `Windows-10-10.0.26300-SP0` | Python `3.10.11`
- **Verification Command:** `python scripts/data/generate_pair_decisions.py`
- **Primary Evidence:** `evidence/data_quality/research_pair_decisions.csv`, `evidence/data_quality/commercial_pair_decisions.csv`, `evidence/data_quality/pair_decisions_summary.json`

---

- **Exact / normalized cross-split hash collisions:** **`0`**.
- **Research subset (`87` candidate pairs, `15` prior human-review):** `{"confirmed_duplicate": 42, "valid_independent_near_duplicate": 43, "label_conflict": 1, "shared_template_different_intent": 1}`.
- **Commercial subset (`70` candidate pairs, `15` prior human-review):** `{"confirmed_duplicate": 38, "valid_independent_near_duplicate": 30, "label_conflict": 1, "shared_template_different_intent": 1}`.
- Frozen V5 splits were **NOT** mutated. High-similarity paraphrase families (Banking77 word reorderings like `fam_46e5ec8a`, `fam_439cddde`) and CFPB FCRA form-letter templates (`fam_13edff8e`) are explicitly documented for immutable group-aware Dataset V6 resplitting.
