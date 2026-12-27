# Five-Seed Reproducibility

- **Generated (UTC):** `2026-12-27T06:23:24.035105+00:00`
- **Source Branch / Commit:** `feat/nexus-slm-final-completion` @ `b4ead4061b9f6c9e5197c00e3b3c9ab4828453a8` (base `origin/main` @ `b4ead4061b9f6c9e5197c00e3b3c9ab4828453a8`)
- **Execution Environment:** `Windows-10-10.0.26300-SP0` | Python `3.10.11`
- **Verification Command:** `cat models/registry.json`
- **Primary Evidence:** `evidence/experiments/five_seed_results.json`, `models/registry.json`

---

- Canonical seeds: **`[7, 42, 99, 1337, 2026]`**.
- Baseline V5 matrix: **20/20** transformer runs verified on Kaggle Tesla T4 (`models/registry.json` updated from stale 3/5 to 5/5 verified).
- Note: V1 `winner_5seed` `.pt` weights remain remote-only on Kaggle (`aviralsangal12/nexus-slm-hingroberta-promotion-study`), while V2/V3 5-seed checkpoints exist locally under `experiments/artifacts/research_v5/final_promotion_study_v{2,3}/checkpoints/winner_5seed/`.
- V4 Kaggle GPU study (`aviralsangal12/nexus-slm-g2-breakthrough-study-v4`) status: NO_COMPLETED_V4_RESULTS_JSON_ON_DISK (Kaggle V4 v2 queued/running or check kernel log)
