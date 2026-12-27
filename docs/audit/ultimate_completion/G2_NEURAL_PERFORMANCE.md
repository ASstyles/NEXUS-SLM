# G2 Neural Performance Assessment

- **Generated (UTC):** `2026-12-27T06:23:24.035105+00:00`
- **Source Branch / Commit:** `feat/nexus-slm-final-completion` @ `b4ead4061b9f6c9e5197c00e3b3c9ab4828453a8` (base `origin/main` @ `b4ead4061b9f6c9e5197c00e3b3c9ab4828453a8`)
- **Execution Environment:** `Windows-10-10.0.26300-SP0` | Python `3.10.11`
- **Verification Command:** `cat evaluation/reports/final_human_validation_multilingual_closure/PROMOTION_GATE_ASSESSMENT.json`
- **Primary Evidence:** `evaluation/reports/final_human_validation_multilingual_closure/PROMOTION_GATE_ASSESSMENT.json`

---

- **Official G2 Target:** `v5_multilingual_test` (`N=190`, frozen) Macro-F1 `>= 0.8500` (unaltered).
- **Baseline 5-seed (`hing_roberta_cls`):** Nat `0.8657 ± 0.0049`, ML `0.7347 ± 0.0160` (`[0.7149, 0.7545]`), Unseen Org `0.8054`, Future `0.4017`, `hr70` FNs `[0,0,0,0,0]`, CPU P95 `122.78 ms`.
- **V1 (`arm4_ml5x_full_ft_ep8`):** Nat `0.8809 ± 0.0034`, ML **`0.7804 ± 0.0206`** (`[0.7548, 0.8060]`, gap **`-0.0696`**), Unseen Org `0.8411`, Future `0.4174`, `hr70` FNs `[1,1,0,1,1]` (`hrc_056`), CPU P95 `125.79 ms`.
- **V2 (`v2_arm4_hardmine_aug_dualstream`):** Nat `0.8760`, ML `0.7482 ± 0.0145`, CPU P95 `199.81 ms` (G6 FAIL).
- **V3 (`v3_arm3_dapt_mlm_cw035`):** Nat `0.8761`, ML `0.7673 ± 0.0193`, CPU P95 `142.61 ms`.
- **V4 Cross-Backbone + 1,621 NLLB-200 EN->HI Train-Only MT Study (Kaggle Tesla T4):** NO_COMPLETED_V4_RESULTS_JSON_ON_DISK (Kaggle V4 v2 queued/running or check kernel log)
- **Promotion Decision:** **`EXPERIMENTAL_NOT_PROMOTED`** for all neural models.
