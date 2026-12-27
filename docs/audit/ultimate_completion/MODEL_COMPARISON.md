# Model Comparison

- **Generated (UTC):** `2026-12-27T06:23:24.035105+00:00`
- **Source Branch / Commit:** `feat/nexus-slm-final-completion` @ `b4ead4061b9f6c9e5197c00e3b3c9ab4828453a8` (base `origin/main` @ `b4ead4061b9f6c9e5197c00e3b3c9ab4828453a8`)
- **Execution Environment:** `Windows-10-10.0.26300-SP0` | Python `3.10.11`
- **Verification Command:** `python scripts/audit/generate_ultimate_completion_package.py`
- **Primary Evidence:** `evidence/experiments/five_seed_results.json`, `evaluation/reports/final_human_validation_multilingual_closure/PROMOTION_GATE_ASSESSMENT.json`

---

| Candidate | `v5_natural_test` | `v5_multilingual_test` | `v5_unseen_org` | `v5_future_time` | `hr70` FNs | G2>=0.85 | Status |
|---|---:|---:|---:|---:|---|---|---|
| `production_heuristic_v3_1` | 0.4010 | 0.4554 | — | — | `[0]` (default) | FAIL | **Active Fallback** |
| `calibrated_linear_svm` | 0.8332 | 0.6023 | 0.7977 | 0.2943 | — | FAIL | Reference |
| `muril_cls` (5-seed) | 0.8431±0.0080 | 0.7322±0.0179 | 0.7463±0.0345 | 0.3843±0.0416 | — | FAIL | Experimental |
| `dual_stream_concat_muril` (5-seed) | 0.8385±0.0091 | 0.7177±0.0362 | 0.7820±0.0311 | 0.3432±0.0345 | — | FAIL | Experimental |
| `dual_stream_gated_muril` (5-seed) | 0.8348±0.0102 | 0.7160±0.0205 | 0.7395±0.0201 | 0.4060±0.0537 | — | FAIL | Experimental |
| `hing_roberta_cls` (5-seed baseline) | 0.8657±0.0049 | 0.7347±0.0160 | 0.8054±0.0404 | 0.4017±0.0299 | `[0,0,0,0,0]` | FAIL | Experimental |
| `v1_arm4_ml5x_full_ft_ep8` (5-seed) | 0.8809±0.0034 | **0.7804±0.0206** | 0.8411±0.0309 | 0.4174±0.0278 | `[1,1,0,1,1]` | FAIL | Experimental |
| `v2_arm4_hardmine_aug_dualstream` | 0.8760±0.0084 | 0.7482±0.0145 | 0.8279±0.0251 | 0.3956±0.0431 | `[1,0,0,1,1]` | FAIL | Experimental |
| `v3_arm3_dapt_mlm_cw035` | 0.8761±0.0064 | 0.7673±0.0193 | 0.8240±0.0197 | 0.4028±0.0325 | `[1,1,1,1,0]` | FAIL | Experimental |
