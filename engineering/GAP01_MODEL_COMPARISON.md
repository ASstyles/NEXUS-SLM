# GAP-01 Five-Seed Model Comparison & Promotion Gate Assessment

All metrics below are computed identically across all `5` random training seeds `[7, 42, 99, 1337, 2026]` on locked held-out Dataset V5 evaluation cohorts, reporting `Mean +/- Sample Std (ddof=1)` and `95% Student's t CI (df = 4)`.

---

## 1. Cross-Cohort Five-Seed Summary (`n = 5` per Transformer Finalist)

| Model | `v5_natural_test` (`N=750`) | `v5_unseen_org` (`N=270`) | `v5_future_time` (`N=197`) | `v5_multilingual_test` (`N=190`) | `v4_test` (`N=144`) | `v5_challenge` (`N=204`) | `hr70_challenge` (`N=70`) |
|---|---|---|---|---|---|---|---|
| **`hing_roberta_cls`** | **`0.8657 +/- 0.0049`** `[0.8596, 0.8717]` | **`0.8054 +/- 0.0404`** `[0.7553, 0.8556]` | `0.4017 +/- 0.0299` `[0.3646, 0.4387]` | **`0.7347 +/- 0.0160`** `[0.7149, 0.7545]` | `0.7862 +/- 0.0201` `[0.7613, 0.8111]` | `0.4306 +/- 0.0236` `[0.4012, 0.4599]` | `0.5254 +/- 0.0428` `[0.4722, 0.5786]` |
| **`muril_cls`** | `0.8431 +/- 0.0080` `[0.8331, 0.8531]` | `0.7463 +/- 0.0345` `[0.7034, 0.7891]` | `0.3843 +/- 0.0416` `[0.3327, 0.4359]` | `0.7322 +/- 0.0179` `[0.7100, 0.7545]` | `0.7913 +/- 0.0184` `[0.7685, 0.8142]` | **`0.4514 +/- 0.0170`** `[0.4303, 0.4725]` | `0.5255 +/- 0.0240` `[0.4957, 0.5553]` |
| `dual_stream_concat_muril` | `0.8385 +/- 0.0091` `[0.8272, 0.8497]` | `0.7820 +/- 0.0311` `[0.7433, 0.8206]` | `0.3432 +/- 0.0345` `[0.3003, 0.3860]` | `0.7177 +/- 0.0362` `[0.6727, 0.7627]` | **`0.7915 +/- 0.0181`** `[0.7690, 0.8140]` | `0.4195 +/- 0.0308` `[0.3813, 0.4578]` | `0.5314 +/- 0.0618` `[0.4547, 0.6081]` |
| `dual_stream_gated_muril` | `0.8348 +/- 0.0102` `[0.8221, 0.8475]` | `0.7395 +/- 0.0201` `[0.7146, 0.7645]` | **`0.4060 +/- 0.0537`** `[0.3394, 0.4726]` | `0.7160 +/- 0.0205` `[0.6906, 0.7414]` | `0.7888 +/- 0.0119` `[0.7740, 0.8035]` | `0.4290 +/- 0.0106` `[0.4158, 0.4422]` | **`0.5461 +/- 0.0290`** `[0.5101, 0.5821]` |
| `calibrated_linear_svm` *(ref, `n=4`)* | `0.8332 +/- 0.0000` | `0.7977 +/- 0.0000` | `0.2943 +/- 0.0000` | `0.6023 +/- 0.0000` | `0.6589 +/- 0.0000` | `0.3304 +/- 0.0000` | `0.4986 +/- 0.0000` |
| `char_cnn_script_only` *(ref, `n=4`)* | `0.7395 +/- 0.0131` | `0.7012 +/- 0.0393` | `0.3453 +/- 0.0069` | `0.4800 +/- 0.0387` | — | `0.2046 +/- 0.0138` | — |

---

## 2. Escalation Recall & Calibration (`5`-Seed Averages)

| Model | `v5_natural_test` Esc Recall | `v5_multilingual_test` Esc Recall | `v5_natural_test` 15-bin ECE | `v5_unseen_org` 15-bin ECE |
|---|---:|---:|---:|---:|
| **`hing_roberta_cls`** | `0.7922 +/- 0.0234` | `0.7737 +/- 0.0546` | **`0.0307`** | **`0.0853`** |
| **`muril_cls`** | **`0.8260 +/- 0.0071`** | **`0.8474 +/- 0.0288`** | `0.0315` | `0.0946` |
| `dual_stream_concat_muril` | `0.8182 +/- 0.0122` | `0.8211 +/- 0.0470` | `0.0422` | `0.1064` |
| `dual_stream_gated_muril` | `0.8156 +/- 0.0135` | `0.8263 +/- 0.0235` | `0.0398` | `0.1015` |

---

## 3. Pairwise Significance vs. `calibrated_linear_svm` (Holm-Bonferroni McNemar, Seed 42)

- **`hing_roberta_cls` vs `calibrated_linear_svm`:**
  - `v5_natural_test`: McNemar `p = 0.00223`, Holm-Bonferroni adjusted `p = 0.033488` (**significant** `p < 0.05`, bootstrap ΔF1 `+0.0348`, 95% CI `[+0.0146, +0.0584]`).
  - `v5_multilingual_test`: McNemar `p = 0.000802`, Holm-Bonferroni adjusted `p = 0.012035` (**significant** `p < 0.05`, bootstrap ΔF1 `+0.1219`, 95% CI `[+0.0479, +0.1993]`).
- **`muril_cls`, `dual_stream_concat_muril`, `dual_stream_gated_muril` vs `calibrated_linear_svm`:** Holm-Bonferroni adjusted `p > 0.05` on both `v5_natural_test` (`adj p = 1.0`) and `v5_multilingual_test` (`adj p = 0.2125`–`0.6149`).

---

## 4. Promotion Gate Reassessment (`docs/MODEL_PROMOTION_POLICY.md`)

| Gate | Requirement Summary | `hing_roberta_cls` | `dual_stream_gated_muril` | `muril_cls` | Decision Note |
|---|---|---|---|---|---|
| **G1** | Natural F1 >= `0.8332` & Holm-Bonferroni McNemar `p < 0.05` | **`PASS`** (`0.8657`, `adj p=0.0335`) | `FAIL` (`0.8348`, `adj p=1.0`) | `FAIL` (`0.8431`, `adj p=1.0`) | Only `hing_roberta_cls` clears statistical significance over SVM |
| **G2** | Unseen-Org >= `0.7827` & Future >= `0.2793` *(+ note `0.85` ML regression target)* | `PASS` OOD (`0.8054`, `0.4017`) / `FAIL` `0.85` ML (`0.7347`) | `FAIL` OOD (`0.7395 < 0.7827`) & `FAIL` `0.85` ML (`0.7160`) | `FAIL` OOD (`0.7463 < 0.7827`) & `FAIL` `0.85` ML (`0.7322`) | Multilingual Macro-F1 remains `< 0.85` across all finalists |
| **G4** | Natural `ECE <= 0.05` | `PASS` (`0.0307`) | `PASS` (`0.0398`) | `PASS` (`0.0315`) | Calibration error remains well-bounded |
| **G6** | CPU `P95 <= 150.0 ms` | Borderline PyTorch (`150.378 ms`, ORT export not benchmarked) | **`PASS`** via ONNX FP32 (`92.794 ms`, `100%` parity) | **`PASS`** in pure PyTorch (`136.887 ms`) | Verified on `n=1,000` CPU cohort (`GAP-03`) |
| **G7** | `5` seeds `[7,42,99,1337,2026]` VERIFIED | **`PASS`** (`5/5`) | **`PASS`** (`5/5`) | **`PASS`** (`5/5`) | **Complete `20/20` transformer matrix verified (`GAP-01`)** |
| **G8** | External Human Eval `300` & Live Pilot | `PENDING` (`0/300`) | `PENDING` (`0/300`) | `PENDING` (`0/300`) | Overall promotion remains **`EXPERIMENTAL_NOT_PROMOTED`** |

**Evidence-Backed Model Ranking:**
1. **`hing_roberta_cls`** (#1 on Natural `0.8657`, Unseen-Org `0.8054`, Multilingual `0.7347`, calibration `ECE=0.0307`, and the ONLY neural model passing Holm-Bonferroni significance over SVM on Natural + Multilingual; pure-PyTorch CPU P95 `150.378 ms` should be exported to ONNX FP32 if promoted).
2. **`muril_cls`** (#2 overall; strongest safety challenge F1 `0.4514` & highest escalation recall `0.8260`/`0.8474`; clears `G6` in pure PyTorch at `136.887 ms` P95).
3. **`dual_stream_concat_muril`** (#3 overall; `0.8385` Natural, `0.7820` Unseen-Org, stronger OOD than gated fusion, though `seed=99` multilingual Macro-F1 dipped to `0.6640`, failing the strict `>= 0.68` per-seed non-regression floor in [`nexus/mlops.py`](../nexus/mlops.py)).
4. **`dual_stream_gated_muril`** (#4 overall on Natural `0.8348` & Multilingual `0.7160`; cleared `G6` via ONNX Runtime FP32 `92.794 ms` P95, yet empirically outperformed by simpler single-stream `hing_roberta_cls` & `muril_cls`).
