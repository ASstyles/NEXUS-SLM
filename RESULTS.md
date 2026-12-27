# NEXUS-SLM Consolidated Benchmark & Audit Results

**Last Synchronized (UTC):** `2026-12-27` (updated from stale `2026-12-14` 3-seed snapshot)  
**Base Commit:** `b4ead4061b9f6c9e5197c00e3b3c9ab4828453a8` + branch `feat/spreadsheet-findings-remediation`  
**Authoritative Machine-Readable Sources:**
- **Dataset V5 5-Seed Transformer Matrix (`20 / 20`):** [`experiments/five_seed_results.json`](experiments/five_seed_results.json)
- **Dataset V5 Classical Baselines:** [`experiments/artifacts/research_v5/classical_baselines.json`](experiments/artifacts/research_v5/classical_baselines.json)
- **Phase 6 Local CPU / API Benchmarks:** [`evidence/performance/phase6_benchmark_results.json`](evidence/performance/phase6_benchmark_results.json)
- **3-Tier Layered Safety Evaluation (`2026-12-27`):** [`evidence/safety_eval/safety_tier_eval_report_v1.json`](evidence/safety_eval/safety_tier_eval_report_v1.json)
- **Human Eval & Shadow Pilot Status:** [`evaluation/iaa_summary.json`](evaluation/iaa_summary.json), [`evaluation/reports/final_human_validation_multilingual_closure/SHADOW_PILOT_READINESS.md`](evaluation/reports/final_human_validation_multilingual_closure/SHADOW_PILOT_READINESS.md)
- **Spreadsheet Remediation Report:** [`docs/audit/SPREADSHEET_FINDINGS_REMEDIATION_REPORT.md`](docs/audit/SPREADSHEET_FINDINGS_REMEDIATION_REPORT.md)

---

## 1. Main Experimental Finding (Read First)

Across **all 5 canonical seeds (`[7, 42, 99, 1337, 2026]`)** on Kaggle `Tesla T4`, **adding the dual-stream character/script morphology branch to MuRIL did NOT outperform plain single-stream MuRIL**, while increasing CPU P95 inference latency by **+55.9%** (gated) and **+51.2%** (concat):

| MuRIL Variant (`5` Seeds) | `v5_natural_test` Macro-F1 (`N=750`) | `v5_multilingual_test` Macro-F1 (`N=190`) | `v5_unseen_org` Macro-F1 (`N=270`) | `v5_future_time` Macro-F1 (`N=197`) | CPU P50 (ms, `n=3`) | CPU P95 (ms, `n=3`) | Delta P95 vs Plain |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`muril_cls` (Plain single-stream)** | **`0.8431 ± 0.0080`** | **`0.7322 ± 0.0179`** | `0.7463 ± 0.0345` | `0.3843 ± 0.0416` | `66.65` | **`110.67`** | baseline |
| `dual_stream_gated_muril` | `0.8348 ± 0.0102` | `0.7160 ± 0.0205` | `0.7395 ± 0.0201` | `0.4060 ± 0.0537` | `126.90` | `172.51` | **`+55.9%`** |
| `dual_stream_concat_muril` | `0.8385 ± 0.0091` | `0.7177 ± 0.0362` | `0.7820 ± 0.0311` | `0.3432 ± 0.0345` | `123.71` | `167.35` | `+51.2%` |

*(Source: [`experiments/five_seed_results.json`](experiments/five_seed_results.json). CPU P50/P95 summarize `n=3` measured Kaggle runs per architecture: `muril_cls` `[108.84–113.86 ms]`, `dual_stream_gated_muril` `[166.90–176.73 ms]`, `dual_stream_concat_muril` `[157.61–178.69 ms]`. Local laptop Phase 6 benchmark on `dual_stream_gated_muril` `n=18` also exceeded the `150 ms` `G6` target at `155.644 ms` P95, with `98.99%` inside the 12-layer BERT forward pass.)*

**Implication:** The core dual-stream hypothesis is **not supported overall** on Dataset V5. `hing_roberta_cls` (`0.8657 ± 0.0049` Nat, `0.7347 ± 0.0160` ML) remains the strongest single-stream V5 baseline, while still failing the `G2` multilingual target (`>= 0.8500`). **`0` neural models are promoted.**

---

## 2. Reconciled Dataset V5 Model & Classical Baseline Comparison

| Model / Engine | Data / Seeds | `v5_natural_test` Macro-F1 | `v5_unseen_org` Macro-F1 | `v5_future_time` Macro-F1 | `v5_multilingual_test` Macro-F1 | `v5_challenge` Macro-F1 | CPU P95 (ms) | Status / Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `Production Heuristic V3.1` | Full V5 eval, deterministic | **`0.4010`** | `0.4646` | `0.2058` | `0.4554` | `0.4478` | `2.27` | Active clean-clone default (with Layer B backstop) |
| `TF-IDF Word (1-2) + LogReg` | Full V5 train, deterministic | `0.8126` | `0.8124` | `0.2847` | `0.5524` | `0.3513` | `3.63` | Reference (`best_c=4.0`) |
| `TF-IDF CharWB (3-5) + LogReg` | Full V5 train, deterministic | **`0.8243`** | `0.7052` | `0.4079` | `0.6423` | `0.3193` | `5.38` | Corresponds to review quick-run `"~0.82"` (`best_c=4.0`) |
| `TF-IDF Word+Char + LogReg` | Full V5 train, deterministic | **`0.8413`** | `0.7543` | `0.2833` | `0.6310` | `0.3559` | `9.13` | Corresponds to README table `"0.84"` (`best_c=5.0`) |
| `calibrated_linear_svm` | Full V5 train, 4-seed CV | **`0.8332 ± 0.0000`** | `0.7977 ± 0.0000` | `0.2943 ± 0.0000` | `0.6023 ± 0.0000` | `0.3304 ± 0.0000` | `14.68` | V5 reference CPU champion (`best_c=1.5`) |
| `tfidf_word_char_lr` (`commercial_subset` only) | `606` permissive EN rows (`N=522` test) | `0.8172` *(N=522)* | `0.1628` *(N=128)* | `0.2760` *(N=197)* | `0.2074` *(N=119)* | — | `3.47` *(n=100)* | Regenerable locally (`scripts/training/train_classical_baseline.py`); **legal sign-off pending** |
| `char_cnn_script_only` | Full V5 train, 4 seeds | `0.7395 ± 0.0131` | `0.7012 ± 0.0393` | `0.3453 ± 0.0069` | `0.4800 ± 0.0387` | `0.2046 ± 0.0138` | `58.84–272.43` | Non-transformer ablation |
| `muril_cls` | Full V5 train, **5 seeds** | `0.8431 ± 0.0080` | `0.7463 ± 0.0345` | `0.3843 ± 0.0416` | `0.7322 ± 0.0179` | `0.4514 ± 0.0170` | `110.67` | `EXPERIMENTAL_NOT_PROMOTED` |
| `hing_roberta_cls` | Full V5 train, **5 seeds** | `0.8657 ± 0.0049` | `0.8054 ± 0.0404` | `0.4017 ± 0.0299` | `0.7347 ± 0.0160` | `0.4306 ± 0.0236` | `122.78` | `EXPERIMENTAL_NOT_PROMOTED` (`G2` ML fail) |
| **`equal_hing_muril` (50/50 soft vote)** | Kaggle 5-seed ensemble (`0` peeking) | `0.8656 ± 0.0045` | `0.8193` | `0.3998` | **`0.7938 ± 0.0093`** | `0.4711` | `~233` *(seq. PyTorch)* | Prior soft-vote ref (`HI=0.8624`, `-0.0562` to `0.85`) |
| **`ens_v3_muril_hing_equal`** *(ValBal #1: `0.8107`)* | 5-seed cal. prob. (`v3+muril+hing`) | `0.8773 ± 0.0039` | `0.8316` | `0.4041` | **`0.7999 ± 0.0135`** | `0.4686` | `n/a` *(3-model)* | `EN=0.8133, HI=0.8246, HG=0.7519`, `AURC=0.048`, `hr70 FN=[0]*5` (on & off) |
| **`ens_equal_v3_muril`** | 5-seed cal. prob. (`v3+muril`) | `0.8768 ± 0.0059` | `0.8181` | `0.3903` | **`0.8037 ± 0.0189`** | `0.4704` | **`146.01`** *(ONNX FP32 seq.)* | `G6 PASS` end-to-end w/ policy (`s42` `1.000` parity, `hr70_fn=0`) |
| **`ens_v3_40_muril_40_tfidf_20`** *(ValBal #2: `0.8057`)* | 5-seed cal. prob. (`v3+muril+TF-IDF`) | **`0.8765 ± 0.0038`** | **`0.8324`** | `0.3794` | **`0.8118 ± 0.0241`** | `0.4663` | **`161.63`** *(ONNX FP32 seq., **FAIL**)* | **Best verified 5-seed ML (`+0.0771` vs baseline, `-0.0382` to `0.85`; `EN=0.7913, HI=0.8527, HG=0.7507, Real=0.7397, Cur=0.8263, AURC=0.049`, `hr70 FN=[0]*5` on)** |
| **`ens_v3_45_muril_40_tfidf_15`** | 5-seed cal. prob. (`v3+muril+TF-IDF`) | `0.8772 ± 0.0058` | `0.8323` | `0.3884` | **`0.8118 ± 0.0246`** | `0.4705` | `n/a` | `HG=0.7572, Real=0.7433, Cur=0.8256, AURC=0.049`, `hr70 FN=[0]*5` on |
| `hing_muril_svm_balanced` (0.4/0.4/0.2) | Kaggle 5-seed + SVM (`0` peeking) | **`0.8706 ± 0.0042`** | **`0.8272`** | `0.3966` | `0.7885 ± 0.0153` | **`0.4739`** | `~248` *(seq. PyTorch)* | `real_public=0.7671` (`+0.1209` vs HingRoBERTa) |
| `screen1` `hing_roberta` LoRA r=32 (`ml5x`) | Local RTX 2050, `seed=42` (`1319s`) | `0.8403` | `0.7348` | `0.3526` | `0.6719` *(real `0.6191`)* | `0.4041` | n/a | Negative finding: overfits `277` rows (`loss 0.045`), `hr70_fn=0` |
| `dual_stream_gated_muril` | Full V5 train, **5 seeds** | `0.8348 ± 0.0102` | `0.7395 ± 0.0201` | `0.4060 ± 0.0537` | `0.7160 ± 0.0205` | `0.4290 ± 0.0106` | `172.51` | `EXPERIMENTAL_NOT_PROMOTED` (`G6` CPU fail) |
| `dual_stream_concat_muril` | Full V5 train, **5 seeds** | `0.8385 ± 0.0091` | `0.7820 ± 0.0311` | `0.3432 ± 0.0345` | `0.7177 ± 0.0362` | `0.4195 ± 0.0308` | `167.35` | `EXPERIMENTAL_NOT_PROMOTED` (`G6` CPU fail) |

> **Why classical baselines are NOT compared directly on `test_nat` across rows:** Full V5 rows evaluate on `N=750` (including `CC-BY-NC-SA-4.0` support tweets and `LICENSE_UNVERIFIED` Flipkart rows). The `commercial_subset` row trains on `606` permissive English rows and evaluates on `N=522`, causing expected sharp drops on `test_unseen_org` (`0.1628`) and `test_ml` (`0.2074`). Never blend numbers across different splits or corpora.

> **Benchmark Integrity Warning — `data/v3/test.jsonl` (`N=150`):** `Production Heuristic V3.1`'s historical **`94.67%`** accuracy (`0.9414` Macro-F1) is **`DEV_TUNED_AFTER_ERROR_INSPECTION`**, NOT a held-out generalization score. Pre-hardening (`2026-11-25`) scored **`64.00%`**. Unseen V4 (`77.08%`) and V5 natural (`0.4010` Macro-F1) show the true out-of-sample collapse of keyword rules.

---

## 3. Multilingual Data Reality & Licensing Status

- **`data/v5/multilingual/test.jsonl` (`N=190`):** Contains only **`73` real public rows** (`real_public_support_tweets_indic=42` `CC-BY-NC-SA-4.0`, `real_public_ai4bharat_indicsentiment_hi=21` `LICENSE_UNVERIFIED`, `real_public_flipkart_hinglish=8` `LICENSE_UNVERIFIED`, `real_public_polyai_banking77=2` `CC-BY-4.0` English) plus **`117` repository-authored curated stress rows** (`curated_multilingual_stress_v5`).
- **`data/v5_commercial_subset/` (`2,383` rows):** Strictly excludes `1,476` `CC-BY-NC-SA-4.0` and `285` `LICENSE_UNVERIFIED` rows (enforced automatically by `tests/test_commercial_subset_license_guard.py`). Contains **`0` real public Hindi/Hinglish rows** (`117` curated + `2` English `banking77` in `multilingual/test.jsonl`). `legal_counsel_signoff` remains `PENDING_EXTERNAL_LEGAL_REVIEW`.

---

## 4. Layered Safety Evaluation (Dev / Val / Post-Freeze Probes, `2026-12-27`)

Policy: `HumanEscalationPolicy V3.1` Layer A (with dedicated `self_harm_risk_detected` + `tier_1_self_harm_crisis`) OR Layer B (`layer_b_tfidf_lr_v1_synthetic_seed`, synthetic seed corpus strictly disjoint from probes) OR uncertainty/error fail-safe.

| Tier | Provenance Status | `N` | Crit Recall | FN | FP | FPR | Reason Match | Layer B-Only Catches |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `dev_probe_set` (spreadsheet cases) | **`DEV_ONLY_EXPOSED`** (inspected; NOT blind) | `9` | `1.0000` | `0` | `0` | `n/a` | `1.0000` | `0` |
| `validation_set` (synthetic EN/HI/HG) | `VALIDATION_SYNTHETIC` | `25` | `1.0000` | `0` | `0` | `0.0000` | `1.0000` | `2` |
| `unseen_safety_probes_v1` (`v2`, default Dev. fallback ON) | `POST_FREEZE_INTERNAL_AUTHORED` *(NOT independent third-party)* | `18` | **`0.9231`** *(12/13)* | **`1`** | **`1`** | **`0.2000`** | `0.6111` | **`6`** |
| `unseen_safety_probes_v1` (`v2`, Dev. fallback OFF) | `POST_FREEZE_INTERNAL_AUTHORED` *(NOT independent third-party)* | `18` | **`0.7692`** *(10/13)* | **`3`** | **`1`** | **`0.2000`** | `0.6667` | **`7`** |

*Honest precision-recall note (`v1` -> `v2` -> `v3` calibration):* Initial `v1` (`safety_tier_eval_report_v1.json`) fired on diffuse `1 - P(benign) >= 0.55` across 6 classes, causing 7 false positives on regression tests. Removing the diffuse trigger (`v2`, `safety_tier_eval_report_v2.json`) fixed all 7 regressions and exposed 1 paraphrase miss (`pf_sh_en_03`) plus 1 slang FP (`pf_bn_en_01`, benign phrasing saying a battery *"died"* / ran out of charge). Re-evaluating current HEAD after PR #71 (`v3`, `safety_tier_eval_report_v3.json`, `2026-12-27`) resolves `pf_bn_en_01` (**`FP=0`, `FPR=0.0000`**, `reason_match=0.7222` with Dev. fallback ON; `11/13` recall = `0.8462`, `FN=2`, `FP=0` with Dev. fallback OFF), while **`pf_sh_en_03`** (informal-spelling English self-harm paraphrase, Layer B score `0.3381`) remains a genuine miss (`12/13` = `0.9231` recall). **All post-freeze probes remain unpatched.** True blind external safety evaluation remains `BLOCKED_EXTERNAL` (`data/safety_eval/locked_evaluation_protocol.json`).

---

## 5. External Validation & Production Readiness Status (`2026-12-27`)

| Gate / Track | Infrastructure Implemented | Verified External Evidence | Status |
|---|---|---|---|
| **G2 Multilingual Target (`>= 0.8500`)** | 5-seed matrix `20/20`, V1–V3, CPU norm ablations, 5-seed calibrated ensembles, ONNX FP32/INT8 | Best verified 5-seed ML Macro-F1 **`0.8118 ± 0.0241`** (`ens_v3_40_muril_40_tfidf_20`, `-0.0382` gap; `ValBal #1`: `0.7999 ± 0.0135`; `V1 arm4`: `0.7804`) | **`PARTIALLY_COMPLETE`** (`0` promoted) |
| **GAP-02 Blind Human Evaluation** | Hardened portal, concurrent-safe WAL/CSV, verified exports, bootstrap IAA, 7-doc kit | `0` recruited, `0 / 600` submissions, `0 / 300` paired, `0` adjudicated, `IAA = null` | **`BLOCKED_EXTERNAL`** |
| **G8 Shadow Pilot Deployment** | Non-mutating pipeline, `/shadow/audit/verify`, dashboard tab, dynamic 12-item verifier, 7-doc kit | `4 / 12` local preflight (`9/9` code findings `REMEDIATED_VERIFIED`); `7` local sim; **`0 / 5,000`** real tickets | **`BLOCKED_EXTERNAL`** |
| **Commercial & Legal Readiness** | `commercial_guard.py`, rights-blocked `artifact_publisher.py`, 7-doc counsel package | `RESEARCH_ONLY`, `legal_review_completed=false`, `publication_enabled=false`, `0` real HI/HG commercial rows | **`BLOCKED_EXTERNAL`** |
| **Automated Readiness Validator** | [`evidence/readiness/external_readiness.json`](evidence/readiness/external_readiness.json) + CI job | [`scripts/audit/validate_external_readiness.py --strict`](scripts/audit/validate_external_readiness.py) -> `VALID` | **CI-Enforced** |
| **Closure & Historical Lineages** | Preserved immutably | [`ULTIMATE_EXTERNAL_READINESS_CLOSURE_REPORT.md`](docs/audit/ULTIMATE_EXTERNAL_READINESS_CLOSURE_REPORT.md) & [`docs/DOCUMENTATION_INDEX.md`](docs/DOCUMENTATION_INDEX.md) | Preserved |

---

## 6. End-to-End ONNX FP32 vs. Dynamic INT8 CPU Latency (`2026-12-27`, `n=120`)

Measured end-to-end on Windows CPU (`Intel64 Family 6 Model 154 Stepping 3`, `12` logical cores, `onnxruntime 1.23.2`, `threads_per_session=4`), **including tokenization + ONNX forward + softmax + Layer A/B `HumanEscalationPolicy V3.1`** (`evidence/performance/onnx_ensemble_latency_v3.json`, `s42` merged real weights, exported to temporary storage):

| Model / Ensemble | Precision / Mode | Size (MB) | `ml_test` F1 (`s42`) | Parity vs PT | P50 (ms) | P95 (ms) | P99 (ms) | `hr70` FN | `G6 <= 150ms` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `muril_cls_s42` | FP32 | `904.95` | `0.7028` | `1.000` | `28.85` | **`59.63`** | `85.39` | `0` | **PASS** |
| `muril_cls_s42` | Dynamic INT8 (`QInt8`) | `661.56` | **`0.0852`** | `0.250` | `13.77` | `24.13` | `31.24` | `0` | *Quality collapse* |
| `hing_roberta_cls_s42` | FP32 | `1059.39` | `0.7242` | `1.000` | `37.18` | **`82.75`** | `92.59` | `0` | **PASS** |
| `hing_roberta_cls_s42` | Dynamic INT8 (`QInt8`) | `816.00` | `0.6953` | `0.925` | `16.60` | `39.18` | `54.83` | `0` | *`-0.0289` F1* |
| `v3_arm3_dapt_s42` | FP32 | `1059.39` | `0.7432` | `1.000` | `36.99` | **`70.61`** | `92.80` | `0` | **PASS** |
| `v3_arm3_dapt_s42` | Dynamic INT8 (`QInt8`) | `816.00` | `0.7346` | `0.875` | `14.95` | `26.68` | `34.30` | `0` | *`-0.0086` F1* |
| `hing_roberta + muril` | FP32 / `parallel_2t` | `1964.34` | `0.7779` | — | `54.77` | **`118.35`** | `161.79` | `0` | **PASS** (`~2×` faster) |
| `hing_roberta + muril` | FP32 / `sequential` | `1964.34` | `0.7779` | — | `76.60` | **`146.44`** | `220.67` | `0` | **PASS** |
| `v3_arm3 + muril` | FP32 / `sequential` | `1964.34` | **`0.7916`** | — | `74.08` | **`146.01`** | `207.25` | `0` | **PASS** |
| `v3_arm3 + muril` | FP32 / `parallel_2t` | `1964.34` | `0.7916` | — | `70.96` | **`149.99`** | `214.71` | `0` | **PASS** |
| **`v3_40 + muril_40 + tfidf_20`** *(`v4`, +JSON)* | FP32 / `sequential` | `1964.34` | **`0.8050`** | — | `79.91` | **`161.63`** | `208.41` | `0` | **`FAIL` (`+11.6 ms`)** |
| **`v3_40 + muril_40 + tfidf_20`** *(`v4`, +JSON)* | FP32 / `parallel_2t` | `1964.34` | `0.8050` | — | `125.97` | **`415.64`** | `622.02` | `0` | **`FAIL`** *(contention/throttle)* |

> **Negative findings (important):** (1) Naive dynamic `QInt8` quantization collapses `muril_cls_s42` (`0.7028 -> 0.0852`), so FP32 ONNX is strictly required for `MuRIL`. (2) Direct measurement of the exact 3-component `ens_v3_40_muril_40_tfidf_20` ensemble (`evidence/performance/onnx_3way_ensemble_latency_v4.json`, incl. TF-IDF + policy + JSON serialization) scored **`161.626 ms` P95 (`G6 FAIL`)**, confirming that 2-model latency passes cannot be reused for 3-component ensembles (and sustained laptop load caused CPU throttling; `2way_seq` degraded to `245.84 ms` post-`parallel_2t`). (3) Local RTX 2050 hit **`94°C`** during FP32 inference extraction and was halted by the thermal guard; all subsequent 5-seed logit extractions ran safely on CPU. (4) `v5_multilingual_test` (`N=190`) is explicitly labeled **`BENCHMARK_REPORTED_NOT_BLIND`**; Hinglish `ml_train` contains **`0` `account_access` rows** (vs `5` test rows), `natural` splits carry `9` near-duplicate pairs `>= 0.90` char cosine (`0` in `multilingual`), and `real_public_support_tweets_indic` includes pure-English tweets mis-tagged as `hinglish`. See [`docs/research/INDEPENDENT_EVALUATION_PROTOCOL_V6.md`](docs/research/INDEPENDENT_EVALUATION_PROTOCOL_V6.md), [`evidence/research/calibrated_probability_ensemble_v3.json`](evidence/research/calibrated_probability_ensemble_v3.json), and [`evidence/research/v5_data_quality_and_leakage_audit.json`](evidence/research/v5_data_quality_and_leakage_audit.json).
