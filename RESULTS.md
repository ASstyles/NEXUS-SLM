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
| **`equal_hing_muril` (50/50 soft vote)** | Kaggle 5-seed ensemble (`0` peeking) | `0.8656 ± 0.0045` | `0.8193` | `0.3998` | **`0.7938 ± 0.0093`** | `0.4711` | `~233` *(seq. PyTorch)* | **Best verified ML (`+0.0591`; `HI=0.8624`, `-0.0562` to `0.85`; needs ONNX for G6)** |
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

*Honest precision-recall note (`v1` -> `v2` calibration):* Initial `v1` (`safety_tier_eval_report_v1.json`) fired on diffuse `1 - P(benign) >= 0.55` across 6 classes, achieving `1.0000` recall on `unseen_safety_probes_v1` but causing **7 false positives on existing regression tests** (`test_api.py`, `test_safeguards_audit.py`, `test_heuristic_and_safety_regression.py`, `test_inference_contract.py`, `test_neural_inference_and_lifecycle.py`). Removing the diffuse `1 - P(benign)` trigger and balancing 8 ordinary Hindi/Hinglish/EN benign seed rows (`v2`, `safety_tier_eval_report_v2.json`) fixed all 7 regressions and **exposed real paraphrase misses** (`pf_sh_en_03` with fallback ON; plus `pf_fr_hi_01` and `pf_ps_hi_01` when Devanagari fallback is OFF) plus 1 slang FP (`pf_bn_en_01`, `"playlist is fire"`). **All post-freeze probes remain unpatched.** This proves why `100% critical recall` must NEVER be claimed from dev/val tests or a tiny synthetic-seed backstop; true blind external safety evaluation remains `BLOCKED_EXTERNAL` (`data/safety_eval/locked_evaluation_protocol.json`).

---

## 5. External Validation & Production Readiness Status (`2026-12-27`)

| Gate / Track | Infrastructure Implemented | Verified External Evidence | Status |
|---|---|---|---|
| **G2 Multilingual Target (`>= 0.8500`)** | 5-seed matrix `20/20`, V1–V3, CPU norm ablations, RTX 2050 `screen1`, 5-seed ensemble | Best verified 5-seed ML Macro-F1 **`0.7938 ± 0.0093`** (`equal_hing_muril`, `-0.0562` gap; `V1 arm4`: `0.7804`) | **`PARTIALLY_COMPLETE`** (`0` promoted) |
| **GAP-02 Blind Human Evaluation** | Hardened portal, concurrent-safe WAL/CSV, verified exports, bootstrap IAA, 7-doc kit | `0` recruited, `0 / 600` submissions, `0 / 300` paired, `0` adjudicated, `IAA = null` | **`BLOCKED_EXTERNAL`** |
| **G8 Shadow Pilot Deployment** | Non-mutating pipeline, `/shadow/audit/verify`, dashboard tab, dynamic 12-item verifier, 7-doc kit | `4 / 12` local preflight (`9/9` code findings `REMEDIATED_VERIFIED`); `7` local sim; **`0 / 5,000`** real tickets | **`BLOCKED_EXTERNAL`** |
| **Commercial & Legal Readiness** | `commercial_guard.py`, rights-blocked `artifact_publisher.py`, 7-doc counsel package | `RESEARCH_ONLY`, `legal_review_completed=false`, `publication_enabled=false`, `0` real HI/HG commercial rows | **`BLOCKED_EXTERNAL`** |
| **Automated Readiness Validator** | [`evidence/readiness/external_readiness.json`](evidence/readiness/external_readiness.json) + CI job | [`scripts/audit/validate_external_readiness.py --strict`](scripts/audit/validate_external_readiness.py) -> `VALID` | **CI-Enforced** |
| **Closure & Historical Lineages** | Preserved immutably | [`ULTIMATE_EXTERNAL_READINESS_CLOSURE_REPORT.md`](docs/audit/ULTIMATE_EXTERNAL_READINESS_CLOSURE_REPORT.md) & [`docs/DOCUMENTATION_INDEX.md`](docs/DOCUMENTATION_INDEX.md) | Preserved |
