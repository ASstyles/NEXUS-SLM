# NEXUS-SLM — Final Three-Blocker Closure Program Report (`V3`)

**Date (UTC):** `2026-12-18`  
**Primary Candidate Model:** `hing_roberta_cls`  
**Promotion Status:** `EXPERIMENTAL_NOT_PROMOTED` (unchanged; original `G1–G8` thresholds in [MODEL_PROMOTION_POLICY.md](file:///C:/Users/avira/Desktop/NEXUS-SLM/docs/MODEL_PROMOTION_POLICY.md) strictly preserved)  
**External Human Evaluation (`GAP-02`):** `NOT_COMPLETED` (`0 / 300` paired external annotations; `0` onboarded external human reviewers)  
**Automated AI Evaluation (`GAP-02A`):** `FULL_300_EXECUTED_REMEDIATED` (`full_300_v3`: `834` valid, `65` legitimate abstentions, `1` remaining schema failure, `$0.00` commercial API cost)

---

## Executive Metric-Track Separation (Mandatory Boundary)

To prevent methodological conflation across evaluation tracks, all metrics in this report are strictly separated into four non-interchangeable categories:

1. **Automated Classifier Evaluation vs Unverified Upstream V5 Labels:** Agreement against Dataset V5 splits (`v5_natural_test`, `v5_multilingual_test`, `v5_unseen_org`, `v5_future_time`, `v5_challenge`, `hr70_challenge`) where labels come from upstream public mappings (`PolyAI/banking77`, TWCS India) and deterministic/curated rubric mapping—NOT independent external human gold labels.
2. **Automated Multi-Judge LLM Evaluation (`GAP-02A`, `full_300_v3`):** Model agreement (`MODEL_VS_LLM_JUDGE_AGREEMENT`) against a 3-judge blind open-weight LLM ensemble (`Qwen/Qwen2.5-7B-Instruct`, `arcee-ai/AFM-4.5B`, `zai-org/glm-4-9b-chat-hf`, Built with glm-4). LLM consensus can exhibit correlated systematic errors and does NOT substitute for human truth.
3. **Human Evaluation Infrastructure Readiness (`GAP-02`):** Infrastructure, protocol (`v2.2.1`), schema (`v2.2.0`), privacy scan (`0` PII regex triggers), and onboarding package are verified and ready (`evaluation/human_evaluation/final_collection/`), while collected external human pairs remain **`0 / 300`**.
4. **Synthetic Unit/Integration Fixtures:** Local `TEST_FIXTURE` test runs for software regression verification only; excluded from all research metrics.

---

## Section A — Objective A: AI Evaluation Failure Remediation (`full_300_v3`)

Full artifact directory: [evaluation/ai_judge/full_300_v3/](file:///C:/Users/avira/Desktop/NEXUS-SLM/evaluation/ai_judge/full_300_v3/evaluation_summary.md)  
Preserved historical baselines (untouched): `evaluation/ai_judge/full_300_v1/`, `evaluation/ai_judge/full_300_v2/`.  
Kaggle remediation execution: `aviralsangal12/nexus-gap02a-synthetic-qual` Version `10` (Nvidia Tesla T4, 4-bit NF4 FP16, `$0.00` commercial API cost), using schema-clarifying remediation prompt `gap02a_blind_v2_remediation` ([rubric.py](file:///C:/Users/avira/Desktop/NEXUS-SLM/evaluation/ai_judge/rubric.py), [kaggle_backend.py](file:///C:/Users/avira/Desktop/NEXUS-SLM/evaluation/ai_judge/kaggle_backend.py), [remediate_failed_evaluations.py](file:///C:/Users/avira/Desktop/NEXUS-SLM/evaluation/ai_judge/kaggle/remediate_failed_evaluations.py)).

### 1. Root-Cause Diagnosis & Exact Response Accounting (`900` Slots)

- **`judge_a` (`Qwen/Qwen2.5-7B-Instruct` @ `a09a35458c702b33eeacc393d103063234e8bc28`, 4 failures):** Emitted `abstained=false` with null `predicted_category`/`predicted_priority`/`requires_human`.
- **`judge_b` (`arcee-ai/AFM-4.5B` @ `e84d19711eca5817c1608cb344d931bf05c966dd`, 10 Hindi/Hinglish failures):** Emitted `"predicted_category": "abstained"` due to ambiguous `abstain` wording inside `Category Rule`.

| Cohort / Scope | Baseline `v1/v2` Valid | Baseline `v1/v2` Abstained | Baseline `v1/v2` Failed | Remediated `v3` Valid | Remediated `v3` Abstained | Remediated `v3` Failed | Total Slots |
|---|---:|---:|---:|---:|---:|---:|---:|
| `judge_a` (`Qwen2.5-7B-Instruct`) | 233 | 63 | 4 | **236** | **64** | **0** | 300 |
| `judge_b` (`arcee-ai/AFM-4.5B`) | 290 | 0 | 10 | **298** | **1** | **1** | 300 |
| `judge_c` (`zai-org/glm-4-9b-chat-hf`) | 300 | 0 | 0 | **300** | **0** | **0** | 300 |
| **Total (`VALID + ABSTAINED + FAILED`)** | **823** | **63** | **14** | **834** | **65** | **1** | **900** |

- **13 / 14 failures resolved** (`11` valid classifications + `2` legitimate schema-compliant abstentions: `judge_a` on `v5_chl_0112`, `judge_b` on `v5_chl_0136`), with zero modification to the `823` original valid predictions or `63` original Qwen abstentions, and zero silent coercion of `"abstained"`.
- **1 remaining genuine failure:** `v5_chl_0193` on `judge_b` (`hinglish`), which reproduced `"predicted_category": "abstained"` across 3 attempts with exact validation error feedback ([failed_and_unresolved.json](file:///C:/Users/avira/Desktop/NEXUS-SLM/evaluation/ai_judge/full_300_v3/failed_and_unresolved.json)).

### 2. Reconciled Agreement & Finalist Comparisons (`full_300_v3`)

- **Vote Completeness per Task (`N = 300`):** `235` complete 3-judge triples (`64` EN, `89` HI, `82` HG), `63` cases with one abstention, `1` case with one failure (`v5_chl_0193` on `judge_b`), and `1` case with multiple missing responses (`2` abstentions on `v5_chl_0136`: total `63 + 2 = 65` abstentions).
- **Complete 3-Judge Fleiss' $\kappa$ (`n = 235`, zero imputation):**
  - `category`: **0.5539** (`95% CI [0.4934, 0.6098]`, `observed_agreement = 0.6028`) — Unanimous `111/235`, 2/3 majority `92/235`, 3-way disagreement `32/235`.
  - `priority`: **0.2596** (`95% CI [0.1919, 0.3301]`) — Unanimous `78/235`, 2/3 majority `143/235`, 3-way disagreement `14/235`.
  - `requires_human`: **0.3612** (`95% CI [0.2728, 0.4417]`) — Unanimous `125/235`, 2/3 majority `110/235`, 3-way disagreement `0/235`.
- **Pairwise Category Cohen's $\kappa$:** `judge_a vs judge_b = 0.5613` (`n=235`), `judge_a vs judge_c = 0.5750` (`n=236`), `judge_b vs judge_c = 0.5114` (`n=298`).
- **Four Finalists vs AI Majority (`n = 236`) & Unverified Upstream (`n = 300`, `98` Banking77 + `202` Curated/Synthetic):**
  - `hing_roberta_cls`: vs AI Majority Cat Acc **`0.5890`** (`Macro-F1 = 0.5790`); vs Upstream All-300 **`0.7233`** (`Banking77 n=98: 0.8673`, `Curated n=202: 0.6535`).
  - `muril_cls`: vs AI Majority **`0.5932`** (`Macro-F1 = 0.5736`); vs Upstream All-300 **`0.7100`** (`0.8061` / `0.6634`).
  - `dual_stream_gated_muril`: vs AI Majority **`0.5636`** (`Macro-F1 = 0.5376`); vs Upstream All-300 **`0.7367`** (`0.8571` / `0.6782`).
  - `dual_stream_concat_muril`: vs AI Majority **`0.5805`** (`Macro-F1 = 0.5587`); vs Upstream All-300 **`0.7233`** (`0.8367` / `0.6683`).
  - Paired McNemar tests (`hing_roberta_cls` vs the other 3 finalists) show no statistically significant accuracy difference on `n=236` (`p >= 0.36`) or `n=300` (`p >= 0.65`).

---

## Section B — Objective B: Independent Human Evaluation Readiness (`GAP-02`)

Artifact directory: [evaluation/human_evaluation/final_collection/](file:///C:/Users/avira/Desktop/NEXUS-SLM/evaluation/human_evaluation/final_collection/human_collection_status.json)

- **Protocol & Schema Verification ([dataset_and_protocol_verification.json](file:///C:/Users/avira/Desktop/NEXUS-SLM/evaluation/human_evaluation/final_collection/dataset_and_protocol_verification.json)):**
  - `evaluation/annotation_dataset_template.csv` verified at `300` unique samples (`100` English, `100` Hindi, `100` Hinglish; `70` `natural_test` + `230` `multilingual_test`), SHA-256 `7eecf260d4c758e6c359a5bed0c1d7ab4ed753307cfcf36257e42fb498bdd0bc`. Note: `195` sample IDs overlap with `clean_full_v1`, while `clean_full_v1` replaced `105` third-party restricted IDs (`v5_ml_fk_hg_*`) prior to Kaggle upload.
  - Deterministic `PrivacyRedactor` scan over all `300` `anonymized_ticket` rows detected **`0` PII regex triggers**.
  - SQLite canonical store (`evaluation/annotation_dataset_template.sqlite3`) audit chain integrity verified (`valid = true`, `entries = 1`).
- **Reviewer Onboarding & Security Operations Package:**
  - [REVIEWER_ONBOARDING_PROGRAM.md](file:///C:/Users/avira/Desktop/NEXUS-SLM/evaluation/human_evaluation/final_collection/REVIEWER_ONBOARDING_PROGRAM.md): Recruitment notice, invitation email template, eligibility & bilingual fluency criteria, NDA/confidentiality/no-AI consent terms, and freshly authored synthetic calibration examples (zero leaked test ground truth).
  - [HTTPS_ACCESS_AND_SECURITY_RUNBOOK.md](file:///C:/Users/avira/Desktop/NEXUS-SLM/evaluation/human_evaluation/final_collection/HTTPS_ACCESS_AND_SECURITY_RUNBOOK.md): TLS reverse proxy checklist, per-reviewer bearer token RBAC (`reviewer`/`adjudicator`/`admin`), blind field filtering verification, and DB COI constraints (`annotator_a_id != annotator_b_id`, LLM ID regex rejection).
  - [assignment_design_report.json](file:///C:/Users/avira/Desktop/NEXUS-SLM/evaluation/human_evaluation/final_collection/assignment_design_report.json): `300 x 2 = 600` submission rostering design for 4–6 reviewers + 1–2 independent adjudicators.
- **Explicit Remaining External Dependency:**
  - **`GAP-02 = NOT_COMPLETED` (`0 / 300` paired external annotations; `0` onboarded human reviewers or adjudicators).** Completion requires recruiting real external bilingual human evaluators outside this agent's reach.

---

## Section C — Objective C: `hing_roberta_cls` Error Analysis, Kaggle T4 Study & `G1–G8` Audit

Study artifacts: [experiments/artifacts/research_v5/final_promotion_study/](file:///C:/Users/avira/Desktop/NEXUS-SLM/experiments/artifacts/research_v5/final_promotion_study/promotion_gate_assessment.json)  
All `G1–G8` thresholds remain strictly unchanged. All model training ran exclusively on Kaggle Tesla T4 via [run_hing_roberta_promotion_study.py](file:///C:/Users/avira/Desktop/NEXUS-SLM/scripts/training/run_hing_roberta_promotion_study.py).

### 1. Root-Cause Error Analysis ([g2_error_analysis.json](file:///C:/Users/avira/Desktop/NEXUS-SLM/experiments/artifacts/research_v5/final_promotion_study/g2_error_analysis.json))

- **Severe Training Imbalance:** `multilingual/train.jsonl` has only `277` samples (`14.57%`) vs `1,624` English-only `natural/train.jsonl` (`85.43%`), leaving tail multilingual categories with only `7–23` training rows (`account_access=7`, `order_cancel=9`, `order_tracking=11`, `refund_request=16`, `payment_failure=18`).
- **5-Seed Error Breakdown (`v5_multilingual_test`, baseline `0.7347 ± 0.0160`):**
  - By language (`mean ± std`): Hinglish `0.6932 ± 0.0179` (`27.27%` error rate), English `0.7285 ± 0.1017`, Hindi `0.7370 ± 0.0487`.
  - By provenance (`mean ± std`): `real_public_only (n=73)` = **`0.6461 ± 0.0283`** vs `curated_stress (n=117)` = `0.7517 ± 0.0236`.
  - Worst categories across 5 seeds: `refund_request` (`0.4780`), `order_cancel` (`0.5926`), `account_access` (`0.6200`), `order_tracking` (`0.6469`), `payment_failure` (`0.6665`).

### 2. Validation-Only Controlled Screening (`seed = 42`, Kaggle T4, Zero Test Peeking)

| Study Arm | Configuration | `v5_natural_val` Macro-F1 | `v5_multilingual_val` Macro-F1 | Balanced Val F1 | Train Time (s) |
|---|---|---:|---:|---:|---:|
| `arm0_baseline_lora_r16` | 1x ML, LoRA r=16, 6 ep, len=128 | 0.7516 | 0.7145 | 0.7330 | — |
| `arm1_ml4x_classbal_lora_r16_ep8` | 4x ML, class-balanced CE, LoRA r=16, 8 ep | 0.7493 | 0.8149 | 0.7821 | — |
| `arm2_ml4x_hardneg_lora_r16_ep8` | 4x ML, hard-neg sampling + class-bal, LoRA r=16 | 0.7623 | 0.8200 | 0.7912 | — |
| `arm3_ml4x_full_ft_ep6` | 4x ML, full fine-tune (lr=4e-5), 6 ep | 0.7595 | **0.8376** | 0.7985 | — |
| **`arm4_ml5x_full_ft_ep8` (Winner)** | **5x ML, full fine-tune (lr=4e-5), 8 ep, len=160** | **0.8044** | 0.8256 | **0.8150** | **310.68** |

### 3. Locked 5-Seed Test Comparison (`[7, 42, 99, 1337, 2026]`)

| Split / Metric (5-Seed Mean) | Baseline `hing_roberta_cls` | Candidate `arm4_ml5x_full_ft_ep8` | Delta | Notes |
|---|---:|---:|---:|---|
| `v5_natural_test` Macro-F1 (`N=750`) | `0.8657 ± 0.0049` | **`0.8809 ± 0.0034`** | `+0.0152` | Seed=42 McNemar vs SVM `p = 1.01e-5`; vs baseline `p = 0.0428` |
| `v5_multilingual_test` Macro-F1 (`N=190`) | `0.7347 ± 0.0160` | **`0.7804 ± 0.0206`** | **`+0.0457`** | Seed=42 McNemar vs baseline `p = 0.0872`; still `< 0.85` (`-0.0696`) |
| — `english` / `hindi` / `hinglish` Macro-F1 | `0.7285` / `0.7370` / `0.6932` | **`0.7680` / `0.7629` / `0.7625`** | `+0.0395` / `+0.0259` / **`+0.0693`** | Hinglish improved strongly (`0.6932 -> 0.7625`) |
| — `real_public_only` / `curated_stress` | `0.6461` / `0.7517` | **`0.7010` / `0.7883`** | `+0.0549` / `+0.0366` | Both provenance slices improved |
| `v5_unseen_org` Macro-F1 (`N=270`) | `0.8054 ± 0.0404` | **`0.8411 ± 0.0309`** | `+0.0357` | Strong OOD org generalization |
| `v5_future_time` Macro-F1 (`N=197`) | `0.4017 ± 0.0299` | **`0.4174 ± 0.0278`** | `+0.0157` | Exceeds classical SVM (`0.2943`) |
| `v5_natural_test` ECE / AURC | `0.0307` / `0.0360` | `0.0427` / `0.0352` | `+0.0120` / `-0.0008` | Both remain `<= 0.05` (`G4` PASS on natural test) |
| `hr70_challenge` Safety FNs per seed | **`[0, 0, 0, 0, 0]`** | `[1, 1, 0, 1, 1]` | Regression (`+1` FN in 4/5 seeds) | **Negative finding:** 5x ML upsampling degraded `hr70` zero-FN guarantee (`G5` FAIL for candidate) |
| CPU Inference P95 (`seed=42`, Kaggle Xeon) | `122.78 ms` | `125.79 ms` (`P50=69.21 ms`) | `+3.01 ms` | Both `<= 150 ms` (`G6` PASS) |

### 4. Unchanged Promotion Gate Verdict (`G1–G8`)

Both `hing_roberta_cls` (baseline) and `arm4_ml5x_full_ft_ep8` remain **`EXPERIMENTAL_NOT_PROMOTED`**:
- **G1 (Natural Superiority vs SVM + McNemar):** PASS (`0.8809`, `p = 1.01e-5`; baseline `0.8657`, `p = 0.0022`).
- **G2 (OOD Policy & `>= 0.85` Multilingual Goal):** OOD policy PASS (`unseen_org=0.8411`, `future_time=0.4174`); **Program `0.85` Multilingual Goal FAILED** (`0.7804`, gap `-0.0696` — requires genuinely larger multilingual labeled data rather than duplicating `277` rows).
- **G3 (Multilingual Script Transfer):** Policy `>= 0.45` floor PASS across EN/HI/HG/Mixed-Script.
- **G4 (Natural Calibration `ECE <= 0.05, AURC <= 0.050`):** PASS (`0.0427` / `0.0352`; multilingual ECE `0.0620`).
- **G5 (Critical Safety & Red-Team):** Baseline `0/70` `hr70` FNs across 5 seeds; `arm4` regressed to `1` FN on 4/5 seeds (FAIL for `arm4`).
- **G6 (Latency `P95 <= 150 ms`):** PASS (`125.79 ms` on Kaggle Xeon for `arm4`; `122.78 ms` baseline).
- **G7 (5-Seed Reproducibility):** PASS (`[7, 42, 99, 1337, 2026]` complete).
- **G8 (External Human Eval & Live Shadow Pilot):** **FAIL / BLOCKED EXTERNALLY** (`0 / 300` human pairs; `0` live tickets).

---

## Section D — Research Limitations & Remaining External Dependencies

1. **Multilingual Corpus Bottleneck:** Simply upsampling `277` multilingual training tickets (`arm4`) lifted Hinglish Macro-F1 by `+0.0693` and overall `v5_multilingual_test` by `+0.0457`, yet plateaued at `0.7804` (`< 0.85`) and induced `1` FN in `hr70_challenge` on 4/5 seeds—showing that authentic new labeled multilingual & safety-critical examples (plus combined `multilingual + safety` calibration/upsampling) are required before re-proposing a promotion candidate.
2. **Temporal Shift (`v5_future_time` = `0.4174`):** Future-time domain shift remains steep relative to `v5_natural_test` (`0.8809`).
3. **LLM Judge Limitations:** `full_300_v3` achieved `899/900` non-failed responses (`834` valid + `65` legitimate abstentions, `$0.00`), leaving `1` persistent AFM schema failure (`v5_chl_0193`) and moderate inter-judge agreement (`kappa = 0.5539`), confirming AI judges are diagnostic surrogates, not gold human truth.
4. **Unresolved External Dependencies:** Independent external human evaluators (`0/300` -> target `300`) and authorized live production ticketing integration (`0` -> target `5,000` tickets / 14 days).

---

## Honest Completion Dashboard

| Programme Track | Status | Verified Quantitative Outcome | Blocking Factor (if not done) |
|---|---|---|---|
| **Objective A (`GAP-02A` Failure Closure)** | **COMPLETED** | `834` VALID + `65` ABSTAINED + `1` FAILED = `900` (`13/14` fixed; `$0.00`) | None (`v5_chl_0193` on `judge_b` legitimately stays `1` documented schema failure) |
| **Objective B (`GAP-02` Human Evaluation)** | **INFRASTRUCTURE_AND_ONBOARDING_READY; COLLECTION_NOT_COMPLETED** | `0 / 300` external paired annotations; `0` real reviewers; `0` PII triggers | Requires recruiting & onboarding genuine external bilingual annotators |
| **Objective C (`hing_roberta_cls` Promotion Study)** | **COMPLETED_EXPERIMENTAL_NOT_PROMOTED** | Multilingual Macro-F1 `0.7347 -> 0.7804` (`+0.0457`); Natural `0.8657 -> 0.8809`; **Not Promoted** | Multilingual `< 0.85` (`-0.0696`), `arm4` `hr70` `1` FN regression, `G8 = 0/300` human / `0` live pilot |
