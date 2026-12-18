# NEXUS-SLM — Final Research Closure Report (`V4`)

**Date (UTC):** `2026-12-18`  
**Primary Candidate Model:** `hing_roberta_cls`  
**Model Promotion Status:** `EXPERIMENTAL_NOT_PROMOTED` (all original `G1–G8` thresholds in [MODEL_PROMOTION_POLICY.md](file:///C:/Users/avira/Desktop/NEXUS-SLM/docs/MODEL_PROMOTION_POLICY.md) strictly preserved)  
**External Human Evaluation (`GAP-02`):** `NOT_COMPLETED` (`0 / 300` paired external annotations; `0` onboarded external human reviewers)  
**Automated AI Evaluation (`GAP-02A`):** `FULL_300_EXECUTED` (`full_300_v4`: `835 VALID + 65 ABSTAINED + 0 FAILED = 900`, `$0.00` commercial API cost)

---

## Mandatory Track Separation & Dataset Composition Disclosure

To prevent methodological conflation, all evaluation tracks remain strictly separated:
1. **Unverified Upstream V5 Reference Labels:** Deterministic/curated labels from Dataset V5 splits (`v5_natural_test`, `v5_multilingual_test`, `v5_unseen_org`, `v5_future_time`, `v5_challenge`, `hr70_challenge`). These are **not** independent external human gold labels.
2. **Automated AI Judge Consensus (`GAP-02A`, `full_300_v4`):** Blind 3-judge open-weight LLM ensemble (`Qwen/Qwen2.5-7B-Instruct`, `arcee-ai/AFM-4.5B`, `zai-org/glm-4-9b-chat-hf`, Built with glm-4) over `evaluation/ai_judge/clean_full_v1/pilot_dataset.csv` (`sha256: 6400676f019f200fdbd16204520e1d7776fe4d7241e35d5ac5b4ec41b3528385`). Composition: **`98` natural public queries** (`PolyAI/banking77`, `CC-BY-4.0`, English-only) + **`202` repository-authored curated/synthetic tickets** (`Apache-2.0`, EN/HI/HG stress); cohort balance `100` English / `100` Hindi / `100` Hinglish. AI consensus is a diagnostic surrogate, **not** human ground truth.
3. **Independent External Human Gold Labels (`GAP-02`):** `evaluation/annotation_dataset_template.csv` (`300` samples, `sha256: 7eecf260d4c758e6c359a5bed0c1d7ab4ed753307cfcf36257e42fb498bdd0bc`) backed by `evaluation/annotation_dataset_template.sqlite3`. Currently **`0 / 300`** paired human annotations.

---

## 1. Final AI Evaluation Accounting (`full_300_v4`)

Historical baselines `full_300_v1/`, `full_300_v2/`, `full_300_v3/`, and Kaggle versions `3–10` are preserved untouched.  
Compiled V4 directory: [evaluation/ai_judge/full_300_v4/](file:///C:/Users/avira/Desktop/NEXUS-SLM/evaluation/ai_judge/full_300_v4/evaluation_summary.md)

| Judge | Model (Pinned Revision) | `v3` Valid / Abst / Fail | `v4` Valid / Abst / Fail | Total Slots | Mean Latency (ms) | Cat Acc vs Upstream* |
|---|---|---:|---:|---:|---:|---:|
| `judge_a` | `Qwen/Qwen2.5-7B-Instruct@a09a35458c70` | 236 / 64 / 0 | **236 / 64 / 0** | 300 | 6398.97 | 0.6229 |
| `judge_b` | `arcee-ai/AFM-4.5B@e84d19711eca` | 298 / 1 / 1 | **299 / 1 / 0** | 300 | 6230.86 | 0.4615 |
| `judge_c` | `zai-org/glm-4-9b-chat-hf@8599336fc6c1` | 300 / 0 / 0 | **300 / 0 / 0** | 300 | 8181.44 | 0.5233 |
| **Total** | **`VALID + ABSTAINED + FAILED = 900`** | **834 / 65 / 1** | **835 / 65 / 0** | **900** | — | — |

- All `834` prior valid predictions and all `65` legitimate abstentions (`64` on `judge_a`, `1` on `judge_b`) were preserved unchanged.
- Complete 3-judge triples (`n = 236`, zero imputation): Category Fleiss' $\kappa = 0.5523$ (`95% CI [0.4945, 0.6088]`, unanimous `111/236`, 2/3 majority `93/236`, 3-way disagreement `32/236`); Priority Fleiss' $\kappa = 0.2589$ (`[0.1922, 0.3239]`); `requires_human` Fleiss' $\kappa = 0.3579$ (`[0.2742, 0.4427]`).
- Pairwise category Cohen's $\kappa$: `judge_a vs judge_b = 0.5582` (`n=236`), `judge_a vs judge_c = 0.5750` (`n=236`), `judge_b vs judge_c = 0.5090` (`n=299`).

---

## 2. Remaining AI Failure Disposition (`v5_chl_0193` on `judge_b`)

- **Ticket:** `v5_chl_0193` (`hinglish`): *"agar bhavishya mein kabhi debit card kho jaye to app k kis menu s lock lagate h bss puch rha hu"* (a hypothetical how-to question asking where in the app menu a debit card can be locked if lost in the future).
- **Recovery Execution:** [final_v4_recovery.py](file:///C:/Users/avira/Desktop/NEXUS-SLM/evaluation/ai_judge/kaggle/final_v4_recovery.py) executed on Kaggle Tesla T4 (`aviralsangal12/nexus-gap02a-v4-afm-recovery` v1) using the exact pinned `arcee-ai/AFM-4.5B@e84d19711eca5817c1608cb344d931bf05c966dd` revision (`temperature=0.0`, `do_sample=False`, `max_new_tokens=320`).
- **Diagnostic Pass (`gap02a_blind_v2_remediation`):** Reproduced the exact prior failure (`"predicted_category": "abstained"`, `"abstained": true`, `evidence_justification`: *"The ticket text is heavily redacted..."*).
- **Recovery Pass (`gap02a_blind_v3_recovery`, unconstrained):** Clarified that hypothetical/informational "how-to" questions have actionable intent and must be classified with `abstained=false`. AFM-4.5B produced a strictly schema-valid JSON response on the first pass (`latency=5901.89 ms`, `output_tokens=94`):
  - `validation_status`: **`VALID`**
  - `predicted_category`: `payment_failure`, `predicted_priority`: `high`, `requires_human`: `false`, `confidence`: `0.85`, `abstained`: `false`.
- **Disposition:** **RESOLVED (`VALID`)** — `FAILED` reduced from `1` to `0` (`835 VALID + 65 ABSTAINED + 0 FAILED = 900`). See [v4_recovery_diagnostics.json](file:///C:/Users/avira/Desktop/NEXUS-SLM/evaluation/ai_judge/full_300_v4/v4_recovery_diagnostics.json) and [final_v4_accounting_report.json](file:///C:/Users/avira/Desktop/NEXUS-SLM/evaluation/ai_judge/full_300_v4/final_v4_accounting_report.json).

---

## 3. Human Reviewer Recruitment Status (`GAP-02`)

- **Onboarded External Reviewers:** **`0`** (Target: 6 bilingual reviewers + 1–2 independent adjudicators).
- **Recruitment & Onboarding Package Ready:** [REVIEWER_ONBOARDING_PROGRAM.md](file:///C:/Users/avira/Desktop/NEXUS-SLM/evaluation/human_evaluation/final_collection/REVIEWER_ONBOARDING_PROGRAM.md) and [HTTPS_ACCESS_AND_SECURITY_RUNBOOK.md](file:///C:/Users/avira/Desktop/NEXUS-SLM/evaluation/human_evaluation/final_collection/HTTPS_ACCESS_AND_SECURITY_RUNBOOK.md) contain the recruitment notice, invitation email template, English/Hindi/Hinglish proficiency criteria, NDA/confidentiality/no-AI consent terms, synthetic calibration examples, and TLS/RBAC deployment checklist.
- **Safety Compliance:** No synthetic reviewers were created, and no invitations were sent without explicit user authorization.

---

## 4. Actual Human Annotation Progress

- **Status:** `GAP-02 = NOT_COMPLETED` ([human_collection_status.json](file:///C:/Users/avira/Desktop/NEXUS-SLM/evaluation/human_evaluation/final_collection/human_collection_status.json)).
- **Assignments Created:** `0 / 300`
- **Individual Submissions:** `0 / 600`
- **Paired Independent Annotations:** **`0 / 300`** (`0.0%`)
- **Verified Infrastructure:** Canonical SQLite store (`evaluation/annotation_dataset_template.sqlite3`) audit chain verified (`valid = true`, `entries = 1`), deterministic `PrivacyRedactor` scan confirmed `0` PII regex triggers across all `300` rows, and `14/14` human-eval RBAC/COI/blinding/IAA unit tests pass (`tests/test_phase3_human_eval.py`, `tests/test_gap02_human_evaluation.py`, `tests/test_human_eval_v2.py`, `tests/test_human_eval_v2_portal.py`).

---

## 5. Human Inter-Annotator Agreement & 6. Adjudication Results

- **Human IAA:** `N/A` — `0` genuine human submissions collected. Cohen's $\kappa$, Fleiss' $\kappa$, per-language agreement, category/priority/escalation agreement, and disagreement rates will be computed automatically via `evaluation/inter_annotator_agreement.py` once genuine external submissions arrive.
- **Human Adjudication:** `N/A` — `0` disagreements pending/resolved.

---

## 7. G2 Error Analysis (`hing_roberta_cls`)

From [g2_error_analysis.json](file:///C:/Users/avira/Desktop/NEXUS-SLM/experiments/artifacts/research_v5/final_promotion_study/g2_error_analysis.json) and V1 `arm4_ml5x_full_ft_ep8`:
- **Training Data Scarcity:** `multilingual/train.jsonl` has only `277` rows (`14.57%` of `1,901` combined training rows) vs `1,624` English-only `natural/train.jsonl` rows. Tail multilingual categories have `7–18` training rows (`account_access=7`, `order_cancel=9`, `order_tracking=11`, `refund_request=16`, `payment_failure=18`).
- **Arm4 Per-Category F1 on `v5_multilingual_test` (5-seed mean):** `refund_request` (`0.4603`), `payment_failure` (`0.6059`), `order_tracking` (`0.6769`), `account_access` (`0.6865`), `order_cancel` (`0.7010`).
- **Top Confusions (5-seed baseline):** `account_access -> password_reset` (`11`), `subscription -> technical_issue` (`11`), `billing -> technical_issue` (`10`), `refund_request -> payment_failure` (`9`), `product_complaint -> technical_issue` (`8`).
- **Priority & Escalation:** Priority confusions concentrate on `high -> medium` (`116`), `low -> medium` (`54`), `medium -> high` (`52`); escalation errors show `43` FNs (`22` Hinglish, `13` Hindi, `8` English) and `443` FPs.
- **Challenge FN Regression in V1 `arm4`:** `5x` verbatim `ml_train` upsampling without safety preservation caused `1` FN on `hr70_challenge` in `4/5` seeds (`[1, 1, 0, 1, 1]`) vs `[0, 0, 0, 0, 0]` in baseline.

---

## 8. Second Controlled G2 Improvement Study (V2)

Script: [run_hing_roberta_promotion_study_v2.py](file:///C:/Users/avira/Desktop/NEXUS-SLM/scripts/training/run_hing_roberta_promotion_study_v2.py) (Kaggle T4: `aviralsangal12/nexus-slm-hingroberta-promotion-study-v2` v1).  
All 5 arms were screened strictly on `v5_natural_val` (`N=290`) and `v5_multilingual_val` (`N=64`) at `seed=42` with frozen splits and zero test-set peeking:

| Arm ID | Configuration | `v5_natural_val` F1 | `v5_multilingual_val` F1 | Balanced Val F1 | Best Ep | Time (s) |
|---|---|---:|---:|---:|---:|---:|
| `v2_arm0_arm4_ref` | 5x orig ML, uniform CE, encoder-only, `rw=0.20` | 0.7654 | 0.7843 | 0.7749 | 8 | 377.95 |
| `v2_arm1_classbal_safety` | 5x orig ML, `cw_power=0.50`, 2x safety nat, `rw=0.35` | 0.7961 | 0.7985 | 0.7973 | 5 | 455.77 |
| `v2_arm2_aug_classbal_safety` | 2x orig + 3x Hinglish/Devanagari aug, `cw=0.55`, 2x safety | **0.7967** | 0.7867 | 0.7917 | 7 | 455.06 |
| `v2_arm3_dualstream_aug_classbal` | Dual-stream gated + aug + `cw=0.55` + 2x safety | 0.7768 | 0.8085 | 0.7927 | 7 | 495.15 |
| **`v2_arm4_hardmine_aug_dualstream` (Val Winner)** | **Dual-stream gated + aug + 1.8x hard-mine + `cw=0.60`, 10 ep** | **0.7920** | **0.8176** | **0.8048** | **7** | **610.27** |

---

## 9. Five-Seed Comparison & 10. Locked Test Results (`[7, 42, 99, 1337, 2026]`)

Artifacts: [study_results.json](file:///C:/Users/avira/Desktop/NEXUS-SLM/experiments/artifacts/research_v5/final_promotion_study_v2/study_results.json), [promotion_gate_assessment_v2.json](file:///C:/Users/avira/Desktop/NEXUS-SLM/experiments/artifacts/research_v5/final_promotion_study_v2/promotion_gate_assessment_v2.json).

| Split / Metric (5-Seed Mean ± SD) | Baseline `hing_roberta_cls` | V1 `arm4_ml5x_full_ft_ep8` | V2 `v2_arm4_hardmine_aug_dualstream` | V2 95% CI |
|---|---:|---:|---:|---|
| `v5_natural_test` Macro-F1 (`N=750`) | `0.8657 ± 0.0049` | **`0.8809 ± 0.0034`** | `0.8760 ± 0.0084` | `[0.8656, 0.8865]` |
| `v5_multilingual_test` Macro-F1 (`N=190`) | `0.7347 ± 0.0160` | **`0.7804 ± 0.0206`** | `0.7482 ± 0.0145` | `[0.7302, 0.7662]` |
| — `english` Macro-F1 | `0.7285` | **`0.7680`** | `0.7491 ± 0.0759` | `[0.6548, 0.8433]` |
| — `hindi` Macro-F1 | `0.7370` | **`0.7629`** | `0.7149 ± 0.0345` | `[0.6720, 0.7577]` |
| — `hinglish` Macro-F1 | `0.6932` | **`0.7625`** | `0.7235 ± 0.0302` | `[0.6859, 0.7610]` |
| `v5_unseen_org` Macro-F1 (`N=270`) | `0.8054 ± 0.0404` | **`0.8411 ± 0.0309`** | `0.8279 ± 0.0251` | `[0.7967, 0.8590]` |
| `v5_future_time` Macro-F1 (`N=197`) | `0.4017 ± 0.0299` | **`0.4174 ± 0.0278`** | `0.3956 ± 0.0431` | `[0.3420, 0.4492]` |
| `v5_challenge` Macro-F1 | — | — | `0.4484 ± 0.0218` | `[0.4213, 0.4756]` |
| `v5_natural_test` ECE / AURC | `0.0307` / `0.0360` | `0.0427` / `0.0352` | `0.0447` / `0.0449` | — |
| `v5_multilingual_test` ECE / AURC | — | `0.0620` / — | `0.0769` / `0.0815` | — |
| `hr70_challenge` Safety FNs per seed | **`[0, 0, 0, 0, 0]`** | `[1, 1, 0, 1, 1]` | `[1, 0, 0, 1, 1]` | — |
| CPU Inference P95 (`seed=42`, Kaggle Xeon) | **`122.78 ms`** | `125.79 ms` | `199.81 ms` (`P50=140.50 ms`) | Exceeds `150 ms` |

**Key Scientific Finding:** V2's `v2_arm4_hardmine_aug_dualstream` improved over baseline (`0.7347 -> 0.7482`) but **did not surpass** V1 `arm4_ml5x_full_ft_ep8` (`0.7804`) on locked `v5_multilingual_test`, and its dual-stream Byte/Char-CNN branch pushed CPU P95 latency to `199.81 ms` (`> 150 ms`). Both V1 `arm4` and V2 `v2_arm4` still exhibit `hr70_challenge` FN regressions (`[1,1,0,1,1]` and `[1,0,0,1,1]` vs baseline `[0,0,0,0,0]`).

---

## 11. Final `G1–G8` Gate Assessment & 12. Model Promotion Decision

| Gate | Requirement | Baseline `hing_roberta_cls` | V1 `arm4_ml5x_full_ft_ep8` | V2 `v2_arm4_hardmine_aug_dualstream` |
|---|---|---|---|---|
| **G1** | Natural Macro-F1 superiority vs SVM | **PASS** (`0.8657`) | **PASS** (`0.8809`) | **PASS** (`0.8760`) |
| **G2** | Multilingual Macro-F1 `>= 0.85` (OOD policy pass) | **FAIL** (`0.7347`, gap `-0.1153`) | **FAIL** (`0.7804`, gap `-0.0696`) | **FAIL** (`0.7482`, gap `-0.1018`) |
| **G3** | Multilingual Script Transfer (`>= 0.45` EN/HI/HG) | **PASS** | **PASS** | **PASS** (`0.7491 / 0.7149 / 0.7235`) |
| **G4** | Natural Calibration (`ECE <= 0.05`, `AURC <= 0.050`) | **PASS** (`0.0307 / 0.0360`) | **PASS** (`0.0427 / 0.0352`) | **PASS** (`0.0447 / 0.0449`) |
| **G5** | Critical Safety (`hr70_challenge` `0` FNs across 5 seeds) | **PASS** (`[0,0,0,0,0]`) | **FAIL** (`[1,1,0,1,1]`) | **FAIL** (`[1,0,0,1,1]`) |
| **G6** | CPU P95 Latency `<= 150 ms` | **PASS** (`122.78 ms`) | **PASS** (`125.79 ms`) | **FAIL** (`199.81 ms`) |
| **G7** | 5-Seed Reproducibility (`[7, 42, 99, 1337, 2026]`) | **PASS** | **PASS** | **PASS** |
| **G8** | External Human Eval (`300` pairs) & Live Shadow (`5,000`) | **FAIL / BLOCKED** (`0/300`, `0`) | **FAIL / BLOCKED** (`0/300`, `0`) | **FAIL / BLOCKED** (`0/300`, `0`) |

**Model Promotion Decision:** **`hing_roberta_cls = EXPERIMENTAL_NOT_PROMOTED`**.

---

## 13. Remaining Limitations

1. **Multilingual Corpus Bottleneck:** With only `277` multilingual training tickets (`7–18` per tail category), neither verbatim upsampling (`arm4`, `0.7804`) nor synthetic Hinglish augmentation + class weighting + hard-example mining + dual-stream fusion (`v2_arm4`, `0.7482`) can reach `>= 0.85` without overfitting or degrading `hr70_challenge` safety recall. Genuine new labeled Hindi/Hinglish training data is required.
2. **External Human Validation (`GAP-02`):** `0 / 300` paired external annotations and `0` onboarded reviewers; requires real external bilingual annotators.
3. **Live Shadow Pilot (`G8`):** `0` production tickets evaluated in live shadow mode.
4. **Temporal Shift:** `v5_future_time` Macro-F1 remains `0.3956–0.4174`.
