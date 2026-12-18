# NEXUS-SLM — Final Research Completion & Programme Readiness Report (Phases 0–8)

- **Generated (UTC):** `2026-12-16`
- **Repository:** `https://github.com/ASstyles/NEXUS-SLM` (`feat/nexus-slm-final-evidence-closure`)
- **Primary Candidate Model:** `hing_roberta_cls` — Status: **`EXPERIMENTAL_NOT_PROMOTED`**
- **Track Governance:**
  - `GAP-02` (Independent Human Evaluation): **`NOT_COMPLETED` (`0 / 300` paired external annotations)**
  - `GAP-02A` (Automated Multi-Judge AI Evaluation): **`IMPLEMENTATION_COMPLETE`** (`SYNTHETIC_KAGGLE_QUALIFICATION = COMPLETED` at v5; full 300-sample remote execution `BLOCKED_EXTERNAL_AUTHORIZATION`)
  - **Model Promotion Gates (`G1–G8`):** Unchanged
  - **Model Attribution:** **Built with glm-4** (`zai-org/glm-4-9b-chat-hf`, `glm-4-9b-license`: academic research permitted; commercial use requires registration); `Qwen/Qwen2.5-7B-Instruct` (`Apache-2.0`); `arcee-ai/AFM-4.5B` (`Apache-2.0`).

---

## Executive Completion Matrix (Independent Programme Status)

| Programme Area | Status | Verified Count / Evidence | Blocker / Next Action |
|---|---|---|---|
| **1. AFM KV-Cache Optimization** | **COMPLETED & VERIFIED** | Kaggle `nexus-gap02a-afm-kv-profile` v1: `9/9` exact raw & structured match vs v5; **`8.66x` speedup** (`500.7366s -> 57.8486s`); `3.997 GB` peak VRAM | None (`use_cache: true` enabled on `judge_b`) |
| **2. Dataset Clearance (`clean_full_v1`)** | **COMPLETED & FROZEN** | `300 / 300` (`100` EN / `100` HI / `100` HG), `6400676f...28385`, `0` leakage, `0` PII triggers | None |
| **3. External Processing Auth** | **PENDING / FAIL-CLOSED** | `NEXUS_AI_JUDGE_EXTERNAL_PROCESSING_APPROVED=false` (unset) | Explicit researcher sign-off on data transfer to private Kaggle |
| **4. Full AI Evaluation (300 × 3)** | **BLOCKED AT PHASE 1** | `0 / 900` real-data AI predictions executed (`9/9 × 3 = 27` synthetic only at v5) | Blocked strictly by unset `NEXUS_AI_JUDGE_EXTERNAL_PROCESSING_APPROVED` |
| **5. Four-Model Prediction Coverage** | **COMPLETED LOCALLY (300/300)** | All `4` finalists @ `seed=42` (`195` preserved + `105` inferred) in `four_model_predictions_300.json` | Surrogate comparison awaits Phase 2 AI consensus (`0/300`) |
| **6. Human Annotation Collection** | **NOT_COMPLETED (`0 / 300`)** | Portal, SQLite store, RBAC, COI & blind queues verified (`0` live annotators, `0` submissions) | Recruit bilingual reviewers (2 EN, 2 HI, 2 HG + 1 adjudicator) |
| **7. Human Adjudication** | **NOT_COMPLETED (`0` resolved)** | Adjudication queue & immutable audit chain verified in `tests/test_gap02_human_evaluation.py` | Awaits paired human submissions |
| **8. Statistical Reporting** | **PARTIAL (V5 & Ref-Only Complete)** | 5-seed (`20/20`) CI matrix + `300/300` separated ref metrics complete; AI/Human CIs pending | Complete after Phase 2 & Phase 5 data collection |
| **9. Final Promotion Decision** | **`EXPERIMENTAL_NOT_PROMOTED`** | `G5` (`0/300` human) & `G2` (`v5_multilingual_test` < `0.85`) unsatisfied | Do not promote |

---

## 1. Phase 0 & 1 — Dataset Construction, Licensing, Privacy & Transfer Gate

- **Original Frozen Template (Preserved Untouched):** `evaluation/annotation_dataset_template.csv` (`300` rows, SHA-256 `7eecf260d4c758e6c359a5bed0c1d7ab4ed753307cfcf36257e42fb498bdd0bc`).
- **Clean 300-Sample Cohort (`evaluation/ai_judge/clean_full_v1/pilot_dataset.csv`):**
  - **SHA-256:** `6400676f019f200fdbd16204520e1d7776fe4d7241e35d5ac5b4ec41b3528385`
  - **Total / Cohorts:** `300` unique `sample_id`s, `300` unique normalized texts (`100` English, `100` Hindi, `100` Hinglish).
  - **Retained (`195`):** `37` EN (`35` `PolyAI/banking77`, `2` `curated_enriched_challenge_v5`), `80` HI (`Apache-2.0`), `78` HG (`Apache-2.0`).
  - **Excluded (`105` from Original 300):** `67` TWCS (`CC-BY-NC-SA-4.0` ShareAlike/personality uncertainties), `20` CFPB (bank/state/date/balance + `XXXX` narrative risks), `11` Flipkart (no declared repository license), `7` `ai4bharat/IndicSentiment` (missing repository license tag/file).
  - **Held-Out Replacements (`105`):** Deterministically selected by SHA-256 tie-break from unused held-out Dataset V5 splits: `+63` EN (`PolyAI/banking77`, `CC-BY-4.0`), `+20` HI (`curated_*`, `Apache-2.0`), `+22` HG (`curated_*`, `Apache-2.0`).
  - **Natural vs. Repository-Authored Disclosure:** Overall `clean_full_v1` contains **`98` real public `PolyAI/banking77` (`CC-BY-4.0`)** records (all in English) and **`202` repository-authored curated/synthetic (`Apache-2.0`)** records (`2` EN, `100` HI, `100` HG).
  - **Leakage & Privacy Screening:** `0` exact or near-duplicate (`SequenceMatcher >= 0.85`) matches against all Dataset V5 `train`/`val`/`cal` splits (`v5_nat_b77_test_00716` skipped at `0.853`), `0` internal near-duplicates (`v5_nat_b77_train_00212` skipped at `0.930` vs `00240`), `0` `PrivacyRedactor` regex triggers, and `PASSED_NO_REAL_PII` across local review of all `300` texts.
- **External Transfer Authorization Scope (If Approved Later):** Transfers ONLY anonymized `sample_id`, `cohort`, and `anonymized_ticket` via `build_blind_outbound_payload()` to private Kaggle execution containers (`aviralsangal12`, private visibility, outputs downloaded only to owner workspace, `"Built with glm-4"` preserved). Fails closed while `NEXUS_AI_JUDGE_EXTERNAL_PROCESSING_APPROVED=false`.

---

## 2. Phase 2 — Three-Judge AI Configuration & AFM Optimization Summary

- **Qualified Judges (`evaluation/ai_judge/judge_config.kaggle.yaml`):**
  1. `judge_a`: `Qwen/Qwen2.5-7B-Instruct` @ `a09a35458c702b33eeacc393d103063234e8bc28` (`Apache-2.0`, 4-bit NF4, FP16, `trust_remote_code=false`)
  2. `judge_b`: `arcee-ai/AFM-4.5B` @ `e84d19711eca5817c1608cb344d931bf05c966dd` (`Apache-2.0`, 4-bit NF4, FP16, `trust_remote_code=false`, `use_cache=true`)
  3. `judge_c`: `zai-org/glm-4-9b-chat-hf` @ `8599336fc6c125203efb2360bfaf4c80eef1d1bf` (`glm-4-9b-license` — **Built with glm-4**, 4-bit NF4, FP16, `trust_remote_code=false`)
- **Synthetic Qualification (Kaggle v5, `2 × Tesla T4`, `SYNTHETIC_QUALIFICATION_ONLY` — `27/27` Valid JSON, `0` Failures):**
  - `judge_a` (`Qwen2.5-7B-Instruct`): `9/9` valid JSON, category `1.0`, priority `0.6667`, escalation `0.8889`, avg latency `6,640.65 ms` (`59.7699s` total), peak `5.605 GB` allocated on `cuda:0`.
  - `judge_b` (`AFM-4.5B`, v5 `use_cache=False` baseline): `9/9` valid JSON, category `1.0`, priority `0.5556`, escalation `0.8889`, avg latency `55,636.91 ms` (`500.7366s` total, `1.76 tok/s`), peak `3.997 GB` allocated on `cuda:0`.
  - `judge_c` (`glm-4-9b-chat-hf`): `9/9` valid JSON, category `1.0`, priority `0.6667`, escalation `0.7778`, avg latency `8,390.63 ms` (`75.5196s` total), peak `6.735 GB` allocated on `cuda:0`.
- **AFM KV-Cache Optimization (`nexus-gap02a-afm-kv-profile` v1, `afm_kv_cache_profile_v1`):**
  - Enabling `use_cache=True` (`DynamicCache`) produced **`9/9` exact structured label matches** and **`9/9` exact raw text matches**, cutting 9-fixture inference wall time from **`500.7366s` to `57.8486s`** (**`8.66x` speedup**, `14.97 tok/s`), unchanged `3.997 GB` peak allocated VRAM, and `memory_released_cleanly: true`.
- **Full `clean_full_v1` AI Evaluation Metrics (`300 × 3 = 900`):** `0 / 900` executed (`BLOCKED_EXTERNAL_AUTHORIZATION`). Batch runner prepared at `evaluation/ai_judge/kaggle/submit_clean_full_evaluation.py`.

---

## 3. Phase 3 — Complete Four-Model Prediction Coverage (`300 / 300`, Local Frozen Checkpoints)

All four `seed=42` frozen checkpoints under `experiments/artifacts/research_v5/checkpoints/` were SHA-256 verified against `evidence/human_evaluation/gap02/frozen_model_predictions.json` (which remains untouched). Deterministic CPU inference (`torch.inference_mode()`, `max_len=128`, `max_bytes=512`, `max_chars=256`, `HumanEscalationPolicy.evaluate_escalation(..., inference_mode="neural", enforce_devanagari_fallback=False)`) covered all `300` rows, preserving the `195` retained predictions verbatim and filling the `105` missing replacement rows into `evaluation/ai_judge/clean_full_v1/four_model_predictions_300.json`.

| Finalist Model | Verified SHA-256 Prefix | Coverage | Retained Cat/Prio/Esc Reconciliation (`n=195`) | Natural `Banking77` Ref (`n=98` EN) Macro F1 / Acc | Curated Synthetic Ref (`n=202` EN/HI/HG) Macro F1 / Acc |
|---|---|---|---|---:|---:|
| `hing_roberta_cls` | `3b594a0a6935` | `300/300` | `195/195`, `195/195`, `194/195` (`max_dconf=0.0038`) | `0.7986` / `0.8673` | `0.6272` / `0.6535` |
| `muril_cls` | `ba01a48305f0` | `300/300` | `195/195`, `195/195`, `194/195` (`max_dconf=0.0023`) | `0.7400` / `0.8061` | `0.6388` / `0.6634` |
| `dual_stream_gated_muril` | `40b5888cca59` | `300/300` | `195/195`, `195/195`, `193/195` (`max_dconf=0.0033`) | `0.7921` / `0.8571` | `0.6389` / `0.6782` |
| `dual_stream_concat_muril` | `d865638f0491` | `300/300` | `195/195`, `195/195`, `193/195` (`max_dconf=0.0025`) | `0.7704` / `0.8367` | `0.6529` / `0.6683` |

> **Separated Comparison Safeguard:** The metrics above are **exclusively** against upstream deterministic / author-curated reference labels in `clean_full_v1`. They are **NOT** human-validated accuracy (`0/300`) and **NOT** surrogate AI consensus agreement (`0/300`). Model-vs-AI surrogate agreement remains uncomputed until Phase 2 runs under explicit authorization.

---

## 4. Historical Five-Seed Reproducibility, Calibration & Inference Summary (`evidence/experiments/`)

Across the completed `4 × 5 = 20` Kaggle T4 transformer matrix (`seeds = [7, 42, 99, 1337, 2026]`, `five_seed_report.md` & `statistical_validation_report.json`):

| Finalist Model | `v5_natural_test` Macro F1 (5-Seed Mean ± Std) | `v5_unseen_org` Macro F1 (Mean ± Std) | `v5_multilingual_test` Macro F1 (Mean ± Std) | `v5_challenge` Macro F1 (Mean ± Std) | Seed-42 Natural ECE / Brier / AURC | Natural P50 / P95 Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `hing_roberta_cls` | `0.8657 ± 0.0049` | `0.8054 ± 0.0404` | `0.7347 ± 0.0160` | `0.4306 ± 0.0236` | `0.0348` / `0.0886` / `0.0362` | `67.20 / 122.78` |
| `muril_cls` | `0.8431 ± 0.0080` | `0.7463 ± 0.0345` | `0.7322 ± 0.0179` | `0.4514 ± 0.0170` | `0.0303` / `0.0953` / `0.0410` | `66.65 / 110.67` |
| `dual_stream_gated_muril` | `0.8348 ± 0.0102` | `0.7395 ± 0.0201` | `0.7160 ± 0.0205` | `0.4290 ± 0.0106` | `0.0363` / `0.0991` / `0.0399` | `126.90 / 172.51` |
| `dual_stream_concat_muril` | `0.8385 ± 0.0091` | `0.7820 ± 0.0311` | `0.7177 ± 0.0362` | `0.4195 ± 0.0308` | `0.0494` / `0.0983` / `0.0413` | `123.71 / 167.35` |

- **GAP-03 ONNX CPU Latency Benchmark (`dual_stream_gated_muril`):** Satisfies `G6` (`<= 150 ms`) at `P95 = 92.794 ms` on `n = 1,000` local CPU tickets (`five_seed_report.md`).
- **Four Strictly Separated Evaluation Regimes (Never Merged):**
  1. Verified upstream reference (`v5_natural_test` `Banking77` / `clean_full_v1` EN `n=98`): Reported above separately (`0.8657` 5-seed Macro F1; `0.7986` Macro F1 on `clean_full_v1` EN slice for `hing_roberta_cls`).
  2. Author-curated labels (`v5_multilingual_test`, `v5_challenge`, `clean_full_v1` `n=202` HI/HG/EN): Reported above separately (`0.7347` V5 multilingual 5-seed mean; `0.6272` on `clean_full_v1` curated `n=202` slice).
  3. Model-versus-AI surrogate agreement: **Pending Phase 2 (`0/300`)**.
  4. Human-validated performance: **Pending Phase 5 (`0/300`)**.

---

## 5. Phases 4 & 5 — Human Evaluation Portal Readiness & Real Collection Status

- **Prepared & Verified Portal Components:** `evaluation/canonical_store.py`, `evaluation/annotation_dashboard.py`, `evaluation/inter_annotator_agreement.py`, `evaluation/ANNOTATOR_GUIDE.md`, `evaluation/ANNOTATION_ADMIN_GUIDE.md`, `evaluation/ANNOTATION_SECURITY.md`, and `evidence/human_evaluation/gap02/annotator_onboarding_checklist.json`.
- **Verified Safeguards (`tests/test_gap02_human_evaluation.py`):** Salted PBKDF2-HMAC-SHA256 tokens, RBAC role separation, conflict-of-interest `UNIQUE(sample_id, slot)` / `UNIQUE(sample_id, annotator_pseudonymous_id)` constraints, third-party adjudicator separation (`adjudicator_id not in {annotator_a, annotator_b}`), SHA-256 hash-chained `audit_log`, blind payload stripping (zero peer labels, zero model predictions, zero reference labels), and synthetic reviewer ID blocking.
- **Actual Live Reviewer Collection:** `0 / 300` paired human annotations, `0 / 600` individual submissions, `0` onboarded reviewers, `0` resolved adjudications (`BLOCKED_EXTERNAL_ANNOTATORS`). No synthetic human annotations were created.
- **Security Deployment Checklist:** When reviewers are onboarded, deploy behind HTTPS TLS termination with `--require-auth`, `NEXUS_ENFORCE_ADMIN_AUTH=true`, high-entropy `NEXUS_ADMIN_KEY`, and restricted SQLite ACLs.

---

## 6. Key Limitations & Promotion Decision

1. **External Authorization Pending (Phase 1 -> Phase 2):** `NEXUS_AI_JUDGE_EXTERNAL_PROCESSING_APPROVED` remains `false`; `0/900` real-data AI judge evaluations have executed.
2. **No Independent Human Ground Truth (Phase 5):** `0/300` paired human annotations exist (`GAP-02 = NOT_COMPLETED`).
3. **Hindi & Hinglish Domain Shift:** Clean Hindi (`100`) and Hinglish (`100`) cohorts in `clean_full_v1` are `100%` repository-authored curated/challenge records because unverified/unlicensed public consumer posts (`TWCS`, `Flipkart`, `IndicSentiment`, `CFPB`) were excluded for licensing/privacy integrity.
4. **Multilingual & Promotion Gates:** Under `docs/MODEL_PROMOTION_POLICY.md`, **`hing_roberta_cls` remains `EXPERIMENTAL_NOT_PROMOTED`** (`G1–G8` unchanged; `G2` multilingual macro F1 `< 0.85` and `G5` external human validation `< 300`).
