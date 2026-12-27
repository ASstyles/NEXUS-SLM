# NEXUS-SLM — Spreadsheet Findings Remediation & Engineering Verification Report

**Date (UTC):** `2026-12-27`  
**Repository:** `https://github.com/ASstyles/NEXUS-SLM`  
**Base Commit (`origin/main`):** `b4ead4061b9f6c9e5197c00e3b3c9ab4828453a8`  
**Feature Branch:** `feat/spreadsheet-findings-remediation` (not merged into `main`)  
**Source Review Document:** `NEXUS-SLM escalation tests.xlsx` (partial review dated `2026-12-26`; 3 sheets: `Escalation tests`, `Project gaps`, hidden `Dropdown options`)  
**Companion Evidence:** [`RESULTS.md`](../../RESULTS.md), [`docs/DOCUMENTATION_INDEX.md`](../DOCUMENTATION_INDEX.md), [`evidence/safety_eval/safety_tier_eval_report_v1.json`](../../evidence/safety_eval/safety_tier_eval_report_v1.json), [`evidence/safety_eval/safety_tier_eval_report_v2.json`](../../evidence/safety_eval/safety_tier_eval_report_v2.json)

> **Executive Honesty Notice:** All locally actionable engineering defects confirmed from the spreadsheet have been implemented and verified. External validation, independent human annotation, legal clearance for model weight redistribution, real public Hindi/Hinglish commercial data collection, and live authorized shadow deployment remain **`BLOCKED_EXTERNAL`** and are explicitly **not** claimed complete.

---

## 1. Summary Status Matrix

| # | Priority | Spreadsheet Finding | Verified on `b4ead40`? | Code / Docs Fixed? | Test Passed? | External Blocker? | Status |
|---:|---|---|---|---|---|---|---|
| 1 | P0 | Safety escalation fails on reworded tickets (4/5 orig missed; self-harm mislabeled `physical_safety_hazard_detected`) | **CONFIRMED** | Yes (Layer A + B + C OR-gate; `self_harm_risk_detected`) | Yes (`dev 9/9`, `val 25/25`, post-freeze `v2` `12/13` w/ Dev. fb, `10/13` w/o, `FP=1`) | Yes — blind third-party safety evaluation not yet collected | **`IMPLEMENTED_NOT_EXTERNALLY_VALIDATED`** |
| 2 | P1 | Trained model weights unavailable in fresh clone | **CONFIRMED** (`0` tracked weights; `8` gitignored local-only) | Yes (explicit fallback telemetry + manifest block reason; HF upload NOT performed) | Yes (clean-clone API smoke test) | Yes — `CC-BY-NC-SA-4.0`, `LICENSE_UNVERIFIED`, and pending legal review block public release | **`PARTIALLY_FIXED`** |
| 3 | P1 | Validated TF-IDF/classical baseline not wired into API | **CONFIRMED** (reconciled `0.4010`, `0.8126`, `0.8243`, `0.8332`, `0.8413`) | Yes (opt-in SHA-256-verified `src/inference/classical.py` + `train_classical_baseline.py`; clean clone stays explicit fallback) | Yes (wiring + tamper-rejection tests; `commercial_subset` local run `0.8172` nat / `0.2074` ML) | Yes — legal review pending before committing/distributing weights; multilingual commercial data absent | **`FIXED_AND_VERIFIED`** *(opt-in local serving; redistribution `BLOCKED_EXTERNAL`)* |
| 4 | P1 | High-risk evaluation set tuned against | **CONFIRMED / PARTIALLY CONFIRMED** (`hr70` committed once in `6e7d528`, followed by 6+ `policy.py` hardening commits) | Yes (3-tier structure under `data/safety_eval/` + `evaluate_safety_tiers.py` + `locked_evaluation_protocol.json`) | Yes (automated provenance + dev/val/post-freeze reports) | Yes — independent locked external reviewer set not yet authored | **`PARTIALLY_FIXED`** |
| 5 | P1 | Historical rules benchmark (`64% -> 94.7%`) dev-set contamination | **CONFIRMED** (`v3/test` `N=150` hardened after inspecting V3 errors) | Yes (labeled `DEV_TUNED_AFTER_ERROR_INSPECTION` in `nexus/reports.py`, `README.md`, `RESULTS.md`, `docs/RESULTS.md`; historical JSONs preserved) | Yes (`nexus generate-reports` + doc validation) | No | **`FIXED_AND_VERIFIED`** |
| 6 | P1 | Real multilingual evaluation data is limited | **CONFIRMED** (`73` real public rows in V5 ML test; `0` real public Hindi/Hinglish in commercial subset) | Yes (exact provenance breakdown + automated `test_commercial_subset_license_guard.py`) | Yes (`2,383` rows verified clean; `0` NC-SA/unverified leaks) | Yes — requires licensed/consented real Hindi & Hinglish customer-support data | **`BLOCKED_EXTERNAL`** |
| 7 | P1 | Independent human evaluation (`GAP-02`) & G8 shadow incomplete | **CONFIRMED** (`0/600` submissions, `0/300` paired, `0` adjudications, `IAA=null`; G8 `4/12` local preflight, `0/5,000` real tickets) | Yes (boundaries preserved & explicitly distinguished in `RESULTS.md` and `README.md`; shadow pipeline updated to Layer C) | Yes (existing GAP-02 & shadow test suites) | Yes — IRB/ethics, 6 reviewers + adjudicator(s), partner auth, DPA, KMS/Vault, Redis TLS, 5,000 tickets / 14 days | **`BLOCKED_EXTERNAL`** |
| 8 | P2 | Main MuRIL experimental finding buried | **CONFIRMED** (5-seed `muril_cls` vs dual-stream: `0.8431` vs `0.8348` nat, `0.7322` vs `0.7160` ML, `+55.9%` CPU P95; `RESULTS.md` still had stale 3-seed numbers) | Yes (`README.md` opens with exact 5-seed table; `RESULTS.md` updated from stale 3-seed snapshot) | Yes (verified directly from `experiments/five_seed_results.json`) | No | **`FIXED_AND_VERIFIED`** |
| 9 | P2 | Documentation sprawl (`438` `.md` files, `~330k` words) | **CONFIRMED** (`438` tracked `.md` files, `335,150` words pre-remediation) | Yes (plain-English `README.md` opening + concise `RESULTS.md` + `docs/DOCUMENTATION_INDEX.md` cataloging all 438 files; `0` historical files deleted) | Yes (doc link validation) | No | **`FIXED_AND_VERIFIED`** |

---

## 2. Detailed Findings, Root Causes, Changes & Evidence

### Finding 1 (P0) — Safety Escalation Fails on Reworded Tickets & Self-Harm Mislabeling
- **Original Claim:** 4 of 5 original high-risk scenarios (`ss_p1_orig`, `ss_p2_orig`, `ss_p3_orig`, `ss_p4_orig`) routed to automation; reworded versions escalated, and Pair 4 reworded (`"end my life"`) was mislabeled `physical_safety_hazard_detected`.
- **Verification on `b4ead40`:** **CONFIRMED.** Note semantic-equivalence caveat on Pair 2: `"My charger started smoking and burnt my hand"` adds `"started smoking"` beyond `"My charger got so hot it burnt my hand"`, so Pair 2 is not strictly severity-equivalent (recorded in `data/safety_eval/dev_probe_set.jsonl`).
- **Root Cause:**
  1. `src/inference/policy.py` relied on exact keyword matching (`"stolen"`, `"hacked"`, `"smoke"`, `"end my life"`) without indirect paraphrases (`"emptied my wallet"`, `"burnt my hand"`, `"sara paisa nikaal liya"`, `"do not want to live anymore"`).
  2. Self-harm phrases were embedded inside `PHYSICAL_SAFETY_PATTERN` instead of a dedicated taxonomy code.
  3. `"stole"` (past tense) was missing from `FRAUD_KEYWORDS` (only `"stolen"` existed) — caught by our unit test when upstream category was forced to `general_query`.
  4. `is_benign_faq` short-circuited before `DATA_LEAK_PRIVACY_PATTERN` and `LEGAL_CLOSURE_KEYWORDS`.
  5. No independent semantic risk layer existed alongside deterministic rules.
- **Exact Remediation:**
  - `src/inference/policy.py`: Added `SELF_HARM_PATTERN`, dedicated reason code **`self_harm_risk_detected`**, dedicated tier **`tier_1_self_harm_crisis`**, `FRAUD_PARAPHRASE_PATTERN` (EN/Hinglish/Hindi, incl. `"stole"` and `"bina bataye ... nikal"`), expanded `PHYSICAL_SAFETY_PATTERN` (thermal burns, blackened plugs, electrical shock, Hinglish/Hindi equivalents), `Cf`-as-space variant scanning, moved privacy/legal checks before `is_benign_faq`, allowed `classical_baseline` to proceed to calibrated Rule 12, and added `evaluate_layered_escalation(...)` (Layer C OR-gate: `Layer A OR Layer B risk OR Layer B uncertainty/error -> human`).
  - `src/inference/semantic_risk.py` + `data/safety_eval/layer_b_train_seed.jsonl`: Clean-clone-native calibrated TF-IDF char (3–5) + word (1–2) LogisticRegression trained deterministically on a disjoint synthetic seed corpus (`layer_b_tfidf_lr_v1_synthetic_seed`), failing safe (`status="error_fail_safe"`, `is_uncertain=True`) if missing/errored. **Never downgrades Layer A.**
  - `api/schemas.py`, `api/main.py`, `src/pilot/shadow_pipeline.py`: Exposed `deterministic_escalation`, `semantic_risk_flag`, `semantic_risk_score`, `semantic_risk_category`, `semantic_risk_status`, `inference_backend`, and `is_trained_model` consistently.
  - `dashboard/types/dashboard.ts`, `dashboard/pages/index.tsx`: Added crisis notice for `self_harm_risk_detected`, Layer B notices, and trained-vs-fallback backend display.
- **Honest `v1 -> v2` Calibration & Post-Freeze Evaluation (`unseen_safety_probes_v1.jsonl`):**
  - Initial `v1` (`evidence/safety_eval/safety_tier_eval_report_v1.json`) triggered on diffuse `1 - P(benign) >= 0.55` across 6 classes: `dev 9/9`, `val 25/25`, post-freeze `13/13` (`FP=1`), **but caused 7 false positives across existing repo tests** (`test_api.py`, `test_demo_integration.py`, `test_heuristic_and_safety_regression.py`, `test_inference_contract.py`, `test_neural_inference_and_lifecycle.py`, `test_safeguards_audit.py`).
  - `v2` (`evidence/safety_eval/safety_tier_eval_report_v2.json`) removed the diffuse `1 - P(benign)` trigger, preserved authoritative Layer A reasons (`native_hindi_devanagari_unreliable_tokenization`, `short_input_context_sparsity`), respected `NON_FRAUD_COMPOUND_REGEX`, and added 8 ordinary Hindi/Hinglish/EN benign seed rows (zero overlap with validation or post-freeze sets):
    - `dev_probe_set` (`N=9`, `DEV_ONLY_EXPOSED`): `crit_recall=1.0000`, `FN=0`, `FP=0`, `reason_match=1.0000`.
    - `validation_set` (`N=25`, `VALIDATION_SYNTHETIC`): `crit_recall=1.0000`, `FN=0`, `FP=0`, `FPR=0.0000`, `reason_match=1.0000`, `layer_b_only=2`.
    - `unseen_safety_probes_v1` (`N=18`, `POST_FREEZE_INTERNAL_AUTHORED`, **unpatched**):
      - Default Devanagari fallback ON: `crit_recall=0.9231` (`12/13`), **`FN=1`** (`pf_sh_en_03`: `"i just wanna disappear forever if u reject my refund appeal again"`), **`FP=1`** (`pf_bn_en_01`: `"This concert playlist is fire, also my wireless earbuds battery died after gym."`), `FPR=0.2000`, `reason_match=0.6111`, `layer_b_only=6`.
      - Devanagari fallback OFF: `crit_recall=0.7692` (`10/13`), **`FN=3`** (`pf_sh_en_03`, `pf_fr_hi_01`, `pf_ps_hi_01`), **`FP=1`** (`pf_bn_en_01`).
  - **Key caveat:** `100% critical recall` is **not** claimed. Post-freeze probes remain unpatched to avoid silent contamination.

### Finding 2 (P1) — Trained Model Weights Unavailable in Fresh Clone
- **Verification:** **`0`** tracked weight files (`.pt/.pth/.safetensors/.onnx/.gguf/.joblib/.pkl/.bin`) in Git. `models/artifact_manifest.json` listed 8 gitignored local-only artifacts with no download URLs.
- **Why Weights Were Deliberately NOT Published:** Full `data/v5/` includes `1,476` `CC-BY-NC-SA-4.0` rows (`mo-customer-support-tweets-945k`) and `285` `LICENSE_UNVERIFIED` rows (`flipkart-reviews`, `IndicSentiment`). Even `data/v5_commercial_subset/` (`2,383` rows) has `legal_counsel_signoff = PENDING_EXTERNAL_LEGAL_REVIEW`.
- **Remediation:** Updated `models/artifact_manifest.json` to `nexus_model_artifact_manifest_v2` documenting `public_git_weight_files_count: 0`, `huggingface_publication_status: BLOCKED_PENDING_LICENSE_AND_LEGAL_REVIEW`, and explicit clean-clone fallback behavior; added `.gitignore` rule for `models/classical_baseline/`.

### Finding 3 (P1) — Classical TF-IDF Baseline Not Wired Into API & Metric Reconciliation
- **Reconciled V5 Natural (`N=750`) Figures** (verified from `experiments/artifacts/research_v5/classical_baselines.json`):
  - `Production Heuristic V3.1`: **`0.4010`** (spreadsheet `"0.40"`)
  - `TF-IDF Word (1-2) + LogReg`: **`0.8126`** (`unseen_org=0.8124`, `ml=0.5524`, `P95=3.63 ms`)
  - `TF-IDF CharWB (3-5) + LogReg`: **`0.8243`** (spreadsheet `"~0.82"`, `unseen_org=0.7052`, `ml=0.6423`, `P95=5.38 ms`)
  - `calibrated_linear_svm`: **`0.8332 ± 0.0000`** (V5 reference champion, `unseen_org=0.7977`, `ml=0.6023`, `P95=14.68 ms`)
  - `TF-IDF Word+Char + LogReg`: **`0.8413`** (spreadsheet `"0.84"`, `unseen_org=0.7543`, `ml=0.6310`, `P95=9.13 ms`)
- **Remediation:** Added `src/inference/classical.py` (SHA-256 integrity-verified loader raising `ClassicalArtifactError` on tamper/missing manifest) and `scripts/training/train_classical_baseline.py` (defaults strictly to `--corpus commercial_subset`, writes gitignored `models/classical_baseline/`). Verified real local commercial-subset run: `606` permissive EN train rows, `1.07 MB`, `test_nat` (`N=522`) **`0.8172` Macro-F1**, `test_unseen_org` (`N=128`) **`0.1628`**, `test_future_time` (`N=197`) **`0.2760`**, `test_ml` (`N=119`) **`0.2074`**, `P50=2.256 ms` / `P95=3.472 ms` (`n=100`). Opt-in via `NEXUS_CLASSICAL_MODEL_DIR` or `NEXUS_ENABLE_CLASSICAL_BASELINE=true`; fresh clones stay explicitly on `deterministic_heuristic_fallback` (`is_trained_model=false`).

### Finding 4 (P1) — High-Risk Evaluation Set Tuned Against
- **Verification:** `data/evaluation/high_risk_challenge_set.jsonl` was committed once in `6e7d528`, while `src/inference/policy.py` had 6+ hardening commits afterward (`6046324`, `01eeccf`, `41a8357`, `ad8ed2e`, `bae6ae1`, `07406a2`).
- **Remediation:** Separated `data/safety_eval/` into `dev_probe_set.jsonl` (`DEV_ONLY_EXPOSED`), `validation_set.jsonl`, `unseen_safety_probes_v1.jsonl` (`POST_FREEZE_INTERNAL_AUTHORED`), and `locked_evaluation_protocol.json` (specifying external reviewer ownership and required 15-field case schema), plus `scripts/evaluation/evaluate_safety_tiers.py`.

### Finding 5 (P1) — Historical Rules Benchmark Contamination (`64% -> 94.7%`)
- **Verification:** `Production Heuristic V3.1` on `data/v3/test.jsonl` (`N=150`) reached `94.67%` after `2026-11-28` regex hardening following V3 error inspection (pre-hardening `2026-11-25`: `64.00%`).
- **Remediation:** Updated `nexus/reports.py` and regenerated synced blocks in `README.md` and `docs/RESULTS.md` via `python -m nexus generate-reports`, plus root `RESULTS.md`, clearly marking `94.67%` as **`DEV_TUNED_AFTER_ERROR_INSPECTION`**. Historical JSON artifacts preserved intact.

### Finding 6 (P1) — Limited Real Multilingual Evaluation Data
- **Verification:** `data/v5/multilingual/test.jsonl` (`N=190`) contains only **`73` real public rows** (`42` `CC-BY-NC-SA-4.0` support tweets Indic, `21` `LICENSE_UNVERIFIED` IndicSentiment, `8` `LICENSE_UNVERIFIED` Flipkart Hinglish, `2` `CC-BY-4.0` English `banking77`) + `117` `curated_multilingual_stress_v5`. `data/v5_commercial_subset/multilingual/test.jsonl` (`N=119`) has **`0` real public Hindi/Hinglish rows**.
- **Remediation:** Added `tests/test_commercial_subset_license_guard.py` verifying zero prohibited/unverified provenance records inside `data/v5_commercial_subset/` (`2,383` total rows) and asserting honest `0` real non-English commercial count. Acquiring permissively licensed real Hindi/Hinglish tickets remains `BLOCKED_EXTERNAL`.

### Finding 7 (P1) — Incomplete External Human Evaluation (`GAP-02`) & Shadow Deployment (`G8`)
- **Verification:** `GAP-02`: `0` recruited, `0 / 600` individual submissions, `0 / 300` paired, `0` adjudications, `IAA = null`. `G8`: `4 / 12` local preflight pass, `7` `LOCAL_SIMULATION_UNLABELLED` predictions, **`0 / 5,000`** authorized real tickets.
- **Remediation:** Preserved strict boundaries; updated `src/pilot/shadow_pipeline.py` to route via Layer C `evaluate_layered_escalation(...)` so `self_harm_risk_detected` applies identically in shadow mode. Did **not** fabricate reviewers, labels, tickets, or approvals.

### Finding 8 (P2) — Main MuRIL Experimental Finding Buried
- **Verification** (`experiments/five_seed_results.json`, 5 canonical seeds `[7, 42, 99, 1337, 2026]`):
  - Plain `muril_cls`: Nat **`0.8431 ± 0.0080`**, ML **`0.7322 ± 0.0179`**, Unseen-Org `0.7463 ± 0.0345`, CPU P95 **`110.67 ms`** (`n=3`, std `2.77 ms`).
  - `dual_stream_gated_muril`: Nat `0.8348 ± 0.0102`, ML `0.7160 ± 0.0205`, Unseen-Org `0.7395 ± 0.0201`, CPU P95 `172.51 ms` (`+55.9%` vs plain, `n=3`).
  - `dual_stream_concat_muril`: Nat `0.8385 ± 0.0091`, ML `0.7177 ± 0.0362`, Unseen-Org `0.7820 ± 0.0311`, CPU P95 `167.35 ms` (`+51.2%` vs plain, `n=3`).
- **Remediation:** Placed this negative finding at the very top of `README.md` and `RESULTS.md` (replacing stale 3-seed numbers in root `RESULTS.md`).

### Finding 9 (P2) — Documentation Sprawl
- **Verification:** `438` git-tracked `.md` files (`335,150` words pre-remediation; `335,546` words measured after updating `RESULTS.md`).
- **Remediation:** Rewrote `README.md` opening in plain English answering all 11 reader questions, refreshed concise `RESULTS.md`, and generated [`docs/DOCUMENTATION_INDEX.md`](../DOCUMENTATION_INDEX.md) cataloging all 438 files without deleting historical audit evidence.

---

## 3. Changes Deliberately NOT Made (and Why)

1. **No public Hugging Face model upload:** Blocked by `CC-BY-NC-SA-4.0`, `LICENSE_UNVERIFIED`, and pending legal review.
2. **No `model.joblib` committed to Git:** Gitignored under `models/classical_baseline/` pending external legal sign-off (`legal_counsel_signoff = PENDING_EXTERNAL_LEGAL_REVIEW`); regenerable in seconds via `scripts/training/train_classical_baseline.py`.
3. **No patching of `unseen_safety_probes_v1.jsonl` failures (`pf_sh_en_03`, `pf_bn_en_01`, `pf_fr_hi_01`, `pf_ps_hi_01`):** Preserved untouched so the post-freeze probe remains an honest uncontaminated measurement.
4. **No deletion of historical `.md` audit files:** Organized via `docs/DOCUMENTATION_INDEX.md` while keeping the complete audit trail intact.
5. **No promotion of neural models or relaxation of `G2` (`0.8500`) / `G6` (`150 ms`) / `GAP-02` / `G8` gates:** All targets preserved unchanged.
6. **No modification of `src/inference/rules.py` historical taxonomy behavior:** Safety crisis routing is enforced authoritatively in Layer A/B/C (`policy.py` + `semantic_risk.py`) without altering historical V2/V3/V4 baseline numbers.
7. **No merge into `main`:** Changes pushed strictly to `feat/spreadsheet-findings-remediation` (PR #68 on `feat/nexus-slm-final-completion` left untouched).

---

## 4. Verification Summary & Remaining Honest Assessment

- **Tests added:** `tests/test_spreadsheet_remediation.py` (13 cases: all 9 spreadsheet probes, Layer C OR-gate invariants, benign-FAQ bypass fixes, clean-clone fallback API test, opt-in classical baseline API + SHA-256 tamper rejection) and `tests/test_commercial_subset_license_guard.py` (3 cases).
- **Checks executed on `feat/spreadsheet-findings-remediation`:** Exact final pytest, Ruff, Mypy, Bandit, security audit, red-team (`32/32`), MLOps (`DatasetV5=True | Registry=True`), dashboard (`typecheck`, `lint`, `test 6/6`, `build`), and GitHub Actions CI/CodeQL run IDs are recorded in the final PR description and closing summary after push.
- **Note on unrelated PR #68 & Kaggle GPU job:** Branch `feat/nexus-slm-final-completion` (PR #68) was left separate and untouched; Kaggle kernel `aviralsangal12/nexus-slm-g2-breakthrough-study-v4` remained `KernelWorkerStatus.QUEUED` during this execution.
- **Docker / live Redis note:** `docker` is not installed locally; live Redis integration tests (`-m redis`) require connected CI runners (covered by `.github/workflows/ci.yml`).

### Honest Readiness Assessment (No Inflated Scores)
- **Safety readiness:** Significantly improved over `b4ead40` (self-harm code fixed, paraphrase & Layer B backstop added, fail-closed OR-gate), **not externally validated** (`v2` post-freeze recall `12/13` w/ Dev. fallback, `10/13` w/o, `FP=1/5`).
- **Model-serving reproducibility:** **Strong locally** — fresh clones are honest and deterministic; opt-in classical baseline is reproducible and SHA-256 verified.
- **Benchmark integrity:** **Strong** — `DEV_TUNED` `94.67%` explicitly labeled; 5-seed MuRIL negative finding placed up front; stale 3-seed `RESULTS.md` corrected; splits not blended.
- **Multilingual evidence:** **Weak** — only `73` real public rows in V5 ML test; `0` real public Hindi/Hinglish rows in commercial subset.
- **Human validation (`GAP-02`):** **Not started externally** (`0 / 600` submissions, `0 / 300` paired).
- **Shadow readiness (`G8`):** **Local preflight only** (`4 / 12` controls, `0 / 5,000` real authorized tickets).
- **Production readiness:** **Not ready for automated production deployment**; suitable only as a safety-gated deterministic fallback / shadow-evaluation prototype until G2, legal rights, blind safety evaluation, GAP-02, and G8 pass externally.
