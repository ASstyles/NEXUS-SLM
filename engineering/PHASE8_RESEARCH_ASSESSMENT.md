# NEXUS-SLM Phase 8 Independent Research & ML Engineering Assessment

**Audit Date (UTC):** `2026-12-14`  
**Experimental Maturity:** Stages 1–4 Complete; **`12 / 20` Transformer Multi-Seed Runs Verified** (`[42, 1337, 2026]`); **`8 / 20` Pending Cloud GPU (`[7, 99]`)**; **`0 / 300` External Human Evaluation**.

---

## 1. Model Architecture Audit (Parts 4)

### Design Inspected ([`src/models/multilingual_dual_stream.py`](../src/models/multilingual_dual_stream.py), [`src/inference/engine.py`](../src/inference/engine.py))
- `ScriptAwareDualStreamClassifier` fuses a LoRA-adapted pretrained encoder (`google/muril-base-cased`, `l3cube-pune/hing-roberta`, `ai4bharat/IndicBERTv2-MLM-only`, or `FacebookAI/xlm-roberta-base`) with a `CharMorphologyEncoder` processing bounded UTF-8 bytes (`max_bytes=512`), Unicode characters (`max_chars=256`), and normalized script linguistic statistics via `concat` or learned `gated` fusion, outputting `14` categories, `4` priorities, and binary human-escalation risk calibrated with fitted temperatures (`temperature_cat`, `temperature_prio`).
- Inference parity was verified cleanly: `ClassifierInferenceEngine` aligns `max_len=128`, `max_bytes=512`, and `max_chars=256` with `MultilingualTicketDataset` defaults, validates finiteness (`NaN`/`Inf` fail closed to `requires_human=True`), and post-Phase-6 (`REL-04`) loads both `model_state_dict` exports and V5 `trainable_state_dict` + LoRA research checkpoints via `torch.load(..., weights_only=True)`.

### Complexity vs. Empirical Justification Verdict
- **Is the added dual-stream complexity justified overall?** **No — not on aggregate accuracy or latency efficiency.**
  - Where dual-stream adds signal: Strong improvement over frozen MuRIL (`0.8438` vs `0.5310` Nat F1 at `seed=42`), slight edge for `dual_stream_concat_muril` on `ml_real_public` (`0.770` at `seed=42`), and higher `v5_challenge` F1 for `muril` variants (`0.43–0.45`).
  - Where it loses: Across `[42, 1337, 2026]`, `dual_stream_gated_muril` (`0.8345 ± 0.0117` Nat F1, `0.7390 ± 0.0191` Unseen-Org, `0.7187 ± 0.0284` Multilingual) does **not** beat single-stream `muril_cls` (`0.8407 ± 0.0086`, `0.7389 ± 0.0416`, `0.7256 ± 0.0217`) and significantly trails `hing_roberta_cls` (`0.8635 ± 0.0043` Nat, `0.8067 ± 0.0324` Unseen-Org), while nearly doubling CPU inference latency (`155.644 ms` P95 in Phase 6 vs `~114–118 ms` P95 for single-stream encoders in Kaggle T4 metadata) and adding `+734.52 MB` RSS.
- **Honest Capability Boundary:** NEXUS-SLM models predict **category**, **priority**, and **escalation risk** (`requires_human`) only, using deterministic script/lexicon detection for language and having **no trained sentiment classification head** (`TD-08`).

---

## 2. Dataset V5 Audit & Cross-Cohort Overlap Analysis

Verified independently in [`evidence/reproducibility/dataset_v5_verification.json`](../evidence/reproducibility/dataset_v5_verification.json) and [`evidence/experiments/phase5_model_audit.json`](../evidence/experiments/phase5_model_audit.json):
- **Size & Splits (`N = 4,144` rows across `11` SHA-256 verified files):**
  - Natural (`3,363`): `train=1,624`, `val=290`, `cal=232`, `test=750`, `test_unseen_org=270`, `test_future_time=197`.
  - Multilingual (`577`): `train=277`, `val=64`, `cal=46`, `test=190` (`73` `real_public_only` vs `117` `curated_stress`).
  - Challenge (`204`): `enriched_safety_challenge_v5.jsonl`.
- **Integrity:** `0` within-split duplicates; `0` train-to-heldout normalized text collisions across all 9 held-out slices; combined training set `1,901` has `14/14` classes (`50` min to `268` max, `5.36:1` imbalance ratio).
- **Exact Impact Assessment of the `8` Cross-Cohort Group Overlaps:**
  - `within_cohort_group_overlaps = 0` everywhere, while `8` Flipkart product-ID groups span train and a *different* cohort's split (`natural_val=1`, `natural_test=2`, `ml_val=4`, `ml_test=1`, `0` in `v5_unseen_org`, `0` in `v5_future_time`) with **`0` shared text**.
  - *Methodological Impact:* Does **not** invalidate `v5_unseen_org`, `v5_future_time`, or text-level deduplication (`0` text overlap), and only affects `2 / 750` (`0.27%`) natural test and `1 / 190` (`0.53%`) multilingual test rows at the product-entity level — negligible for macro conclusions, yet worth full group-disjoint isolation in any future Dataset V6.
- **Temporal & Commercial Caveats:** `v5_future_time` (`>= 2023-07-01`) only covers `5 / 14` categories (`billing=129`, `fraud_report=52`, `account_access=9`, `payment_failure=4`, `account_closure=3`), so unweighted 14-class Macro-F1 severely amplifies minor tail errors; `1,476 / 4,144` rows carry `CC-BY-NC-SA-4.0`.

---

## 3. Baseline Comparisons & Temporal / Out-of-Org Performance

| Model | Natural F1 (`N=750`) | Unseen-Org F1 (`N=270`) | Future-Time F1 (`N=197`) | Multilingual F1 (`N=190`) | CPU P95 Latency | Honest Assessment |
|---|---:|---:|---:|---:|---|---|
| `Production Heuristic V3.1` | `0.4010` | `0.4646` | `0.2058` | `0.4554` | `1.628 ms` *(local P6)* / `2.27 ms` | Essential `100%` critical safety floor & sub-2ms CPU fallback, weak intent F1 on unseen public prose. |
| `TF-IDF Word+Char + LR` | `0.8413` | `0.7543` | `0.2833` | `0.6310` | `9.13 ms` | Strongest latency-accuracy trade-off for English natural tickets; lags transformers on Devanagari/Hinglish. |
| `calibrated_linear_svm` | `0.8332 ± 0.0` | `0.7977 ± 0.0` | `0.2943 ± 0.0` | `0.6023 ± 0.0` | `14.68 ms` | Beats MuRIL on `v5_unseen_org`; fails non-English multilingual (`0.6023`). |
| `hing_roberta_cls` (`3` seeds) | **`0.8635 ± 0.0043`** | **`0.8067 ± 0.0324`** | **`0.3851 ± 0.0255`** | `0.7232 ± 0.0041` | `117.84 ms` *(T4/V5)* | Strongest overall empirical performer on Natural + Unseen-Org (`[7, 99]` pending). |
| `muril_cls` (`3` seeds) | `0.8407 ± 0.0086` | `0.7389 ± 0.0416` | `0.3640 ± 0.0372` | **`0.7256 ± 0.0217`** | `113.86 ms` *(T4/V5)* | Strongest Hindi/multilingual transfer, weaker unseen-org transfer than HingRoBERTa/SVM. |
| `dual_stream_gated_muril` (`3` seeds) | `0.8345 ± 0.0117` | `0.7390 ± 0.0191` | `0.3781 ± 0.0360` | `0.7187 ± 0.0284` | **`155.644 ms` *(P6 CPU)* (`FAILED G6`)** | Calibrated (`ECE ~0.037`), yet underperforms single-stream `hing_roberta_cls`/`muril_cls` on Nat/ML/Unseen-Org and fails G2 & G6. |

---

## 4. Five-Seed Reproducibility Audit (Part 5)

- **Checked Artifacts:** `experiments/artifacts/research_v5/multiseed_runs.json`, `experiments/experiment_matrix.json`, `experiments/five_seed_results.json`, `experiments/seed_manifest.json`, `experiments/experiment_index.json`, plus direct existence check across all `12` target transformer `.pt` checkpoints (`0` missing).
- **Verified Provenance:** All `12` runs (`4` finalists × `[42, 1337, 2026]`) trace cleanly to Kaggle T4 `cuda:0` (`fp16_gradscaler`), unified `dataset_manifest_sha256` (`95543675...`), unified `training_config_sha256` (`1e7ed678...`), `12` local `.pt` checksums in `seed_manifest.json`, and explicit Kaggle execution logs (`v8`, `v11`).
- **Statistical Honesty Verified:** `five_seed_results.json` and `five_seed_report.md` report `n=3` sample `std (ddof=1)` and Student-$t$ 95% CIs (`df = 2`), explicitly clarify intervals bound seed variance rather than independent test datasets, isolate deterministic `calibrated_linear_svm` (`4` runs, `std = 0.0`) and `char_cnn_script_only` (`4` runs including local RTX 2050 `seed=7`), and mark `all_five_seeds_complete = false` (`8 / 20` pending `[7, 99]`).
- **Reproducibility Verdict:** Infrastructure, deterministic seeding (`src/utils/seeding.py`), and the `12` existing runs achieve high methodological rigor; statistical completion strictly requires cloud GPU execution of the remaining `8` runs (`("muril_cls", 7)` first).
