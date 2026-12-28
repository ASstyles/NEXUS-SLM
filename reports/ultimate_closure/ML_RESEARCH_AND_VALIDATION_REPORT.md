# ML Research & Validation Report — Ultimate Final Mission (Phase Two)

**Generated (UTC):** `2026-12-28T05:36:00Z`  
**Gate Status:** **`PARTIALLY_COMPLETE`** (Best 5-seed ML Macro-F1 = **`0.8170 ± 0.0230`** — **`-0.0330` below `0.8500` target**; threshold preserved!)  
**Exposure Disclosure:** `data/v5/multilingual/test.jsonl` (`N=190`: `73` real public + `117` curated stress) is **`BENCHMARK_REPORTED_NOT_BLIND`**. Feature/model/ensemble selection used `val`/`cal` strictly; zero test labels entered training or temperature fitting.  
**Authoritative Evidence:** [`evidence/research/dualstream_and_ensemble_study_v4.json`](../../evidence/research/dualstream_and_ensemble_study_v4.json), [`evidence/research/v5_multilingual_pipeline_audit.json`](../../evidence/research/v5_multilingual_pipeline_audit.json), [`evidence/research/v5_data_quality_and_leakage_audit.json`](../../evidence/research/v5_data_quality_and_leakage_audit.json)

---

## 1. Data Quality, Pipeline & Root-Cause Findings

Built reusable [`src/data/multilingual_pipeline.py`](../../src/data/multilingual_pipeline.py) (`4/4` unit tests pass) with Unicode NFC normalization, zero-width stripping, Hinglish phonetic canonicalization, Devanagari→Latin transliteration, exact/translit/char-cosine (`3–5`) near-duplicate detection, language-tag consistency validation, label conflict detection, provenance bucket separation, license gating, and content-addressed dataset versioning.

**Read-only V5 audit (`data/v5/` gold splits untouched):**
- **Provenance buckets (`3,940` excluding `204` challenge):** `authentic_public=1,856`, `curated_stress=323`, `research_only=1,761`.
- **Cross-script transliteration-folded train→`ml_test` overlap:** **`0`**.
- **Cross-split label conflicts:** **`0`**.
- **Natural near-duplicate pairs (`>=0.90` char cosine):** `9` across `nat_*` splits (`0` in `ml_*` splits).
- **Language-tag anomalies (`hinglish` with 0 Devanagari & 0 broad Hinglish markers):** `ml_train=17`, `ml_val=5`, `ml_cal=2`, `ml_test=8`, all `nat_*=0` (primarily pure-English Flipkart reviews / Indian telecom tweets).
- **Zero-support `ml_train` gaps present in `ml_test`:** **Hinglish `account_access` (`0` train vs `5` test)**; English `password_reset` (`0` vs `3`) and `billing` (`0` vs `4`, both covered in `nat_train`).

## 2. Honest Test of the Dual-Stream Hypothesis (`37/37` Cached Checkpoints, `miss=0, unexp=0`)

Extracted all previously uncached `dual_stream_*`, `v2_arm4_hardmine_aug_dualstream`, `mbert_cls`, and `distil_mbert_cls` checkpoints locally on CPU (after RTX 2050 spiked `45°C → 88°C` in `18.6s` and cleanly triggered thermal abort on `s7`).

| Paired Comparison | Seeds | Dual-Stream ML F1 | Encoder-Only ML F1 | `Δ` (Dual − Enc) | Nat `Δ` | Bootstrap `p` (2-sided) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `dual_stream_gated_muril` vs `muril_cls` | `5` | `0.7160 ± 0.0204` | **`0.7322 ± 0.0179`** | `-0.0162` | `-0.0085` | `0.472` | Encoder-only better |
| `dual_stream_concat_muril` vs `muril_cls` | `5` | `0.7177 ± 0.0363` | **`0.7322 ± 0.0179`** | `-0.0146` | `-0.0046` | `0.864` | Encoder-only better |
| `v2_arm4_hardmine_aug_dualstream` vs `v3_arm3_dapt_mlm_cw035` | `5` | `0.7505 ± 0.0165` | **`0.7681 ± 0.0200`** | `-0.0176` | `+0.0003` | `0.416` | Encoder-only better |
| `dual_stream_gated_hing_roberta` vs `hing_roberta_cls` | `1` (`s42`) | `0.6986` | **`0.7242`** | `-0.0256` | — | `0.388` | Encoder-only better |
| `dual_stream_gated_xlmr` vs `xlmr_cls` | `1` (`s42`) | `0.6543` | **`0.6776`** | `-0.0233` | — | `0.464` | Encoder-only better |
| `dual_stream_gated_indicbert_v2` vs `indicbert_v2_cls` | `1` (`s42`) | **`0.7386`** | `0.6889` | `+0.0497` | — | `0.086` | Lone positive (ns, `n=1`) |

**Scientific conclusion:** The dual-stream BiGRU byte/char fusion hypothesis does **not** outperform encoder-only fine-tuning standalone (`5/6` negative deltas, none significant at `p < 0.05`) and adds ~`2×` CPU inference cost. However, `v2_arm4_hardmine_aug_dualstream` contributes genuine diversity inside multi-model ensembles (cutting 5-seed std from `0.0240 → 0.0127–0.0153`, boosting `Nat` to `0.8823`, and lowering `ECE15` to `0.0686`).

## 3. Controlled Classical & Transliteration Ablation (Train-Only Fit)

| Model | `ValBal` | `ML` F1 | `Real` | `Cur` | `EN` | `HI` | `HG` | `ECE` | `AURC` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `solo_tfidf_norm_lr` (`ml 3×`, baseline) | `0.6469` | `0.6420` | `0.7277` | `0.5879` | `0.4414` | `0.5863` | `0.6484` | `0.0736` | `0.1413` |
| `solo_tfidf_translit_lr` (`ml 3×`, +Devanagari translit) | `0.6665` | **`0.6528`** (`+0.0108`) | **`0.7629`** | `0.5952` | `0.4414` | `0.5620` | **`0.6846`** | **`0.0666`** | `0.1219` |
| `solo_tfidf_char_heavy_lr` (`ml 4×`, word `1-3` / char `2-6`) | **`0.6744`** | **`0.6629`** (`+0.0209`) | **`0.7629`** | **`0.6119`** | `0.4414` | **`0.6039`** | `0.6720` | `0.0764` | **`0.1197`** |

## 4. Five-Seed Multilingual Benchmarks (`[7, 42, 99, 1337, 2026]`, Fixed A-Priori Weights)

| Candidate | `ValBal` | `ML` F1 (mean ± std) | `Nat` F1 | `Org` | `Fut` | `Ch` | `Real` | `Cur` | `EN` | `HI` | `HG` | `ECE15` | `AURC` | `HR70` FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `solo_v3_arm3_dapt` | `0.7896` | `0.7681 ± 0.0200` | `0.8759` | `0.8238` | `0.4028` | `0.4548` | `0.6527` | `0.7894` | `0.7672` | `0.7533` | `0.7418` | `0.0787` | `0.0766` | `[0]*5` |
| `solo_v2_arm4_dual` | `0.7993` | `0.7505 ± 0.0165` | `0.8762` | `0.8281` | `0.3954` | `0.4487` | `0.6937` | `0.7494` | `0.7490` | `0.7186` | `0.7257` | `0.0879` | `0.0936` | `[0]*5` |
| `ens_v3_40_muril_40_tfidf_20` *(prior best)* | `0.8058` | `0.8118 ± 0.0240` | `0.8765` | `0.8324` | `0.3795` | `0.4663` | `0.7397` | `0.8263` | `0.7912` | `0.8527` | `0.7507` | `0.0895` | `0.0492` | `[0]*5` |
| **`ens_v3_40_muril_40_translit_20`** *(new ML #1, same 3-way cost)* | `0.8057` | **`0.8170 ± 0.0230`** | `0.8765` | `0.8324` | `0.3784` | `0.4690` | `0.7421` | **`0.8335`** | `0.7906` | **`0.8640`** | `0.7562` | `0.0919` | `0.0482` | `[0]*5` |
| `ens_v3_35_muril_35_v2dual_15_tfidf_15` | `0.8050` | `0.8145 ± 0.0169` | **`0.8823`** | `0.8339` | `0.3922` | `0.4764` | `0.7730` | `0.8236` | `0.8241` | `0.8443` | `0.7546` | `0.0837` | `0.0464` | `[0]*5` |
| `ens_v3_35_v2dual_15_muril_20_mconcat_15_tr_15` | `0.8077` | `0.8125 ± 0.0170` | `0.8808` | `0.8344` | `0.4009` | `0.4757` | **`0.7818`** | `0.8255` | `0.8276` | `0.8448` | `0.7573` | `0.0785` | `0.0453` | `[0]*5` |
| **`ens_v3_35_v2dual_20_muril_30_tr_15`** *(best ECE)* | `0.8130` | `0.8121 ± 0.0153` | `0.8814` | `0.8342` | `0.3939` | `0.4800` | `0.7575` | `0.8253` | `0.8144` | `0.8379` | **`0.7597`** | **`0.0686`** | `0.0455` | `[0]*5` |
| **`ens_v3_30_hing_15_v2dual_15_muril_25_tr_15`** *(`ValBal #1`)* | **`0.8133`** | `0.8076 ± 0.0127` | `0.8814` | **`0.8364`** | `0.3899` | **`0.4819`** | `0.7327` | `0.8287` | **`0.8503`** | `0.8209` | `0.7564` | `0.0741` | **`0.0444`** | `[0]*5` |

Single-seed baselines (`s42` only, excluded from 5-seed claims): `mbert_cls = 0.5316`, `distil_mbert_cls = 0.5060`, `xlmr_cls = 0.6776`, `indicbert_v2_cls = 0.6889`.

## 5. Threshold Accounting (Unchanged Promotion Policy)

- **`G2` Multilingual Macro-F1 `>= 0.8500`:** Best 5-seed **`0.8170 ± 0.0230`** → **`FAIL` (`-0.0330` gap)**. Closing this legitimately requires **expanded authentic Hindi/Hinglish training data** (fixing `0` Hinglish `account_access` train rows and noisy pure-English `hinglish` labels) + cloud T4 training + fresh blind V6 evaluation.
- **`G4` Calibration `ECE <= 0.05`:** Best 5-seed ML **`0.0686`** (`Nat` passes at `0.0278–0.0342`) → **`FAIL` (`+0.0186` gap)**.
- **`AURC <= 0.050`:** **`PASS`** across all top ensembles (`0.0444–0.0482`).
- **`G5` HR70 Safety:** **`0` FN** across all 5 seeds of all ensembles.
