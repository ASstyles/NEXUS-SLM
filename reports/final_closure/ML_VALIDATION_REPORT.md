# ML Research & Technical Validation Report

**Generated (UTC):** `2026-12-27`  
**Gate Status:** **`PARTIALLY_COMPLETE`** (`0` neural models promoted; `heuristic_fallback_v3` active)  
**Authoritative Evidence:** [`evidence/research/calibrated_probability_ensemble_v3.json`](../../evidence/research/calibrated_probability_ensemble_v3.json), [`evidence/research/v5_data_quality_and_leakage_audit.json`](../../evidence/research/v5_data_quality_and_leakage_audit.json), [`evidence/performance/onnx_ensemble_latency_v3.json`](../../evidence/performance/onnx_ensemble_latency_v3.json), [`evidence/performance/onnx_3way_ensemble_latency_v4.json`](../../evidence/performance/onnx_3way_ensemble_latency_v4.json)

---

## 1. Benchmark Integrity & Exposure Disclosure

- `data/v5/multilingual/test.jsonl` (`N=190`: `73` real public + `117` curated stress) is **`BENCHMARK_REPORTED_NOT_BLIND`**. Temperatures and `ValBal` selection used `val`/`cal` splits strictly.
- Manifest checksums (`data/v5/dataset_v5_manifest.json`):
  - LF SHA-256: `0f7848b76522249c981b79d07d17ab033d310332286f6bafa4174e4ba9447120`
  - Raw Windows CRLF SHA-256: `955436759b2b570689d0b2bb862c57210dbae53448fc9df9083ee8fe795d5d5c`

## 2. Data Quality, Leakage & Language-Tag Audit (`audit_v5_data_quality_and_leakage.py`)

- **Split sizes:** `nat_train=1624`, `nat_val=290`, `nat_cal=232`, `nat_test=750`, `nat_unseen_org=270`, `nat_future_time=197`, `ml_train=277` (`hinglish=118, hindi=132, english=27`), `ml_val=64`, `ml_cal=46`, `ml_test=190` (`hinglish=77, hindi=93, english=20`), `challenge=204`. *(Note: license status is mapped per `source` via `commercial_rights_ledger.json`, not stored per row in raw JSONL.)*
- **Exact & normalized train→eval leakage:** **`0 / 0`** across all `8` evaluation splits; **`0`** cross-split label conflicts.
- **Near-duplicate TF-IDF char-ngram (`3–5`) cosine `>= 0.90`:**
  - Multilingual splits: `ml_val=0` (`max=0.8290`), `ml_cal=0` (`max=0.8163`), `ml_test=0` (`max=0.7444`).
  - **Natural splits (`9` pairs `>= 0.90` — newly documented):** `nat_val=1` (`0.9381`), `nat_cal=1` (`0.9085`), `nat_test=4` (`0.9693`), `nat_unseen_org=1` (`0.9532`), `nat_future_time=2` (`0.9769`).
- **Zero-support `ml_train` classes present in `ml_test`:**
  - **Hinglish:** `account_access` (`ml_train=0`, `ml_test=5`) — confirmed primary driver of Hinglish `account_access → password_reset` errors.
  - **English (`ml_train` only; covered in `nat_train`):** `password_reset` (`0` vs `3`), `billing` (`0` vs `4`).
  - **Hindi:** `0` gaps.
- **Language-tag anomaly flags:** `29` rows in `ml_train` and `11` rows in `ml_test` tagged `hinglish` contain zero Devanagari characters and zero common Hindi lexical markers (upstream noisy/pure-English tweets or SMS-vowel-dropped Hinglish).

## 3. Five-Seed Multilingual Results (`[7, 42, 99, 1337, 2026]`)

| Candidate | `ValBal` | `ML` F1 (mean ± std) | `Nat` F1 | `Org` | `Fut` | `Ch` | `EN` | `HI` | `HG` | `Real` | `Cur` | `ECE` (ML) | `AURC` (ML) | `hr70` FN (on / off) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `solo_hing_roberta_cls` | `0.7561` | `0.7347 ± 0.0160` | `0.8659 ± 0.0053` | `0.8054` | `0.4017` | `0.4306` | `0.7285` | `0.7370` | `0.6932` | `0.6461` | `0.7517` | `0.0867` | `0.0729` | `[0]*5` / `[0]*5` |
| `solo_muril_cls` | `0.7445` | `0.7322 ± 0.0179` | `0.8433 ± 0.0083` | `0.7463` | `0.3843` | `0.4514` | `0.6335` | `0.8250` | `0.6299` | `0.7093` | `0.7415` | `0.0843` | `0.0978` | `[0]*5` / `[0,0,0,1,0]` |
| `solo_v3_arm3_dapt` | `0.7896` | `0.7681 ± 0.0200` | `0.8760 ± 0.0060` | `0.8238` | `0.4028` | `0.4547` | `0.7672` | `0.7533` | `0.7418` | `0.6527` | `0.7895` | `0.0787` | `0.0766` | `[0]*5` / `[1,1,1,1,0]` |
| `ens_equal_hing_muril` (cal.) | `0.7684` | `0.7886 ± 0.0120` | `0.8667 ± 0.0039` | `0.8159` | `0.3997` | `0.4700` | `0.7042` | `0.8564` | `0.7219` | `0.7423` | `0.8051` | `0.0895` | `0.0614` | `[0]*5` / `[0]*5` |
| `ens_v3_muril_hing_equal` (`ValBal #1`) | **`0.8107`** | `0.7999 ± 0.0135` | `0.8773 ± 0.0039` | `0.8316` | `0.4041` | `0.4686` | `0.8133` | `0.8246` | `0.7519` | `0.7225` | `0.8168` | `0.0775` | **`0.0483`** | `[0]*5` / `[0]*5` |
| `ens_equal_v3_muril` | `0.7977` | `0.8037 ± 0.0189` | `0.8768 ± 0.0059` | `0.8181` | `0.3903` | `0.4704` | `0.7814` | `0.8484` | `0.7355` | `0.7280` | `0.8187` | **`0.0700`** | `0.0514` | `[0]*5` / `[0,0,0,1,0]` |
| **`ens_v3_40_muril_40_tfidf_20`** (`ValBal #2`) | `0.8057` | **`0.8118 ± 0.0241`** | `0.8765 ± 0.0038` | `0.8324` | `0.3794` | `0.4663` | `0.7913` | `0.8527` | `0.7507` | `0.7397` | `0.8263` | `0.0895` | `0.0493` | `[0]*5` / `[0,0,0,1,0]` |
| `ens_v3_45_muril_40_tfidf_15` | `0.7965` | **`0.8118 ± 0.0246`** | `0.8772 ± 0.0058` | `0.8323` | `0.3884` | `0.4705` | `0.7906` | `0.8444` | `0.7572` | `0.7433` | `0.8256` | `0.1041` | `0.0485` | `[0]*5` / `[0,0,0,1,0]` |

**Threshold comparison (original promotion policy thresholds preserved):**
- **`G2` Multilingual Macro-F1 (`>= 0.8500`):** Best 5-seed `0.8118 ± 0.0241` → **`FAIL` (`-0.0382` gap)**.
- **`G4` Calibration (`ECE <= 0.05`):** Best 5-seed ML `ECE` `0.0700–0.0895` → **`FAIL`** (`NatECE` passes at `0.0293–0.0359`).
- **Original training hardware:** Kaggle `Tesla T4` GPUs. Local RTX 2050 thermally aborted at `94°C`; all logit extractions ran safely on CPU.

## 4. End-to-End CPU Latency Benchmarks (2-Model vs Exact 3-Component Ensemble)

Hardware: Windows `Intel64 Family 6 Model 154 Stepping 3` (`12` logical cores, `onnxruntime 1.23.2`, `threads_per_session=4`, `n=120`, `s42` merged real weights).

| Configuration | Source File | Disk (MB) | `ml_test` F1 (`s42`) | `ECE` (`s42`, no post-cal) | P50 (ms) | P95 (ms) | P99 (ms) | `hr70` FN | `G6 <= 150ms` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `muril_cls_s42` FP32 | `v3` | `904.95` | `0.7028` | — | `28.85` | `59.63` | `85.39` | `0` | **PASS** |
| `muril_cls_s42` dynamic `QInt8` | `v3` | `661.56` | **`0.0852`** | — | `13.77` | `24.13` | `31.24` | `0` | **REJECTED** (collapse) |
| `hing_roberta + muril` FP32 `parallel_2t` | `v3` | `1964.34` | `0.7779` | — | `54.77` | **`118.35`** | `161.79` | `0` | **PASS** |
| `v3_arm3 + muril` FP32 `sequential` | `v3` | `1964.34` | `0.7916` | — | `74.08` | **`146.01`** | `207.25` | `0` | **PASS** |
| **`v3_40 + muril_40 + tfidf_20` FP32 `seq` (+JSON)** | **`v4`** | `1964.34` | `0.8050` | **`0.1993`** | `79.91` | **`161.63`** | `208.41` | `0` | **`FAIL` (`+11.6 ms`)** |
| **`v3_40 + muril_40 + tfidf_20` FP32 `par2t` (+JSON)** | **`v4`** | `1964.34` | `0.8050` | **`0.1993`** | `125.97` | **`415.64`** | `622.02` | `0` | **`FAIL`** (contention/throttle) |
| `v3_50 + muril_50` FP32 `seq` (+JSON, post-throttle) | `v4` | `1964.34` | `0.7932` | `0.1245` | `107.87` | `245.84` | `328.66` | `0` | **`FAIL`** (throttled run) |

**Critical scientific finding:** A 2-model `G6` latency pass (`146.01 ms`) **cannot** be reused for the 3-component `ens_v3_40_muril_40_tfidf_20` ensemble. Under direct end-to-end measurement including TF-IDF, policy Layers A+B, and JSON serialization (`onnx_3way_ensemble_latency_v4.json`), the 3-component ensemble scored **`161.626 ms` P95 (`G6 FAIL`)**, and sustained laptop CPU execution triggered frequency throttling (`2way_seq` degraded to `245.837 ms`). Production latency gating must be run on cold, pinned server CPUs.

## 5. Promotion Verdict

**`0` neural models promoted.** Active runtime remains `heuristic_fallback_v3`. `ens_v3_40_muril_40_tfidf_20` fails `G2` (`0.8118 < 0.8500`), `G4` (`ECE 0.0895 > 0.05`), `G6` (`161.63 ms > 150 ms`), `G8` (`0/600`, `0/5,000`), and commercial rights (`RESEARCH_ONLY`).
