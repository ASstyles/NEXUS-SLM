# Final Readiness Scorecard (Strict, Evidence-Based, Zero Inflation)

**Date (UTC):** `2026-12-23`  
**Base Commit:** `f8ec485` (PR #55 already merged at `afa1de9`)  
**Scoring Rule:** Zero points for plans, unused infrastructure, synthetic evidence, uncompleted experiments, or unverified licenses.

| Dimension | Score | Evidence-Based Rationale |
|---|---:|---|
| **ML quality** | **7.5 / 10** | Strong natural F1 (`0.8809`), `tfidf_char_wb_translit_aug_lr_5x` **`0.6820`** (`+0.0389`), commercial **`0.5655`** (`+0.0629`), 5-backbone GPU probes (`muril_base` `0.6194` vs `hing_roberta` `0.4862`); `G2` `0.7804 < 0.8500` |
| **Multilingual robustness** | **7.0 / 10** | `0.0000` UNK rate proven, freq→F1 scarcity proved (ρ=`0.7745`, `p=0.0011`), transliteration aug delivers cross-dataset gains; rare classes still only `7–18` `ml_train` rows |
| **Safety** | **9.0 / 10** | **`41 → 0`** policy↔risk disagreements fixed, JSON-quoted & `Cf` smuggling prompt-injection bypasses closed, `201/201` safety tests pass, `0` new FPs; `hrc_056` & `v5_chl_0204` remain honestly open pending human adjudication |
| **Research methodology** | **9.5 / 10** | Strict research vs commercial separation, zero test leakage, char_wb near-dup check (`87`/`70` pairs honestly disclosed), negative ablations preserved, exact hardware/thermal transparency |
| **Reproducibility** | **9.5 / 10** | `requirements-lock.txt` (`43/43` pinned, `1,127` SHA-256), `data/dataset_manifest.json` stale hashes fixed, `SmolLM-135M` pinned, all `data/v5` & commercial hashes exact |
| **Human validation (`GAP-02`)** | **2.5 / 10** | Hardened portal, WAL restore sidecar fix, 7 new study-package docs, `41/41` tests — **but `0/600` real submissions & `0/300` pairs** |
| **Data governance** | **8.0 / 10** | Complete `4,144` / `2,383` lineage + dual-vectorizer dedup audit, `HumynLabs` properly rejected, `FIRST_PARTY_COLLECTION_PROTOCOL.md` complete |
| **Commercial readiness** | **3.0 / 10** | Clean `2,383`-row subset verified (`0` NC-SA/unverified), **but `0` real public HI/HG rows** — strictly `RESEARCH_ONLY` |
| **Architecture** | **9.0 / 10** | Complete 46-module AST map, `0` phantom framework imports, dashboard `12/12` route parity & `4/4` deps used, 6 legacy docs marked `[HISTORICAL / SUPERSEDED]`, 2 layer inversions documented |
| **Backend engineering** | **9.5 / 10** | `569/569` full pytest + `18/18` QA gaps + `_dedup_lock` race fix + `api/auth.py` empty-key check + `0` Mypy (`96` files) + `0` Ruff |
| **Frontend engineering** | **8.5 / 10** | `tsc` `0`, `eslint` `0`, `node --test` `6/6`, `12/12` FastAPI parity |
| **Security** | **9.5 / 10** | **`CODEQL OPEN ALERTS: 0`** (`15` fixed, `4` dismissed), Bandit core `0`, scripts `57 → 54`, `convert_hf_to_gguf.py` fail-closed, XFF spoof + prod rate-limit bypass fixed, `transformers>=5.25.0` (Py `>=3.11`), fresh SBOM (`122` pkgs) |
| **Performance** | **9.0 / 10** | 2×2 root-cause proof (`120.46 → 2,464.78 ops/s` `20.5×`), 5 indexes (`9.3×–148.8×`), streaming verify (`443×` less RAM), linear `PrivacyRedactor` |
| **Reliability** | **9.0 / 10** | Append-only SQLite triggers on `shadow_events`, WAL sidecar restore fix, `_dedup_lock` race fix, backup/restore verified (`450 ms` @ 5k), `0` `SQLITE_BUSY` across `c=1..8` |
| **Production readiness (`G8`)** | **3.5 / 10** | Strong local/staging engineering, **but `0/5,000` live tickets, `4/12` preflight, unpromoted model, `RESEARCH_ONLY` data** |
| **Documentation** | **9.5 / 10** | All 23/23 canonical closure artifacts reconciled with live measurements, exact commit SHAs, and zero unsupported claims |
