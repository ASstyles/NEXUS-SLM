# Multilingual Failure Analysis

**Sources:** [`evidence/multilingual_closure/model_and_perf_closure.json`](../../../evidence/multilingual_closure/model_and_perf_closure.json), [`evidence/multilingual_closure/hrc056_and_preprocessing_ablation.json`](../../../evidence/multilingual_closure/hrc056_and_preprocessing_ablation.json)

## 1. Exact Tokenizer Verification (`unk_rate = 0.0000` — Zero Devanagari Collapse)

Prior script failed offline because sorting `snapshots/` by mtime selected PR safetensors-only snapshots (`refs/pr/2`, `refs/pr/3`). Using `refs/main` loads both tokenizers cleanly offline (`local_files_only=True`):
- `l3cube-pune/hing-roberta` (`f714c4bdce6b008a2fbb84193eee99e651c59e15`, vocab `250,002`, `unk_id=3`)
- `google/muril-base-cased` (`afd9f36c7923d54e97903922ff1b260d091d202f`, vocab `197,285`, `unk_id=100`)

| Slice | `hing-roberta` Mean Tokens / UNK Rate | `muril-base-cased` Mean Tokens / UNK Rate |
|---|---|---|
| `hrc_056` (`56` chars Devanagari) | **`19` / `0.0000`** | **`18` / `0.0000`** |
| All 6 `hr70` `native_hindi` rows | `16–21` / **`0.0000`** | `15–19` / **`0.0000`** |
| `v5_multilingual_test` EN (`n=20`) | `21.35` / **`0.0000`** | `19.25` / **`0.0000`** |
| `v5_multilingual_test` HI (`n=93`) | `30.84` / **`0.0000`** | `27.28` / **`0.0000`** |
| `v5_multilingual_test` HG (`n=77`) | `30.91` / **`0.0000`** | `29.53` / **`0.0000`** |

**Conclusion:** Tokenization is **NOT** the cause of either the `G2` gap (`0.7804` vs `0.8500`) or `hrc_056`.

## 2. True Root Causes

1. **Multilingual training scarcity (`277 / 1,901` = `14.57%`):** Rare classes have only `7–18` rows in `ml_train`.
2. **Real-public vs curated-stress domain shift:** Colloquial tweets/reviews lag curated stress by ~9–10 F1 points in neural runs.
3. **Unicode/script text rewriting adds zero value:** `raw`, `nfc_ws`, `nfkc_ws_punct`, and `romanized_hinglish_norm` all plateaued at `0.6368` classical F1 (`rowdup 5x_ml`), and adding L2-normalized script indicators hurt (`0.6246 -> 0.6110`).
4. **`hrc_056` label-policy mismatch:** Explicitly described as *"Devanagari Hindi routine tracking inquiry"* (`order_tracking/medium`), yet labelled `requires_human=true` under legacy `native_hindi` fallback while `7/7` Hindi `order_tracking` and `114/132` Hindi rows in `ml_train` have `requires_human=False`. Frozen label preserved untouched.
