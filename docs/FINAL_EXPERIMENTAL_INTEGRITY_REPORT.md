# Final Experimental Integrity Report (Workstream 1)

> **Status:** Authoritative Evidence Ledger | **Canonical Verification:** `python -m nexus evaluate --suite all && python -m nexus audit && python -m nexus sync-results`

---

## 1. Executive Summary

Workstream 1 establishes mathematical and experimental reproducibility across all NEXUS-SLM datasets and models under a single-source-of-truth Python package (`nexus/`):

1. Every legacy V2, V3, Human-Dev-V1, Qwen2.5-0.5B LoRA, and TF-IDF result was reproduced from raw datasets and verified model artifacts.
2. Why `exp_v2_2_tfidf_v3_balanced_mix` (`91.55%` / `0.8966` F1 on `test_clean`, `85.71%` on `dev_audit_v3`) outperformed `exp_v2_5_hybrid_qwen_lexical_fusion` (`89.14%` / `0.8558` F1 on `test_clean`, `80.95%` on `dev_audit_v3`) was diagnosed and confirmed across clean Dataset V4 benchmarks (`N=144`).
3. A critical V2->V4 train/test pool-overlap distortion (`96.53%` inflated vs. `85.65%` strictly isolated) was surfaced with explicit `pool_overlap_disclosure` metadata in [`nexus/evaluate.py`](file:///C:/Users/avira/Desktop/NEXUS-SLM/nexus/evaluate.py).
4. All automated tables in [`README.md`](file:///C:/Users/avira/Desktop/NEXUS-SLM/README.md), [`docs/RESULTS.md`](file:///C:/Users/avira/Desktop/NEXUS-SLM/docs/RESULTS.md), [`docs/dataset_card.md`](file:///C:/Users/avira/Desktop/NEXUS-SLM/docs/dataset_card.md), and [`docs/model_card.md`](file:///C:/Users/avira/Desktop/NEXUS-SLM/docs/model_card.md) are generated programmatically from JSON artifacts via `python -m nexus sync-results` and drift-checked by CI.

---

## 2. Single-Source-of-Truth Pipeline (`python -m nexus`)

All governance, audit, evaluation, benchmarking, synchronization, and verification commands route through [`nexus/cli.py`](file:///C:/Users/avira/Desktop/NEXUS-SLM/nexus/cli.py):

| Command | Role | Primary Artifacts / Outputs |
|---|---|---|
| `python -m nexus audit` | Full forensic dataset audit + canonical/doc validation | [`experiments/artifacts/forensic_dataset_audit.json`](file:///C:/Users/avira/Desktop/NEXUS-SLM/experiments/artifacts/forensic_dataset_audit.json) |
| `python -m nexus data validate` | Verify all 28 dataset manifests, V3/V4 zero-leakage & conflict invariants | Schema & hash validation exit code |
| `python -m nexus evaluate --suite all` | Regenerate all 7 canonical JSON artifacts with dual hashes & bootstrap CIs | [`experiments/results/canonical/`](file:///C:/Users/avira/Desktop/NEXUS-SLM/experiments/results/canonical/) |
| `python -m nexus benchmark --suite models` | Execute Priority Research (10 formulations) + 3-seed V3/V4 Leaderboard | `baseline_ladder_results.json`, `priority_research_results.json` |
| `python -m nexus sync-results` | Update README, RESULTS, dataset card, and model card from JSONs | Synchronized Markdown markers |
| `python -m nexus validate-results` | Verify canonical JSON metadata completeness, LF hashes, and doc parity | CI drift check gate |
| `python -m nexus test` | Run pytest suite | Verified test pass/skip counts |

---

## 3. Complete Reproduction Matrix

### 3.1 Canonical Artifacts (`experiments/results/canonical/`)

| Artifact | Split (`N` / Uniq / Groups) | Cat Acc | Bal Acc | Cat Macro-F1 | Prio Acc | Prio Macro-F1 | Lang Acc | HR Recall (FN) | P95 Latency |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [`canon_synthetic_test_heuristic.json`](file:///C:/Users/avira/Desktop/NEXUS-SLM/experiments/results/canonical/canon_synthetic_test_heuristic.json) | `test_clean` (`746 / 291 / 66`) | 92.63% | 94.74% | 0.9300 | 42.49% | 0.3820 | 94.64% | 85.17% (31) | 0.5901 ms |
| [`canon_synthetic_test_qwen.json`](file:///C:/Users/avira/Desktop/NEXUS-SLM/experiments/results/canonical/canon_synthetic_test_qwen.json) | `test_clean` (`746 / 291 / 66`) | 53.89% | 59.39% | 0.5375 | 44.24% | 0.2491 | 84.58% | 100.00% (0) | 1384.63 ms |
| [`canon_human_development_heuristic.json`](file:///C:/Users/avira/Desktop/NEXUS-SLM/experiments/results/canonical/canon_human_development_heuristic.json) | `human_eval` (`184` dev-exposed) | 87.50% | 86.42% | 0.8814 | 63.59% | 0.6763 | 99.46% | 92.06% (5) | 0.5224 ms |
| [`canon_v3_test_heuristic.json`](file:///C:/Users/avira/Desktop/NEXUS-SLM/experiments/results/canonical/canon_v3_test_heuristic.json) | `v3/test` (`150 / 150 / 150`) | 94.67% | 94.63% | 0.9414 | 73.33% | 0.7699 | 98.00% | 89.41% (9) | 0.5941 ms |
| [`canon_v3_test_qwen_hybrid.json`](file:///C:/Users/avira/Desktop/NEXUS-SLM/experiments/results/canonical/canon_v3_test_qwen_hybrid.json) | `v3/test` (`150 / 150 / 150`) | 86.00% | 85.55% | 0.8569 | 54.00% | 0.5132 | 98.67% | 91.76% (7) | 0.6000 ms* |
| [`canon_v4_test_heuristic.json`](file:///C:/Users/avira/Desktop/NEXUS-SLM/experiments/results/canonical/canon_v4_test_heuristic.json) | `v4/test` (`144 / 144 / 144`) | 77.08% | 76.87% | 0.7900 | 64.58% | 0.6780 | 100.00% | 95.92% (2) | 0.7736 ms |
| [`canon_v4_test_qwen_hybrid.json`](file:///C:/Users/avira/Desktop/NEXUS-SLM/experiments/results/canonical/canon_v4_test_qwen_hybrid.json)** | `v4/test` (`144 / 144 / 144`) | 96.53%** | — | 0.9653** | 63.89% | 0.6038 | 98.61% | 89.80% (5) | 368.10 ms |

*\*`canon_v3_test_qwen_hybrid.json` records cached head playback latency; true Qwen2.5-0.5B frozen backbone P50/P95 is `186.37 ms / 288.78 ms` (`experiments/artifacts/runtime_inference_benchmarks_v2.json`).*  
*\*\*`pool_overlap_disclosure`: V2 hybrid checkpoint (`sha256:29156d39...`) was trained on V2 `train_clean.jsonl` before V4 split construction, overlapping with unified pool templates; strictly isolated V4 3-seed training achieves `85.65% ± 0.87%` (`0.8582 ± 0.0089` F1).*

### 3.2 Discrepancies Investigated & Root Causes Resolved

1. **`exp_v2_2` (TF-IDF Word+Char LR) vs. `exp_v2_5` (Qwen Hybrid) — Why TF-IDF Beat Qwen Hybrid on V2/V3:**
   - Reproduced verbatim from [`experiments/runs_v2.json`](file:///C:/Users/avira/Desktop/NEXUS-SLM/experiments/runs_v2.json):
     - `exp_v2_2_tfidf_v3_balanced_mix` achieved `91.55%` / `0.8966` F1 on `test_clean` and `85.71%` / `0.8617` F1 on `dev_audit_v3` (`2.08s` training, raw prio `41.29%` / `0.4226`).
     - `exp_v2_5_hybrid_qwen_lexical_fusion` achieved `89.14%` / `0.8558` F1 on `test_clean` and `80.95%` / `0.8055` F1 on `dev_audit_v3` (raw prio `48.66%` / `0.4290`, temp-scaled ECE `0.1343 -> 0.0534` at `T=0.5446`).
   - **Root Cause:** Direct high-dimensional sparse word (1–2) + char_wb (3–5) TF-IDF weights retain exact lexical and transliterated Hinglish subword signatures across `2,580` mixed rows, whereas `exp_v2_5` compresses lexical features to `384-d` SVD before fusing with `1792-d` frozen causal-LM embeddings (`mean + last token`), diluting fine-grained domain discriminators.
2. **Escalation Rate Report Drift (`75.20%` vs `72.92%`):**
   - [`nexus/reports.py`](file:///C:/Users/avira/Desktop/NEXUS-SLM/nexus/reports.py) previously displayed a stale literal `75.20%`; patched to pull directly from `canon_synthetic_test_heuristic.json['escalation_metrics']['overall_escalation_rate']` (`72.92%` after policy V3.1 generalization).
3. **Rule 12 Over-Escalation on Low-Confidence Neural Output:**
   - Because `canon_synthetic_test_qwen.json` emitted low raw confidence on noisy templates, Rule 12 triggered `100.00%` escalation (`0 FN` trivially, `1.0` escalation rate).
4. **Row Wilson CIs vs. Cluster-Aware Bootstrap CIs:**
   - On duplicated `test_clean` (`N=746`, `66` template groups), naive binomial Wilson CI claims `[90.53%, 94.29%]` for heuristic category accuracy, whereas non-parametric cluster bootstrap across the `66` independent groups reveals true uncertainty `[83.92%, 99.86%]`. Canonical JSONs report both side by side.
5. **Immutable Historical Preservation:**
   - `experiments/results/archive_v1/` and `data/v2_clean_template_grouped/` remain completely untouched.

---

## 4. Schema Metadata Recorded Per Canonical Run

Every artifact in `experiments/results/canonical/` records:
`experiment_id`, `dataset_id`, `dataset_version`, `dataset_sha256`, `dataset_split`, `record_count`, `unique_texts`, `unique_normalized_texts`, `unique_templates`, `effective_sample_size`, `model_id`, `model_version`, `policy_version`, `model_artifact_hash`, `artifact_checksums` (`dataset_raw_sha256`, `dataset_canonical_lf_sha256`, `dataset_canonical_logical_sha256`, `model_artifact_hash`), `training_configuration`, `source_commit_sha`, `random_seed`, `hardware_information`, `environment`, `metric_definitions`, `evaluation_timestamp`, and `statistical_uncertainty`.
