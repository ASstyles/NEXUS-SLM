# Repository Hygiene & Structure Audit

**Audit Date:** 2026-11-25  
**Scope:** Tracked assets, duplicate binaries/tokenizers, script consolidation, telemetry logs, markdown portability, and community governance files.

---

## 1. Duplicate Tokenizer Remediation (`34.3 MB` Redundancy Eliminated)

`git ls-files` confirmed that 4 identical `11,421,896`-byte `tokenizer.json` blobs (`1f5d3e1393e827d00e12de3753c1d60333d43476`), plus 4 copies each of `vocab.json` and `merges.txt`, were tracked inside:
1. `models/qwen25_05b_lora_seed42/` (**Canonical Retained Copy**)
2. `models/qwen25_05b_lora_seed42_gguf_q4_k_m/` (**Removed via `git rm`**)
3. `models/qwen25_05b_lora_seed42_gguf_q8_0/` (**Removed via `git rm`**)
4. `models/qwen25_05b_lora_seed42_int8/` (**Removed via `git rm`**)

Updated [`src/models/loader.py`](../src/models/loader.py), [`api/main.py`](../api/main.py), [`scripts/evaluation/benchmark_all_runtimes_v2.py`](../scripts/evaluation/benchmark_all_runtimes_v2.py), and [`tests/test_qwen_quantized_candidate.py`](../tests/test_qwen_quantized_candidate.py) so derived candidate directories seamlessly resolve tokenizer files from canonical `models/qwen25_05b_lora_seed42/`. Verified cleanly (`66 passed`).

---

## 2. Telemetry Archive & Pytest Isolation

1. **Legacy `nexus-v1.0` & Old-Schema Telemetry Cleanup:** Archived `42` obsolete rows (`37` `nexus-v1.0` rows + legacy schema records missing `request_id`/`status`) out of `monitoring/telemetry.jsonl` into [`monitoring/archive/telemetry_v1_legacy.jsonl`](../monitoring/archive/telemetry_v1_legacy.jsonl), retaining a clean `200`-row sample of current-schema records in `monitoring/telemetry.jsonl`.
2. **Test Side-Effect Isolation:** Updated [`tests/test_extended.py`](../tests/test_extended.py) to pass pytest `tmp_path` to `AdversarialBenchmark`, `RobustnessBenchmark`, and `ModelRegistry` so executing `pytest` never dirties tracked files (`experiments/artifacts/*.json`, `models/registry.json`).
3. **Temporary Directory Cleanup:** Removed leftover `tmp_test_ckpt` / `tmp_test_ckpt2` test directories from workspace root.

---

## 3. Script Inventory & Canonical CLI Consolidation

All `85` historical Python scripts under `scripts/` remain preserved cleanly by domain:

| Directory | File Count | Role | Canonical CLI Replacement (`python -m nexus`) |
|---|---:|---|---|
| `scripts/evaluation/` | 23 | Legacy evals & sync wrappers | `nexus evaluate`, `nexus generate-reports`, `nexus validate-results` |
| `scripts/data/` | 11 | Legacy dataset audit/generators | `nexus audit-data`, `nexus build-v3` |
| `scripts/experiments/` | 10 | Historical V1 MLflow / QLoRA | Preserved for historical traceability |
| `scripts/deployment/` | 9 | Smoke/security/manifest utilities | `nexus fetch-models`, CI workflows |
| `scripts/benchmarking/` | 8 | Runtime & API load probes | Preserved standalone utilities |
| `scripts/training/` | 7 | Training launchers & Kaggle builders | Preserved standalone training utilities |
| `scripts/benchmark/` | 6 | Cost/memory/quantization studies | Preserved standalone profiling |
| `scripts/experiments_v2/` | 6 | V2 architecture ablations | Superseded by `nexus train-baselines` for V3 |
| `scripts/optimization/` | 3 | GGUF / ONNX quantization scripts | Preserved standalone export utilities |
| `scripts/` root | 2 | `check_env.py`, `verify_dataset_stats.py` | `python -m nexus validate-results` |

Legacy sync scripts [`scripts/evaluation/sync_results_from_artifacts.py`](../scripts/evaluation/sync_results_from_artifacts.py) and [`scripts/evaluation/check_documentation_consistency.py`](../scripts/evaluation/check_documentation_consistency.py) now delegate directly to `nexus.reports` and `nexus.validate` with zero duplicate metric logic.

---

## 4. Markdown Portability & Governance Hygiene

1. **Sanitized Machine-Specific Links:** Replaced `file:///c:/Users/avira/...` and local `C:\Users\avira\...` paths across `35` active docs and `README.md` with portable repo-relative links.
2. **Archived Obsolete Self-Grades:** Moved `FINAL_10_OUT_OF_10_*.md`, `BASELINE_ENGINEERING_AUDIT.md`, and `REMEDIATION_BASELINE.md` into `docs/archive/`; removed `10/10` grading badges from `README.md`.
3. **Added Standard Community & Security Metadata:** Created [`CONTRIBUTING.md`](../CONTRIBUTING.md), [`CHANGELOG.md`](../CHANGELOG.md), [`SECURITY.md`](../SECURITY.md), [`CITATION.cff`](../CITATION.cff), and organized [`docs/README.md`](README.md).
