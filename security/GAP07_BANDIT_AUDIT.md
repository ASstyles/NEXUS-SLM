# GAP-07 Bandit Security Audit

**Repository:** `ASstyles/NEXUS-SLM`  
**Audit Date (UTC):** `2026-12-14`  
**Commit Baseline:** `7414f3f77997247b8a9c2531800211e4ca4d7f82` (`GAP-08`)  
**Tooling:** `bandit` via `.venv/Scripts/bandit.exe`

---

## 1. Executive Summary

| Scope | Baseline (`7414f3f`) | Post-GAP-07 | Delta | Suppressors Added |
|---|---:|---:|---:|---:|
| Core (`src/`, `api/`, `nexus/`, `evaluation/`) — `HIGH` | `0` | **`0`** | `0` | `0` (`# nosec`) |
| Core (`src/`, `api/`, `nexus/`, `evaluation/`) — `MEDIUM` | `19` (`17` `B615`, `2` `B104`) | **`0`** | `-19` (`-100%`) | `0` (`# nosec`) |
| Core (`src/`, `api/`, `nexus/`, `evaluation/`) — `LOW` (`-l`) | Not collected separately | `38` *(audited below)* | — | `0` |
| Scripts (`scripts/`) — `HIGH` | `1` (`B324`) | **`0`** | `-1` (`-100%`) | `0` |
| Scripts (`scripts/`) — `MEDIUM` | `67` (`58` `B615`, `8` `B310`, `1` `B614`) | `56` (`56` `B615` legacy offline scripts) | `-11` | `0` |

---

## 2. Core Codebase Baseline vs. Post-Fix (`src/`, `api/`, `nexus/`, `evaluation/`)

### 2.1 Baseline Findings (`evidence/security/gap07/bandit_core_baseline.json`)

| File | Rule ID | Severity | Baseline Count | Description & Actual Risk |
|---|---|---|---:|---|
| `src/utils/config.py` | `B104` | `MEDIUM` | `1` | Default `AppConfig.host` fell back to `"0.0.0.0"`, exposing local dev servers on all network interfaces unintentionally. |
| `api/main.py` | `B104` | `MEDIUM` | `1` | `start()` hardcoded `uvicorn.run(..., host="0.0.0.0")` instead of consuming `AppConfig.host`. |
| `src/inference/engine.py` | `B615` | `MEDIUM` | `3` | `AutoTokenizer`, `AutoConfig`, and `AutoModel` calls lacked resolved Hugging Face `revision=` pins. |
| `src/training/trainer.py` | `B615` | `MEDIUM` | `2` | `AutoTokenizer` and `AutoModelForCausalLM` loaded unpinned Hugging Face hubs by default. |
| `nexus/evaluate.py` | `B615` | `MEDIUM` | `2` | Qwen generative evaluation branch called `from_pretrained` without `resolve_hf_revision(...)`. |
| `nexus/models_fetch.py` | `B615` | `MEDIUM` | `5` | `snapshot_download` and verification smoke-inference `from_pretrained` calls lacked pinned revisions. |
| `nexus/v5_builder.py` | `B615` | `MEDIUM` | `5` | `hf_hub_download` across 5 benchmark datasets lacked pinned dataset snapshot SHAs. |
| **Core Total (`-ll`)** | — | — | **`19`** | **Post-Fix (`security/GAP07_BANDIT_RESULTS.json`): `0` findings.** |

### 2.2 Core `LOW` Severity Inventory (`evidence/security/gap07/bandit_core_all_post.json`)

A full `-l` scan across `src/`, `api/`, `nexus/`, and `evaluation/` reports `38` `LOW` findings (`0` `MEDIUM`, `0` `HIGH`):

| Rule ID | Count | Files Affected | Risk Assessment |
|---|---:|---|---|
| `B110` (`try_except_pass`) | `11` | `api/main.py` (`4`), `nexus/research_runner.py` (`2`), `api/middleware.py` (`1`), `api/shadow.py` (`1`), `nexus/mlops.py` (`1`), `src/models/prompt_formatter.py` (`1`), `src/pilot/shadow_pipeline.py` (`1`) | Best-effort telemetry/cleanup exception handlers on non-critical paths; non-exploitable, left explicit without masking. |
| `B105` (`hardcoded_password_string`) | `5` | `src/pilot/privacy_redactor.py` (`2`), `api/schemas.py` (`1`), `src/data/synthetic_generator.py` (`1`), `src/inference/parser.py` (`1`) | False positives on PII regex labels/JSON field defaults/enum tokens (`"password_reset"`). |
| `B311` (`random`) | `7` | `evaluation/inter_annotator_agreement.py` (`1`), `nexus/research_runner.py` (`1`), `nexus/v4_builder.py` (`1`), `nexus/v5_builder.py` (`1`), `src/data/splitter.py` (`1`), `src/data/synthetic_generator.py` (`1`), `src/utils/seeding.py` (`1`) | Non-cryptographic deterministic seeding, shuffling, and bootstrap resampling (`secrets` is used for security tokens). |
| `B404` / `B603` / `B607` (`subprocess`) | `11` | `nexus/research_runner.py` (`5`), `nexus/evaluate.py` (`3`), `nexus/mlops.py` (`3`) | Static command lists invoking `git rev-parse`, `git diff`, or local CLI tools (`shell=False`). |
| `B101` (`assert_used`) | `4` | `src/evaluation/temperature_scaling.py` (`2`), `nexus/research_runner.py` (`1`), `src/data/splitter.py` (`1`) | Internal invariant checks not running under `-O` security enforcement. |

---

## 3. Scripts Directory Audit (`scripts/`)

### 3.1 Remediated High & Medium Script Findings

- **`B324` (`HIGH`, resolved):** `scripts/data/audit_contamination_detailed.py` used `hashlib.md5` for deterministic template-skeleton bucketing -> updated to `hashlib.md5(..., usedforsecurity=False)`.
- **`B614` (`MEDIUM`, resolved):** `scripts/experiments/compile_five_seed_report.py` called `torch.load(...)` without `weights_only=True` -> updated to `weights_only=True`.
- **`B310` (`MEDIUM`, `8` occurrences resolved):** `scripts/deployment/{check_github_ci.py,fetch_ci_logs.py,verify_dashboard_e2e.py}` and `scripts/training/submit_kaggle_gpu_job.py` used `urllib.request.urlopen` -> replaced with explicit `requests.get`/`requests.post` with scheme-constrained endpoints and explicit timeouts.
- **`B615` (`MEDIUM`, `2` occurrences resolved):** `scripts/evaluation/run_phase6_benchmarks.py` pinned `google/muril-base-cased` via `resolve_hf_revision(...)`.

### 3.2 Remaining Offline Legacy Script `B615` Findings (`56` across `27` scripts)

Post-GAP-07 [`evidence/security/gap07/bandit_scripts_post.json`](../evidence/security/gap07/bandit_scripts_post.json) records `0` `HIGH` and `56` `MEDIUM` (`B615`) findings confined strictly to `27` legacy offline V1/V2/V4 benchmark, calibration, quantization, and exploratory training scripts:

- **Why unpinned in place:** Several legacy scripts load local directories or historical V1/V2 model IDs (e.g., `SmolLM-135M-Instruct` or CLI arguments) whose exact historical hub commit SHAs are not verified in local Hugging Face snapshots. Per GAP-07 integrity rules, **commit SHAs are never guessed or invented**.
- **Runtime isolation:** None of these `27` scripts are imported or invoked by the production FastAPI server (`api/`), runtime `src/` loaders, `nexus/` CLI evaluation/MROps pipeline, or `evaluation/` annotation portal (`0` findings in all core packages).

| Legacy Script | `B615` Count | Classification |
|---|---:|---|
| `scripts/benchmark/run_{latency,memory,model_comparison,throughput}.py` | `2` each (`8`) | Legacy V1/local model benchmark CLI scripts |
| `scripts/benchmark/run_quantization.py` | `3` | Legacy quantization benchmark CLI script |
| `scripts/benchmarking/benchmark_qwen_vs_smollm.py` | `2` | Legacy historical comparison script |
| `scripts/evaluation/benchmark_all_runtimes_v2.py` | `3` | Legacy V2 runtime harness |
| `scripts/evaluation/{calibrate_on_validation,evaluate_qwen_candidate,evaluate_qwen_clean_test,run_calibration,run_canonical_evaluation,run_final_model_acceptance_evaluation}.py` | `2` each (`12`) | Legacy pre-`nexus.evaluate` evaluation/calibration scripts |
| `scripts/experiments/run_{experiment_campaign,step4_baseline,step5_qlora,step6_eval,step9_robustness}.py` | `2` each (`10`) | Historical V1 numbered step scripts |
| `scripts/experiments_v2/{evaluate_v2_comprehensive,run_diagnostic_ablations,run_hindi_preprocessing_study,run_v2_architecture_experiments,train_nexus_v2}.py` | `2` each (`10`) | Historical V2 ablation scripts |
| `scripts/optimization/{convert_hf_to_gguf,quantize_qwen_gguf,quantize_qwen_onnx}.py` | `1` / `2` / `2` (`5`) | Legacy artifact export utilities |
| `scripts/training/train_qwen25_05b_lora.py` | `3` | Legacy V1 Qwen LoRA training script |
| **Total Legacy Offline `B615`** | **`56`** | Isolated outside core runtime packages |
