# Bandit `scripts/` Triage Report (Workstream G)

- **Generated (UTC):** `2026-12-22T16:40:41.889132+00:00`
- **Production (`src/`, `api/`, `nexus/`, `evaluation/`) Bandit `-ll` Findings:** `0` (LOW excluded: `53`, `nosec`: `0`)
- **`scripts/` Bandit `-ll` Findings:** `57` (all `57` are `B615`, MEDIUM/HIGH; 0 non-B615 findings; 0 unclassified)
- **Production `torch.load` Audit:** `3` calls, `0` unsafe/bare, `0` `trust_remote_code=True`

## Disposition Summary

| Disposition | Count | Policy Action |
| --- | ---: | --- |
| `GENUINE_RISK` | 3 | Remediate before running script (remove `trust_remote_code=True`, require pinned `--revision`) |
| `OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN` | 37 | Wire `resolve_hf_revision()` and pin `HuggingFaceTB/SmolLM-135M-Instruct` before re-running |
| `RISK_ACCEPTED_WITH_JUSTIFICATION` | 11 | Local adapter paths only; recommend adding `local_files_only=True` hardening |
| `FALSE_POSITIVE_WITH_EVIDENCE` | 6 | Explicit `local_files_only=True` verified; no HF Hub network fetch possible |
| **Total** | **57** | No blanket suppressions applied |

## Priority Genuine Risks

- **`scripts/optimization/convert_hf_to_gguf.py:199`** (`snapshot_download`, target: `CLI arg --remote <hf_repo_id> (unrestricted)`, `trust_remote_code=False`): Arbitrary user-supplied HuggingFace repo ID downloaded via snapshot_download() with no revision pin and no repository allowlist. Vendored GGUF converter should expose and enforce --revision.
- **`scripts/training/train_qwen25_05b_lora.py:252`** (`AutoTokenizer.from_pretrained`, target: `cfg base_model (default Qwen/Qwen2.5-0.5B-Instruct)`, `trust_remote_code=True`): CRITICAL supply-chain risk: combines unpinned remote HuggingFace download (no revision=) with trust_remote_code=True, enabling arbitrary Python code execution on model repo mutation or hijack. Set trust_remote_code=False and pin revision via resolve_hf_revision().
- **`scripts/training/train_qwen25_05b_lora.py:285`** (`AutoModelForCausalLM.from_pretrained`, target: `cfg base_model (default Qwen/Qwen2.5-0.5B-Instruct)`, `trust_remote_code=True`): CRITICAL supply-chain risk: combines unpinned remote HuggingFace download (no revision=) with trust_remote_code=True, enabling arbitrary Python code execution on model repo mutation or hijack. Set trust_remote_code=False and pin revision via resolve_hf_revision().

## Additional Findings Outside Bandit `scripts/` Scan

- **Notebook generator scripts emitting `trust_remote_code=True` without `revision=`:**
  - `scripts/training/generate_clean_training_notebook.py:208,305`
  - `scripts/training/generate_clean_training_notebook_v2.py:218,315`
- **Runtime `KNOWN_PINNED_HF_REVISIONS` gaps (`src/models/loader.py`):**
  - `HuggingFaceTB/SmolLM-135M-Instruct` referenced at `api/main.py:289`
  - `Qwen/Qwen2.5-1.5B-Instruct` referenced at `src/models/loader.py:51`, `src/models/loader.py:91`, `src/training/trainer.py:77`
- **Additional production HF API call gaps observed during AST check:**
  - `src/models/loader.py:106` — `ModelLoader.load_model()` calls `ModelLoader.load_tokenizer(model_name_or_path, trust_remote_code)` without forwarding `revision=revision`.
  - `src/models/loader.py:168` — `ORTModelForCausalLM.from_pretrained(...)` omits `revision=`.
  - `nexus/research_runner.py:126,128,129` — `_from_pretrained_safe()` omits `revision=` when `allow_download=True`.
  - `evaluation/ai_judge/adapters.py:57,160` — `revision` defaults to mutable branch `"main"`.

## Production `torch.load` Verification

| File | Line | `weights_only` |
| --- | ---: | --- |
| `src/inference/engine.py` | 391 | `True` |
| `nexus/evaluate.py` | 400 | `True` |
| `nexus/models_fetch.py` | 252 | `True` |

## Full Classification Table (All 57 `B615` Findings)

| File | Line | HF Call | Target | `local_files_only` | `trust_remote_code` | Disposition |
| --- | ---: | --- | --- | --- | --- | --- |
| `scripts/analysis/investigate_hrc056_and_preprocessing.py` | 105 | `AutoTokenizer.from_pretrained` | local HF cache snapshot (l3cube-pune/hing-roberta, google/muril-base-cased) | `True` | `False` | `FALSE_POSITIVE_WITH_EVIDENCE` |
| `scripts/evaluation/benchmark_all_runtimes_v2.py` | 113 | `AutoTokenizer.from_pretrained` | local path ROOT/<dir_rel> | `True` | `False` | `FALSE_POSITIVE_WITH_EVIDENCE` |
| `scripts/evaluation/benchmark_all_runtimes_v2.py` | 219 | `AutoTokenizer.from_pretrained` | local HF cache snapshot (Qwen/Qwen2.5-0.5B-Instruct) | `True` | `False` | `FALSE_POSITIVE_WITH_EVIDENCE` |
| `scripts/evaluation/benchmark_all_runtimes_v2.py` | 223 | `AutoModel.from_pretrained` | local HF cache snapshot (Qwen/Qwen2.5-0.5B-Instruct) | `True` | `False` | `FALSE_POSITIVE_WITH_EVIDENCE` |
| `scripts/experiments_v2/run_v2_architecture_experiments.py` | 141 | `AutoTokenizer.from_pretrained` | local HF cache snapshot (Qwen/Qwen2.5-0.5B-Instruct) | `True` | `False` | `FALSE_POSITIVE_WITH_EVIDENCE` |
| `scripts/experiments_v2/run_v2_architecture_experiments.py` | 146 | `AutoModel.from_pretrained` | local HF cache snapshot (Qwen/Qwen2.5-0.5B-Instruct) | `True` | `False` | `FALSE_POSITIVE_WITH_EVIDENCE` |
| `scripts/optimization/convert_hf_to_gguf.py` | 199 | `snapshot_download` | CLI arg --remote <hf_repo_id> (unrestricted) | `False` | `False` | `GENUINE_RISK` |
| `scripts/training/train_qwen25_05b_lora.py` | 252 | `AutoTokenizer.from_pretrained` | cfg base_model (default Qwen/Qwen2.5-0.5B-Instruct) | `False` | `True` | `GENUINE_RISK` |
| `scripts/training/train_qwen25_05b_lora.py` | 285 | `AutoModelForCausalLM.from_pretrained` | cfg base_model (default Qwen/Qwen2.5-0.5B-Instruct) | `False` | `True` | `GENUINE_RISK` |
| `scripts/benchmark/run_latency.py` | 40 | `AutoTokenizer.from_pretrained` | HuggingFaceTB/SmolLM-135M-Instruct | `False` | `False` | `OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN` |
| `scripts/benchmark/run_latency.py` | 44 | `AutoModelForCausalLM.from_pretrained` | HuggingFaceTB/SmolLM-135M-Instruct | `False` | `False` | `OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN` |
| `scripts/benchmark/run_memory.py` | 39 | `AutoTokenizer.from_pretrained` | HuggingFaceTB/SmolLM-135M-Instruct | `False` | `False` | `OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN` |
| `scripts/benchmark/run_memory.py` | 40 | `AutoModelForCausalLM.from_pretrained` | HuggingFaceTB/SmolLM-135M-Instruct | `False` | `False` | `OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN` |
| `scripts/benchmark/run_model_comparison.py` | 49 | `AutoTokenizer.from_pretrained` | HuggingFaceTB/SmolLM-135M-Instruct | `False` | `False` | `OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN` |
| `scripts/benchmark/run_model_comparison.py` | 53 | `AutoModelForCausalLM.from_pretrained` | HuggingFaceTB/SmolLM-135M-Instruct | `False` | `False` | `OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN` |
| `scripts/benchmark/run_quantization.py` | 33 | `AutoTokenizer.from_pretrained` | HuggingFaceTB/SmolLM-135M-Instruct | `False` | `False` | `OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN` |
| `scripts/benchmark/run_quantization.py` | 38 | `AutoModelForCausalLM.from_pretrained` | HuggingFaceTB/SmolLM-135M-Instruct | `False` | `False` | `OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN` |
| `scripts/benchmark/run_quantization.py` | 49 | `AutoModelForCausalLM.from_pretrained` | HuggingFaceTB/SmolLM-135M-Instruct | `False` | `False` | `OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN` |
| `scripts/benchmark/run_throughput.py` | 39 | `AutoTokenizer.from_pretrained` | HuggingFaceTB/SmolLM-135M-Instruct | `False` | `False` | `OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN` |
| `scripts/benchmark/run_throughput.py` | 43 | `AutoModelForCausalLM.from_pretrained` | HuggingFaceTB/SmolLM-135M-Instruct | `False` | `False` | `OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN` |
| `scripts/benchmarking/benchmark_qwen_vs_smollm.py` | 80 | `AutoTokenizer.from_pretrained` | Qwen/Qwen2.5-0.5B-Instruct | `False` | `False` | `OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN` |
| `scripts/evaluation/calibrate_on_validation.py` | 40 | `AutoModelForCausalLM.from_pretrained` | HuggingFaceTB/SmolLM-135M-Instruct | `False` | `False` | `OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN` |
| `scripts/evaluation/evaluate_qwen_candidate.py` | 231 | `AutoTokenizer.from_pretrained` | local HF snapshot or fallback Qwen/Qwen2.5-0.5B-Instruct | `False` | `False` | `OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN` |
| `scripts/evaluation/evaluate_qwen_candidate.py` | 256 | `AutoModelForCausalLM.from_pretrained` | base_model_id (default Qwen/Qwen2.5-0.5B-Instruct, CLI --base-model) | `False` | `False` | `OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN` |
| `scripts/evaluation/evaluate_qwen_clean_test.py` | 79 | `AutoModelForCausalLM.from_pretrained` | local HF snapshot or fallback Qwen/Qwen2.5-0.5B-Instruct | `False` | `False` | `OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN` |
| `scripts/evaluation/run_calibration.py` | 40 | `AutoModelForCausalLM.from_pretrained` | HuggingFaceTB/SmolLM-135M-Instruct | `False` | `False` | `OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN` |
| `scripts/evaluation/run_canonical_evaluation.py` | 72 | `AutoModelForCausalLM.from_pretrained` | HuggingFaceTB/SmolLM-135M-Instruct | `False` | `False` | `OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN` |
| `scripts/evaluation/run_final_model_acceptance_evaluation.py` | 124 | `AutoModelForCausalLM.from_pretrained` | local HF snapshot or fallback Qwen/Qwen2.5-0.5B-Instruct | `False` | `False` | `OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN` |
| `scripts/experiments/run_experiment_campaign.py` | 348 | `AutoTokenizer.from_pretrained` | HuggingFaceTB/SmolLM-135M-Instruct | `False` | `False` | `OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN` |
| `scripts/experiments/run_experiment_campaign.py` | 355 | `AutoModelForCausalLM.from_pretrained` | HuggingFaceTB/SmolLM-135M-Instruct | `False` | `False` | `OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN` |
| `scripts/experiments/run_step4_baseline.py` | 37 | `AutoTokenizer.from_pretrained` | HuggingFaceTB/SmolLM-135M-Instruct | `False` | `False` | `OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN` |
| `scripts/experiments/run_step4_baseline.py` | 41 | `AutoModelForCausalLM.from_pretrained` | HuggingFaceTB/SmolLM-135M-Instruct | `False` | `False` | `OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN` |
| `scripts/experiments/run_step5_qlora.py` | 42 | `AutoTokenizer.from_pretrained` | HuggingFaceTB/SmolLM-135M-Instruct (from configs/training/qlora_step5.yaml) | `False` | `False` | `OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN` |
| `scripts/experiments/run_step5_qlora.py` | 84 | `AutoModelForCausalLM.from_pretrained` | HuggingFaceTB/SmolLM-135M-Instruct (from configs/training/qlora_step5.yaml) | `False` | `False` | `OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN` |
| `scripts/experiments/run_step6_eval.py` | 43 | `AutoModelForCausalLM.from_pretrained` | HuggingFaceTB/SmolLM-135M-Instruct | `False` | `False` | `OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN` |
| `scripts/experiments/run_step9_robustness.py` | 31 | `AutoModelForCausalLM.from_pretrained` | HuggingFaceTB/SmolLM-135M-Instruct | `False` | `False` | `OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN` |
| `scripts/experiments_v2/evaluate_v2_comprehensive.py` | 134 | `AutoModelForCausalLM.from_pretrained` | HuggingFaceTB/SmolLM-135M-Instruct | `False` | `False` | `OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN` |
| `scripts/experiments_v2/run_diagnostic_ablations.py` | 57 | `AutoTokenizer.from_pretrained` | HuggingFaceTB/SmolLM-135M-Instruct | `False` | `False` | `OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN` |
| `scripts/experiments_v2/run_diagnostic_ablations.py` | 61 | `AutoModelForCausalLM.from_pretrained` | HuggingFaceTB/SmolLM-135M-Instruct | `False` | `False` | `OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN` |
| `scripts/experiments_v2/run_hindi_preprocessing_study.py` | 172 | `AutoTokenizer.from_pretrained` | HuggingFaceTB/SmolLM-135M-Instruct | `False` | `False` | `OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN` |
| `scripts/experiments_v2/run_hindi_preprocessing_study.py` | 176 | `AutoModelForCausalLM.from_pretrained` | HuggingFaceTB/SmolLM-135M-Instruct | `False` | `False` | `OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN` |
| `scripts/experiments_v2/train_nexus_v2.py` | 53 | `AutoTokenizer.from_pretrained` | HuggingFaceTB/SmolLM-135M-Instruct | `False` | `False` | `OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN` |
| `scripts/experiments_v2/train_nexus_v2.py` | 106 | `AutoModelForCausalLM.from_pretrained` | HuggingFaceTB/SmolLM-135M-Instruct | `False` | `False` | `OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN` |
| `scripts/optimization/quantize_qwen_gguf.py` | 65 | `AutoModelForCausalLM.from_pretrained` | cfg base_model_name_or_path (default Qwen/Qwen2.5-0.5B-Instruct) | `False` | `False` | `OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN` |
| `scripts/optimization/quantize_qwen_onnx.py` | 77 | `AutoModelForCausalLM.from_pretrained` | base_model_id (default Qwen/Qwen2.5-0.5B-Instruct, CLI --base-model) | `False` | `False` | `OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN` |
| `scripts/training/train_qwen25_05b_lora.py` | 251 | `AutoConfig.from_pretrained` | cfg base_model (default Qwen/Qwen2.5-0.5B-Instruct) | `False` | `False` | `OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN` |
| `scripts/benchmarking/benchmark_qwen_vs_smollm.py` | 79 | `AutoTokenizer.from_pretrained` | local path models/nexus_qlora_v1 | `False` | `False` | `RISK_ACCEPTED_WITH_JUSTIFICATION` |
| `scripts/evaluation/calibrate_on_validation.py` | 36 | `AutoTokenizer.from_pretrained` | local path models/nexus_qlora_v1 | `False` | `False` | `RISK_ACCEPTED_WITH_JUSTIFICATION` |
| `scripts/evaluation/evaluate_qwen_clean_test.py` | 74 | `AutoTokenizer.from_pretrained` | local path experiments/artifacts/training_runs/qwen25_05b_clean_v2_lora_run_20261030_190017/adapter | `False` | `False` | `RISK_ACCEPTED_WITH_JUSTIFICATION` |
| `scripts/evaluation/run_calibration.py` | 36 | `AutoTokenizer.from_pretrained` | local path models/nexus_qlora_v1 | `False` | `False` | `RISK_ACCEPTED_WITH_JUSTIFICATION` |
| `scripts/evaluation/run_canonical_evaluation.py` | 68 | `AutoTokenizer.from_pretrained` | local path models/nexus_qlora_v1 | `False` | `False` | `RISK_ACCEPTED_WITH_JUSTIFICATION` |
| `scripts/evaluation/run_final_model_acceptance_evaluation.py` | 118 | `AutoTokenizer.from_pretrained` | local path experiments/artifacts/training_runs/qwen25_05b_clean_v2_lora_run_20261030_190017/adapter | `False` | `False` | `RISK_ACCEPTED_WITH_JUSTIFICATION` |
| `scripts/experiments/run_step6_eval.py` | 39 | `AutoTokenizer.from_pretrained` | local path models/nexus_qlora_v1 | `False` | `False` | `RISK_ACCEPTED_WITH_JUSTIFICATION` |
| `scripts/experiments/run_step9_robustness.py` | 27 | `AutoTokenizer.from_pretrained` | local path models/nexus_qlora_v1 | `False` | `False` | `RISK_ACCEPTED_WITH_JUSTIFICATION` |
| `scripts/experiments_v2/evaluate_v2_comprehensive.py` | 130 | `AutoTokenizer.from_pretrained` | local path models/nexus_qlora_v2 | `False` | `False` | `RISK_ACCEPTED_WITH_JUSTIFICATION` |
| `scripts/optimization/quantize_qwen_gguf.py` | 74 | `AutoTokenizer.from_pretrained` | local path adapter_dir (CLI) | `False` | `False` | `RISK_ACCEPTED_WITH_JUSTIFICATION` |
| `scripts/optimization/quantize_qwen_onnx.py` | 76 | `AutoTokenizer.from_pretrained` | local path adapter_dir (CLI) | `False` | `False` | `RISK_ACCEPTED_WITH_JUSTIFICATION` |
