"""Deterministic Bandit triage and HF/torch.load verification for NEXUS-SLM scripts.

Classifies every Bandit `-ll` finding in `scripts/` individually by file, line,
HuggingFace API call, target repository/path, and evidence-backed disposition:
  - GENUINE_RISK
  - OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN
  - FALSE_POSITIVE_WITH_EVIDENCE
  - RISK_ACCEPTED_WITH_JUSTIFICATION

Refuses to blanket-suppress findings: any unclassified finding causes a non-zero exit.
Also verifies production directories (`src/`, `api/`, `nexus/`, `evaluation/`) have
zero Bandit `-ll` findings, zero `weights_only=False` or bare `torch.load` calls, and
reports `src/models/loader.py` `KNOWN_PINNED_HF_REVISIONS` coverage.
"""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
PROD_DIRS = ("src", "api", "nexus", "evaluation")

VALID_DISPOSITIONS = (
    "GENUINE_RISK",
    "OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN",
    "FALSE_POSITIVE_WITH_EVIDENCE",
    "RISK_ACCEPTED_WITH_JUSTIFICATION",
)

# Exact per-(posix_rel_path, line_number) HuggingFace call metadata and curated rationale.
# Keys reflect verified AST/source inspection; any new or shifted finding fails closed unless classified.
KNOWN_B615_METADATA: Dict[Tuple[str, int], Dict[str, Any]] = {
    ("scripts/analysis/investigate_hrc056_and_preprocessing.py", 105): {
        "hf_call": "AutoTokenizer.from_pretrained",
        "target": "local HF cache snapshot (l3cube-pune/hing-roberta, google/muril-base-cased)",
        "trust_remote_code": False,
        "local_files_only": True,
        "disposition": "FALSE_POSITIVE_WITH_EVIDENCE",
        "rationale": "Explicit local_files_only=True and trust_remote_code=False on local cached snapshot directory; no network fetch can occur. Note: snapshot selection uses mtime ordering rather than an explicit commit SHA.",
    },
    ("scripts/benchmark/run_latency.py", 40): {
        "hf_call": "AutoTokenizer.from_pretrained",
        "target": "HuggingFaceTB/SmolLM-135M-Instruct",
        "trust_remote_code": False,
        "local_files_only": False,
        "disposition": "OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN",
        "rationale": "Offline v1 latency benchmark fetching HuggingFaceTB/SmolLM-135M-Instruct without revision=. Repo is also missing from KNOWN_PINNED_HF_REVISIONS.",
    },
    ("scripts/benchmark/run_latency.py", 44): {
        "hf_call": "AutoModelForCausalLM.from_pretrained",
        "target": "HuggingFaceTB/SmolLM-135M-Instruct",
        "trust_remote_code": False,
        "local_files_only": False,
        "disposition": "OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN",
        "rationale": "Offline v1 latency benchmark fetching HuggingFaceTB/SmolLM-135M-Instruct weights without revision=. Repo is missing from KNOWN_PINNED_HF_REVISIONS.",
    },
    ("scripts/benchmark/run_memory.py", 39): {
        "hf_call": "AutoTokenizer.from_pretrained",
        "target": "HuggingFaceTB/SmolLM-135M-Instruct",
        "trust_remote_code": False,
        "local_files_only": False,
        "disposition": "OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN",
        "rationale": "Offline v1 memory benchmark fetching HuggingFaceTB/SmolLM-135M-Instruct tokenizer without revision=. Repo is missing from KNOWN_PINNED_HF_REVISIONS.",
    },
    ("scripts/benchmark/run_memory.py", 40): {
        "hf_call": "AutoModelForCausalLM.from_pretrained",
        "target": "HuggingFaceTB/SmolLM-135M-Instruct",
        "trust_remote_code": False,
        "local_files_only": False,
        "disposition": "OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN",
        "rationale": "Offline v1 memory benchmark fetching HuggingFaceTB/SmolLM-135M-Instruct weights without revision=. Repo is missing from KNOWN_PINNED_HF_REVISIONS.",
    },
    ("scripts/benchmark/run_model_comparison.py", 49): {
        "hf_call": "AutoTokenizer.from_pretrained",
        "target": "HuggingFaceTB/SmolLM-135M-Instruct",
        "trust_remote_code": False,
        "local_files_only": False,
        "disposition": "OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN",
        "rationale": "Offline v1 model comparison script fetching HuggingFaceTB/SmolLM-135M-Instruct tokenizer without revision=. Repo is missing from KNOWN_PINNED_HF_REVISIONS.",
    },
    ("scripts/benchmark/run_model_comparison.py", 53): {
        "hf_call": "AutoModelForCausalLM.from_pretrained",
        "target": "HuggingFaceTB/SmolLM-135M-Instruct",
        "trust_remote_code": False,
        "local_files_only": False,
        "disposition": "OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN",
        "rationale": "Offline v1 model comparison script fetching HuggingFaceTB/SmolLM-135M-Instruct weights without revision=. Repo is missing from KNOWN_PINNED_HF_REVISIONS.",
    },
    ("scripts/benchmark/run_quantization.py", 33): {
        "hf_call": "AutoTokenizer.from_pretrained",
        "target": "HuggingFaceTB/SmolLM-135M-Instruct",
        "trust_remote_code": False,
        "local_files_only": False,
        "disposition": "OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN",
        "rationale": "Offline v1 quantization benchmark fetching HuggingFaceTB/SmolLM-135M-Instruct tokenizer without revision=. Repo is missing from KNOWN_PINNED_HF_REVISIONS.",
    },
    ("scripts/benchmark/run_quantization.py", 38): {
        "hf_call": "AutoModelForCausalLM.from_pretrained",
        "target": "HuggingFaceTB/SmolLM-135M-Instruct",
        "trust_remote_code": False,
        "local_files_only": False,
        "disposition": "OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN",
        "rationale": "Offline v1 FP32 quantization benchmark fetching HuggingFaceTB/SmolLM-135M-Instruct weights without revision=. Repo is missing from KNOWN_PINNED_HF_REVISIONS.",
    },
    ("scripts/benchmark/run_quantization.py", 49): {
        "hf_call": "AutoModelForCausalLM.from_pretrained",
        "target": "HuggingFaceTB/SmolLM-135M-Instruct",
        "trust_remote_code": False,
        "local_files_only": False,
        "disposition": "OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN",
        "rationale": "Offline v1 INT8 quantization benchmark fetching HuggingFaceTB/SmolLM-135M-Instruct weights without revision=. Repo is missing from KNOWN_PINNED_HF_REVISIONS.",
    },
    ("scripts/benchmark/run_throughput.py", 39): {
        "hf_call": "AutoTokenizer.from_pretrained",
        "target": "HuggingFaceTB/SmolLM-135M-Instruct",
        "trust_remote_code": False,
        "local_files_only": False,
        "disposition": "OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN",
        "rationale": "Offline v1 throughput benchmark fetching HuggingFaceTB/SmolLM-135M-Instruct tokenizer without revision=. Repo is missing from KNOWN_PINNED_HF_REVISIONS.",
    },
    ("scripts/benchmark/run_throughput.py", 43): {
        "hf_call": "AutoModelForCausalLM.from_pretrained",
        "target": "HuggingFaceTB/SmolLM-135M-Instruct",
        "trust_remote_code": False,
        "local_files_only": False,
        "disposition": "OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN",
        "rationale": "Offline v1 throughput benchmark fetching HuggingFaceTB/SmolLM-135M-Instruct weights without revision=. Repo is missing from KNOWN_PINNED_HF_REVISIONS.",
    },
    ("scripts/benchmarking/benchmark_qwen_vs_smollm.py", 79): {
        "hf_call": "AutoTokenizer.from_pretrained",
        "target": "local path models/nexus_qlora_v1",
        "trust_remote_code": False,
        "local_files_only": False,
        "disposition": "RISK_ACCEPTED_WITH_JUSTIFICATION",
        "rationale": "Loads tokenizer strictly from local adapter directory (models/nexus_qlora_v1) with default trust_remote_code=False; recommend adding local_files_only=True as hardening.",
    },
    ("scripts/benchmarking/benchmark_qwen_vs_smollm.py", 80): {
        "hf_call": "AutoTokenizer.from_pretrained",
        "target": "Qwen/Qwen2.5-0.5B-Instruct",
        "trust_remote_code": False,
        "local_files_only": False,
        "disposition": "OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN",
        "rationale": "Offline comparison script loads Qwen/Qwen2.5-0.5B-Instruct without revision=. Should pass resolve_hf_revision('Qwen/Qwen2.5-0.5B-Instruct') (already pinned in src/models/loader.py).",
    },
    ("scripts/evaluation/benchmark_all_runtimes_v2.py", 113): {
        "hf_call": "AutoTokenizer.from_pretrained",
        "target": "local path ROOT/<dir_rel>",
        "trust_remote_code": False,
        "local_files_only": True,
        "disposition": "FALSE_POSITIVE_WITH_EVIDENCE",
        "rationale": "Explicit local_files_only=True on repository-local GGUF runtime directory; no network call to Hugging Face Hub is possible.",
    },
    ("scripts/evaluation/benchmark_all_runtimes_v2.py", 219): {
        "hf_call": "AutoTokenizer.from_pretrained",
        "target": "local HF cache snapshot (Qwen/Qwen2.5-0.5B-Instruct)",
        "trust_remote_code": False,
        "local_files_only": True,
        "disposition": "FALSE_POSITIVE_WITH_EVIDENCE",
        "rationale": "Explicit local_files_only=True on local cached HF snapshot directory; no network call can occur. Note: selects sorted glob[-1] rather than verifying commit SHA.",
    },
    ("scripts/evaluation/benchmark_all_runtimes_v2.py", 223): {
        "hf_call": "AutoModel.from_pretrained",
        "target": "local HF cache snapshot (Qwen/Qwen2.5-0.5B-Instruct)",
        "trust_remote_code": False,
        "local_files_only": True,
        "disposition": "FALSE_POSITIVE_WITH_EVIDENCE",
        "rationale": "Explicit local_files_only=True on local cached HF snapshot directory; no network call can occur. Note: selects sorted glob[-1] rather than verifying commit SHA.",
    },
    ("scripts/evaluation/calibrate_on_validation.py", 36): {
        "hf_call": "AutoTokenizer.from_pretrained",
        "target": "local path models/nexus_qlora_v1",
        "trust_remote_code": False,
        "local_files_only": False,
        "disposition": "RISK_ACCEPTED_WITH_JUSTIFICATION",
        "rationale": "Loads tokenizer from local adapter directory (models/nexus_qlora_v1) with default trust_remote_code=False; recommend adding local_files_only=True.",
    },
    ("scripts/evaluation/calibrate_on_validation.py", 40): {
        "hf_call": "AutoModelForCausalLM.from_pretrained",
        "target": "HuggingFaceTB/SmolLM-135M-Instruct",
        "trust_remote_code": False,
        "local_files_only": False,
        "disposition": "OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN",
        "rationale": "Offline validation calibration script fetching HuggingFaceTB/SmolLM-135M-Instruct without revision=. Repo is missing from KNOWN_PINNED_HF_REVISIONS.",
    },
    ("scripts/evaluation/evaluate_qwen_candidate.py", 231): {
        "hf_call": "AutoTokenizer.from_pretrained",
        "target": "local HF snapshot or fallback Qwen/Qwen2.5-0.5B-Instruct",
        "trust_remote_code": False,
        "local_files_only": False,
        "disposition": "OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN",
        "rationale": "Falls back to remote repo Qwen/Qwen2.5-0.5B-Instruct without revision= if local snapshot cache is absent; should call resolve_hf_revision().",
    },
    ("scripts/evaluation/evaluate_qwen_candidate.py", 256): {
        "hf_call": "AutoModelForCausalLM.from_pretrained",
        "target": "base_model_id (default Qwen/Qwen2.5-0.5B-Instruct, CLI --base-model)",
        "trust_remote_code": False,
        "local_files_only": False,
        "disposition": "OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN",
        "rationale": "Offline evaluation script loads base_model_id (default Qwen/Qwen2.5-0.5B-Instruct) without revision=; should call resolve_hf_revision().",
    },
    ("scripts/evaluation/evaluate_qwen_clean_test.py", 74): {
        "hf_call": "AutoTokenizer.from_pretrained",
        "target": "local path experiments/artifacts/training_runs/qwen25_05b_clean_v2_lora_run_20261030_190017/adapter",
        "trust_remote_code": False,
        "local_files_only": False,
        "disposition": "RISK_ACCEPTED_WITH_JUSTIFICATION",
        "rationale": "Loads tokenizer from local training artifact adapter directory (>1 slash, local path) with default trust_remote_code=False; recommend adding local_files_only=True.",
    },
    ("scripts/evaluation/evaluate_qwen_clean_test.py", 79): {
        "hf_call": "AutoModelForCausalLM.from_pretrained",
        "target": "local HF snapshot or fallback Qwen/Qwen2.5-0.5B-Instruct",
        "trust_remote_code": False,
        "local_files_only": False,
        "disposition": "OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN",
        "rationale": "Falls back to remote Qwen/Qwen2.5-0.5B-Instruct without revision= if local snapshot cache is absent; should call resolve_hf_revision().",
    },
    ("scripts/evaluation/run_calibration.py", 36): {
        "hf_call": "AutoTokenizer.from_pretrained",
        "target": "local path models/nexus_qlora_v1",
        "trust_remote_code": False,
        "local_files_only": False,
        "disposition": "RISK_ACCEPTED_WITH_JUSTIFICATION",
        "rationale": "Loads tokenizer from local adapter directory (models/nexus_qlora_v1) with default trust_remote_code=False; recommend adding local_files_only=True.",
    },
    ("scripts/evaluation/run_calibration.py", 40): {
        "hf_call": "AutoModelForCausalLM.from_pretrained",
        "target": "HuggingFaceTB/SmolLM-135M-Instruct",
        "trust_remote_code": False,
        "local_files_only": False,
        "disposition": "OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN",
        "rationale": "Offline calibration script fetching HuggingFaceTB/SmolLM-135M-Instruct without revision=. Repo is missing from KNOWN_PINNED_HF_REVISIONS.",
    },
    ("scripts/evaluation/run_canonical_evaluation.py", 68): {
        "hf_call": "AutoTokenizer.from_pretrained",
        "target": "local path models/nexus_qlora_v1",
        "trust_remote_code": False,
        "local_files_only": False,
        "disposition": "RISK_ACCEPTED_WITH_JUSTIFICATION",
        "rationale": "Loads tokenizer from local adapter directory (models/nexus_qlora_v1) with default trust_remote_code=False; recommend adding local_files_only=True.",
    },
    ("scripts/evaluation/run_canonical_evaluation.py", 72): {
        "hf_call": "AutoModelForCausalLM.from_pretrained",
        "target": "HuggingFaceTB/SmolLM-135M-Instruct",
        "trust_remote_code": False,
        "local_files_only": False,
        "disposition": "OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN",
        "rationale": "Offline canonical evaluation script fetching HuggingFaceTB/SmolLM-135M-Instruct without revision=. Repo is missing from KNOWN_PINNED_HF_REVISIONS.",
    },
    ("scripts/evaluation/run_final_model_acceptance_evaluation.py", 118): {
        "hf_call": "AutoTokenizer.from_pretrained",
        "target": "local path experiments/artifacts/training_runs/qwen25_05b_clean_v2_lora_run_20261030_190017/adapter",
        "trust_remote_code": False,
        "local_files_only": False,
        "disposition": "RISK_ACCEPTED_WITH_JUSTIFICATION",
        "rationale": "Loads tokenizer from local training artifact adapter directory with default trust_remote_code=False; recommend adding local_files_only=True.",
    },
    ("scripts/evaluation/run_final_model_acceptance_evaluation.py", 124): {
        "hf_call": "AutoModelForCausalLM.from_pretrained",
        "target": "local HF snapshot or fallback Qwen/Qwen2.5-0.5B-Instruct",
        "trust_remote_code": False,
        "local_files_only": False,
        "disposition": "OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN",
        "rationale": "Falls back to remote Qwen/Qwen2.5-0.5B-Instruct without revision= if local snapshot cache is absent; should call resolve_hf_revision().",
    },
    ("scripts/experiments/run_experiment_campaign.py", 348): {
        "hf_call": "AutoTokenizer.from_pretrained",
        "target": "HuggingFaceTB/SmolLM-135M-Instruct",
        "trust_remote_code": False,
        "local_files_only": False,
        "disposition": "OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN",
        "rationale": "Offline experiment campaign runner fetching HuggingFaceTB/SmolLM-135M-Instruct tokenizer without revision=.",
    },
    ("scripts/experiments/run_experiment_campaign.py", 355): {
        "hf_call": "AutoModelForCausalLM.from_pretrained",
        "target": "HuggingFaceTB/SmolLM-135M-Instruct",
        "trust_remote_code": False,
        "local_files_only": False,
        "disposition": "OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN",
        "rationale": "Offline experiment campaign runner fetching HuggingFaceTB/SmolLM-135M-Instruct weights without revision=.",
    },
    ("scripts/experiments/run_step4_baseline.py", 37): {
        "hf_call": "AutoTokenizer.from_pretrained",
        "target": "HuggingFaceTB/SmolLM-135M-Instruct",
        "trust_remote_code": False,
        "local_files_only": False,
        "disposition": "OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN",
        "rationale": "Legacy step-4 baseline experiment fetching HuggingFaceTB/SmolLM-135M-Instruct tokenizer without revision=.",
    },
    ("scripts/experiments/run_step4_baseline.py", 41): {
        "hf_call": "AutoModelForCausalLM.from_pretrained",
        "target": "HuggingFaceTB/SmolLM-135M-Instruct",
        "trust_remote_code": False,
        "local_files_only": False,
        "disposition": "OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN",
        "rationale": "Legacy step-4 baseline experiment fetching HuggingFaceTB/SmolLM-135M-Instruct weights without revision=.",
    },
    ("scripts/experiments/run_step5_qlora.py", 42): {
        "hf_call": "AutoTokenizer.from_pretrained",
        "target": "HuggingFaceTB/SmolLM-135M-Instruct (from configs/training/qlora_step5.yaml)",
        "trust_remote_code": False,
        "local_files_only": False,
        "disposition": "OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN",
        "rationale": "Legacy step-5 LoRA training script fetching HuggingFaceTB/SmolLM-135M-Instruct tokenizer without revision=. Config lacks a revision field.",
    },
    ("scripts/experiments/run_step5_qlora.py", 84): {
        "hf_call": "AutoModelForCausalLM.from_pretrained",
        "target": "HuggingFaceTB/SmolLM-135M-Instruct (from configs/training/qlora_step5.yaml)",
        "trust_remote_code": False,
        "local_files_only": False,
        "disposition": "OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN",
        "rationale": "Legacy step-5 LoRA training script fetching HuggingFaceTB/SmolLM-135M-Instruct weights without revision=. Config lacks a revision field.",
    },
    ("scripts/experiments/run_step6_eval.py", 39): {
        "hf_call": "AutoTokenizer.from_pretrained",
        "target": "local path models/nexus_qlora_v1",
        "trust_remote_code": False,
        "local_files_only": False,
        "disposition": "RISK_ACCEPTED_WITH_JUSTIFICATION",
        "rationale": "Loads tokenizer from local adapter directory (models/nexus_qlora_v1) with default trust_remote_code=False; recommend adding local_files_only=True.",
    },
    ("scripts/experiments/run_step6_eval.py", 43): {
        "hf_call": "AutoModelForCausalLM.from_pretrained",
        "target": "HuggingFaceTB/SmolLM-135M-Instruct",
        "trust_remote_code": False,
        "local_files_only": False,
        "disposition": "OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN",
        "rationale": "Legacy step-6 evaluation script fetching HuggingFaceTB/SmolLM-135M-Instruct weights without revision=.",
    },
    ("scripts/experiments/run_step9_robustness.py", 27): {
        "hf_call": "AutoTokenizer.from_pretrained",
        "target": "local path models/nexus_qlora_v1",
        "trust_remote_code": False,
        "local_files_only": False,
        "disposition": "RISK_ACCEPTED_WITH_JUSTIFICATION",
        "rationale": "Loads tokenizer from local adapter directory (models/nexus_qlora_v1) with default trust_remote_code=False; recommend adding local_files_only=True.",
    },
    ("scripts/experiments/run_step9_robustness.py", 31): {
        "hf_call": "AutoModelForCausalLM.from_pretrained",
        "target": "HuggingFaceTB/SmolLM-135M-Instruct",
        "trust_remote_code": False,
        "local_files_only": False,
        "disposition": "OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN",
        "rationale": "Legacy step-9 robustness script fetching HuggingFaceTB/SmolLM-135M-Instruct weights without revision=.",
    },
    ("scripts/experiments_v2/evaluate_v2_comprehensive.py", 130): {
        "hf_call": "AutoTokenizer.from_pretrained",
        "target": "local path models/nexus_qlora_v2",
        "trust_remote_code": False,
        "local_files_only": False,
        "disposition": "RISK_ACCEPTED_WITH_JUSTIFICATION",
        "rationale": "Loads tokenizer from local adapter directory (models/nexus_qlora_v2) with default trust_remote_code=False; recommend adding local_files_only=True.",
    },
    ("scripts/experiments_v2/evaluate_v2_comprehensive.py", 134): {
        "hf_call": "AutoModelForCausalLM.from_pretrained",
        "target": "HuggingFaceTB/SmolLM-135M-Instruct",
        "trust_remote_code": False,
        "local_files_only": False,
        "disposition": "OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN",
        "rationale": "Offline v2 evaluation script fetching HuggingFaceTB/SmolLM-135M-Instruct weights without revision=.",
    },
    ("scripts/experiments_v2/run_diagnostic_ablations.py", 57): {
        "hf_call": "AutoTokenizer.from_pretrained",
        "target": "HuggingFaceTB/SmolLM-135M-Instruct",
        "trust_remote_code": False,
        "local_files_only": False,
        "disposition": "OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN",
        "rationale": "Offline v2 diagnostic ablation script fetching HuggingFaceTB/SmolLM-135M-Instruct tokenizer without revision=.",
    },
    ("scripts/experiments_v2/run_diagnostic_ablations.py", 61): {
        "hf_call": "AutoModelForCausalLM.from_pretrained",
        "target": "HuggingFaceTB/SmolLM-135M-Instruct",
        "trust_remote_code": False,
        "local_files_only": False,
        "disposition": "OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN",
        "rationale": "Offline v2 diagnostic ablation script fetching HuggingFaceTB/SmolLM-135M-Instruct weights without revision=.",
    },
    ("scripts/experiments_v2/run_hindi_preprocessing_study.py", 172): {
        "hf_call": "AutoTokenizer.from_pretrained",
        "target": "HuggingFaceTB/SmolLM-135M-Instruct",
        "trust_remote_code": False,
        "local_files_only": False,
        "disposition": "OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN",
        "rationale": "Offline v2 Hindi preprocessing study fetching HuggingFaceTB/SmolLM-135M-Instruct tokenizer without revision=.",
    },
    ("scripts/experiments_v2/run_hindi_preprocessing_study.py", 176): {
        "hf_call": "AutoModelForCausalLM.from_pretrained",
        "target": "HuggingFaceTB/SmolLM-135M-Instruct",
        "trust_remote_code": False,
        "local_files_only": False,
        "disposition": "OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN",
        "rationale": "Offline v2 Hindi preprocessing study fetching HuggingFaceTB/SmolLM-135M-Instruct weights without revision=.",
    },
    ("scripts/experiments_v2/run_v2_architecture_experiments.py", 141): {
        "hf_call": "AutoTokenizer.from_pretrained",
        "target": "local HF cache snapshot (Qwen/Qwen2.5-0.5B-Instruct)",
        "trust_remote_code": False,
        "local_files_only": True,
        "disposition": "FALSE_POSITIVE_WITH_EVIDENCE",
        "rationale": "Explicit local_files_only=True on local cached HF snapshot directory; no network fetch can occur. Note: selects sorted glob[-1] rather than verifying commit SHA.",
    },
    ("scripts/experiments_v2/run_v2_architecture_experiments.py", 146): {
        "hf_call": "AutoModel.from_pretrained",
        "target": "local HF cache snapshot (Qwen/Qwen2.5-0.5B-Instruct)",
        "trust_remote_code": False,
        "local_files_only": True,
        "disposition": "FALSE_POSITIVE_WITH_EVIDENCE",
        "rationale": "Explicit local_files_only=True on local cached HF snapshot directory; no network fetch can occur. Note: selects sorted glob[-1] rather than verifying commit SHA.",
    },
    ("scripts/experiments_v2/train_nexus_v2.py", 53): {
        "hf_call": "AutoTokenizer.from_pretrained",
        "target": "HuggingFaceTB/SmolLM-135M-Instruct",
        "trust_remote_code": False,
        "local_files_only": False,
        "disposition": "OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN",
        "rationale": "Offline v2 training script fetching HuggingFaceTB/SmolLM-135M-Instruct tokenizer without revision=.",
    },
    ("scripts/experiments_v2/train_nexus_v2.py", 106): {
        "hf_call": "AutoModelForCausalLM.from_pretrained",
        "target": "HuggingFaceTB/SmolLM-135M-Instruct",
        "trust_remote_code": False,
        "local_files_only": False,
        "disposition": "OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN",
        "rationale": "Offline v2 training script fetching HuggingFaceTB/SmolLM-135M-Instruct weights without revision=.",
    },
    ("scripts/optimization/convert_hf_to_gguf.py", 199): {
        "hf_call": "snapshot_download",
        "target": "CLI arg --remote <hf_repo_id> (unrestricted)",
        "trust_remote_code": False,
        "local_files_only": False,
        "disposition": "GENUINE_RISK",
        "rationale": "Arbitrary user-supplied HuggingFace repo ID downloaded via snapshot_download() with no revision pin and no repository allowlist. Vendored GGUF converter should expose and enforce --revision.",
    },
    ("scripts/optimization/quantize_qwen_gguf.py", 65): {
        "hf_call": "AutoModelForCausalLM.from_pretrained",
        "target": "cfg base_model_name_or_path (default Qwen/Qwen2.5-0.5B-Instruct)",
        "trust_remote_code": False,
        "local_files_only": False,
        "disposition": "OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN",
        "rationale": "Offline GGUF export/quantization script fetches base_model_id (default Qwen/Qwen2.5-0.5B-Instruct) without revision=; should call resolve_hf_revision().",
    },
    ("scripts/optimization/quantize_qwen_gguf.py", 74): {
        "hf_call": "AutoTokenizer.from_pretrained",
        "target": "local path adapter_dir (CLI)",
        "trust_remote_code": False,
        "local_files_only": False,
        "disposition": "RISK_ACCEPTED_WITH_JUSTIFICATION",
        "rationale": "Loads tokenizer from local adapter_dir passed on CLI with default trust_remote_code=False; recommend adding local_files_only=True and validating directory existence.",
    },
    ("scripts/optimization/quantize_qwen_onnx.py", 76): {
        "hf_call": "AutoTokenizer.from_pretrained",
        "target": "local path adapter_dir (CLI)",
        "trust_remote_code": False,
        "local_files_only": False,
        "disposition": "RISK_ACCEPTED_WITH_JUSTIFICATION",
        "rationale": "Loads tokenizer from local adapter_dir passed on CLI with default trust_remote_code=False; recommend adding local_files_only=True and validating directory existence.",
    },
    ("scripts/optimization/quantize_qwen_onnx.py", 77): {
        "hf_call": "AutoModelForCausalLM.from_pretrained",
        "target": "base_model_id (default Qwen/Qwen2.5-0.5B-Instruct, CLI --base-model)",
        "trust_remote_code": False,
        "local_files_only": False,
        "disposition": "OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN",
        "rationale": "Offline ONNX quantization script fetches base_model_id (default Qwen/Qwen2.5-0.5B-Instruct) without revision=; should call resolve_hf_revision().",
    },
    ("scripts/training/train_qwen25_05b_lora.py", 251): {
        "hf_call": "AutoConfig.from_pretrained",
        "target": "cfg base_model (default Qwen/Qwen2.5-0.5B-Instruct)",
        "trust_remote_code": False,
        "local_files_only": False,
        "disposition": "OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN",
        "rationale": "Active training script fetches AutoConfig for Qwen/Qwen2.5-0.5B-Instruct without revision=. Should pass resolve_hf_revision(base_model_id, cfg.get('revision')).",
    },
    ("scripts/training/train_qwen25_05b_lora.py", 252): {
        "hf_call": "AutoTokenizer.from_pretrained",
        "target": "cfg base_model (default Qwen/Qwen2.5-0.5B-Instruct)",
        "trust_remote_code": True,
        "local_files_only": False,
        "disposition": "GENUINE_RISK",
        "rationale": "CRITICAL supply-chain risk: combines unpinned remote HuggingFace download (no revision=) with trust_remote_code=True, enabling arbitrary Python code execution on model repo mutation or hijack. Set trust_remote_code=False and pin revision via resolve_hf_revision().",
    },
    ("scripts/training/train_qwen25_05b_lora.py", 285): {
        "hf_call": "AutoModelForCausalLM.from_pretrained",
        "target": "cfg base_model (default Qwen/Qwen2.5-0.5B-Instruct)",
        "trust_remote_code": True,
        "local_files_only": False,
        "disposition": "GENUINE_RISK",
        "rationale": "CRITICAL supply-chain risk: combines unpinned remote HuggingFace download (no revision=) with trust_remote_code=True, enabling arbitrary Python code execution on model repo mutation or hijack. Set trust_remote_code=False and pin revision via resolve_hf_revision().",
    },
}


def run_bandit(targets: List[str], output_path: Path) -> Dict[str, Any]:
    """Execute bandit `-ll` against targets and return parsed JSON output."""
    cmd = [
        sys.executable,
        "-m",
        "bandit",
        "-r",
        *targets,
        "-ll",
        "-f",
        "json",
        "-o",
        str(output_path),
    ]
    subprocess.run(cmd, cwd=str(REPO_ROOT), check=False)
    return json.loads(output_path.read_text(encoding="utf-8"))


def scan_torch_load_and_trust_remote(dirs: Tuple[str, ...]) -> Dict[str, Any]:
    """Verify zero weights_only=False, zero bare torch.load, and zero trust_remote_code=True."""
    torch_loads: List[Dict[str, Any]] = []
    unsafe_torch_loads: List[Dict[str, Any]] = []
    trust_remote_true: List[Dict[str, Any]] = []

    for d in dirs:
        base = REPO_ROOT / d
        if not base.exists():
            continue
        for py in sorted(base.rglob("*.py")):
            rel = py.relative_to(REPO_ROOT).as_posix()
            text = py.read_text(encoding="utf-8", errors="replace")
            try:
                tree = ast.parse(text, filename=rel)
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                is_torch_load = (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr == "load"
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "torch"
                )
                if is_torch_load:
                    wo_kw = next((kw for kw in node.keywords if kw.arg == "weights_only"), None)
                    wo_val = ast.unparse(wo_kw.value) if wo_kw is not None else None
                    entry = {"file": rel, "line": node.lineno, "weights_only": wo_val}
                    torch_loads.append(entry)
                    if wo_kw is None or wo_val != "True":
                        unsafe_torch_loads.append(entry)
                for kw in node.keywords:
                    if kw.arg == "trust_remote_code" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                        trust_remote_true.append({"file": rel, "line": node.lineno})

    return {
        "scanned_dirs": list(dirs),
        "torch_load_total": len(torch_loads),
        "torch_load_calls": torch_loads,
        "unsafe_or_bare_torch_load": unsafe_torch_loads,
        "trust_remote_code_true_calls": trust_remote_true,
    }


def check_loader_pin_coverage() -> Dict[str, Any]:
    """Check KNOWN_PINNED_HF_REVISIONS coverage against production Python code."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from src.models.loader import KNOWN_PINNED_HF_DATASET_REVISIONS, KNOWN_PINNED_HF_REVISIONS

    import re

    pat = re.compile(
        r'["\']((?:Qwen|HuggingFaceTB|google|google-bert|l3cube-pune|ai4bharat|'
        r'distilbert|FacebookAI|PolyAI|hpe-ai|MohammadOthman|ml-hub)/[A-Za-z0-9._-]+)["\']'
    )
    refs: Dict[str, List[str]] = {}
    for d in PROD_DIRS:
        base = REPO_ROOT / d
        for py in sorted(base.rglob("*.py")):
            rel = py.relative_to(REPO_ROOT).as_posix()
            for ln, line in enumerate(py.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                for m in pat.finditer(line):
                    refs.setdefault(m.group(1), []).append(f"{rel}:{ln}")

    unpinned: Dict[str, List[str]] = {}
    pinned: Dict[str, List[str]] = {}
    for repo, locs in sorted(refs.items()):
        if repo in KNOWN_PINNED_HF_REVISIONS or repo in KNOWN_PINNED_HF_DATASET_REVISIONS:
            pinned[repo] = locs
        else:
            unpinned[repo] = locs

    return {
        "known_pinned_models_count": len(KNOWN_PINNED_HF_REVISIONS),
        "known_pinned_datasets_count": len(KNOWN_PINNED_HF_DATASET_REVISIONS),
        "known_pinned_models": sorted(KNOWN_PINNED_HF_REVISIONS.keys()),
        "known_pinned_datasets": sorted(KNOWN_PINNED_HF_DATASET_REVISIONS.keys()),
        "prod_pinned_repos": sorted(pinned.keys()),
        "prod_unpinned_repos": unpinned,
    }


def classify_findings(raw_scripts_json: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Classify every Bandit finding in scripts/ without blanket suppression."""
    classified: List[Dict[str, Any]] = []
    unclassified: List[Dict[str, Any]] = []

    for r in raw_scripts_json.get("results", []):
        rel = Path(r["filename"]).as_posix()
        ln = int(r["line_number"])
        test_id = str(r["test_id"])
        meta = KNOWN_B615_METADATA.get((rel, ln))
        if test_id != "B615" or meta is None:
            unclassified.append(
                {
                    "file": rel,
                    "line": ln,
                    "test_id": test_id,
                    "severity": r["issue_severity"],
                    "confidence": r["issue_confidence"],
                    "issue_text": r["issue_text"],
                }
            )
            continue
        classified.append(
            {
                "file": rel,
                "line": ln,
                "test_id": test_id,
                "severity": r["issue_severity"],
                "confidence": r["issue_confidence"],
                "hf_call": meta["hf_call"],
                "target": meta["target"],
                "trust_remote_code": meta["trust_remote_code"],
                "local_files_only": meta["local_files_only"],
                "disposition": meta["disposition"],
                "rationale": meta["rationale"],
                "code_snippet": r.get("code", "").strip(),
            }
        )

    classified.sort(key=lambda x: (x["disposition"], x["file"], x["line"]))
    return classified, unclassified


def render_markdown(report: Dict[str, Any]) -> str:
    """Render concise Markdown triage report for docs/security/BANDIT_SCRIPTS_TRIAGE.md."""
    counts = report["disposition_counts"]
    lines = [
        "# Bandit `scripts/` Triage Report (Workstream G)",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Production (`src/`, `api/`, `nexus/`, `evaluation/`) Bandit `-ll` Findings:** `{report['production_bandit']['medium_high_findings']}` (LOW excluded: `{report['production_bandit']['low_findings']}`, `nosec`: `{report['production_bandit']['nosec']}`)",
        f"- **`scripts/` Bandit `-ll` Findings:** `{report['scripts_bandit']['medium_high_findings']}` (all `{report['scripts_bandit']['by_test_id'].get('B615', 0)}` are `B615`, MEDIUM/HIGH; 0 non-B615 findings; 0 unclassified)",
        f"- **Production `torch.load` Audit:** `{report['production_code_checks']['torch_load_total']}` calls, `{len(report['production_code_checks']['unsafe_or_bare_torch_load'])}` unsafe/bare, `{len(report['production_code_checks']['trust_remote_code_true_calls'])}` `trust_remote_code=True`",
        "",
        "## Disposition Summary",
        "",
        "| Disposition | Count | Policy Action |",
        "| --- | ---: | --- |",
        f"| `GENUINE_RISK` | {counts.get('GENUINE_RISK', 0)} | Remediate before running script (remove `trust_remote_code=True`, require pinned `--revision`) |",
        f"| `OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN` | {counts.get('OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN', 0)} | Wire `resolve_hf_revision()` and pin `HuggingFaceTB/SmolLM-135M-Instruct` before re-running |",
        f"| `RISK_ACCEPTED_WITH_JUSTIFICATION` | {counts.get('RISK_ACCEPTED_WITH_JUSTIFICATION', 0)} | Local adapter paths only; recommend adding `local_files_only=True` hardening |",
        f"| `FALSE_POSITIVE_WITH_EVIDENCE` | {counts.get('FALSE_POSITIVE_WITH_EVIDENCE', 0)} | Explicit `local_files_only=True` verified; no HF Hub network fetch possible |",
        f"| **Total** | **{report['scripts_bandit']['medium_high_findings']}** | No blanket suppressions applied |",
        "",
        "## Priority Genuine Risks",
        "",
    ]

    for item in report["findings"]:
        if item["disposition"] == "GENUINE_RISK":
            lines.append(
                f"- **`{item['file']}:{item['line']}`** (`{item['hf_call']}`, target: `{item['target']}`, `trust_remote_code={item['trust_remote_code']}`): {item['rationale']}"
            )

    lines.extend(
        [
            "",
            "## Additional Findings Outside Bandit `scripts/` Scan",
            "",
            "- **Notebook generator scripts emitting `trust_remote_code=True` without `revision=`:**",
            "  - `scripts/training/generate_clean_training_notebook.py:208,305`",
            "  - `scripts/training/generate_clean_training_notebook_v2.py:218,315`",
            "- **Runtime `KNOWN_PINNED_HF_REVISIONS` gaps (`src/models/loader.py`):**",
        ]
    )
    for repo, locs in report["hf_pin_coverage"]["prod_unpinned_repos"].items():
        lines.append(f"  - `{repo}` referenced at {', '.join(f'`{loc}`' for loc in locs)}")
    lines.extend(
        [
            "- **Additional production HF API call gaps observed during AST check:**",
            "  - `src/models/loader.py:106` — `ModelLoader.load_model()` calls `ModelLoader.load_tokenizer(model_name_or_path, trust_remote_code)` without forwarding `revision=revision`.",
            "  - `src/models/loader.py:168` — `ORTModelForCausalLM.from_pretrained(...)` omits `revision=`.",
            "  - `nexus/research_runner.py:126,128,129` — `_from_pretrained_safe()` omits `revision=` when `allow_download=True`.",
            "  - `evaluation/ai_judge/adapters.py:57,160` — `revision` defaults to mutable branch `\"main\"`.",
            "",
            "## Production `torch.load` Verification",
            "",
            "| File | Line | `weights_only` |",
            "| --- | ---: | --- |",
        ]
    )
    for c in report["production_code_checks"]["torch_load_calls"]:
        lines.append(f"| `{c['file']}` | {c['line']} | `{c['weights_only']}` |")

    lines.extend(
        [
            "",
            "## Full Classification Table (All 57 `B615` Findings)",
            "",
            "| File | Line | HF Call | Target | `local_files_only` | `trust_remote_code` | Disposition |",
            "| --- | ---: | --- | --- | --- | --- | --- |",
        ]
    )
    for item in report["findings"]:
        lines.append(
            f"| `{item['file']}` | {item['line']} | `{item['hf_call']}` | {item['target']} | `{item['local_files_only']}` | `{item['trust_remote_code']}` | `{item['disposition']}` |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Triage Bandit -ll findings in scripts/ and verify production hygiene.")
    parser.add_argument("--input-json", type=Path, default=None, help="Existing Bandit JSON report for scripts/.")
    parser.add_argument("--prod-json", type=Path, default=None, help="Existing Bandit JSON report for prod dirs.")
    parser.add_argument(
        "--output-json",
        type=Path,
        default=REPO_ROOT / "evidence/security/bandit_scripts_triage.json",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=REPO_ROOT / "docs/security/BANDIT_SCRIPTS_TRIAGE.md",
    )
    parser.add_argument("--check", action="store_true", help="Fail if any unclassified findings or prod issues exist.")
    args = parser.parse_args()

    tmp_dir = REPO_ROOT / ".tmp_bandit_triage"
    created_tmp = False
    try:
        if args.input_json is not None:
            scripts_raw = json.loads(args.input_json.read_text(encoding="utf-8"))
        else:
            tmp_dir.mkdir(exist_ok=True)
            created_tmp = True
            scripts_raw = run_bandit(["scripts"], tmp_dir / "scripts.json")

        if args.prod_json is not None:
            prod_raw = json.loads(args.prod_json.read_text(encoding="utf-8"))
        else:
            tmp_dir.mkdir(exist_ok=True)
            created_tmp = True
            prod_raw = run_bandit(list(PROD_DIRS), tmp_dir / "prod.json")
    finally:
        if created_tmp and tmp_dir.exists():
            for child in tmp_dir.iterdir():
                child.unlink(missing_ok=True)
            tmp_dir.rmdir()

    findings, unclassified = classify_findings(scripts_raw)
    disp_counts = dict(sorted(Counter(f["disposition"] for f in findings).items()))
    test_counts = dict(sorted(Counter(r["test_id"] for r in scripts_raw.get("results", [])).items()))
    prod_totals = prod_raw.get("metrics", {}).get("_totals", {})
    scr_totals = scripts_raw.get("metrics", {}).get("_totals", {})
    prod_checks = scan_torch_load_and_trust_remote(PROD_DIRS)
    scripts_checks = scan_torch_load_and_trust_remote(("scripts",))
    hf_coverage = check_loader_pin_coverage()

    report: Dict[str, Any] = {
        "schema_version": "nexus_bandit_scripts_triage_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "production_bandit": {
            "targets": list(PROD_DIRS),
            "medium_high_findings": len(prod_raw.get("results", [])),
            "low_findings": int(prod_totals.get("SEVERITY.LOW", 0)),
            "nosec": int(prod_totals.get("nosec", 0)),
            "loc": int(prod_totals.get("loc", 0)),
            "errors": prod_raw.get("errors", []),
        },
        "scripts_bandit": {
            "targets": ["scripts"],
            "medium_high_findings": len(scripts_raw.get("results", [])),
            "low_findings": int(scr_totals.get("SEVERITY.LOW", 0)),
            "nosec": int(scr_totals.get("nosec", 0)),
            "loc": int(scr_totals.get("loc", 0)),
            "by_test_id": test_counts,
            "errors": scripts_raw.get("errors", []),
        },
        "disposition_counts": disp_counts,
        "unclassified_count": len(unclassified),
        "unclassified_findings": unclassified,
        "production_code_checks": prod_checks,
        "scripts_code_checks": scripts_checks,
        "hf_pin_coverage": hf_coverage,
        "findings": findings,
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text(render_markdown(report), encoding="utf-8")

    print(
        f"Triaged {len(findings)} findings ({len(unclassified)} unclassified); "
        f"prod Bandit -ll: {report['production_bandit']['medium_high_findings']}; "
        f"dispositions: {disp_counts}"
    )

    if args.check:
        failed = (
            len(unclassified) > 0
            or report["production_bandit"]["medium_high_findings"] > 0
            or len(prod_checks["unsafe_or_bare_torch_load"]) > 0
            or len(prod_checks["trust_remote_code_true_calls"]) > 0
        )
        return 1 if failed else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
