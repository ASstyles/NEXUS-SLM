"""GAP-02A Multi-Judge AI Evaluation Framework package for NEXUS-SLM.

Provides an independent, blind, fail-closed, checkpointed AI-judge evaluation pipeline
(supporting Kaggle open-weight Hugging Face GPU inference without commercial API keys),
distinct from the blocked external human evaluation track (GAP-02).
"""

from evaluation.ai_judge.adapters import (
    BaseJudgeAdapter,
    JudgeConfig,
    JudgeExecutionResult,
    ProviderHttpJudgeAdapter,
    build_blind_outbound_payload,
    build_judge_adapter,
    is_external_processing_approved,
    load_judge_configs,
)
from evaluation.ai_judge.kaggle_backend import KaggleHFJudgeAdapter, probe_kaggle_gpu_environment
from evaluation.ai_judge.metrics import (
    compare_four_finalists,
    compute_judge_agreement,
    compute_per_judge_summary,
    evaluate_against_reference,
    extract_failed_and_unresolved,
)
from evaluation.ai_judge.rubric import (
    DEFAULT_RUBRIC_PATH,
    JudgeStructuredResponse,
    build_blind_judge_prompt,
    load_rubric,
    validate_judge_json_response,
)
from evaluation.ai_judge.runner import MultiJudgeEvaluator, write_checksums_file
from evaluation.ai_judge.synthetic_qualification import (
    SYNTHETIC_QUALIFICATION_FIXTURES,
    run_synthetic_qualification,
)

__all__ = [
    "BaseJudgeAdapter",
    "DEFAULT_RUBRIC_PATH",
    "JudgeConfig",
    "JudgeExecutionResult",
    "JudgeStructuredResponse",
    "KaggleHFJudgeAdapter",
    "MultiJudgeEvaluator",
    "ProviderHttpJudgeAdapter",
    "SYNTHETIC_QUALIFICATION_FIXTURES",
    "build_blind_judge_prompt",
    "build_blind_outbound_payload",
    "build_judge_adapter",
    "compare_four_finalists",
    "compute_judge_agreement",
    "compute_per_judge_summary",
    "evaluate_against_reference",
    "extract_failed_and_unresolved",
    "is_external_processing_approved",
    "load_judge_configs",
    "load_rubric",
    "probe_kaggle_gpu_environment",
    "run_synthetic_qualification",
    "validate_judge_json_response",
    "write_checksums_file",
]
