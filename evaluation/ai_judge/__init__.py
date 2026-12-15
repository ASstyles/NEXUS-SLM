"""GAP-02A Multi-Judge AI Evaluation Framework package for NEXUS-SLM.

Provides an independent, blind, fail-closed, checkpointed AI-judge evaluation pipeline
distinct from the blocked external human evaluation track (GAP-02).
"""

from evaluation.ai_judge.adapters import (
    JudgeConfig,
    JudgeExecutionResult,
    ProviderHttpJudgeAdapter,
    build_blind_outbound_payload,
    is_external_processing_approved,
    load_judge_configs,
)
from evaluation.ai_judge.metrics import (
    compare_four_finalists,
    compute_judge_agreement,
    evaluate_against_reference,
)
from evaluation.ai_judge.rubric import (
    DEFAULT_RUBRIC_PATH,
    JudgeStructuredResponse,
    build_blind_judge_prompt,
    load_rubric,
    validate_judge_json_response,
)
from evaluation.ai_judge.runner import MultiJudgeEvaluator, write_checksums_file

__all__ = [
    "DEFAULT_RUBRIC_PATH",
    "JudgeConfig",
    "JudgeExecutionResult",
    "JudgeStructuredResponse",
    "MultiJudgeEvaluator",
    "ProviderHttpJudgeAdapter",
    "build_blind_judge_prompt",
    "build_blind_outbound_payload",
    "compare_four_finalists",
    "compute_judge_agreement",
    "evaluate_against_reference",
    "is_external_processing_approved",
    "load_judge_configs",
    "load_rubric",
    "validate_judge_json_response",
    "write_checksums_file",
]
