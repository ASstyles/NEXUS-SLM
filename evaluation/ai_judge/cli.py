"""CLI entry point for GAP-02A Multi-Judge AI Evaluation dry-run, Kaggle GPU pilot, and execution."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from evaluation.ai_judge.kaggle_backend import probe_kaggle_gpu_environment  # noqa: E402
from evaluation.ai_judge.runner import MultiJudgeEvaluator, write_checksums_file  # noqa: E402
from evaluation.ai_judge.synthetic_qualification import run_synthetic_qualification  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="NEXUS-SLM GAP-02A Multi-Judge AI Evaluation Runner")
    parser.add_argument("--csv", default="evaluation/annotation_dataset_template.csv")
    parser.add_argument("--config", default="evaluation/ai_judge/judge_config.kaggle.yaml")
    parser.add_argument("--rubric", default="evaluation/ai_judge/rubric.yaml")
    parser.add_argument("--output-dir", default="evaluation/ai_judge")
    parser.add_argument("--dry-run", action="store_true", help="Validate locally without inference calls")
    parser.add_argument("--pilot", action="store_true", help="Run stratified 20-sample pilot (60 judge evaluations)")
    parser.add_argument(
        "--allow-full",
        action="store_true",
        help="Explicitly unlock full 300-sample execution after reviewing pilot results",
    )
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-requests", type=int, default=None)
    parser.add_argument("--max-cost-usd", type=float, default=None)
    parser.add_argument("--expected-dataset-sha256", default=None)
    parser.add_argument(
        "--frozen-predictions",
        default="evidence/human_evaluation/gap02/frozen_model_predictions.json",
        help="Path to frozen 4-model predictions JSON for post-evaluation comparison",
    )
    parser.add_argument("--probe-gpu", action="store_true", help="Print detected GPU/CUDA/HF environment and exit")
    parser.add_argument(
        "--synthetic-qualification",
        action="store_true",
        help="Run synthetic EN/HI/HG qualification fixtures only (never touches real 300-ticket CSV)",
    )
    parser.add_argument(
        "--judge-id",
        action="append",
        default=None,
        help="Optional judge_id filter for batched execution (repeatable, e.g. --judge-id judge_b)",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.probe_gpu:
        print(json.dumps(probe_kaggle_gpu_environment(), indent=2))
        return 0

    if args.synthetic_qualification:
        qual = run_synthetic_qualification(
            config_path=args.config,
            rubric_path=args.rubric,
            output_dir=args.output_dir,
            seed=args.seed,
        )
        print(json.dumps({k: v for k, v in qual.items() if k != "per_judge"}, indent=2))
        return 0

    if not args.dry_run and not args.pilot and args.max_samples is None and not args.allow_full:
        parser.error("Live execution defaults to --pilot (20 samples). Pass --pilot or explicitly pass --allow-full.")

    evaluator = MultiJudgeEvaluator(
        csv_path=args.csv,
        frozen_predictions_path=args.frozen_predictions,
        config_path=args.config,
        rubric_path=args.rubric,
        output_dir=args.output_dir,
        expected_dataset_sha256=args.expected_dataset_sha256,
        seed=args.seed,
    )
    out = evaluator.run(
        dry_run=args.dry_run,
        pilot=args.pilot,
        max_samples=args.max_samples,
        max_requests=args.max_requests,
        max_cost_usd=args.max_cost_usd,
        seed=args.seed,
        judge_ids=args.judge_id,
    )
    out_dir = Path(args.output_dir)
    write_checksums_file(
        out_dir,
        [
            "protocol.md",
            "rubric.yaml",
            "judge_config.example.yaml",
            "judge_config.kaggle.yaml",
            "provenance_audit.md",
            "run_manifest.json",
            "judge_predictions.jsonl",
            "agreement_report.json",
            "disagreements.csv",
            "model_comparison.json",
            "runtime_gpu_report.json",
            "failed_and_unresolved.json",
            "evaluation_summary.md",
            "results.md",
            "limitations.md",
        ],
    )
    m = out["manifest"]
    print(
        f"GAP-02A RunStatus={m['run_status']} | Backend={m['backend_mode']} | Selected={m['selected_sample_count']} | "
        f"Evaluations={m['execution_metrics']['logical_evaluations_this_run']} | CostUSD={m['execution_metrics']['actual_cost_usd']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
