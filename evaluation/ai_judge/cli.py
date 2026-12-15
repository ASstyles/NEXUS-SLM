"""CLI entry point for GAP-02A Multi-Judge AI Evaluation dry-run, pilot, and execution."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from evaluation.ai_judge.runner import MultiJudgeEvaluator, write_checksums_file  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="NEXUS-SLM GAP-02A Multi-Judge AI Evaluation Runner")
    parser.add_argument("--csv", default="evaluation/annotation_dataset_template.csv")
    parser.add_argument("--config", default="evaluation/ai_judge/judge_config.example.yaml")
    parser.add_argument("--rubric", default="evaluation/ai_judge/rubric.yaml")
    parser.add_argument("--output-dir", default="evaluation/ai_judge")
    parser.add_argument("--dry-run", action="store_true", help="Validate locally without external API calls")
    parser.add_argument("--pilot", action="store_true", help="Run stratified 20-sample pilot (60 judge requests)")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-requests", type=int, default=None)
    parser.add_argument("--max-cost-usd", type=float, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    evaluator = MultiJudgeEvaluator(
        csv_path=args.csv,
        config_path=args.config,
        rubric_path=args.rubric,
        output_dir=args.output_dir,
    )
    out = evaluator.run(
        dry_run=args.dry_run,
        pilot=args.pilot,
        max_samples=args.max_samples,
        max_requests=args.max_requests,
        max_cost_usd=args.max_cost_usd,
        seed=args.seed,
    )
    out_dir = Path(args.output_dir)
    write_checksums_file(
        out_dir,
        [
            "protocol.md",
            "rubric.yaml",
            "judge_config.example.yaml",
            "provenance_audit.md",
            "run_manifest.json",
            "judge_predictions.jsonl",
            "agreement_report.json",
            "disagreements.csv",
            "model_comparison.json",
            "results.md",
            "limitations.md",
        ],
    )
    m = out["manifest"]
    print(
        f"GAP-02A RunStatus={m['run_status']} | Selected={m['selected_sample_count']} | "
        f"APIRequests={m['execution_metrics']['api_requests_this_run']} | CostUSD={m['execution_metrics']['actual_cost_usd']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
