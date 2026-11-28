"""Unified command-line interface for `python -m nexus`."""

from __future__ import annotations

import argparse
import json


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="nexus",
        description="NEXUS-SLM canonical evaluation, data integrity, baseline ladder, and report verification CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_eval = sub.add_parser("evaluate", help="Run canonical evaluation and write standardized JSON artifact.")
    p_eval.add_argument("--dataset", help="Dataset ID (synthetic-test, human-development, v3-test, v3-val, v3-cal, v3-diverse-audit, v4-test, v4-val, v4-cal)")
    p_eval.add_argument("--engine", help="Engine ID (heuristic, qwen, qwen-hybrid)")
    p_eval.add_argument("--suite", choices=["all"], help="Run all canonical evaluations cleanly")
    p_eval.add_argument("--seed", type=int, default=42, help="Random seed for bootstrap uncertainty")
    p_eval.add_argument("--live", action="store_true", help="Force live Qwen generative inference instead of verified cached predictions")

    sub.add_parser("audit", help="Run complete forensic data audit and canonical artifact/doc validation.")
    sub.add_parser("audit-data", help="Run complete forensic duplicate, conflict, diversity, and leakage audit across all datasets.")
    sub.add_parser("build-v3", help="Build deduplicated, rubric-adjudicated, group-isolated Dataset V3 under data/v3/.")
    sub.add_parser("build-v4", help="Build deduplicated, Rubric V4.0.0 adjudicated Dataset V4 under data/v4/.")

    p_data = sub.add_parser("data", help="Dataset governance subcommands (validate, build-v3, build-v4).")
    p_data.add_argument("data_action", choices=["validate", "build-v3", "build-v4"])

    sub.add_parser("train-baselines", help="Run Priority Research (Phase D) and Baseline Ladder across 3 seeds.")
    p_bench = sub.add_parser("benchmark", help="Run model/priority benchmark suites.")
    p_bench.add_argument("--suite", default="models", choices=["models"], help="Benchmark suite to run")

    sub.add_parser("validate-results", help="Verify canonical JSON artifacts, hashes, archives, manifests, and doc synchronization.")
    sub.add_parser("generate-reports", help="Synchronize benchmark tables and dataset/model cards from canonical artifacts.")
    sub.add_parser("sync-results", help="Synchronize README and docs benchmark tables from canonical JSON artifacts.")
    sub.add_parser("test", help="Run pytest verification suite.")

    p_fetch = sub.add_parser("fetch-models", help="Verify model artifact checksums, download missing weights if configured, and run real inference smoke test.")
    p_fetch.add_argument("--download-hf-base", action="store_true", help="Download public Qwen/Qwen2.5-0.5B-Instruct base snapshot if missing")
    p_fetch.add_argument("--no-smoke", action="store_true", help="Skip real neural smoke inference")

    args = parser.parse_args(argv)

    if args.command == "evaluate":
        from nexus.evaluate import run_all_canonical_evaluations, run_canonical_evaluation
        if args.suite == "all":
            suite_res = run_all_canonical_evaluations(seed=args.seed, live=args.live)
            print(json.dumps(suite_res, indent=2))
            return 0
        if not args.dataset or not args.engine:
            parser.error("evaluate requires either --suite all OR both --dataset and --engine")
        res = run_canonical_evaluation(args.dataset, args.engine, seed=args.seed, live=args.live)
        print(json.dumps({
            "experiment_id": res["experiment_id"],
            "record_count": res["record_count"],
            "unique_texts": res["unique_texts"],
            "category_accuracy": res["category_metrics"]["accuracy"],
            "category_macro_f1": res["category_metrics"]["macro_f1"],
            "priority_accuracy": res["priority_metrics"]["accuracy"],
            "priority_macro_f1": res["priority_metrics"]["macro_f1"],
            "language_accuracy": res["language_metrics"]["overall_accuracy"],
            "critical_recall": res["escalation_metrics"]["critical_recall"],
            "high_risk_recall": res["escalation_metrics"]["high_risk_recall"],
        }, indent=2))
        return 0

    if args.command == "audit":
        from nexus.audit_data import run_forensic_audit
        from nexus.validate import validate_all
        summary = run_forensic_audit()
        errs = validate_all()
        print(json.dumps({
            "datasets_audited": len(summary["datasets"]),
            "validation_errors": errs,
        }, indent=2))
        return 1 if errs else 0

    if args.command == "data":
        if args.data_action == "build-v3":
            args.command = "build-v3"
        elif args.data_action == "build-v4":
            args.command = "build-v4"
        else:
            from nexus.audit_data import run_forensic_audit
            from nexus.validate import validate_all
            summary = run_forensic_audit()
            errs = [e for e in validate_all() if "out of sync" not in e]
            print(json.dumps({"datasets_audited": len(summary["datasets"]), "data_validation_errors": errs}, indent=2))
            return 1 if errs else 0

    if args.command == "audit-data":
        from nexus.audit_data import run_forensic_audit
        summary = run_forensic_audit()
        print(json.dumps({
            "datasets_audited": len(summary["datasets"]),
            "v2_test_clean": summary["datasets"].get("data/v2_clean_template_grouped/test_clean.jsonl", {}).get("raw_exact_duplicates"),
            "v2_train_clean": summary["datasets"].get("data/v2_clean_template_grouped/train_clean.jsonl", {}).get("raw_exact_duplicates"),
        }, indent=2))
        return 0

    if args.command == "build-v3":
        from nexus.v3_builder import build_dataset_v3
        man = build_dataset_v3()
        print(json.dumps({
            "dataset_version": man["dataset_version"],
            "conflict_groups_documented": man["conflict_groups_documented"],
            "priority_conflicts_resolved": man["priority_conflict_groups_resolved"],
            "splits": {k: v["count"] for k, v in man["splits"].items()},
            "cross_split_leakage": man["cross_split_leakage_verification"],
        }, indent=2))
        return 0

    if args.command == "build-v4":
        from nexus.v4_builder import build_dataset_v4
        man = build_dataset_v4()
        print(json.dumps({
            "dataset_version": man["dataset_version"],
            "unique_merged_groups": man["unique_merged_groups_jaccard_085"],
            "splits": {k: {sk: sv for sk, sv in v.items() if sk in ("rows", "unique_groups", "priority_conflicts", "language_conflicts")} for k, v in man["splits"].items()},
            "cross_split_leakage": man["cross_split_leakage"],
        }, indent=2))
        return 0

    if args.command in ("train-baselines", "benchmark"):
        from nexus.baselines import run_baseline_ladder, run_priority_research
        p_res = run_priority_research()
        b_res = run_baseline_ladder()
        print(json.dumps({
            "best_v3_priority_model": p_res["best_v3_priority_model"],
            "v3_priority_gate_passed": p_res["v3_priority_gate_passed"],
            "baseline_models_count": len(b_res["v3_baseline_ladder"]),
            "has_v4_ladder": "v4_baseline_ladder" in b_res,
        }, indent=2))
        return 0

    if args.command == "validate-results":
        from nexus.validate import validate_all
        errs = validate_all()
        if errs:
            print("VALIDATION ERRORS:")
            for e in errs:
                print(f"  - {e}")
            return 1
        print("PASS: All canonical evaluation artifacts, hashes, manifests, and synced documentation verified.")
        return 0

    if args.command in ("generate-reports", "sync-results"):
        from nexus.reports import generate_all_reports
        res = generate_all_reports()
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "test":
        import pytest
        return int(pytest.main(["-v", "--tb=short"]))

    if args.command == "fetch-models":
        from nexus.models_fetch import fetch_and_smoke_test
        res = fetch_and_smoke_test(download_hf_base=args.download_hf_base, run_smoke=(not args.no_smoke))
        print(json.dumps(res, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
