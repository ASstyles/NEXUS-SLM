"""CLI runner for GAP-04 Staging and Production Shadow Deployment Preflight Checks."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from src.pilot.preflight import run_deployment_preflight  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="NEXUS-SLM Shadow Pilot Deployment Preflight Check")
    parser.add_argument(
        "--target",
        default="AUTHORIZED_STAGING",
        choices=("LOCAL_SIMULATION", "AUTHORIZED_STAGING", "AUTHORIZED_PRODUCTION_SHADOW"),
        help="Target deployment environment to validate",
    )
    parser.add_argument(
        "--shadow-log-dir",
        default=None,
        help="Optional override for isolated shadow storage directory",
    )
    parser.add_argument(
        "--ping-redis",
        action="store_true",
        help="Attempt a live Redis PING against REDIS_URL",
    )
    parser.add_argument(
        "--output",
        default="evidence/shadow_pilot/gap04/staging_preflight_results.json",
        help="Path to write machine-readable preflight report JSON",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with non-zero code if any required deployment gate fails",
    )
    args = parser.parse_args()

    report = run_deployment_preflight(
        target_environment=args.target,
        shadow_log_dir=args.shadow_log_dir,
        ping_live_redis=args.ping_redis,
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(
        f"Preflight Target={report['target_environment']} | Status={report['overall_status']} | "
        f"Passed={report['passed_checks']}/{report['total_checks']}"
    )
    if args.strict and not report["all_passed"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
