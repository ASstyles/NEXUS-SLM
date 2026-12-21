"""Read-only Shadow Pilot Monitoring, Counting, and Preflight Audit Utility (G8).

Strictly separates AUTHORIZED_PRODUCTION_SHADOW tickets from LOCAL_SIMULATION,
AUTHORIZED_STAGING, or unlabelled test records so dry runs never count toward
the mandatory 5,000 live shadow ticket requirement.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pilot.preflight import run_deployment_preflight  # noqa: E402


def audit_shadow_logs(
    predictions_path: Path = ROOT / "experiments" / "artifacts" / "shadow_predictions.jsonl",
    escalations_path: Path = ROOT / "experiments" / "artifacts" / "shadow_escalations.jsonl",
    telemetry_path: Path = ROOT / "monitoring" / "telemetry.jsonl",
) -> Dict[str, Any]:
    pred_rows = (
        [json.loads(line) for line in predictions_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if predictions_path.exists()
        else []
    )
    esc_rows = (
        [json.loads(line) for line in escalations_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if escalations_path.exists()
        else []
    )
    tel_rows = (
        [json.loads(line) for line in telemetry_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if telemetry_path.exists()
        else []
    )

    env_counts: Counter[str] = Counter()
    dedup_live_keys = set()
    for r in pred_rows:
        env = str(r.get("environment_mode") or "LOCAL_SIMULATION_UNLABELLED")
        env_counts[env] += 1
        if env == "AUTHORIZED_PRODUCTION_SHADOW":
            idem = r.get("idempotency_key") or r.get("ticket_id") or r.get("record_id")
            if idem:
                dedup_live_keys.add(str(idem))

    preflight = run_deployment_preflight(target_environment="AUTHORIZED_PRODUCTION_SHADOW")
    live_count = len(dedup_live_keys)
    return {
        "schema_version": "1.0.0",
        "g8_shadow_target_tickets": 5000,
        "g8_shadow_target_days": 14,
        "authorized_production_shadow_unique_tickets": live_count,
        "g8_shadow_completed": live_count >= 5000,
        "preserved_artifact_counts": {
            "shadow_predictions_rows": len(pred_rows),
            "shadow_escalations_rows": len(esc_rows),
            "monitoring_telemetry_rows": len(tel_rows),
            "predictions_by_environment": dict(env_counts),
        },
        "preflight_summary": {
            "overall_status": preflight["overall_status"],
            "passed_checks": preflight["passed_checks"],
            "total_checks": preflight["total_checks"],
            "failing_checks": [
                {"check": k, "issues": v.get("issues", [])}
                for k, v in preflight["checks"].items()
                if not v.get("passed")
            ],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit shadow pilot readiness and unique live ticket count")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    rep = audit_shadow_logs()
    if args.json:
        print(json.dumps(rep, indent=2))
        return
    print(
        f"Live Shadow Tickets: {rep['authorized_production_shadow_unique_tickets']}/{rep['g8_shadow_target_tickets']} "
        f"| Preflight: {rep['preflight_summary']['overall_status']} "
        f"({rep['preflight_summary']['passed_checks']}/{rep['preflight_summary']['total_checks']})"
    )


if __name__ == "__main__":
    main()
