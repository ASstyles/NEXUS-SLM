"""G8 Shadow Deployment 12-control preflight check and real-ticket provenance audit."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from scripts.kaggle_closure.paths import ClosurePaths
from src.pilot.preflight import run_deployment_preflight


def run_shadow_readiness_audit(paths: ClosurePaths) -> dict[str, Any]:
    """Run live 12-control preflight for AUTHORIZED_PRODUCTION_SHADOW without fabricating external secrets."""
    live = run_deployment_preflight(target_environment="AUTHORIZED_PRODUCTION_SHADOW", ping_live_redis=False)
    prior_path = paths.repo_root / "evidence/shadow/g8_preflight_12_matrix.json"
    prior = json.loads(prior_path.read_text(encoding="utf-8")) if prior_path.exists() else {}
    preserved = prior.get("preserved_logs_audit", {})

    real_tickets = int(preserved.get("authorized_production_shadow_unique_tickets") or 0)
    passed = int(live.get("passed_checks", 0))
    total = int(live.get("total_checks", 12))
    status = "VERIFIED_COMPLETE" if (passed == total and real_tickets >= 5000) else "BLOCKED_EXTERNAL_DEPENDENCY"

    return {
        "schema_version": "shadow_readiness_audit_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "g8_status": status,
        "target_environment": live.get("target_environment"),
        "overall_status": live.get("overall_status"),
        "passed_checks": passed,
        "total_checks": total,
        "all_passed": bool(live.get("all_passed")),
        "authorized_real_tickets": real_tickets,
        "target_real_tickets": 5000,
        "target_observation_days": 14,
        "local_simulations_excluded": True,
        "check_summary": {
            cid: {"passed": bool(c.get("passed")), "issues": c.get("issues", [])}
            for cid, c in (live.get("checks") or {}).items()
        },
        "external_blockers": [
            "Signed partner authorization & DPA",
            "CA-issued TLS 1.3 certificate and key",
            "Vault/KMS secret provisioning and live Redis TLS (rediss://)",
            "Staffed QA reviewer roster with per-reviewer X-Nexus-QA-Token",
            "5,000 authorized real shadow tickets over >= 14 days on persistent non-Kaggle host",
        ],
    }
