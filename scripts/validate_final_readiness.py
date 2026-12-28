#!/usr/bin/env python3
"""Unified 9-gate NEXUS-SLM Final Readiness Validator.

Validates `reports/final_closure/final_readiness.json` against live canonical
repository evidence (`evidence/readiness/external_readiness.json`, `models/registry.json`,
`models/commercial_artifact_manifest.json`, `evaluation/iaa_summary.json`,
`evidence/data_quality/commercial_rights_ledger.json`, `evidence/safety_eval/safety_tier_eval_report_v2.json`).

Modes:
  - Diagnostic (default): verifies schema, evidence existence, freshness, SHA-256 integrity,
    and threshold honesty; exits 0 when the report is truthful & internally consistent.
  - Strict release (`--strict`): exits 1 if ANY of the 9 gates is incomplete or externally blocked.
    External blockers can NEVER be converted into a pass.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PATH = ROOT / "reports" / "final_closure" / "final_readiness.json"

REQUIRED_GATES = (
    "software_development",
    "technical_validation",
    "safety_and_security",
    "model_promotion",
    "human_evaluation",
    "blind_independent_evaluation",
    "g8_shadow_pilot",
    "commercial_and_legal_clearance",
    "documentation_and_reproducibility",
)

ALLOWED_STATUSES = {
    "COMPLETE_VERIFIED",
    "PARTIALLY_COMPLETE",
    "FAILED",
    "BLOCKED_EXTERNAL",
    "NOT_IMPLEMENTED",
    "NOT_APPLICABLE",
}

REQUIRED_GATE_FIELDS = (
    "status",
    "acceptance_criteria",
    "current_value",
    "required_value",
    "evidence_path",
    "test_date_utc",
    "owner",
    "remaining_blocker",
    "next_action",
)


def _sha256_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _parse_iso_utc(value: str) -> Optional[datetime]:
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except (TypeError, ValueError):
        return None


def validate_final_readiness(
    path: Path = DEFAULT_PATH,
    *,
    repo_root: Path = ROOT,
    strict: bool = False,
    max_age_days: int = 30,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Validate 9-gate readiness manifest. Returns dict with valid, release_ready, errors, warnings."""
    errors: List[str] = []
    warnings: List[str] = []
    now = now_utc or datetime.now(timezone.utc)

    if not path.is_file():
        return {
            "valid": False,
            "release_ready": False,
            "errors": [f"Missing readiness manifest: {path}"],
            "warnings": [],
            "incomplete_gates": list(REQUIRED_GATES),
        }

    data = json.loads(path.read_text(encoding="utf-8"))
    gates = data.get("gates")
    if not isinstance(gates, dict):
        return {
            "valid": False,
            "release_ready": False,
            "errors": ["Missing or invalid 'gates' object"],
            "warnings": [],
            "incomplete_gates": list(REQUIRED_GATES),
        }

    incomplete: List[str] = []
    for gname in REQUIRED_GATES:
        if gname not in gates or not isinstance(gates[gname], dict):
            errors.append(f"Missing required gate: '{gname}'")
            incomplete.append(gname)
            continue
        g = gates[gname]
        for field in REQUIRED_GATE_FIELDS:
            if field not in g:
                errors.append(f"{gname}: missing required field '{field}'")

        st = str(g.get("status", ""))
        if st not in ALLOWED_STATUSES:
            errors.append(f"{gname}: invalid status '{st}'")
        elif st != "COMPLETE_VERIFIED":
            incomplete.append(gname)

        # Evidence existence & SHA-256 integrity
        ev_rel = str(g.get("evidence_path", "")).strip()
        if not ev_rel:
            errors.append(f"{gname}: empty evidence_path")
        else:
            ev_path = repo_root / ev_rel
            if not ev_path.is_file():
                errors.append(f"{gname}: evidence_path not found: '{ev_rel}'")
            else:
                expected_sha = g.get("expected_sha256_lf")
                if expected_sha:
                    actual_sha = _sha256_lf(ev_path)
                    if actual_sha != str(expected_sha):
                        errors.append(
                            f"{gname}: SHA-256 mismatch on '{ev_rel}' (expected {str(expected_sha)[:12]}, got {actual_sha[:12]})"
                        )

        # Freshness check
        ts_raw = str(g.get("test_date_utc", ""))
        ts = _parse_iso_utc(ts_raw)
        if ts is None:
            errors.append(f"{gname}: invalid ISO-8601 test_date_utc '{ts_raw}'")
        elif (now - ts).days > max_age_days:
            msg = f"{gname}: stale evidence ({(now - ts).days}d old > {max_age_days}d)"
            warnings.append(msg)
            if strict:
                errors.append(msg)

    # Anti-fabrication cross-checks against authoritative repo evidence
    iaa_p = repo_root / "evaluation" / "iaa_summary.json"
    if "human_evaluation" in gates and iaa_p.is_file():
        iaa = json.loads(iaa_p.read_text(encoding="utf-8"))
        indiv = int(iaa.get("individual_submissions", iaa.get("total_submissions", 0)) or 0)
        paired = int(iaa.get("paired_examples", iaa.get("completed_pairs", 0)) or 0)
        if gates["human_evaluation"].get("status") == "COMPLETE_VERIFIED" and (indiv < 600 or paired < 300):
            errors.append(
                f"human_evaluation: CANNOT be COMPLETE_VERIFIED with {indiv}/600 individual and {paired}/300 paired annotations"
            )

    ext_p = repo_root / "evidence" / "readiness" / "external_readiness.json"
    if ext_p.is_file():
        ext = json.loads(ext_p.read_text(encoding="utf-8"))
        areas = ext.get("areas", {})

        if "g8_shadow_pilot" in gates and "g8_shadow_deployment" in areas:
            qp = areas["g8_shadow_deployment"].get("quantitative_progress", {})
            tix = int(qp.get("authorized_live_tickets", 0) or 0)
            days = int(qp.get("pilot_days_observed", 0) or 0)
            pf = int(qp.get("preflight_passed_checks", 0) or 0)
            if gates["g8_shadow_pilot"].get("status") == "COMPLETE_VERIFIED" and (tix < 5000 or days < 14 or pf < 12):
                errors.append(
                    f"g8_shadow_pilot: CANNOT be COMPLETE_VERIFIED with {tix}/5000 tickets, {days}/14 days, {pf}/12 preflight"
                )

        if "commercial_and_legal_clearance" in gates:
            ledger_p = repo_root / "evidence" / "data_quality" / "commercial_rights_ledger.json"
            comm_m_p = repo_root / "models" / "commercial_artifact_manifest.json"
            legal_ok = False
            pub_on = False
            if ledger_p.is_file():
                led = json.loads(ledger_p.read_text(encoding="utf-8"))
                legal_ok = bool(led.get("legal_review_completed", False)) and str(led.get("overall_commercial_status", "")) != "RESEARCH_ONLY"
            if comm_m_p.is_file():
                pub_on = bool(json.loads(comm_m_p.read_text(encoding="utf-8")).get("publication_enabled", False))
            if gates["commercial_and_legal_clearance"].get("status") == "COMPLETE_VERIFIED" and not legal_ok:
                errors.append("commercial_and_legal_clearance: CANNOT be COMPLETE_VERIFIED without legal_review_completed=true and cleared status")
            if pub_on and not legal_ok:
                errors.append("commercial_and_legal_clearance: publication_enabled=true while legal_review_completed=false")

        if "technical_validation" in gates and "multilingual_generalization" in areas:
            qp = areas["multilingual_generalization"].get("quantitative_progress", {})
            best_f1 = float(qp.get("best_verified_5seed_calibrated_ensemble_v3_ml_f1", 0.0) or 0.0)
            target_f1 = float(qp.get("target_multilingual_macro_f1", 0.85) or 0.85)
            if gates["technical_validation"].get("status") == "COMPLETE_VERIFIED" and best_f1 < target_f1:
                errors.append(
                    f"technical_validation: CANNOT be COMPLETE_VERIFIED with ML Macro-F1 {best_f1:.4f} < {target_f1:.4f}"
                )

    v6_p = repo_root / "evidence" / "research" / "locked_eval_protocol_v6.json"
    if "blind_independent_evaluation" in gates and v6_p.is_file():
        v6 = json.loads(v6_p.read_text(encoding="utf-8"))
        rows = int(v6.get("collected_blind_rows", 0) or 0)
        req_rows = int(v6.get("minimum_target_rows", 2400) or 2400)
        if gates["blind_independent_evaluation"].get("status") == "COMPLETE_VERIFIED" and rows < req_rows:
            errors.append(f"blind_independent_evaluation: CANNOT be COMPLETE_VERIFIED with {rows}/{req_rows} blind rows")

    reg_p = repo_root / "models" / "registry.json"
    if "model_promotion" in gates and reg_p.is_file():
        reg = json.loads(reg_p.read_text(encoding="utf-8"))
        promoted_neural = [
            r for r in reg
            if r.get("lifecycle_state") == "APPROVED" and "heuristic" not in str(r.get("version", "")).lower()
        ]
        if gates["model_promotion"].get("status") == "COMPLETE_VERIFIED" and not promoted_neural:
            errors.append("model_promotion: CANNOT be COMPLETE_VERIFIED with 0 promoted neural models")

    if "safety_and_security" in gates:
        ev_rel_safety = str(gates["safety_and_security"].get("evidence_path", "")).strip()
        safety_candidates: List[Path] = []
        if ev_rel_safety.endswith(".json"):
            safety_candidates.append(repo_root / ev_rel_safety)
        safety_dir = repo_root / "evidence" / "safety_eval"
        if safety_dir.is_dir():
            safety_candidates.extend(sorted(safety_dir.glob("safety_tier_eval_report_v*.json"), reverse=True))
        for safety_p in safety_candidates:
            if not safety_p.is_file():
                continue
            srep = json.loads(safety_p.read_text(encoding="utf-8"))
            if "blind_independent_evaluation_completed" in srep:
                if gates["safety_and_security"].get("status") == "COMPLETE_VERIFIED" and not bool(
                    srep.get("blind_independent_evaluation_completed", False)
                ):
                    errors.append(
                        f"safety_and_security: CANNOT be COMPLETE_VERIFIED before blind_independent_evaluation_completed=true ({safety_p.name})"
                    )
                break

    release_ready = (len(errors) == 0) and (len(incomplete) == 0)
    if strict and incomplete:
        for gn in incomplete:
            errors.append(f"STRICT RELEASE BLOCK: gate '{gn}' status='{gates.get(gn, {}).get('status')}' != COMPLETE_VERIFIED")

    return {
        "valid": len(errors) == 0,
        "release_ready": release_ready,
        "total_gates": len(REQUIRED_GATES),
        "complete_gates": len(REQUIRED_GATES) - len(incomplete),
        "incomplete_gates": incomplete,
        "warnings": warnings,
        "errors": errors,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Validate 9-gate final readiness manifest.")
    ap.add_argument("--path", type=Path, default=DEFAULT_PATH)
    ap.add_argument("--strict", action="store_true", help="Exit 1 if ANY required gate is incomplete or externally blocked.")
    ap.add_argument("--max-age-days", type=int, default=30)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    res = validate_final_readiness(args.path, strict=args.strict, max_age_days=args.max_age_days)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        mode = "STRICT RELEASE" if args.strict else "DIAGNOSTIC"
        print(f"NEXUS-SLM Final Readiness Validator ({mode}):")
        if args.path.is_file():
            gates = json.loads(args.path.read_text(encoding="utf-8")).get("gates", {})
            for g in REQUIRED_GATES:
                st = gates.get(g, {}).get("status", "MISSING")
                val = gates.get(g, {}).get("current_value", "n/a")
                print(f"  - {g:35s} {st:24s} ({val})")
        print(f"Summary: complete={res['complete_gates']}/{res['total_gates']} release_ready={res['release_ready']}")
        for w in res["warnings"]:
            print(f"  WARN: {w}")
        for e in res["errors"]:
            print(f"  ERROR: {e}")
    return 0 if res["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
