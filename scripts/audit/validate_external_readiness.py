#!/usr/bin/env python3
"""Fail-closed CI validator for evidence/readiness/external_readiness.json.

Cross-checks every status claim against live supporting evidence files so that no
automated test or manual edit can prematurely flip human evaluation, shadow pilot,
commercial/legal clearance, or multilingual model promotion to PASS_VERIFIED.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.commercial_guard import LicenseComplianceError, validate_commercial_corpus  # noqa: E402

ALLOWED_STATUSES = {
    "NOT_STARTED",
    "IN_PROGRESS",
    "IMPLEMENTED_NOT_EXTERNALLY_VALIDATED",
    "BLOCKED_EXTERNAL",
    "PARTIALLY_COMPLETE",
    "PASS_VERIFIED",
}

REQUIRED_AREAS = (
    "gap02_human_evaluation",
    "g8_shadow_deployment",
    "commercial_legal_clearance",
    "multilingual_generalization",
)

REQUIRED_AREA_FIELDS = (
    "status",
    "evidence_reference",
    "last_verified_commit",
    "last_verification_timestamp",
    "quantitative_progress",
    "acceptance_criteria",
    "external_dependencies",
    "blockers",
    "next_required_action",
)


def validate_external_readiness(
    readiness_path: Path = ROOT / "evidence" / "readiness" / "external_readiness.json",
    *,
    repo_root: Path = ROOT,
    check_commercial_subset_rows: bool = True,
) -> List[str]:
    errors: List[str] = []
    if not readiness_path.exists():
        return [f"Missing readiness state file: {readiness_path}"]

    data = json.loads(readiness_path.read_text(encoding="utf-8"))
    areas = data.get("areas") or {}

    for area_key in REQUIRED_AREAS:
        if area_key not in areas:
            errors.append(f"Missing required area '{area_key}'")
            continue
        entry: Dict[str, Any] = areas[area_key]
        for f in REQUIRED_AREA_FIELDS:
            if f not in entry or entry[f] is None:
                errors.append(f"{area_key}: missing required field '{f}'")
        st = entry.get("status")
        if st not in ALLOWED_STATUSES:
            errors.append(f"{area_key}: invalid status '{st}'")
        ev_ref = str(entry.get("evidence_reference") or "")
        ev_path = repo_root / ev_ref
        if not ev_ref or not ev_path.exists():
            errors.append(f"{area_key}: evidence_reference does not exist: '{ev_ref}'")

    if errors:
        return errors

    # 1. GAP-02 Human Evaluation consistency
    gap02 = areas["gap02_human_evaluation"]
    iaa = json.loads((repo_root / gap02["evidence_reference"]).read_text(encoding="utf-8"))
    actual_indiv = int(iaa.get("total_individual_submissions", 0))
    actual_paired = int(iaa.get("paired_independent_annotations", 0))
    actual_pending_adj = int(iaa.get("pending_adjudication_count", 0))
    actual_prov_err = int(iaa.get("provenance_error_count", 0))
    cat_k = (((iaa.get("iaa") or {}).get("cohen_kappa") or {}).get("category_unweighted") or {}).get("kappa")
    qp_h = gap02["quantitative_progress"]
    if int(qp_h.get("individual_submissions", -1)) != actual_indiv:
        errors.append(f"gap02_human_evaluation: individual_submissions mismatch (claim={qp_h.get('individual_submissions')}, actual={actual_indiv})")
    if int(qp_h.get("paired_examples", -1)) != actual_paired:
        errors.append(f"gap02_human_evaluation: paired_examples mismatch (claim={qp_h.get('paired_examples')}, actual={actual_paired})")
    if gap02["status"] == "PASS_VERIFIED":
        if actual_indiv < 600 or actual_paired < 300:
            errors.append("gap02_human_evaluation: CANNOT be PASS_VERIFIED with fewer than 600 individual / 300 paired genuine submissions")
        if actual_pending_adj > 0 or actual_prov_err > 0:
            errors.append("gap02_human_evaluation: CANNOT be PASS_VERIFIED with pending adjudications or provenance errors")
        if cat_k is None or float(cat_k) < 0.80:
            errors.append("gap02_human_evaluation: CANNOT be PASS_VERIFIED with Cohen's kappa < 0.80 or null")

    # 2. G8 Shadow Deployment consistency
    g8 = areas["g8_shadow_deployment"]
    g8_ev = json.loads((repo_root / g8["evidence_reference"]).read_text(encoding="utf-8"))
    live_tickets = int((g8_ev.get("preserved_logs_audit") or {}).get("authorized_production_shadow_unique_tickets", 0))
    pf_pass = int(g8_ev.get("passed_checks", 0))
    pf_tot = int(g8_ev.get("total_checks", 12))
    qp_g8 = g8["quantitative_progress"]
    if int(qp_g8.get("authorized_live_tickets", -1)) != live_tickets:
        errors.append(f"g8_shadow_deployment: authorized_live_tickets mismatch (claim={qp_g8.get('authorized_live_tickets')}, actual={live_tickets})")
    if int(qp_g8.get("preflight_passed_checks", -1)) != pf_pass:
        errors.append(f"g8_shadow_deployment: preflight_passed_checks mismatch (claim={qp_g8.get('preflight_passed_checks')}, actual={pf_pass})")
    if g8["status"] == "PASS_VERIFIED":
        if live_tickets < 5000:
            errors.append("g8_shadow_deployment: CANNOT be PASS_VERIFIED with fewer than 5,000 authorized production tickets")
        if pf_pass < pf_tot:
            errors.append("g8_shadow_deployment: CANNOT be PASS_VERIFIED with failing preflight checks")
        if int(qp_g8.get("pilot_days_observed", 0)) < 14:
            errors.append("g8_shadow_deployment: CANNOT be PASS_VERIFIED with < 14 continuous pilot days")
        if int(qp_g8.get("sev1_incidents", 1)) > 0:
            errors.append("g8_shadow_deployment: CANNOT be PASS_VERIFIED with Sev-1 incidents > 0")

    # 3. Commercial & Legal Clearance consistency
    comm = areas["commercial_legal_clearance"]
    ledger = json.loads((repo_root / comm["evidence_reference"]).read_text(encoding="utf-8"))
    legal_done = bool(ledger.get("legal_review_completed", False))
    comm_status = str(ledger.get("overall_commercial_status", "RESEARCH_ONLY"))
    comm_manifest_p = repo_root / "models" / "commercial_artifact_manifest.json"
    pub_enabled = False
    if comm_manifest_p.exists():
        pub_enabled = bool(json.loads(comm_manifest_p.read_text(encoding="utf-8")).get("publication_enabled", False))
    if pub_enabled and not legal_done:
        errors.append("commercial_legal_clearance: publication_enabled=true while legal_review_completed=false")
    if comm["status"] == "PASS_VERIFIED" and (not legal_done or comm_status == "RESEARCH_ONLY"):
        errors.append("commercial_legal_clearance: CANNOT be PASS_VERIFIED without legal_review_completed=true and cleared status")
    if bool(comm["quantitative_progress"].get("legal_review_completed", False)) != legal_done:
        errors.append("commercial_legal_clearance: legal_review_completed mismatch against ledger")
    if check_commercial_subset_rows:
        try:
            validate_commercial_corpus(
                subset_dir=repo_root / "data" / "v5_commercial_subset",
                ledger_path=repo_root / comm["evidence_reference"],
                require_legal_signoff=False,
            )
        except (LicenseComplianceError, FileNotFoundError) as exc:
            errors.append(f"commercial_legal_clearance: commercial subset integrity failed: {exc}")

    # 4. Multilingual Generalization consistency
    ml = areas["multilingual_generalization"]
    pg = json.loads((repo_root / ml["evidence_reference"]).read_text(encoding="utf-8"))
    final_status = str(pg.get("final_model_status", "EXPERIMENTAL_NOT_PROMOTED"))
    any_all_pass = any(bool(v.get("all_gates_pass", False)) for v in (pg.get("candidates") or {}).values())
    if ml["status"] == "PASS_VERIFIED":
        if final_status != "PROMOTED" or not any_all_pass:
            errors.append("multilingual_generalization: CANNOT be PASS_VERIFIED when promotion gates do not all pass")
    if str(ml["quantitative_progress"].get("final_model_status", "")) != final_status:
        errors.append(f"multilingual_generalization: final_model_status mismatch (claim={ml['quantitative_progress'].get('final_model_status')}, actual={final_status})")

    # Optional expanded governance areas (backwards-compatible when absent in minimal fixtures)
    if "safety_gate" in areas:
        sg = areas["safety_gate"]
        if sg.get("status") not in ALLOWED_STATUSES:
            errors.append(f"safety_gate: invalid status '{sg.get('status')}'")
        ev_sg = repo_root / str(sg.get("evidence_reference") or "")
        if not ev_sg.is_file():
            errors.append(f"safety_gate: evidence_reference does not exist: '{sg.get('evidence_reference')}'")
        else:
            srep = json.loads(ev_sg.read_text(encoding="utf-8"))
            if sg.get("status") == "PASS_VERIFIED" and not bool(srep.get("blind_independent_evaluation_completed", False)):
                errors.append("safety_gate: CANNOT be PASS_VERIFIED before blind_independent_evaluation_completed=true")

    if "model_promotion" in areas:
        mp = areas["model_promotion"]
        if mp.get("status") not in ALLOWED_STATUSES:
            errors.append(f"model_promotion: invalid status '{mp.get('status')}'")
        ev_mp = repo_root / str(mp.get("evidence_reference") or "")
        if not ev_mp.is_file():
            errors.append(f"model_promotion: evidence_reference does not exist: '{mp.get('evidence_reference')}'")
        else:
            reg_rows = json.loads(ev_mp.read_text(encoding="utf-8"))
            promoted_neural = [
                r for r in reg_rows
                if r.get("lifecycle_state") == "APPROVED" and "heuristic" not in str(r.get("version", "")).lower()
            ]
            if mp.get("status") == "PASS_VERIFIED" and not promoted_neural:
                errors.append("model_promotion: CANNOT be PASS_VERIFIED with 0 promoted neural models")

    for opt_key in ("ci_pipeline", "clean_clone_reproducibility"):
        if opt_key in areas:
            entry_opt = areas[opt_key]
            if entry_opt.get("status") not in ALLOWED_STATUSES:
                errors.append(f"{opt_key}: invalid status '{entry_opt.get('status')}'")
            ev_opt = repo_root / str(entry_opt.get("evidence_reference") or "")
            if not ev_opt.is_file():
                errors.append(f"{opt_key}: evidence_reference does not exist: '{entry_opt.get('evidence_reference')}'")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate evidence/readiness/external_readiness.json consistency.")
    parser.add_argument("--path", type=Path, default=ROOT / "evidence" / "readiness" / "external_readiness.json")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    errs = validate_external_readiness(args.path)
    if errs:
        print("EXTERNAL READINESS VALIDATION FAILED:")
        for e in errs:
            print(f"  - {e}")
        return 1
    data = json.loads(args.path.read_text(encoding="utf-8"))
    print("External readiness state VALID:")
    for k in data["areas"]:
        print(f"  - {k}: {data['areas'][k]['status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
