"""Lightweight Phase 7 Documentation, Evidence Manifest, Link & Milestone Consistency Validator.

Run directly via:
    python -m nexus.validate_documentation

Checks:
  1. Required Phase 7 portfolio, evidence, security, performance & reliability files exist.
  2. Internal Markdown links resolve to existing files and contain zero non-portable local prefixes
     (e.g., file:///c:/Users/ or file:///C:/Users/) in active Phase 7 docs.
  3. Evidence manifest (evidence/manifests/evidence_manifest.json) references only existing files
     and every recorded SHA-256 matches disk bytes.
  4. Project completion trackers (project_completion_status.json & engineering/PROJECT_STATUS.json)
     agree on blocked/pending external milestones and never mark Phase 2 (12/20), Phase 3 (0/300),
     or Phase 4 (0 prod) as externally completed.
  5. README.md, RESULTS.md, docs/RESULTS.md, and Phase 6 reports contain consistent numbers and zero
     contradictory claims (e.g., false 20/20 completion, false 300/300 human eval, false CPU G6 pass).
  6. Executes `nexus.validate.validate_all()` for canonical artifacts, hashes, and synced blocks.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

from nexus.validate import validate_all
from src.utils.hashing import sha256_raw

ROOT = Path(__file__).resolve().parents[1]

REQUIRED_PHASE7_FILES = [
    "README.md",
    "RESULTS.md",
    "docs/RESULTS.md",
    "docs/MODEL_PROMOTION_POLICY.md",
    "project_completion_status.json",
    "engineering/PROJECT_STATUS.md",
    "engineering/PROJECT_STATUS.json",
    "engineering/EXECUTION_LOG.md",
    "engineering/PHASE7_DOCUMENTATION_REPORT.md",
    "engineering/PHASE7_EVIDENCE_AUDIT.md",
    "evidence/EVIDENCE_INDEX.md",
    "evidence/manifests/evidence_manifest.json",
    "evidence/security/security_findings.json",
    "evidence/performance/phase6_benchmark_results.json",
    "evidence/reliability/phase6_reliability_results.json",
    "security/SECURITY_AUDIT.md",
    "security/THREAT_MODEL.md",
    "security/DEPENDENCY_SECURITY_REPORT.md",
    "performance/PERFORMANCE_REPORT.md",
    "performance/MODEL_INFERENCE_BENCHMARK.md",
    "performance/API_BENCHMARK.md",
    "reliability/RELIABILITY_REPORT.md",
    "reliability/FAILURE_MODE_ANALYSIS.md",
    "reliability/DISASTER_RECOVERY_REPORT.md",
]

ACTIVE_LINK_CHECK_DOCS = [
    "README.md",
    "RESULTS.md",
    "docs/RESULTS.md",
    "evidence/EVIDENCE_INDEX.md",
    "security/SECURITY_AUDIT.md",
    "security/THREAT_MODEL.md",
    "security/DEPENDENCY_SECURITY_REPORT.md",
    "security/SHADOW_SECURITY_TEST_REPORT.md",
    "performance/PERFORMANCE_REPORT.md",
    "performance/MODEL_INFERENCE_BENCHMARK.md",
    "performance/API_BENCHMARK.md",
    "reliability/RELIABILITY_REPORT.md",
    "reliability/FAILURE_MODE_ANALYSIS.md",
    "reliability/DISASTER_RECOVERY_REPORT.md",
    "pilot/SHADOW_PILOT_REPORT.md",
    "engineering/PHASE6_EXECUTION_REPORT.md",
    "engineering/PHASE7_DOCUMENTATION_REPORT.md",
    "engineering/PHASE7_EVIDENCE_AUDIT.md",
]

_MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")


def _strip_code_fences(text: str) -> str:
    return re.sub(r"```.*?```", "", text, flags=re.DOTALL)


def _check_markdown_links(doc_path: Path, root: Path = ROOT) -> Tuple[List[str], int]:
    errors: List[str] = []
    checked = 0
    raw = doc_path.read_text(encoding="utf-8")
    clean = _strip_code_fences(raw)
    rel_doc = doc_path.relative_to(root).as_posix()

    if "file:///c:/Users/" in clean or "file:///C:/Users/" in clean:
        errors.append(f"{rel_doc}: contains non-portable local 'file:///C:/Users/...' link")

    for match in _MD_LINK_RE.finditer(clean):
        target = match.group(1).strip()
        if not target or target.startswith(("#", "http://", "https://", "mailto:")):
            continue
        if target.startswith("<") and target.endswith(">"):
            target = target[1:-1].strip()
        # Drop optional title or #anchor
        path_only = target.split()[0].split("#")[0]
        if not path_only:
            continue
        checked += 1
        resolved = (doc_path.parent / path_only).resolve()
        if not resolved.exists():
            errors.append(f"{rel_doc}: broken relative link -> '{target}'")
    return errors, checked


def _validate_evidence_manifest(root: Path = ROOT) -> Tuple[List[str], int]:
    errors: List[str] = []
    man_p = root / "evidence/manifests/evidence_manifest.json"
    if not man_p.exists():
        return ["Missing evidence/manifests/evidence_manifest.json"], 0

    data = json.loads(man_p.read_text(encoding="utf-8"))
    records = data.get("records") or []
    if len(records) != int(data.get("artifact_count", -1)):
        errors.append(
            f"evidence_manifest.json: artifact_count ({data.get('artifact_count')}) != len(records) ({len(records)})"
        )

    required_fields = {
        "evidence_id",
        "description",
        "evidence_category",
        "file_path",
        "sha256",
        "associated_phase",
        "verification_method",
        "verification_status",
        "generated_at_utc",
        "milestone",
    }
    for rec in records:
        missing = required_fields - set(rec.keys())
        if missing:
            errors.append(f"evidence_manifest.json ({rec.get('evidence_id')}): missing fields {sorted(missing)}")
            continue
        fp = root / rec["file_path"]
        if not fp.exists():
            errors.append(f"evidence_manifest.json ({rec['evidence_id']}): missing file '{rec['file_path']}'")
            continue
        actual_sha = sha256_raw(fp)
        if actual_sha != rec["sha256"]:
            errors.append(
                f"evidence_manifest.json ({rec['evidence_id']}): SHA-256 mismatch for '{rec['file_path']}'"
            )
    return errors, len(records)


def _validate_milestone_and_claims(root: Path = ROOT) -> List[str]:
    errors: List[str] = []
    fs_p = root / "experiments/five_seed_results.json"
    iaa_p = root / "evaluation/iaa_summary.json"
    sim_p = root / "evidence/shadow_pilot/local_simulation_results.json"
    bench_p = root / "evidence/performance/phase6_benchmark_results.json"
    comp_p = root / "project_completion_status.json"
    status_p = root / "engineering/PROJECT_STATUS.json"

    fs = json.loads(fs_p.read_text(encoding="utf-8")) if fs_p.exists() else {}
    iaa = json.loads(iaa_p.read_text(encoding="utf-8")) if iaa_p.exists() else {}
    sim = json.loads(sim_p.read_text(encoding="utf-8")) if sim_p.exists() else {}
    bench = json.loads(bench_p.read_text(encoding="utf-8")) if bench_p.exists() else {}
    comp = json.loads(comp_p.read_text(encoding="utf-8")) if comp_p.exists() else {}
    status_json = json.loads(status_p.read_text(encoding="utf-8")) if status_p.exists() else {}

    all_five = bool(fs.get("all_five_seeds_complete", False))
    human_paired = int(iaa.get("paired_independent_annotations", 0))
    prod_tickets = int(sim.get("live_production_tickets", 0))
    muril_cpu = bench.get("local_dual_stream_muril_cpu") or {}
    muril_p95 = float(muril_cpu.get("total_latency", {}).get("p95_ms", 0.0))
    muril_g6 = bool(muril_cpu.get("passes_g6_cpu_gate", False))

    # Cross-check project_completion_status.json vs engineering/PROJECT_STATUS.json
    p2_obs = (status_json.get("observed_baselines") or {}).get("completed_neural_transformer_seeds", [])
    if not all_five and len(p2_obs) >= 5:
        errors.append("engineering/PROJECT_STATUS.json claims 5 completed transformer seeds while five_seed_results.json does not")

    comp_tasks = {t.get("task_id"): t for t in comp.get("tasks", [])}
    p2_task = comp_tasks.get("PHASE_2_FIVE_SEED_REPRODUCIBILITY", {})
    if not all_five and p2_task.get("validation_status") == "VERIFIED":
        errors.append("project_completion_status.json marks PHASE_2_FIVE_SEED_REPRODUCIBILITY VERIFIED despite incomplete seeds")

    p3_task = comp_tasks.get("PHASE_3_INDEPENDENT_HUMAN_EVALUATION", {})
    if human_paired < 300 and p3_task.get("validation_status") == "VERIFIED":
        errors.append("project_completion_status.json marks PHASE_3_INDEPENDENT_HUMAN_EVALUATION VERIFIED despite <300 annotations")

    p4_task = comp_tasks.get("PHASE_4_SHADOW_PILOT", {})
    if prod_tickets == 0 and p4_task.get("validation_status") == "VERIFIED":
        errors.append("project_completion_status.json marks PHASE_4_SHADOW_PILOT VERIFIED with 0 live production tickets")

    # Claim checks in README.md and RESULTS.md
    for rel in ("README.md", "RESULTS.md", "docs/RESULTS.md"):
        p = root / rel
        if not p.exists():
            continue
        low = p.read_text(encoding="utf-8").lower()
        if not all_five:
            for forbidden in ("20 / 20 verified", "20/20 transformer runs verified", "all five seeds complete"):
                if forbidden in low:
                    errors.append(f"{rel}: unsupported claim '{forbidden}' when 5-seed matrix is partial (12/20)")
        if human_paired == 0:
            for forbidden in ("300 / 300 paired", "300/300 completed", "human evaluation completed"):
                if forbidden in low:
                    errors.append(f"{rel}: unsupported claim '{forbidden}' when 0/300 paired annotations exist")
        if prod_tickets == 0:
            for forbidden in ("currently running in live production", "certified for production deployment"):
                if forbidden in low:
                    errors.append(f"{rel}: unsupported production claim '{forbidden}' when 0 prod tickets exist")
        if not muril_g6 and "155.644" not in low and rel in ("README.md", "RESULTS.md"):
            errors.append(f"{rel}: missing measured dual_stream_gated_muril CPU P95 (155.644 ms) disclosure")
        if not muril_g6 and ("passes g6 cpu gate" in low or "g6 cpu gate: passed" in low):
            errors.append(f"{rel}: falsely claims neural model passes G6 CPU latency gate (measured {muril_p95} ms > 150 ms)")

    return errors


def validate_documentation(root: Path = ROOT, run_canonical: bool = True) -> Dict[str, Any]:
    errors: List[str] = []

    for rel in REQUIRED_PHASE7_FILES:
        if not (root / rel).exists():
            errors.append(f"Missing required Phase 7 file: {rel}")

    links_checked = 0
    for rel in ACTIVE_LINK_CHECK_DOCS:
        p = root / rel
        if p.exists():
            link_errs, n_links = _check_markdown_links(p, root=root)
            errors.extend(link_errs)
            links_checked += n_links

    man_errs, man_count = _validate_evidence_manifest(root=root)
    errors.extend(man_errs)

    claim_errs = _validate_milestone_and_claims(root=root)
    errors.extend(claim_errs)

    canonical_errors: List[str] = []
    if run_canonical:
        canonical_errors = validate_all()
        errors.extend(canonical_errors)

    return {
        "valid": len(errors) == 0,
        "required_files_checked": len(REQUIRED_PHASE7_FILES),
        "docs_checked": len([r for r in ACTIVE_LINK_CHECK_DOCS if (root / r).exists()]),
        "relative_links_checked": links_checked,
        "evidence_artifacts_verified": man_count,
        "canonical_validation_errors": canonical_errors,
        "errors": errors,
    }


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate NEXUS-SLM Phase 7 documentation and evidence integrity.")
    parser.add_argument("--skip-canonical", action="store_true", help="Skip nexus.validate.validate_all() hash check")
    args = parser.parse_args(argv)
    res = validate_documentation(root=ROOT, run_canonical=not args.skip_canonical)
    print(json.dumps(res, indent=2))
    return 0 if res["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
