"""Single-command reproducible Phase 4 MLOps & end-to-end verification workflow.

Runs dataset versioning/leakage audit, 5-seed statistical compilation & checkpoint
verification, Phase 5 model/baseline/calibration audit, human-evaluation IAA integrity
check, Shadow Pilot LOCAL_SIMULATION verification, security & robustness audits,
canonical doc sync check, and Phase 7 evidence manifest generation.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def run_complete_reproduction_suite(
    *,
    with_training: bool = False,
    benchmark_missing_checkpoints: bool = False,
) -> int:
    steps = []
    py = sys.executable

    if with_training:
        steps.append((
            "Run V5 multi-seed GPU training pipeline",
            [py, "scripts/training/run_remote_research_v5.py", "--stage", "multiseed", "--best-backbone", "muril"],
        ))

    steps.extend([
        ("Dataset versioning & zero-leakage audit", [py, "-m", "nexus", "audit-data"]),
        (
            "Five-seed statistical report & manifest compilation",
            [py, "scripts/experiments/compile_five_seed_report.py"]
            + (["--benchmark-missing-checkpoints"] if benchmark_missing_checkpoints else []),
        ),
        ("Phase 5 model quality, baseline & calibration audit", [py, "scripts/evaluation/run_phase5_model_audit.py"]),
        (
            "Phase 2 human evaluation schema & IAA integrity audit",
            [
                py,
                "-m",
                "evaluation.inter_annotator_agreement",
                "--csv",
                "evaluation/annotation_dataset_template.csv",
                "--output-json",
                "evaluation/iaa_summary.json",
                "--output-md",
                "evaluation/human_evaluation_report.md",
            ],
        ),
        ("Phase 3 Shadow Pilot LOCAL_SIMULATION check", [py, "scripts/deployment/run_shadow_local_simulation.py"]),
        ("Phase 6 Security audit", [py, "scripts/deployment/run_security_audit.py"]),
        ("Phase 5 Adversarial red-team v5 suite", [py, "scripts/evaluation/run_adversarial_red_team_v5.py"]),
        ("Phase 6 Load & failure injection suite", [py, "scripts/evaluation/run_load_and_failure_suite.py"]),
        ("Canonical artifact & documentation validation", [py, "-m", "nexus", "validate-results"]),
        ("Phase 7 Centralized evidence & completion status build", [py, "scripts/evidence/build_evidence_package.py"]),
    ])

    summary = []
    for label, cmd in steps:
        print(f"[reproduce-suite] -> {label}", flush=True)
        res = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
        summary.append({"step": label, "returncode": res.returncode})
        if res.returncode != 0:
            print(f"[reproduce-suite] FAILED at step '{label}' (exit {res.returncode})", flush=True)
            return res.returncode

    print(json.dumps({"status": "REPRODUCE_SUITE_PASSED", "steps": summary}, indent=2))
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description="Reproduce complete NEXUS-SLM evaluation, audits, and evidence artifacts")
    ap.add_argument("--with-training", action="store_true", help="Also execute GPU multi-seed training before audits")
    ap.add_argument("--benchmark-missing-checkpoints", action="store_true", help="Measure CPU latency/RSS on any saved checkpoints missing benchmarks")
    args = ap.parse_args()
    raise SystemExit(
        run_complete_reproduction_suite(
            with_training=args.with_training,
            benchmark_missing_checkpoints=args.benchmark_missing_checkpoints,
        )
    )


if __name__ == "__main__":
    main()
