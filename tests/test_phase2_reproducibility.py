"""Phase 2 reproducibility, experiment matrix, and single-seed cloud workflow tests."""

from __future__ import annotations

import json
from pathlib import Path

from nexus.reports import build_results_summary_block
from nexus.research_runner import _write_json
from scripts.training.run_remote_research_v5 import validate_research_outputs
from scripts.training.submit_kaggle_research_v5 import generate_kaggle_runner_source


def test_five_seed_artifacts_and_honest_partial_matrix():
    """Verify compiled 5-seed reports accurately track 12/20 verified transformer runs."""
    res_p = Path("experiments/five_seed_results.json")
    mat_p = Path("experiments/experiment_matrix.json")
    man_p = Path("experiments/seed_manifest.json")
    csv_p = Path("experiments/five_seed_comparison.csv")
    rep_p = Path("experiments/five_seed_report.md")
    for p in (res_p, mat_p, man_p, csv_p, rep_p):
        assert p.exists(), f"Missing Phase 2 deliverable: {p}"

    res = json.loads(res_p.read_text(encoding="utf-8"))
    mat = json.loads(mat_p.read_text(encoding="utf-8"))

    assert res["canonical_seeds"] == [7, 42, 99, 1337, 2026]
    assert res["completed_seeds"] == [42, 1337, 2026]
    assert res["pending_seeds"] == [7, 99]
    assert res["all_five_seeds_complete"] is False
    assert res["report_status"] == "PRELIMINARY_PARTIAL_FIVE_SEED"
    assert mat["total_target_experiments"] == 20
    assert mat["verified_target_experiments"] == 12
    assert mat["blocked_or_pending_experiments"] == 8

    # Verify non-finalist seed=7 does not mark transformer matrix cells as VERIFIED
    pending_cells = [c for c in mat["cells"] if c["seed"] in (7, 99)]
    assert len(pending_cells) == 8
    assert all(c["status"] == "BLOCKED_EXTERNAL_COMPUTE" for c in pending_cells)


def test_reports_summary_removes_false_rtx2050_claim():
    """Verify reports.py never injects unverified local RTX 2050 claims."""
    summary_md = build_results_summary_block()
    assert "RTX 2050" not in summary_md
    assert "3/5 Completed" in summary_md
    assert "[42, 1337, 2026]" in summary_md
    assert "[7, 99]" in summary_md


def test_atomic_write_and_single_seed_validation(tmp_path: Path):
    """Verify atomic JSON writes and single-(model, seed) completeness checks."""
    out_p = tmp_path / "research_v5"
    ms_p = out_p / "multiseed_runs.json"
    _write_json(
        ms_p,
        {
            "seeds": [42, 1337, 2026, 7],
            "models": {
                "muril_cls": [
                    {"seed": 42, "status": "COMPLETED"},
                    {"seed": 1337, "status": "COMPLETED"},
                    {"seed": 2026, "status": "COMPLETED"},
                    {"seed": 7, "status": "COMPLETED"},
                ],
                "hing_roberta_cls": [
                    {"seed": 42, "status": "COMPLETED"},
                ],
            },
        },
    )
    assert not ms_p.with_suffix(".json.tmp").exists()
    # Single-model single-seed check passes for (muril_cls, seed=7) even when hing_roberta_cls lacks seed 7
    chk = validate_research_outputs(out_p, "multiseed", seed_subset=[7], model_subset=["muril_cls"])
    assert chk["valid"] is True


def test_kaggle_single_model_single_seed_generation():
    """Verify Kaggle runner generator wires --model-subset and --seed-subset cleanly."""
    cells = generate_kaggle_runner_source(
        stage="multiseed",
        max_dual_backbones=4,
        b64_payload="dGVzdA==",
        resume_remote=True,
        seed_subset="7",
        model_subset="muril_cls",
        best_backbone="muril",
    )
    assert "--model-subset" in cells[1]
    assert "muril_cls" in cells[1]
    assert "--seed-subset" in cells[1]
    assert "--best-backbone" in cells[1]
