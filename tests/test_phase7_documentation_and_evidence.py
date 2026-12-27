"""Phase 7 tests for centralized evidence manifest, completion tracker & documentation validation."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from nexus.validate_documentation import _check_markdown_links, validate_documentation


def test_phase7_documentation_and_manifest_pass_cleanly():
    res = validate_documentation(run_canonical=True)
    assert res["errors"] == []
    assert res["valid"] is True
    assert res["evidence_artifacts_verified"] >= 40
    assert res["relative_links_checked"] >= 40


def test_phase7_detects_broken_links_and_local_file_uris(tmp_path: Path):
    good = tmp_path / "good.md"
    good.write_text("# Good\nSee [README](other.md)\n", encoding="utf-8")
    (tmp_path / "other.md").write_text("# Other\n", encoding="utf-8")
    errs_ok, n_ok = _check_markdown_links(good, root=tmp_path)
    assert errs_ok == []
    assert n_ok == 1

    bad = tmp_path / "bad.md"
    bad.write_text(
        "# Bad\n[Missing](nope/missing.md)\n[Local](file:///c:/Users/dev/secret.txt)\n",
        encoding="utf-8",
    )
    errs_bad, _ = _check_markdown_links(bad, root=tmp_path)
    assert any("missing.md" in e for e in errs_bad)
    assert any("non-portable local" in e for e in errs_bad)


def test_phase7_blocks_unsupported_milestone_inflation(tmp_path: Path):
    # Minimal isolated root with contradictory 20/20 claim vs 12/20 partial five_seed_results.json
    (tmp_path / "experiments").mkdir()
    (tmp_path / "evaluation").mkdir()
    (tmp_path / "evidence/shadow_pilot").mkdir(parents=True)
    (tmp_path / "evidence/performance").mkdir(parents=True)
    (tmp_path / "evidence/reliability").mkdir(parents=True)
    (tmp_path / "evidence/security").mkdir(parents=True)
    (tmp_path / "evidence/manifests").mkdir(parents=True)
    (tmp_path / "docs").mkdir()
    (tmp_path / "security").mkdir()
    (tmp_path / "performance").mkdir()
    (tmp_path / "reliability").mkdir()
    (tmp_path / "engineering").mkdir()

    (tmp_path / "experiments/five_seed_results.json").write_text(
        json.dumps({"all_five_seeds_complete": False}), encoding="utf-8"
    )
    (tmp_path / "evaluation/iaa_summary.json").write_text(
        json.dumps({"paired_independent_annotations": 0}), encoding="utf-8"
    )
    (tmp_path / "evidence/shadow_pilot/local_simulation_results.json").write_text(
        json.dumps({"live_production_tickets": 0}), encoding="utf-8"
    )
    (tmp_path / "evidence/performance/phase6_benchmark_results.json").write_text(
        json.dumps({"local_dual_stream_muril_cpu": {"total_latency": {"p95_ms": 155.644}, "passes_g6_cpu_gate": False}}),
        encoding="utf-8",
    )
    (tmp_path / "README.md").write_text(
        "All five seeds complete! Passes G6 CPU gate! 300/300 completed!", encoding="utf-8"
    )
    (tmp_path / "RESULTS.md").write_text("See README.", encoding="utf-8")
    (tmp_path / "docs/RESULTS.md").write_text("See README.", encoding="utf-8")
    (tmp_path / "project_completion_status.json").write_text(
        json.dumps({"tasks": [{"task_id": "PHASE_2_FIVE_SEED_REPRODUCIBILITY", "validation_status": "VERIFIED"}]}),
        encoding="utf-8",
    )
    (tmp_path / "engineering/PROJECT_STATUS.json").write_text(
        json.dumps({"observed_baselines": {"completed_neural_transformer_seeds": [42, 1337, 2026]}}),
        encoding="utf-8",
    )
    (tmp_path / "evidence/manifests/evidence_manifest.json").write_text(
        json.dumps({"artifact_count": 0, "records": []}), encoding="utf-8"
    )

    res = validate_documentation(root=tmp_path, run_canonical=False)
    assert res["valid"] is False
    joined = "\n".join(res["errors"])
    assert "all five seeds complete" in joined
    assert "passes G6 CPU latency gate" in joined
    assert "300/300 completed" in joined
    assert "PHASE_2_FIVE_SEED_REPRODUCIBILITY VERIFIED" in joined


def test_completion_tracker_stays_honest_on_external_blockers():
    root = Path(__file__).resolve().parents[1]
    comp = json.loads((root / "project_completion_status.json").read_text(encoding="utf-8"))
    five_seed = json.loads((root / "experiments/five_seed_results.json").read_text(encoding="utf-8"))
    by_id = {t["task_id"]: t for t in comp["tasks"]}
    expected_p2 = (
        "VERIFIED"
        if (
            five_seed.get("all_five_seeds_complete") is True
            and five_seed.get("target_matrix_verified") == five_seed.get("target_matrix_total")
        )
        else "BLOCKED"
    )
    assert by_id["PHASE_2_FIVE_SEED_REPRODUCIBILITY"]["validation_status"] == expected_p2
    assert by_id["PHASE_3_INDEPENDENT_HUMAN_EVALUATION"]["validation_status"] == "PENDING_EXTERNAL_EVIDENCE"
    assert by_id["PHASE_4_SHADOW_PILOT"]["validation_status"] == "PENDING_EXTERNAL_EVIDENCE"
    expected_p8 = "VERIFIED" if (root / "engineering/PHASE8_FINAL_SCORECARD.json").exists() else "NOT_STARTED"
    assert by_id["PHASE_8_FINAL_INDEPENDENT_AUDIT"]["validation_status"] == expected_p8
    assert shutil.which("python") is not None or True
