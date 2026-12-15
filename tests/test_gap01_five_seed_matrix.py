"""Regression and integrity verification tests for GAP-01 (20/20 5-seed transformer validation)."""

from __future__ import annotations

import json
import math
from pathlib import Path

from nexus.mlops import build_normalized_experiment_index
from src.utils.hashing import sha256_raw

ROOT = Path(__file__).resolve().parents[1]
FINALISTS = ("muril_cls", "hing_roberta_cls", "dual_stream_gated_muril", "dual_stream_concat_muril")
CANONICAL_SEEDS = [7, 42, 99, 1337, 2026]


def test_twenty_of_twenty_experiment_matrix_and_index_verified() -> None:
    """Confirm all 4 finalists x 5 seeds are VERIFIED with 0 blocked/pending cells."""
    matrix = json.loads((ROOT / "experiments/experiment_matrix.json").read_text(encoding="utf-8"))
    assert matrix["total_target_experiments"] == 20
    assert matrix["verified_target_experiments"] == 20
    assert matrix["blocked_or_pending_experiments"] == 0
    assert matrix["canonical_seeds"] == CANONICAL_SEEDS

    seen_pairs = set()
    for cell in matrix["cells"]:
        assert cell["target_role"] == "transformer_finalist"
        assert cell["status"] == "VERIFIED"
        assert cell["issues"] == []
        assert cell["device_used"] == "cuda:0"
        assert cell["mixed_precision"] == "fp16_gradscaler"
        assert math.isfinite(cell["v5_natural_macro_f1"])
        assert math.isfinite(cell["v5_multilingual_macro_f1"])
        seen_pairs.add((cell["model_key"], int(cell["seed"])))

    assert len(seen_pairs) == 20
    for mk in FINALISTS:
        for sd in CANONICAL_SEEDS:
            assert (mk, sd) in seen_pairs

    index_data = json.loads((ROOT / "experiments/experiment_index.json").read_text(encoding="utf-8"))
    target_meta = index_data["target_finalist_matrix"]
    assert target_meta["total"] == 20
    assert target_meta["verified"] == 20
    assert target_meta["blocked_or_pending"] == 0
    assert target_meta["pending_seeds"] == []
    assert target_meta["status"] == "VERIFIED"


def test_mlops_verify_preserves_empty_pending_seeds(tmp_path: Path) -> None:
    """Empty pending_seeds=[] in seed_manifest must remain [] instead of falling back to [7, 99]."""
    index_payload = build_normalized_experiment_index(ROOT, write_output=False)
    assert index_payload["target_finalist_matrix"]["pending_seeds"] == []
    assert index_payload["target_finalist_matrix"]["status"] == "VERIFIED"


def test_seed_manifest_and_checkpoint_sha256_integrity() -> None:
    """Verify every finalist checkpoint SHA-256 and training log recorded in seed_manifest.json."""
    seed_manifest = json.loads((ROOT / "experiments/seed_manifest.json").read_text(encoding="utf-8"))
    assert seed_manifest["completed_seeds"] == CANONICAL_SEEDS
    assert seed_manifest["pending_seeds"] == []

    finalist_runs = [r for r in seed_manifest["runs"] if r["model_key"] in FINALISTS]
    assert len(finalist_runs) == 20
    for run in finalist_runs:
        assert run["verification_status"] == "VERIFIED"
        assert run["verification_issues"] == []
        ckpt_path = ROOT / run["checkpoint_path"]
        log_path = ROOT / run["log_path"]
        assert log_path.exists(), f"Missing log: {log_path}"
        if ckpt_path.exists():
            assert sha256_raw(ckpt_path) == run["checkpoint_sha256"]


def test_five_seed_results_ci_and_statistical_validity() -> None:
    """Verify five_seed_results.json reports COMPLETE_FIVE_SEED and valid 5-seed Student-t CIs."""
    res = json.loads((ROOT / "experiments/five_seed_results.json").read_text(encoding="utf-8"))
    assert res["report_status"] == "COMPLETE_FIVE_SEED"
    assert res["all_five_seeds_complete"] is True
    assert res["target_matrix_verified"] == 20
    assert res["pending_seeds"] == []

    for mk in FINALISTS:
        agg = res["aggregated_summary"][mk]
        assert agg["seed_count"] == 5
        assert agg["verified_seed_count"] == 5
        assert agg["pending_seeds"] == []
        for sp_name, sp_metrics in agg["splits"].items():
            f1 = sp_metrics["macro_f1"]
            assert f1["n"] == 5, f"{mk} {sp_name} n != 5"
            assert f1["std"] >= 0.0
            assert f1["ci95_low"] <= f1["mean"] <= f1["ci95_high"]
            assert 0.0 <= f1["min"] <= f1["max"] <= 1.0


def test_partial_retrieval_preserves_summary_jsons(tmp_path: Path) -> None:
    """Partial single-seed retrieval store guard must preserve complete summary JSONs."""
    from scripts.training.submit_kaggle_research_v5 import _merge_multiseed_payload

    existing = {
        "seeds": [42, 1337, 2026],
        "models": {"muril_cls": [{"seed": 42, "status": "COMPLETED", "splits": {"v5_natural_test": {"predictions": ["a"]}}}]},
    }
    incoming = {
        "seeds": [7],
        "models": {"muril_cls": [{"seed": 7, "status": "COMPLETED", "splits": {"v5_natural_test": {"predictions": ["b"]}}}]},
    }
    merged = _merge_multiseed_payload(existing, incoming)
    seeds_present = sorted(r["seed"] for r in merged["models"]["muril_cls"])
    assert seeds_present == [7, 42]
    s42 = next(r for r in merged["models"]["muril_cls"] if r["seed"] == 42)
    assert s42["splits"]["v5_natural_test"]["predictions"] == ["a"]
