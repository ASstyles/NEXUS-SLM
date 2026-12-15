"""Phase 5 MLOps, experiment tracking, streaming dataset verification, registry lifecycle & evidence tests."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from nexus.mlops import (
    build_model_regression_report,
    build_normalized_experiment_index,
    verify_registry_and_artifacts,
    verify_v5_dataset_integrity,
)
from src.models.registry import MODEL_LIFECYCLE_STATES, ModelRegistry
from src.utils.hashing import sha256_raw


@pytest.mark.unit
def test_experiment_index_preserves_provenance_and_matrix_counts():
    idx = build_normalized_experiment_index(write_output=False)
    assert idx["schema_version"] == "nexus_experiment_index_v1"
    matrix = idx["target_finalist_matrix"]
    assert matrix["total"] == 20
    assert matrix["verified"] == 20
    assert matrix["blocked_or_pending"] == 0
    assert matrix["status"] == "VERIFIED"

    required_keys = {
        "experiment_id",
        "model_name",
        "model_version",
        "seed",
        "dataset_version",
        "dataset_hash",
        "config_hash",
        "training_environment",
        "hardware_information",
        "precision_mode",
        "started_at_utc",
        "completed_at_utc",
        "duration_seconds",
        "checkpoint_path",
        "evaluation_report",
        "status",
        "artifact_checksums",
    }
    for rec in idx["records"]:
        assert required_keys.issubset(rec.keys())


@pytest.mark.data
def test_streaming_v5_dataset_integrity_and_tamper_detection(tmp_path: Path):
    # 1. Verify live repository V5 dataset passes cleanly via streaming hashing
    report = verify_v5_dataset_integrity()
    assert report["verified"] is True
    assert report["splits_checked"] >= 10
    assert report["errors"] == []
    assert all(cnt == 0 for cnt in report["cross_split_train_overlaps"].values())

    # 2. Verify tamper & train/test overlap detection on isolated synthetic copy
    nat_dir = tmp_path / "data/v5/natural"
    nat_dir.mkdir(parents=True)
    train_p = nat_dir / "train.jsonl"
    test_p = nat_dir / "test.jsonl"
    train_p.write_text(
        '{"id": "1", "text": "Double debit on UPI checkout", "category": "payment_failure", "priority": "high"}\n',
        encoding="utf-8",
    )
    test_p.write_text(
        '{"id": "2", "text": "Double debit on UPI checkout", "category": "payment_failure", "priority": "high"}\n',
        encoding="utf-8",
    )
    man = {
        "schema_version": "dataset_v5_syn",
        "splits": {
            "natural_train": {"path": "data/v5/natural/train.jsonl", "count": 1, "sha256": sha256_raw(train_p)},
            "natural_test": {"path": "data/v5/natural/test.jsonl", "count": 1, "sha256": "0" * 64},
        },
    }
    (tmp_path / "data/v5/dataset_v5_manifest.json").write_text(json.dumps(man), encoding="utf-8")
    tampered = verify_v5_dataset_integrity(root=tmp_path)
    assert tampered["verified"] is False
    assert any("SHA-256 mismatch" in e for e in tampered["errors"])
    assert tampered["cross_split_train_overlaps"]["natural_test"] == 1


@pytest.mark.unit
def test_model_registry_lifecycle_and_promotion_gate_enforcement(tmp_path: Path):
    reg_file = tmp_path / "registry.json"
    reg = ModelRegistry(str(reg_file))
    rec = reg.register_model(
        version="cand-v5-test",
        base_model_name="google/muril-base-cased",
        adapter_path=str(tmp_path),
        dataset_version="dataset_v5",
        quantization="fp16",
        evaluation_results={"v5_natural_macro_f1": 0.84},
        deployment_status="STAGED",
        lifecycle_state="REGISTERED",
    )
    assert rec["lifecycle_state"] == "REGISTERED"
    reg.transition_lifecycle_state("cand-v5-test", "EXPERIMENTAL")
    reg.transition_lifecycle_state("cand-v5-test", "EVALUATED")
    reg.transition_lifecycle_state("cand-v5-test", "CANDIDATE")

    # Cannot skip or bypass promotion gates to APPROVED
    with pytest.raises(PermissionError, match="MODEL_PROMOTION_POLICY"):
        reg.transition_lifecycle_state(
            "cand-v5-test",
            "APPROVED",
            all_five_seeds_complete=False,
            human_eval_verified=False,
            shadow_pilot_verified=False,
        )

    # Succeeds ONLY when all gates pass
    approved = reg.transition_lifecycle_state(
        "cand-v5-test",
        "APPROVED",
        all_five_seeds_complete=True,
        human_eval_verified=True,
        shadow_pilot_verified=True,
        checksums_verified=True,
    )
    assert approved["lifecycle_state"] == "APPROVED"

    # Repo registry & artifact checksums verify cleanly
    repo_ver = verify_registry_and_artifacts()
    assert repo_ver["verified"] is True
    assert repo_ver["registered_models_count"] >= 12
    for item in repo_ver["entries"]:
        assert item["lifecycle_state"] in MODEL_LIFECYCLE_STATES


@pytest.mark.inference
def test_regression_report_separates_floors_from_promotion_gates():
    rep = build_model_regression_report()
    assert rep["any_neural_model_promoted"] is False
    assert len(rep["models"]) == 4
    by_model = {row["model"]: row for row in rep["models"]}
    for row in rep["models"]:
        assert row["seed_count_verified"] == 5
        assert row["promotion_gates"]["G7_five_seed_complete"] is True
        assert row["promotion_eligible"] is False
    assert by_model["hing_roberta_cls"]["observed_regression_floors_pass"] is True
    assert by_model["muril_cls"]["observed_regression_floors_pass"] is True
    assert by_model["dual_stream_gated_muril"]["observed_regression_floors_pass"] is True
    # Preserve strict >= 0.68 per-seed multilingual floor: dual_stream_concat_muril seed=99 scored 0.6640
    assert by_model["dual_stream_concat_muril"]["observed_regression_floors_pass"] is False
    assert rep["all_observed_regression_floors_pass"] is False


@pytest.mark.unit
def test_pyproject_markers_and_dependency_sync():
    text = Path("pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r"^markers\s*=\s*\[(.*?)^\]", text, re.MULTILINE | re.DOTALL)
    assert m is not None
    names = {ln.strip().strip('",').split(":", 1)[0].strip() for ln in m.group(1).splitlines() if ":" in ln}
    for req in ("unit", "integration", "api", "data", "inference", "neural", "gpu", "redis", "security"):
        assert req in names, f"Missing pytest marker '{req}' in pyproject.toml"

    res = subprocess.run(
        [sys.executable, "scripts/ci/check_dependency_sync.py"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stdout + res.stderr
