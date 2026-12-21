"""Phase 4 MLOps, Integrity Checksum & Regression Gate Tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from src.utils.hashing import sha256_raw


@pytest.mark.data
def test_v5_dataset_manifest_sha256_integrity():
    manifest_path = Path("data/v5/dataset_v5_manifest.json")
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    splits = manifest.get("splits") or {}
    assert len(splits) >= 10
    for split_name, info in splits.items():
        rel_path = info.get("path")
        expected_sha = info.get("sha256")
        if rel_path and expected_sha:
            fp = Path(rel_path)
            assert fp.exists(), f"Missing split file {rel_path} for {split_name}"
            assert sha256_raw(fp) == expected_sha, f"Checksum mismatch on {rel_path}"


@pytest.mark.unit
def test_all_yaml_configs_valid_and_locked():
    expected_configs = [
        "configs/dataset/dataset_config.yaml",
        "configs/deployment/deployment_config.yaml",
        "configs/evaluation/evaluation_config.yaml",
        "configs/model/candidate_models.yaml",
        "configs/training/research_v5_remote_gpu.yaml",
        "configs/training/qlora_default.yaml",
    ]
    for cfg_rel in expected_configs:
        p = Path(cfg_rel)
        assert p.exists(), f"Missing config {cfg_rel}"
        parsed = yaml.safe_load(p.read_text(encoding="utf-8"))
        assert isinstance(parsed, dict) and len(parsed) > 0


@pytest.mark.data
def test_zero_v5_train_heldout_leakage():
    train_texts = set()
    for p in ("data/v5/natural/train.jsonl", "data/v5/multilingual/train.jsonl"):
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if line.strip():
                train_texts.add(" ".join(json.loads(line)["text"].strip().lower().split()))

    for hp in (
        "data/v5/natural/test.jsonl",
        "data/v5/natural/test_unseen_org.jsonl",
        "data/v5/natural/test_future_time.jsonl",
        "data/v5/multilingual/test.jsonl",
    ):
        for line in Path(hp).read_text(encoding="utf-8").splitlines():
            if line.strip():
                norm = " ".join(json.loads(line)["text"].strip().lower().split())
                assert norm not in train_texts, f"Leakage found in {hp}: {norm[:60]}"


@pytest.mark.inference
def test_verified_model_regression_floors():
    """Verify artifact integrity, SHA-256 checksums, and non-regression below observed T4 floors.

    Note: Recorded Kaggle T4 `dual_stream_gated_muril` results span [0.8214, 0.8438] Nat Macro-F1,
    [0.6916, 0.7482] ML Macro-F1, and [0.7987, 0.8312] `escalation_recall` on `v5_natural_test`.
    Regression floors catch degradation below those observed runs without fabricating unattained thresholds.
    """
    ms_path = Path("experiments/artifacts/research_v5/multiseed_runs.json")
    assert ms_path.exists()
    ms = json.loads(ms_path.read_text(encoding="utf-8"))
    ds_runs = [r for r in (ms.get("models") or {}).get("dual_stream_gated_muril", []) if r.get("status") == "COMPLETED"]
    assert len(ds_runs) >= 3
    for r in ds_runs:
        nat = (r.get("splits") or {}).get("v5_natural_test", {}).get("metrics", {})
        ml = (r.get("splits") or {}).get("v5_multilingual_test", {}).get("metrics", {})
        assert nat.get("category_macro_f1", 0.0) >= 0.81, f"Regression on v5_natural_test seed {r.get('seed')}"
        assert ml.get("category_macro_f1", 0.0) >= 0.68, f"Regression on v5_multilingual_test seed {r.get('seed')}"
        assert (nat.get("escalation") or {}).get("escalation_recall", 0.0) >= 0.78
        ckpt = r.get("checkpoint_path")
        ckpt_sha = r.get("checkpoint_sha256")
        assert isinstance(ckpt_sha, str) and len(ckpt_sha) == 64, (
            f"Missing valid checkpoint_sha256 for seed {r.get('seed')}"
        )
        if ckpt:
            ckpt_file = Path("experiments/artifacts/research_v5") / ckpt
            # Checkpoints (*.pt) are gitignored in clean CI checkouts; verify hash whenever present locally.
            if ckpt_file.exists():
                assert sha256_raw(ckpt_file) == ckpt_sha


@pytest.mark.inference
def test_formal_promotion_gate_status_disclosure():
    """Verify MODEL_PROMOTION_POLICY.md gates remain strict and block premature promotion.

    Even after 5-seed execution completed (G7 count=5), `dual_stream_gated_muril` STILL
    does NOT clear Promotion Gate G2 (unseen-org non-inferiority vs Calibrated Linear SVM)
    or an >= 0.80 per-seed `escalation_recall` floor (seed 1337 = 0.7987), so it stays
    EXPERIMENTAL_NOT_PROMOTED rather than lowering promotion criteria.
    """
    ms = json.loads(Path("experiments/artifacts/research_v5/multiseed_runs.json").read_text(encoding="utf-8"))
    svm_runs = [r for r in (ms.get("models") or {}).get("calibrated_linear_svm", []) if r.get("status") == "COMPLETED"]
    ds_runs = [r for r in (ms.get("models") or {}).get("dual_stream_gated_muril", []) if r.get("status") == "COMPLETED"]
    assert svm_runs and ds_runs

    svm_uorg = sum(r["splits"]["v5_unseen_org"]["metrics"]["category_macro_f1"] for r in svm_runs) / len(svm_runs)
    ds_uorg = sum(r["splits"]["v5_unseen_org"]["metrics"]["category_macro_f1"] for r in ds_runs) / len(ds_runs)
    min_esc_rec = min((r["splits"]["v5_natural_test"]["metrics"].get("escalation") or {}).get("escalation_recall", 0.0) for r in ds_runs)

    passes_g2_unseen_org = ds_uorg >= (svm_uorg - 0.015)
    passes_g7_five_seed = len(ds_runs) >= 5
    passes_esc_80_all_seeds = min_esc_rec >= 0.80

    assert passes_g7_five_seed is True
    assert passes_g2_unseen_org is False
    assert passes_esc_80_all_seeds is False
