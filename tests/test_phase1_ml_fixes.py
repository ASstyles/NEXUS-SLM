"""Focused Phase 1 regression tests for ML engineering fixes."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch

from src.inference.engine import ClassifierInferenceEngine
from src.models.calibration import CalibrationEvaluator, TemperatureScalingCalibrator
from src.models.loader import ModelLoader
from src.models.multilingual_dual_stream import ScriptAwareDualStreamClassifier
from src.training.trainer import NexusTrainer


def test_classifier_engine_matches_training_byte_and_char_limits():
    """Verify ClassifierInferenceEngine defaults max_bytes=512 & max_chars=256 for max_len=128."""
    model = ScriptAwareDualStreamClassifier(
        encoder=None,
        hidden_size=32,
        num_categories=14,
        num_priorities=4,
        fusion_type="gated",
        ablation_mode="char_script_only",
        proj_dim=32,
        dropout=0.0,
    )
    eng = ClassifierInferenceEngine(model=model, tokenizer=None, max_len=128)
    assert eng.max_bytes == 512
    assert eng.max_chars == 256

    spy_shapes = {}
    orig_forward = model.forward

    def _wrapped_forward(*args, **kwargs):
        spy_shapes["byte_len"] = kwargs["byte_ids"].shape[1]
        spy_shapes["char_len"] = kwargs["char_ids"].shape[1]
        return orig_forward(*args, **kwargs)

    model.forward = _wrapped_forward  # type: ignore[method-assign]
    long_ticket = "payment issue " * 40  # > 512 chars
    pred = eng.predict(long_ticket)
    assert pred.is_valid is True
    assert spy_shapes == {"byte_len": 512, "char_len": 256}


def test_classifier_from_checkpoint_restores_config_limits_and_temperatures(tmp_path: Path):
    """Verify from_checkpoint loads max_bytes, max_chars, and optional temperature scalars."""
    model = ScriptAwareDualStreamClassifier(
        encoder=None,
        hidden_size=32,
        num_categories=14,
        num_priorities=4,
        fusion_type="gated",
        ablation_mode="char_script_only",
        proj_dim=32,
        dropout=0.0,
    )
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir(parents=True)
    torch.save(model.state_dict(), ckpt_dir / "classifier_checkpoint.pt")
    (ckpt_dir / "classifier_config.json").write_text(
        json.dumps(
            {
                "ablation_mode": "char_script_only",
                "fusion_type": "gated",
                "hidden_size": 32,
                "proj_dim": 32,
                "max_len": 128,
                "max_bytes": 384,
                "max_chars": 192,
                "dropout": 0.0,
            }
        ),
        encoding="utf-8",
    )
    eng = ClassifierInferenceEngine.from_checkpoint(ckpt_dir, version_name="test-v1")
    assert eng.max_len == 128
    assert eng.max_bytes == 384
    assert eng.max_chars == 192


def test_calibration_handles_none_and_non_finite_safely():
    """Verify TemperatureScalingCalibrator and CalibrationEvaluator guard None/NaN/Inf."""
    cal = TemperatureScalingCalibrator(temperature=1.5)
    assert cal.calibrate_probability(None) is None
    assert cal.calibrate_probability(float("nan")) is None
    assert cal.calibrate_probability(float("inf")) is None
    res = cal.calibrate_probability(0.8)
    assert res is not None and math.isfinite(res) and 0.0 < res < 1.0

    ece_res = CalibrationEvaluator.compute_ece(
        confidences=[0.9, None, float("nan"), 0.8],  # type: ignore[list-item]
        accuracies=[True, False, True, True],
        num_bins=10,
    )
    assert ece_res["num_samples"] == 2
    assert math.isfinite(ece_res["ece"])
    assert math.isfinite(ece_res["brier_score"])


def test_model_loader_rejects_missing_forward_slash_local_paths():
    """Verify missing relative forward-slash paths raise FileNotFoundError locally."""
    with pytest.raises(FileNotFoundError):
        ModelLoader.load_tokenizer("./models/definitely_missing_local_model_dir")
    with pytest.raises(FileNotFoundError):
        ModelLoader.load_tokenizer("experiments/definitely_missing_ckpt_dir")


def test_trainer_config_respects_custom_dataset_paths(tmp_path: Path):
    """Verify NexusTrainer configuration supports custom dataset paths without falling back to hardcoded V1."""
    cfg_p = tmp_path / "custom_train.yaml"
    cfg_p.write_text(
        "experiment_name: test-exp\n"
        "dataset:\n"
        "  train_path: data/v5/natural/train.jsonl\n"
        "  val_path: data/v5/natural/val.jsonl\n"
        "training:\n"
        "  dataloader_num_workers: 2\n",
        encoding="utf-8",
    )
    trainer = NexusTrainer(config_path=str(cfg_p))
    assert trainer.config["dataset"]["train_path"] == "data/v5/natural/train.jsonl"
    assert trainer.config["dataset"]["val_path"] == "data/v5/natural/val.jsonl"
    assert trainer.config["training"]["dataloader_num_workers"] == 2
