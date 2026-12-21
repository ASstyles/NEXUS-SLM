"""Focused CPU optimization, ONNX Runtime parity, and dynamic quantization regression tests (GAP-03)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from src.inference.engine import ClassifierInferenceEngine, configure_cpu_threads
from src.models.multilingual_dual_stream import ScriptAwareDualStreamClassifier
from src.utils.config import AppConfig


def _make_synthetic_dual_stream() -> ScriptAwareDualStreamClassifier:
    """Create a tiny zero-network char_script_only dual-stream classifier for fast unit tests."""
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
    model.eval()
    return model


def test_work_dtype_supports_pytorch_dynamic_int8_quantization() -> None:
    """_work_dtype() must not raise AttributeError when DynamicLinear.weight becomes a bound method."""
    model = _make_synthetic_dual_stream()
    assert model._work_dtype() == torch.float32

    q_model: Any = torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)
    assert isinstance(q_model._work_dtype(), torch.dtype)

    engine = ClassifierInferenceEngine(model=q_model, tokenizer=None, max_len=32)
    pred = engine.predict("My payment failed yesterday, please refund")
    assert pred.is_valid is True
    assert pred.confidence is not None
    assert 0.0 <= pred.confidence <= 1.0
    engine.close()


def test_configure_cpu_threads_and_config_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    """configure_cpu_threads respects explicit args and NEXUS_CPU_THREADS bounds."""
    monkeypatch.setenv("NEXUS_ENV", "test")
    monkeypatch.setenv("NEXUS_CPU_THREADS", "4")
    monkeypatch.setenv("NEXUS_PREFER_ONNX_RUNTIME", "true")

    cfg = AppConfig()
    assert cfg.cpu_num_threads == 4
    assert cfg.prefer_onnx_runtime is True

    prev = torch.get_num_threads()
    try:
        resolved = configure_cpu_threads()
        assert resolved == 4
        assert torch.get_num_threads() == 4
    finally:
        torch.set_num_threads(prev)

    monkeypatch.setenv("NEXUS_CPU_THREADS", "0")
    with pytest.raises(ValueError, match="NEXUS_CPU_THREADS"):
        AppConfig()


def test_onnx_export_parity_and_checkpoint_loading(tmp_path: Path) -> None:
    """ClassifierInferenceEngine exports FP32 ONNX, reloads via ORT, and matches PyTorch predictions."""
    pytest.importorskip("onnxruntime")

    ckpt_dir = tmp_path / "synthetic_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model = _make_synthetic_dual_stream()
    with torch.no_grad():
        model.get_buffer("temperature_cat").fill_(1.35)
        model.get_buffer("temperature_prio").fill_(1.15)

    cfg = {
        "ablation_mode": "char_script_only",
        "fusion_type": "gated",
        "hidden_size": 32,
        "proj_dim": 32,
        "max_len": 32,
        "max_bytes": 128,
        "max_chars": 64,
        "num_categories": 14,
        "num_priorities": 4,
        "temperature_cat": 1.35,
        "temperature_prio": 1.15,
    }
    (ckpt_dir / "classifier_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    torch.save({"model_state_dict": model.state_dict()}, ckpt_dir / "classifier_checkpoint.pt")

    pt_engine = ClassifierInferenceEngine.from_checkpoint(ckpt_dir, "test-pt", cpu_threads=2, prefer_onnx=False)
    assert pt_engine.model is not None
    assert pt_engine.onnx_session is None

    texts = [
        "Unable to reset my password after update",
        "Mera payment do baar kat gaya please help refund",
        "मेरा ऑर्डर अभी तक डिलीवर नहीं हुआ है",
    ]
    pt_preds = [pt_engine.predict(t) for t in texts]

    onnx_path = pt_engine.export_onnx(ckpt_dir / "model_fp32.onnx")
    assert onnx_path.exists()
    pt_engine.close()

    ort_engine = ClassifierInferenceEngine.from_checkpoint(ckpt_dir, "test-ort", cpu_threads=2, prefer_onnx=True)
    try:
        assert ort_engine.onnx_session is not None
        assert ort_engine.model is None
        ort_preds = [ort_engine.predict(t) for t in texts]
        for pt_p, ort_p in zip(pt_preds, ort_preds):
            assert ort_p.is_valid is True
            assert ort_p.category == pt_p.category
            assert ort_p.priority == pt_p.priority
            assert ort_p.requires_human == pt_p.requires_human
            assert pt_p.confidence is not None and ort_p.confidence is not None
            assert abs(ort_p.confidence - pt_p.confidence) < 1e-3
    finally:
        ort_engine.close()
        assert ort_engine.onnx_session is None


def test_corrupt_onnx_falls_back_to_pytorch_checkpoint(tmp_path: Path) -> None:
    """If an ONNX file is invalid, from_checkpoint falls back cleanly to PyTorch checkpoint."""
    ckpt_dir = tmp_path / "corrupt_onnx_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model = _make_synthetic_dual_stream()
    cfg = {
        "ablation_mode": "char_script_only",
        "fusion_type": "gated",
        "hidden_size": 32,
        "proj_dim": 32,
        "max_len": 32,
        "num_categories": 14,
        "num_priorities": 4,
    }
    (ckpt_dir / "classifier_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    torch.save({"model_state_dict": model.state_dict()}, ckpt_dir / "classifier_checkpoint.pt")
    (ckpt_dir / "model_fp32.onnx").write_bytes(b"NOT_A_VALID_ONNX_PROTOBUF")

    engine = ClassifierInferenceEngine.from_checkpoint(ckpt_dir, "fallback-pt", cpu_threads=2, prefer_onnx=True)
    try:
        assert engine.onnx_session is None
        assert engine.model is not None
        pred = engine.predict("Where is my package order tracking")
        assert pred.is_valid is True
    finally:
        engine.close()


def test_non_finite_onnx_outputs_trigger_safe_abstention() -> None:
    """Non-finite ONNX outputs must return is_valid=False and escalate to human review."""
    import numpy as np

    class _BadOrtSession:
        def run(self, _outputs: Any, _inputs: Any) -> Any:
            return (
                np.full((1, 14), np.nan, dtype=np.float32),
                np.zeros((1, 4), dtype=np.float32),
                np.zeros((1,), dtype=np.float32),
            )

    engine = ClassifierInferenceEngine(model=None, tokenizer=None, onnx_session=_BadOrtSession())
    pred = engine.predict("Broken output check")
    assert pred.is_valid is False
    assert pred.requires_human is True
    assert pred.confidence is None
    assert pred.raw_output == "NON_FINITE_LOGITS"


def test_gap03_benchmark_json_preserves_g6_threshold_and_measurements() -> None:
    """When CPU_OPTIMIZATION_BENCHMARK.json exists, validate schema and unchanged 150ms G6 threshold."""
    bench_path = Path("performance/CPU_OPTIMIZATION_BENCHMARK.json")
    if not bench_path.exists():
        pytest.skip("CPU_OPTIMIZATION_BENCHMARK.json not yet generated")
    payload = json.loads(bench_path.read_text(encoding="utf-8"))
    assert payload["gate_g6_threshold_ms"] == 150.0
    assert payload["sample_count"] == 1000
    assert payload["baseline_pytorch_fp32_t8"]["latency"]["p95_ms"] > 150.0
    assert payload["best_target_optimization"]["latency"]["p95_ms"] <= 150.0
    assert payload["best_target_optimization"]["passes_g6_cpu_gate_150ms"] is True
