"""Smoke tests verifying research runner classical ladder, char-CNN neural training, and metrics output."""

from nexus.research_runner import (
    run_classical_and_heuristic_eval,
    train_and_evaluate_neural,
)
from src.utils.constants import CATEGORIES, PRIORITIES


def _make_sample_rows(n: int = 42, prefix: str = "tr"):
    langs = ["english", "hindi", "hinglish"]
    scripts = ["latin", "devanagari", "romanized_hinglish"]
    sample_texts = [
        "My Visa debit card payment failed twice at checkout please help.",
        "मेरा पासवर्ड रीसेट लिंक काम नहीं कर रहा है कृपया सहायता करें।",
        "bhai mera order abhi tak deliver nahi hua tracking status error dikha rha h.",
    ]
    rows = []
    for i in range(n):
        c = CATEGORIES[i % len(CATEGORIES)]
        p = PRIORITIES[i % len(PRIORITIES)]
        m = i % 3
        rows.append({
            "id": f"{prefix}_{i}",
            "text": f"{sample_texts[m]} Ticket ref {prefix}_{i} {c.replace('_', ' ')}",
            "category": c,
            "priority": p,
            "language": langs[m],
            "script_type": scripts[m],
            "safety_risk_tier": "tier_1_account_fraud" if c == "fraud_report" else "none",
            "requires_human": c == "fraud_report",
            "group_id": f"{prefix}_grp_{i}",
            "organization_id": f"{prefix}_org_{i % 4}",
        })
    return rows


def test_classical_and_char_stream_research_runner_smoke():
    tr = _make_sample_rows(56, "tr")
    val = _make_sample_rows(28, "val")
    cal = _make_sample_rows(14, "cal")
    te = _make_sample_rows(28, "te")

    cl = run_classical_and_heuristic_eval(tr, val, cal, {"test": te}, seed=42)
    assert "production_heuristic_v3_1" in cl
    assert "calibrated_linear_svm" in cl
    assert 0.0 <= cl["calibrated_linear_svm"]["splits"]["test"]["metrics"]["category_accuracy"] <= 1.0

    nn_res = train_and_evaluate_neural(
        "char_cnn_script_only",
        None,
        tr,
        val,
        cal,
        {"test": te},
        fusion_type="concat",
        ablation_mode="char_script_only",
        epochs=2,
        batch_size=14,
        seed=42,
        measure_cpu_bench=True,
    )
    assert nn_res["status"] == "COMPLETED"
    assert nn_res["cpu_benchmark"]["warm_p95_ms"] >= 0.0
    assert nn_res["model_disk_mb"] > 0.0
    assert len(nn_res["model_state_sha256"]) == 64
    assert len(nn_res["splits"]["test"]["predictions"]) == 28
    assert "risk_prob" in nn_res["splits"]["test"]["predictions"][0]
    assert "risk_head_metrics" in nn_res["splits"]["test"]["metrics"]
    assert "cal_prio_calibrated_ece" in nn_res["calibration_fit"]
    # Verify Dataset V5 provenance slicing exists on test outputs
    m_test = cl["calibrated_linear_svm"]["splits"]["test"]["metrics"]
    assert "provenance_breakdown" in m_test
    assert "cal_calibrated_ece" in cl["calibrated_linear_svm"]["calibration_fit"]


def test_lora_target_inspection_and_stage_guard(tmp_path):
    import torch.nn as nn
    from nexus.research_runner import _get_lora_targets, run_all_research_experiments

    class _FakeBert(nn.Module):
        def __init__(self):
            super().__init__()
            self.query = nn.Linear(8, 8)
            self.key = nn.Linear(8, 8)
            self.value = nn.Linear(8, 8)
            self.dense = nn.Linear(8, 8)

    class _FakeDistil(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_lin = nn.Linear(8, 8)
            self.v_lin = nn.Linear(8, 8)

    assert _get_lora_targets("unknown/repo", module=_FakeBert()) == ["query", "key", "value", "dense"]
    assert _get_lora_targets("unknown/repo", module=_FakeDistil()) == ["q_lin", "v_lin"]
    # Ensure non-ablation stage does not trigger UnboundLocalError from ablations guard
    idx = run_all_research_experiments(out_dir=tmp_path / "r5", resume=True, stage="tokenizer")
    assert idx["stage_executed"] == "tokenizer"
    assert "run_metadata" in idx


def test_remote_gpu_plan_validation_safe_local():
    from pathlib import Path
    from nexus.research_runner import FIVE_SEEDS, collect_run_metadata
    from scripts.training.run_remote_research_v5 import validate_remote_plan

    root = Path(__file__).resolve().parents[1]
    plan = validate_remote_plan(
        root / "configs/training/research_v5_remote_gpu.yaml",
        root / "experiments/artifacts/research_v5",
    )
    assert plan["status"] == "VALIDATED_READY"
    assert plan["dataset_grand_total"] == 4144
    assert "xlmr" in plan["encoders_configured"]
    assert len(plan["seeds"]) == 5
    assert plan["seeds"] == FIVE_SEEDS
    assert len(plan["manifest_sha256"]) == 64
    assert len(plan["config_sha256"]) == 64

    meta = collect_run_metadata()
    assert meta["dataset_manifest_sha256"] == plan["manifest_sha256"]
    assert meta["config_sha256"] == plan["config_sha256"]
    assert meta["seeds"] == FIVE_SEEDS
    assert meta["torch_version"]
    assert meta["python_version"]


def test_calibrated_linear_svm_small_class_fallback():
    from nexus.research_runner import run_classical_and_heuristic_eval

    # Simulated tiny 10% learning-curve slice where one class has < 3 examples
    tr = [
        {"id": f"t{i}", "text": f"payment failed invoice {i}", "category": "billing" if i < 6 else ("fraud_report" if i < 9 else "api_bug"), "priority": "high" if i < 4 else ("critical" if i < 7 else "medium"), "language": "english", "script_type": "latin", "requires_human": False, "safety_risk_tier": "none", "group_id": f"g{i}"}
        for i in range(11)
    ]
    val = tr[:6]
    cal = tr[:6]
    res = run_classical_and_heuristic_eval(tr, val, cal, {"tiny": val}, seed=42, only_models=("calibrated_linear_svm",))
    assert "calibrated_linear_svm" in res
    assert res["calibrated_linear_svm"]["splits"]["tiny"]["metrics"]["n"] == 6


def test_validated_tokenizer_guards_against_degenerate_vocab():
    import pytest
    from nexus.research_runner import _load_validated_tokenizer

    class _DegenerateFastGoodSlowFactory:
        @staticmethod
        def from_pretrained(source, **kwargs):
            return list(range(197285)) if kwargs.get("use_fast") is False else list(range(5))

    tok = _load_validated_tokenizer(_DegenerateFastGoodSlowFactory, "dummy/muril", local_files_only=True)
    assert len(tok) == 197285

    class _AlwaysBrokenFactory:
        @staticmethod
        def from_pretrained(source, **kwargs):
            return list(range(5))

    with pytest.raises(RuntimeError, match="Degenerate tokenizer vocab_size=5"):
        _load_validated_tokenizer(_AlwaysBrokenFactory, "dummy/muril", local_files_only=True)
