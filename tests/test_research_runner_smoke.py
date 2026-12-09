"""Smoke tests verifying research runner classical ladder, char-CNN neural training, and metrics output."""

import pytest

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


def test_learning_curve_dynamic_cv_and_resilience(tmp_path, monkeypatch):
    from nexus.research_runner import resolve_cv_folds_for_subset, run_learning_curve_point

    cv_none, _, reason = resolve_cv_folds_for_subset(["billing", "billing", "billing", "fraud_report"])
    assert cv_none is None and "fraud_report" in (reason or "")

    cv_two, _, r2 = resolve_cv_folds_for_subset(["billing", "billing", "billing", "fraud_report", "fraud_report"])
    assert cv_two == 2 and r2 is None

    cv_three, _, r3 = resolve_cv_folds_for_subset(["billing"] * 3 + ["fraud_report"] * 3)
    assert cv_three == 3 and r3 is None

    base_rows = _make_sample_rows(42, "lc")
    val_rows = _make_sample_rows(28, "lv")
    cal_rows = _make_sample_rows(14, "lcal")
    eval_sp = {"v5_natural_test": _make_sample_rows(28, "lte")}

    # 1-example rare class must skip cleanly without fabricating a score
    one_ex_rows = base_rows[:28] + [{
        "id": "rare_1",
        "text": "Rare singleton subscription termination complaint",
        "category": "rare_singleton_cat",
        "priority": "medium",
        "language": "english",
        "script_type": "latin",
        "requires_human": False,
        "safety_risk_tier": "none",
        "group_id": "rare_g1",
    }]
    skipped = run_learning_curve_point(
        one_ex_rows, val_rows, cal_rows, eval_sp, frac=0.10, best_repo=None, seed=42, run_neural=False
    )
    assert skipped["status"] == "SKIPPED_INSUFFICIENT_CLASS_SUPPORT"
    assert skipped["calibrated_linear_svm"] is None
    assert "rare_singleton_cat" in skipped["skip_reason"]

    # 2-example rare class uses 2-fold CV cleanly and is deterministic/reproducible
    two_ex_rows = base_rows[:28]
    lc_a = run_learning_curve_point(
        two_ex_rows, val_rows, cal_rows, eval_sp, frac=0.25, best_repo=None, seed=42, run_neural=False
    )
    lc_b = run_learning_curve_point(
        two_ex_rows, val_rows, cal_rows, eval_sp, frac=0.25, best_repo=None, seed=42, run_neural=False
    )
    assert lc_a["status"] == "COMPLETED"
    assert lc_a["cv_folds_cat"] == 2
    assert lc_a["cv_folds_prio"] >= 2
    assert lc_a["calibrated_linear_svm"] == lc_b["calibrated_linear_svm"]

    # 3+-example classes use 3-fold CV cleanly
    lc_three = run_learning_curve_point(
        base_rows, val_rows, cal_rows, eval_sp, frac=0.50, best_repo=None, seed=42, run_neural=False
    )
    assert lc_three["status"] == "COMPLETED"
    assert lc_three["cv_folds_cat"] == 3

    # Diagnostic point failure does not propagate uncaught exception
    import nexus.research_runner as rr

    def _boom(*_args, **_kwargs):
        raise RuntimeError("simulated single point failure")

    monkeypatch.setattr(rr, "run_classical_and_heuristic_eval", _boom)
    err_res = run_learning_curve_point(
        base_rows, val_rows, cal_rows, eval_sp, frac=0.75, best_repo=None, seed=42, run_neural=False
    )
    assert err_res["status"] == "ERROR"
    assert "simulated single point failure" in err_res["error"]


def test_gpu_inspection_checkpoint_and_risk_ablation(tmp_path):
    from nexus.research_runner import inspect_gpu_environment, train_and_evaluate_neural

    gpu_env = inspect_gpu_environment()
    assert "cuda_available" in gpu_env
    assert gpu_env["default_device"] in ("cuda:0", "cpu")

    tr = _make_sample_rows(42, "tr")
    val = _make_sample_rows(28, "val")
    cal = _make_sample_rows(14, "cal")
    te = _make_sample_rows(28, "te")
    ckpt_dir = tmp_path / "checkpoints"
    res = train_and_evaluate_neural(
        "char_only_no_risk",
        None,
        tr,
        val,
        cal,
        {"test": te},
        fusion_type="concat",
        ablation_mode="char_only",
        epochs=2,
        batch_size=14,
        seed=42,
        risk_loss_weight=0.0,
        checkpoint_dir=ckpt_dir,
    )
    assert res["status"] == "COMPLETED"
    assert res["risk_loss_weight"] == 0.0
    assert len(res["training_history"]) == 2
    assert res["checkpoint_path"] and (tmp_path / res["checkpoint_path"]).exists()
    assert len(res["checkpoint_sha256"]) == 64
    assert "category_weighted_f1" in res["splits"]["test"]["metrics"]


def test_generated_kaggle_notebook_syntax_and_monitoring_safety(tmp_path):
    import ast
    from unittest.mock import patch
    import scripts.training.submit_kaggle_research_v5 as sub5

    cells = sub5.generate_kaggle_runner_source(stage="all", max_dual_backbones=4, b64_payload="e30=", resume_remote=True)
    assert len(cells) == 2
    for cell in cells:
        ast.parse(cell)

    with pytest.raises(PermissionError, match="Permanent No-Cancellation Policy"):
        sub5.run_kaggle_cli(["kernels", "cancel", "user/slug"])

    # Ensure prior version CANCEL_ACKNOWLEDGED is never mistaken for submitted version=5
    calls = []

    def _fake_cli(args):
        calls.append(args)
        if "aviralsangal12/nexus-slm-research-v5-remote-gpu/5" in args:
            return 0, 'aviralsangal12/nexus-slm-research-v5-remote-gpu/5 has status "KernelWorkerStatus.COMPLETE"'
        return 0, 'aviralsangal12/nexus-slm-research-v5-remote-gpu has status "KernelWorkerStatus.CANCEL_ACKNOWLEDGED"'

    with patch.object(sub5, "run_kaggle_cli", side_effect=_fake_cli):
        with patch.object(sub5, "get_kernel_metadata_info", return_value={"current_version_number": 5}):
            with patch("time.sleep", return_value=None):
                mon = sub5.monitor_v5_kernel(
                    "aviralsangal12/nexus-slm-research-v5-remote-gpu",
                    expected_version=5,
                    poll_sec=1,
                    max_wait_sec=10,
                    out_dir=tmp_path,
                    manifest_entry={"version": 5},
                )
    assert mon["terminal_state"] == "COMPLETE"
    assert any("/5" in " ".join(c) for c in calls)


def test_multilingual_dataset_stream_cache_and_bundle_docker_pinning(tmp_path):
    import ast
    import json
    import scripts.training.submit_kaggle_research_v5 as sub5
    from nexus.research_runner import MultilingualTicketDataset, _collate_bucket

    rows = [
        {"text": "Mera refund pending hai order 123", "category": "refund_request", "priority": "high"},
        {"text": "Payment deducted twice from UPI", "category": "payment_failure", "priority": "critical"},
    ]
    ds1 = MultilingualTicketDataset(rows, tokenizer=None, max_len=32, max_bytes=64, max_chars=48)
    ds2 = MultilingualTicketDataset(rows, tokenizer=None, max_len=64, max_bytes=64, max_chars=48)
    assert ds1.byte_ids is ds2.byte_ids
    assert ds1.char_ids is ds2.char_ids
    assert ds1.script_feats is ds2.script_feats
    batch = _collate_bucket(ds1, [0, 1])
    batch["byte_ids"].zero_()
    assert ds1.byte_ids.sum().item() > 0

    bdir, n_files, _ = sub5.prepare_research_v5_bundle(
        username="tester",
        kernel_slug="nexus-test",
        stage="tokenizer",
        max_dual_backbones=4,
        machine_shape="NvidiaTeslaT4",
        bundle_dir=tmp_path / "bundle",
        docker_pinning="latest",
    )
    assert n_files > 10
    meta = json.loads((bdir / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["docker_image_pinning_type"] == "latest"
    assert meta["machine_shape"] == "NvidiaTeslaT4"

    from scripts.training.run_remote_research_v5 import validate_research_outputs
    v_dir = tmp_path / "val_cn"
    v_dir.mkdir()
    (v_dir / "classical_baselines.json").write_text('{"ok": 1}', encoding="utf-8")
    assert validate_research_outputs(v_dir, "classical_neural")["valid"] is False
    (v_dir / "model_ladder_neural.json").write_text('{"ok": 2}', encoding="utf-8")
    assert validate_research_outputs(v_dir, "classical_neural")["valid"] is True

    from nexus import research_runner as rr
    with pytest.raises(ValueError, match="classical_neural"):
        rr.run_all_research_experiments(out_dir=tmp_path / "bad_st", stage="invalid_stage")
    with pytest.raises(ValueError, match="seed_subset"):
        rr.run_all_research_experiments(out_dir=tmp_path / "bad_sd", stage="multiseed", seed_subset=[12345])

    cells_sd = sub5.generate_kaggle_runner_source(
        stage="multiseed", max_dual_backbones=4, b64_payload="e30=", resume_remote=True, seed_subset="42,1337,2026"
    )
    assert "--seed-subset" in cells_sd[1] and "42,1337,2026" in cells_sd[1]
    ast.parse(cells_sd[1])

    nl_mock = tmp_path / "model_ladder_neural.json"
    nl_mock.write_text(
        json.dumps({
            "char_cnn_script_only": {"status": "COMPLETED", "seed": 42, "splits": {"x": 1}, "val_combined_score": 0.56},
            "muril_cls": {"status": "COMPLETED", "seed": 42, "splits": {"x": 1}, "val_combined_score": 0.75},
            "hing_roberta_cls": {"status": "COMPLETED", "seed": 42, "splits": {"x": 1}, "val_combined_score": 0.73},
            "dual_stream_gated_muril": {"status": "COMPLETED", "seed": 42, "splits": {"x": 1}, "val_combined_score": 0.74},
            "dual_stream_concat_muril": {"status": "COMPLETED", "seed": 42, "splits": {"x": 1}, "val_combined_score": 0.72},
            "xlmr_cls": {"status": "COMPLETED", "seed": 42, "splits": {"x": 1}, "val_combined_score": 0.71},
        }),
        encoding="utf-8",
    )
    compact_ms = json.loads(sub5._compact_resume_json_bytes(nl_mock, "model_ladder_neural.json", "multiseed").decode("utf-8"))
    assert "splits" in compact_ms["char_cnn_script_only"]
    assert "splits" in compact_ms["dual_stream_gated_muril"]
    assert "splits" not in compact_ms["xlmr_cls"]
