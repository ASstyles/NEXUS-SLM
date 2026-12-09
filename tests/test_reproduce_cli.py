"""Tests for clean-environment reproducibility CLI (`python -m nexus reproduce`)."""

from __future__ import annotations

import json
from pathlib import Path

from nexus.cli import main as nexus_main
from nexus.reproduce import reproduce_benchmark, verify_reproduction_bundle


def test_reproduce_list_models_cli(capsys):
    rc = nexus_main(["reproduce", "--list-models"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    names = {m["model"] for m in out["models"]}
    assert {"tfidf_word_char_lr", "calibrated_linear_svm", "char_cnn_script_only", "hing_roberta_cls", "dual_stream_gated_muril"} <= names


def test_reproduce_classical_exact_match_and_tamper_detection(tmp_path: Path):
    """Reproduce tfidf_word_char_lr end-to-end, verify canonical match, and catch prediction tampering."""
    bdir = tmp_path / "rep_lr"
    res = reproduce_benchmark(
        suite="v5",
        model="tfidf_word_char_lr",
        seed=42,
        output_dir=bdir,
    )
    assert res["status"] == "REPRODUCED"
    assert res["canonical_comparison"]["status"] == "EXACT_MATCH"
    assert res["canonical_comparison"]["max_abs_diff"] == 0.0
    assert (bdir / "predictions.jsonl").exists()
    assert (bdir / "reproduction_manifest.json").exists()
    assert (bdir / "artifact_checksums.json").exists()

    man = json.loads((bdir / "reproduction_manifest.json").read_text(encoding="utf-8"))
    assert man["dataset"]["train_count"] > 0
    assert man["environment"]["python_version"]
    assert "v5_natural_test" in man["dataset"]["evaluation_split_identifiers"]

    ver = verify_reproduction_bundle(bdir)
    assert ver["verified"] is True
    assert ver["checksum_mismatches"] == []
    assert ver["metric_mismatches"] == []

    # Tampering predictions.jsonl must cause reproduce-verify to fail closed
    pred_p = bdir / "predictions.jsonl"
    pred_p.write_text(pred_p.read_text(encoding="utf-8") + '{"tampered": true}\n', encoding="utf-8")
    ver_bad = verify_reproduction_bundle(bdir)
    assert ver_bad["verified"] is False
    assert "predictions.jsonl" in ver_bad["checksum_mismatches"]


def test_reproduce_compact_neural_1epoch_and_transformer_cpu_guard(tmp_path: Path, monkeypatch):
    """Verify 1-epoch char_cnn_script_only saves verified .pt checksum + predictions, and Transformer guards CPU."""
    import nexus.reproduce as rep_mod

    bdir = tmp_path / "rep_char_cnn"
    res = reproduce_benchmark(
        suite="v5",
        model="char_cnn_script_only",
        seed=42,
        epochs=1,
        max_train_samples=64,
        output_dir=bdir,
    )
    assert res["status"] == "REPRODUCED"
    man = json.loads((bdir / "reproduction_manifest.json").read_text(encoding="utf-8"))
    assert man["model"]["checkpoint_sha256"]
    assert verify_reproduction_bundle(bdir)["verified"] is True

    # Guard refuses unintentional heavy Transformer training on CPU-only machines unless --allow-cpu is passed
    orig_env_fn = rep_mod._collect_environment_fingerprint

    def _cpu_only_env(root):
        e = orig_env_fn(root)
        e["gpu_and_cuda"] = {"cuda_available": False, "gpu_count": 0}
        return e

    monkeypatch.setattr(rep_mod, "_collect_environment_fingerprint", _cpu_only_env)
    rc = nexus_main(["reproduce", "--suite", "v5", "--model", "hing_roberta_cls", "--seed", "42"])
    assert rc == 1
