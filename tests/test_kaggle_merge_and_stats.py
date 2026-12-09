"""Regression tests for batch-2 Kaggle multi-seed merge and prediction preservation."""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

from scripts.training.submit_kaggle_research_v5 import _merge_multiseed_payload, retrieve_v5_outputs


def _sample_ms(seeds: list[int], include_preds: bool) -> dict:
    def _split(seed: int) -> dict:
        sp = {"metrics": {"category_macro_f1": 0.8 + seed * 1e-4}}
        if include_preds:
            sp["predictions"] = [{"id": f"t-{seed}", "true": "billing", "pred": "billing"}]
        return sp

    return {
        "seeds": seeds,
        "best_backbone": "muril",
        "models": {
            "muril_cls": [
                {
                    "status": "COMPLETED",
                    "seed": s,
                    "is_stochastic_baseline": True,
                    "splits": {"v5_natural_test": _split(s)},
                }
                for s in seeds
            ]
        },
    }


def test_merge_multiseed_payload_preserves_batch1_predictions():
    """Merging compacted batch-1 + fresh batch-2 [7, 99] must preserve batch-1 predictions."""
    existing = _sample_ms([42, 1337, 2026], include_preds=True)
    incoming = _sample_ms([42, 1337, 2026, 7, 99], include_preds=False)
    # Batch-2 seeds have fresh predictions, while resumed [42,1337,2026] had predictions stripped
    for run in incoming["models"]["muril_cls"]:
        if run["seed"] in (7, 99):
            run["splits"]["v5_natural_test"]["predictions"] = [
                {"id": f"t-{run['seed']}", "true": "billing", "pred": "billing"}
            ]

    merged = _merge_multiseed_payload(existing, incoming)
    assert merged["seeds"] == [42, 1337, 2026, 7, 99]
    runs = {r["seed"]: r for r in merged["models"]["muril_cls"]}
    assert sorted(runs.keys()) == [7, 42, 99, 1337, 2026]
    for sd in [42, 1337, 2026, 7, 99]:
        assert runs[sd]["splits"]["v5_natural_test"].get("predictions"), f"Missing predictions for seed {sd}"


def test_retrieve_v5_outputs_archives_raw_version_and_merges_canonical(tmp_path: Path, monkeypatch):
    """retrieve_v5_outputs stores immutable raw archive in versions/v12 while merging canonical multiseed."""
    out_dir = tmp_path / "research_v5"
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = _sample_ms([42, 1337, 2026], include_preds=True)
    (out_dir / "multiseed_runs.json").write_text(json.dumps(existing), encoding="utf-8")

    incoming = _sample_ms([42, 1337, 2026, 7, 99], include_preds=False)
    for run in incoming["models"]["muril_cls"]:
        if run["seed"] in (7, 99):
            run["splits"]["v5_natural_test"]["predictions"] = [
                {"id": f"t-{run['seed']}", "true": "billing", "pred": "billing"}
            ]

    def _fake_run_kaggle_cli(args):
        target_dir = Path(args[args.index("-p") + 1])
        tar_path = target_dir / "research_v5_outputs.tar.gz"
        payload = json.dumps(incoming).encode("utf-8")
        with tarfile.open(tar_path, "w:gz") as tf:
            info = tarfile.TarInfo("multiseed_runs.json")
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))
        return 0, "ok"

    monkeypatch.setattr("scripts.training.submit_kaggle_research_v5.run_kaggle_cli", _fake_run_kaggle_cli)
    extracted = retrieve_v5_outputs("owner/kernel", out_dir=out_dir, version=12)
    assert "multiseed_runs.json" in extracted

    raw_archived = json.loads((out_dir / "versions/v12/multiseed_runs.json").read_text(encoding="utf-8"))
    assert "predictions" not in raw_archived["models"]["muril_cls"][0]["splits"]["v5_natural_test"]

    canonical = json.loads((out_dir / "multiseed_runs.json").read_text(encoding="utf-8"))
    assert canonical["seeds"] == [42, 1337, 2026, 7, 99]
    canon_runs = {r["seed"]: r for r in canonical["models"]["muril_cls"]}
    assert canon_runs[42]["splits"]["v5_natural_test"].get("predictions")
    assert canon_runs[99]["splits"]["v5_natural_test"].get("predictions")
