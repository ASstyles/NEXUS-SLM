"""Safe reproducible remote GPU orchestration wrapper for Dataset V5 research experiments.

Usage:
  1. Safe local validation (verifies config, V5 SHA-256 manifest, and current artifact status):
       python scripts/training/run_remote_research_v5.py --validate-only
  2. Remote Linux CUDA execution:
       python scripts/training/run_remote_research_v5.py --stage all
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def validate_remote_plan(config_path: Path, out_dir: Path) -> Dict[str, Any]:
    """Validate remote GPU config, V5 dataset manifest, per-split SHA-256 hashes, and GPU hardware."""
    if not config_path.exists():
        raise FileNotFoundError(f"Missing remote GPU config: {config_path}")
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    man_path = PROJECT_ROOT / cfg["dataset_manifest"]
    if not man_path.exists():
        raise FileNotFoundError(f"Missing dataset manifest: {man_path}")
    manifest = json.loads(man_path.read_text(encoding="utf-8"))
    if not manifest.get("leakage_audit", {}).get("leakage_free", False):
        raise ValueError("Dataset V5 manifest reports leakage_free != True; refusing to run training.")

    from nexus.research_runner import ENCODER_REGISTRY, FIVE_SEEDS, inspect_gpu_environment
    from src.utils.hashing import sha256_canonical_lf

    split_hashes: Dict[str, str] = {}
    for sp_name, sp_info in manifest.get("splits", {}).items():
        sp_path = PROJECT_ROOT / sp_info["path"]
        if not sp_path.exists():
            raise FileNotFoundError(f"Missing V5 dataset split '{sp_name}': {sp_path}")
        actual_sha = sha256_canonical_lf(sp_path)
        expected_sha = sp_info["sha256"]
        if actual_sha != expected_sha:
            raise ValueError(
                f"SHA-256 mismatch for V5 split '{sp_name}' ({sp_info['path']}): expected {expected_sha}, got {actual_sha}"
            )
        split_hashes[sp_name] = actual_sha

    cfg_encoders = cfg.get("encoders") or {}
    for ek, repo in cfg_encoders.items():
        if ek not in ENCODER_REGISTRY or ENCODER_REGISTRY[ek]["repo"] != repo:
            raise ValueError(f"Config encoder mismatch for '{ek}': {repo}")
    if list(cfg.get("seeds") or []) != list(FIVE_SEEDS):
        raise ValueError(f"Config seeds {cfg.get('seeds')} do not match canonical FIVE_SEEDS {FIVE_SEEDS}")

    status_path = out_dir / "experiment_status.json"
    status_data = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}
    gpu_env = inspect_gpu_environment()

    return {
        "status": "VALIDATED_READY",
        "experiment_suite": cfg.get("experiment_suite"),
        "config_sha256": sha256_canonical_lf(config_path),
        "manifest_sha256": sha256_canonical_lf(man_path),
        "verified_splits": len(split_hashes),
        "split_sha256s": split_hashes,
        "cuda_available": gpu_env["cuda_available"],
        "cuda_device_count": gpu_env["gpu_count"],
        "gpu_environment": gpu_env,
        "dataset_grand_total": manifest.get("populations", {}).get("grand_total_unique"),
        "encoders_configured": list(cfg_encoders.keys()),
        "seeds": cfg.get("seeds"),
        "current_artifact_status": status_data.get("artifacts", {}),
    }


def validate_research_outputs(
    out_dir: Path,
    stage: str,
    *,
    seed_subset: list[int] | None = None,
    model_subset: list[str] | None = None,
) -> Dict[str, Any]:
    """Verify completed artifact JSONs contain finite metrics and expected coverage."""
    import math

    checks: Dict[str, Any] = {"out_dir": str(out_dir), "stage": stage, "missing": [], "incomplete": []}
    expected = {
        "tokenizer": ["tokenizer_study.json"],
        "classical": ["classical_baselines.json"],
        "neural": ["model_ladder_neural.json"],
        "classical_neural": ["classical_baselines.json", "model_ladder_neural.json"],
        "ablations": ["ablations_and_curves.json"],
        "multiseed": ["multiseed_runs.json"],
        "multiseed_full": ["multiseed_runs.json"],
        "all": [
            "tokenizer_study.json",
            "classical_baselines.json",
            "model_ladder_neural.json",
            "ablations_and_curves.json",
            "multiseed_runs.json",
            "research_index.json",
        ],
    }.get(stage, [])
    for fname in expected:
        fp = out_dir / fname
        if not fp.exists():
            checks["missing"].append(fname)
            continue
        obj = json.loads(fp.read_text(encoding="utf-8"))
        stack = [obj]
        while stack:
            cur = stack.pop()
            if isinstance(cur, dict):
                stack.extend(cur.values())
            elif isinstance(cur, list):
                stack.extend(cur)
            elif isinstance(cur, float) and (math.isnan(cur) or math.isinf(cur)):
                checks["incomplete"].append(f"non_finite_float:{fname}")
                break

    if stage in ("all", "multiseed", "multiseed_full") and (out_dir / "multiseed_runs.json").exists():
        ms = json.loads((out_dir / "multiseed_runs.json").read_text(encoding="utf-8"))
        req_seeds = set(seed_subset) if seed_subset else set(ms.get("seeds", []))
        models_map = ms.get("models", {})
        target_models = list(model_subset) if model_subset else list(models_map.keys())
        for mkey in target_models:
            runs = models_map.get(mkey, [])
            done = {r.get("seed") for r in runs if r.get("status") == "COMPLETED" or r.get("is_stochastic_baseline") is False}
            if req_seeds - done:
                checks["incomplete"].append(f"multiseed_missing_seeds:{mkey}:{sorted(req_seeds - done)}")

    checks["valid"] = (not checks["missing"]) and (not checks["incomplete"])
    return checks


def main() -> None:
    ap = argparse.ArgumentParser(description="Run or validate reproducible NEXUS-SLM V5 remote GPU suite.")
    ap.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs/training/research_v5_remote_gpu.yaml",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "experiments/artifacts/research_v5",
    )
    ap.add_argument(
        "--stage",
        default="all",
        choices=["all", "tokenizer", "classical", "neural", "classical_neural", "ablations", "multiseed", "multiseed_full"],
    )
    ap.add_argument("--validate-only", action="store_true", help="Validate config/manifest without training.")
    ap.add_argument("--allow-cpu", action="store_true", help="Override CUDA safety guard for smoke runs.")
    ap.add_argument("--no-resume", action="store_true", help="Re-run completed checkpoints from scratch.")
    ap.add_argument("--allow-hf-download", action="store_true", help="Allow fetching public HF weights if not cached.")
    ap.add_argument("--max-dual-backbones", type=int, default=4, help="Number of backbones for Dual-Stream evaluation.")
    ap.add_argument("--best-backbone", default=None, help="Optional backbone override for ablations/multiseed.")
    ap.add_argument("--seed-subset", default=None, help="Optional comma-separated subset of [42,1337,2026,7,99].")
    ap.add_argument("--model-subset", default=None, help="Optional comma-separated model keys for single-model multiseed execution.")
    ap.add_argument(
        "--precision-mode",
        default="auto",
        choices=["auto", "fp16_gradscaler", "fp32"],
        help="Training/eval precision mode on GPU (auto, fp16_gradscaler, fp32).",
    )
    args = ap.parse_args()

    plan = validate_remote_plan(args.config, args.out_dir)
    if args.validate_only:
        print(json.dumps(plan, indent=2))
        return

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    require_cuda = bool(cfg.get("hardware_policy", {}).get("require_cuda_for_neural_stages", True))
    heavy_stage = args.stage in ("all", "neural", "classical_neural", "ablations", "multiseed", "multiseed_full")
    if heavy_stage and require_cuda and not plan["cuda_available"] and not args.allow_cpu:
        raise RuntimeError(
            "CUDA GPU is required for heavy transformer stages (`require_cuda_for_neural_stages: true`). "
            "Run on a CUDA GPU machine or pass --validate-only for local dry-run checks."
        )

    from nexus.research_runner import run_all_research_experiments
    from nexus.statistical_postprocess import run_statistical_synthesis

    parsed_seeds = [int(x.strip()) for x in args.seed_subset.split(",") if x.strip()] if args.seed_subset else None
    parsed_models = [x.strip() for x in args.model_subset.split(",") if x.strip()] if args.model_subset else None
    run_res = run_all_research_experiments(
        out_dir=args.out_dir,
        resume=not args.no_resume,
        stage=args.stage,
        allow_hf_download=args.allow_hf_download,
        max_dual_backbones=args.max_dual_backbones,
        best_backbone_override=args.best_backbone,
        seed_subset=parsed_seeds,
        model_subset=parsed_models,
        precision_mode=args.precision_mode,
    )
    stat_res = None
    if (args.out_dir / "multiseed_runs.json").exists() and (args.out_dir / "classical_baselines.json").exists() and (args.out_dir / "model_ladder_neural.json").exists():
        stat_res = run_statistical_synthesis(args.out_dir)

    completeness = validate_research_outputs(
        args.out_dir,
        args.stage,
        seed_subset=parsed_seeds,
        model_subset=parsed_models,
    )
    if not completeness["valid"]:
        raise RuntimeError(f"Research output validation failed: {completeness}")

    print(
        json.dumps(
            {
                "research_index": run_res,
                "statistical_validation_generated": stat_res is not None,
                "completeness": completeness,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
