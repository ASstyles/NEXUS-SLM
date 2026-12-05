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
    """Validate remote GPU config, V5 dataset manifest, and current artifact completeness."""
    if not config_path.exists():
        raise FileNotFoundError(f"Missing remote GPU config: {config_path}")
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    man_path = PROJECT_ROOT / cfg["dataset_manifest"]
    if not man_path.exists():
        raise FileNotFoundError(f"Missing dataset manifest: {man_path}")
    manifest = json.loads(man_path.read_text(encoding="utf-8"))
    if not manifest.get("leakage_audit", {}).get("leakage_free", False):
        raise ValueError("Dataset V5 manifest reports leakage_free != True; refusing to run training.")

    status_path = out_dir / "experiment_status.json"
    status_data = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}

    import torch
    from src.utils.hashing import sha256_canonical_lf

    return {
        "status": "VALIDATED_READY",
        "experiment_suite": cfg.get("experiment_suite"),
        "config_sha256": sha256_canonical_lf(config_path),
        "manifest_sha256": sha256_canonical_lf(man_path),
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "dataset_grand_total": manifest.get("populations", {}).get("grand_total_unique"),
        "encoders_configured": list((cfg.get("encoders") or {}).keys()),
        "seeds": cfg.get("seeds"),
        "current_artifact_status": status_data.get("artifacts", {}),
    }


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
        choices=["all", "tokenizer", "classical", "neural", "ablations", "multiseed"],
    )
    ap.add_argument("--validate-only", action="store_true", help="Validate config/manifest without training.")
    ap.add_argument("--allow-cpu", action="store_true", help="Override CUDA safety guard for smoke runs.")
    ap.add_argument("--no-resume", action="store_true", help="Re-run completed checkpoints from scratch.")
    ap.add_argument("--allow-hf-download", action="store_true", help="Allow fetching public HF weights if not cached.")
    ap.add_argument("--max-dual-backbones", type=int, default=3, help="Number of backbones for Dual-Stream evaluation.")
    ap.add_argument("--best-backbone", default=None, help="Optional backbone override for ablations/multiseed.")
    args = ap.parse_args()

    plan = validate_remote_plan(args.config, args.out_dir)
    if args.validate_only:
        print(json.dumps(plan, indent=2))
        return

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    require_cuda = bool(cfg.get("hardware_policy", {}).get("require_cuda_for_neural_stages", True))
    heavy_stage = args.stage in ("all", "neural", "ablations", "multiseed")
    if heavy_stage and require_cuda and not plan["cuda_available"] and not args.allow_cpu:
        raise RuntimeError(
            "CUDA GPU is required for heavy transformer stages (`require_cuda_for_neural_stages: true`). "
            "Run on a CUDA GPU machine or pass --validate-only for local dry-run checks."
        )

    from nexus.research_runner import run_all_research_experiments
    from nexus.statistical_postprocess import run_statistical_synthesis

    run_res = run_all_research_experiments(
        out_dir=args.out_dir,
        resume=not args.no_resume,
        stage=args.stage,
        allow_hf_download=args.allow_hf_download,
        max_dual_backbones=args.max_dual_backbones,
        best_backbone_override=args.best_backbone,
    )
    stat_res = None
    if (args.out_dir / "multiseed_runs.json").exists():
        stat_res = run_statistical_synthesis(args.out_dir)

    print(
        json.dumps(
            {
                "research_index": run_res,
                "statistical_validation_generated": stat_res is not None,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
