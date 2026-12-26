"""Canonical runtime path resolution supporting Kaggle Notebooks and local checkouts."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ClosurePaths:
    """Resolved directories for a closure execution run."""

    repo_root: Path
    output_root: Path
    is_kaggle: bool
    kaggle_input_dir: Path | None
    environment_dir: Path
    evidence_dir: Path
    data_quality_dir: Path
    security_dir: Path
    checkpoints_dir: Path
    reports_dir: Path
    logs_dir: Path
    src_dir: Path

    def ensure_dirs(self) -> None:
        """Create writable output directories without touching read-only inputs."""
        for p in (
            self.output_root,
            self.environment_dir,
            self.evidence_dir,
            self.data_quality_dir,
            self.security_dir,
            self.checkpoints_dir,
            self.reports_dir,
            self.logs_dir,
        ):
            p.mkdir(parents=True, exist_ok=True)


def detect_is_kaggle() -> bool:
    """Detect whether execution is genuinely inside a Kaggle Notebook runtime."""
    return (
        Path("/kaggle/working").is_dir()
        and (
            bool(os.getenv("KAGGLE_KERNEL_RUN_TYPE"))
            or bool(os.getenv("KAGGLE_URL_BASE"))
            or Path("/kaggle/input").is_dir()
        )
    )


def resolve_closure_paths(
    repo_root: Path | None = None,
    output_root: Path | None = None,
) -> ClosurePaths:
    """Resolve repository and output directories for Kaggle or local workstation runs."""
    is_kaggle = detect_is_kaggle()
    detected_repo = (repo_root or Path(__file__).resolve().parents[2]).resolve()
    if output_root is not None:
        out = output_root.resolve()
    elif is_kaggle:
        out = Path("/kaggle/working/nexus_slm_closure")
    else:
        out = detected_repo / "docs" / "audit" / "kaggle_ultimate_closure"

    kaggle_input = Path("/kaggle/input") if Path("/kaggle/input").is_dir() else None
    ev_dir = out / "evidence" if is_kaggle else detected_repo / "evidence"
    env_dir = out / "environment" if is_kaggle else detected_repo / "environment"
    return ClosurePaths(
        repo_root=detected_repo,
        output_root=out,
        is_kaggle=is_kaggle,
        kaggle_input_dir=kaggle_input,
        environment_dir=env_dir,
        evidence_dir=ev_dir,
        data_quality_dir=ev_dir / "data_quality",
        security_dir=ev_dir / "security",
        checkpoints_dir=out / "checkpoints",
        reports_dir=out / "reports",
        logs_dir=out / "logs",
        src_dir=out / "src" if is_kaggle else Path(__file__).resolve().parent,
    )
