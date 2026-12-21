"""Generate reproducible hashed requirements-lock.txt directly from pyproject.toml using pip-compile."""

from __future__ import annotations

import argparse
import hashlib
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def generate_core_lockfile(
    output_path: Path = ROOT / "requirements-lock.txt",
    py_tag: str = "",
) -> None:
    pyproject_path = ROOT / "pyproject.toml"
    pyproject_sha = hashlib.sha256(pyproject_path.read_bytes()).hexdigest()

    resolved_output = output_path.resolve()
    try:
        output_arg = resolved_output.relative_to(ROOT).as_posix()
    except ValueError:
        output_arg = str(output_path)

    ver_out = subprocess.check_output(
        [sys.executable, "-m", "piptools", "compile", "--version"],
        text=True,
    ).strip()

    cmd = [
        sys.executable,
        "-m",
        "piptools",
        "compile",
        "--generate-hashes",
        "--allow-unsafe",
        "--emit-index-url",
        "--strip-extras",
        "--resolver=backtracking",
        "--index-url",
        "https://download.pytorch.org/whl/cpu",
        "--extra-index-url",
        "https://pypi.org/simple",
        "--output-file",
        output_arg,
        "pyproject.toml",
    ]
    subprocess.run(cmd, cwd=str(ROOT), check=True)

    body = output_path.read_text(encoding="utf-8")
    py_label = py_tag or f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    header = "\n".join(
        [
            "# NEXUS-SLM Reproducible Hashed Core Runtime Lockfile",
            f"# Generated-By: {ver_out}",
            f"# Target-Environment: Python {py_label} / {platform.system()} {platform.machine()}",
            f"# Source-Manifest: pyproject.toml (sha256:{pyproject_sha})",
            "# Command: python scripts/ci/generate_lockfile.py --output requirements-lock.txt",
            "",
        ]
    )
    output_path.write_text(header + body, encoding="utf-8", newline="\n")
    print(f"Generated lockfile at {output_path} ({len(body.splitlines())} lock lines).")


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate hashed core runtime lockfile from pyproject.toml")
    ap.add_argument("--output", type=Path, default=ROOT / "requirements-lock.txt")
    args = ap.parse_args()
    generate_core_lockfile(output_path=args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
