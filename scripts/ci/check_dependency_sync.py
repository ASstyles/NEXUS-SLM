"""Verify single-source dependency synchronization anchored to pyproject.toml."""

from __future__ import annotations

import re
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[2]


def _extract_pyproject_core_deps(pyproject_path: Path) -> List[str]:
    text = pyproject_path.read_text(encoding="utf-8")
    m = re.search(r"^dependencies\s*=\s*\[(.*?)^\]", text, re.MULTILINE | re.DOTALL)
    if not m:
        raise ValueError("Could not locate [project].dependencies array in pyproject.toml")
    deps: List[str] = []
    for raw_line in m.group(1).splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        # Strip inline comment outside quotes if any, then outer quotes & comma
        if line.endswith(","):
            line = line[:-1].strip()
        if (line.startswith('"') and line.endswith('"')) or (line.startswith("'") and line.endswith("'")):
            deps.append(line[1:-1].strip())
    return deps


def _extract_req_lines(req_path: Path) -> List[str]:
    lines: List[str] = []
    for raw_line in req_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        lines.append(line)
    return lines


def main() -> int:
    pyproject_deps = _extract_pyproject_core_deps(ROOT / "pyproject.toml")
    runtime_deps = _extract_req_lines(ROOT / "requirements-runtime.txt")

    if pyproject_deps != runtime_deps:
        print("DEPENDENCY SYNC ERROR: requirements-runtime.txt disagrees with pyproject.toml [project].dependencies")
        print("  pyproject.toml:", pyproject_deps)
        print("  requirements-runtime.txt:", runtime_deps)
        return 1

    expected_delegations = {
        "requirements-ci.txt": "-e .[dev]",
        "requirements-training.txt": "-e .[neural,training]",
        "requirements.txt": "-e .[dev,neural]",
    }
    for rel, required_line in expected_delegations.items():
        actual = _extract_req_lines(ROOT / rel)
        if actual != [required_line]:
            print(f"DEPENDENCY DELEGATION ERROR: {rel} must contain only `{required_line}`, got {actual}")
            return 1

    print(
        f"PASS: Core runtime (`{len(pyproject_deps)}` specs) and manifest delegations are 100% synchronized with pyproject.toml."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
