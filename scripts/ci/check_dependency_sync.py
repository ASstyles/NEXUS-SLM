"""Verify single-source dependency synchronization anchored to pyproject.toml (PEP 508 + markers)."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import List, Tuple

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parents[2]


def _strip_inline_comment(line: str) -> str:
    in_quote: str | None = None
    for idx, ch in enumerate(line):
        if ch in ("'", '"'):
            if in_quote is None:
                in_quote = ch
            elif in_quote == ch:
                in_quote = None
        elif ch == "#" and in_quote is None:
            return line[:idx].strip()
    return line.strip()


def _extract_pyproject_core_deps(pyproject_path: Path) -> List[str]:
    text = pyproject_path.read_text(encoding="utf-8")
    m = re.search(r"^dependencies\s*=\s*\[(.*?)^\]", text, re.MULTILINE | re.DOTALL)
    if not m:
        raise ValueError("Could not locate [project].dependencies array in pyproject.toml")
    deps: List[str] = []
    for raw_line in m.group(1).splitlines():
        line = _strip_inline_comment(raw_line.strip())
        if not line:
            continue
        if line.endswith(","):
            line = line[:-1].strip()
        if (line.startswith('"') and line.endswith('"')) or (line.startswith("'") and line.endswith("'")):
            deps.append(line[1:-1].strip())
    return deps


def _extract_req_lines(req_path: Path) -> List[str]:
    lines: List[str] = []
    for raw_line in req_path.read_text(encoding="utf-8").splitlines():
        line = _strip_inline_comment(raw_line.strip())
        if not line:
            continue
        lines.append(line)
    return lines


def _normalize_requirement(spec: str) -> Tuple[str, Tuple[str, ...], str, str]:
    """Normalize a PEP 508 requirement including extras, specifier set, and environment marker."""
    req = Requirement(spec)
    extras = tuple(sorted(canonicalize_name(e) for e in req.extras))
    marker = str(req.marker) if req.marker is not None else ""
    return (canonicalize_name(req.name), extras, str(req.specifier), marker)


def compare_dependency_lists(pyproject_deps: List[str], runtime_deps: List[str]) -> Tuple[bool, List[str]]:
    """Compare two PEP 508 requirement lists semantically, including Python markers and multiplicity."""
    counts_py = Counter(_normalize_requirement(s) for s in pyproject_deps)
    counts_rt = Counter(_normalize_requirement(s) for s in runtime_deps)
    if counts_py == counts_rt:
        return True, []
    diffs: List[str] = []
    for item in sorted(counts_py.keys() | counts_rt.keys()):
        delta = counts_py[item] - counts_rt[item]
        if delta > 0:
            suffix = f" (x{delta})" if delta > 1 else ""
            diffs.append(f"Only in pyproject.toml: {item}{suffix}")
        elif delta < 0:
            suffix = f" (x{-delta})" if delta < -1 else ""
            diffs.append(f"Only in requirements-runtime.txt: {item}{suffix}")
    return False, diffs


def main() -> int:
    pyproject_deps = _extract_pyproject_core_deps(ROOT / "pyproject.toml")
    runtime_deps = _extract_req_lines(ROOT / "requirements-runtime.txt")

    ok, diffs = compare_dependency_lists(pyproject_deps, runtime_deps)
    if not ok:
        print("DEPENDENCY SYNC ERROR: requirements-runtime.txt disagrees with pyproject.toml [project].dependencies")
        for d in diffs:
            print(" ", d)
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
