"""Backend runtime import graph, FastAPI route inventory, and security middleware check."""

from __future__ import annotations

import ast
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scripts.kaggle_closure.paths import ClosurePaths


def _scan_imports(py_file: Path) -> list[str]:
    try:
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
    except (SyntaxError, OSError):
        return []
    mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module.split(".")[0])
    return sorted(mods)


def run_backend_audit(paths: ClosurePaths) -> dict[str, Any]:
    """Inspect backend modules, FastAPI route definitions, and forbidden unused frameworks."""
    repo = paths.repo_root
    api_dir = repo / "api"
    src_dir = repo / "src"
    route_files: dict[str, int] = {}
    api_imports: set[str] = set()

    if api_dir.exists():
        for fp in sorted(api_dir.rglob("*.py")):
            if "__pycache__" in fp.parts:
                continue
            txt = fp.read_text(encoding="utf-8", errors="ignore")
            routes = txt.count("@router.") + txt.count("@app.")
            if routes:
                route_files[str(fp.relative_to(repo)).replace("\\", "/")] = routes
            api_imports.update(_scan_imports(fp))

    src_modules = (
        sorted(str(p.relative_to(repo)).replace("\\", "/") for p in src_dir.rglob("*.py") if "__pycache__" not in p.parts)
        if src_dir.exists()
        else []
    )
    return {
        "schema_version": "backend_audit_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "src_python_module_count": len(src_modules),
        "api_route_files": route_files,
        "total_route_decorators": sum(route_files.values()),
        "has_auth_module": (api_dir / "auth.py").exists(),
        "has_middleware_module": (api_dir / "middleware.py").exists(),
        "has_shadow_router": (api_dir / "shadow.py").exists(),
        "has_reviewer_portal_router": (api_dir / "reviewer_portal.py").exists(),
        "unused_heavy_frameworks_absent": {
            fw: (fw not in api_imports) for fw in ("sqlalchemy", "alembic", "celery", "jose", "argon2")
        },
        "architecture_note": "Single-replica FastAPI + SQLite WAL + optional Redis TLS rate limiting (appropriate without distributed DB bloat).",
    }
