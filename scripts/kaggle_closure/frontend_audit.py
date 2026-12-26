"""Next.js dashboard route, security, and static-artifact audit."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from scripts.kaggle_closure.paths import ClosurePaths


def run_frontend_audit(paths: ClosurePaths) -> dict[str, Any]:
    """Inspect dashboard structure, pages/routes, package.json, and test inventory."""
    dash = paths.repo_root / "dashboard"
    if not dash.exists():
        return {"status": "DASHBOARD_NOT_PRESENT", "path": str(dash)}

    pkg_path = dash / "package.json"
    pkg = json.loads(pkg_path.read_text(encoding="utf-8")) if pkg_path.exists() else {}
    app_dir = dash / "app"
    pages = sorted(str(p.relative_to(dash)).replace("\\", "/") for p in app_dir.rglob("page.tsx")) if app_dir.exists() else []
    api_routes = sorted(str(p.relative_to(dash)).replace("\\", "/") for p in app_dir.rglob("route.ts")) if app_dir.exists() else []
    test_files = sorted(
        str(p.relative_to(dash)).replace("\\", "/")
        for p in dash.rglob("*.test.*")
        if "node_modules" not in p.parts
    )
    return {
        "schema_version": "frontend_audit_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dashboard_present": True,
        "node_modules_installed": (dash / "node_modules").exists(),
        "next_version": (pkg.get("dependencies") or {}).get("next"),
        "react_version": (pkg.get("dependencies") or {}).get("react"),
        "scripts": list((pkg.get("scripts") or {}).keys()),
        "page_routes": pages,
        "api_routes": api_routes,
        "test_files": test_files,
        "hosting_disclaimer": "Kaggle Notebooks is NOT a permanent public web host; deploy dashboard externally behind TLS.",
    }
