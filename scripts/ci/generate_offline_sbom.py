#!/usr/bin/env python3
"""Generate an offline CycloneDX 1.5 SBOM from the active Python environment."""

from __future__ import annotations

import importlib.metadata as md
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    comps = []
    for dist in sorted(md.distributions(), key=lambda d: (d.metadata.get("Name") or "").lower()):
        name = (dist.metadata.get("Name") or "").strip()
        ver = (dist.version or "").strip()
        if not name:
            continue
        purl_name = name.lower().replace("_", "-")
        comps.append(
            {
                "type": "library",
                "name": name,
                "version": ver,
                "purl": f"pkg:pypi/{purl_name}@{ver}",
            }
        )
    sbom = {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "serialNumber": f"urn:uuid:{uuid.uuid4()}",
        "version": 1,
        "metadata": {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "component": {"type": "application", "name": "nexus-slm", "version": "1.0.0"},
            "properties": [{"name": "source", "value": "offline_venv_importlib_metadata_py310"}],
        },
        "components": comps,
    }
    out = ROOT / "docs" / "audit" / "final_master_closure" / "sbom_venv_cyclonedx.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(sbom, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out} ({len(comps)} components)")


if __name__ == "__main__":
    main()
