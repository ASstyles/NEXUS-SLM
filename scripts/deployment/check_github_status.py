#!/usr/bin/env python3
"""Read-only GitHub Actions & CodeQL status checker for NEXUS-SLM (never prints credentials)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Optional

import requests

ROOT = Path(__file__).resolve().parents[2]


def _get_token() -> Optional[str]:
    proc = subprocess.Popen(
        ["git", "credential", "fill"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    stdout, _ = proc.communicate(input="protocol=https\nhost=github.com\n")
    for line in stdout.splitlines():
        if line.startswith("password="):
            return line.split("=", 1)[1].strip()
    return None


def main() -> None:
    tok = _get_token()
    headers = {"User-Agent": "NEXUS-SLM-Audit"}
    if tok:
        headers["Authorization"] = f"token {tok}"

    base = "https://api.github.com/repos/ASstyles/NEXUS-SLM"
    out: dict = {"workflow_runs": [], "code_scanning": {}, "open_prs": []}

    r = requests.get(f"{base}/actions/runs?per_page=10", headers=headers, timeout=15)
    out["workflow_runs_http"] = r.status_code
    if r.status_code == 200:
        for w in r.json().get("workflow_runs", []):
            out["workflow_runs"].append(
                {
                    "id": w["id"],
                    "name": w["name"],
                    "head_sha": w["head_sha"],
                    "head_branch": w["head_branch"],
                    "status": w["status"],
                    "conclusion": w["conclusion"],
                    "html_url": w["html_url"],
                }
            )
            print(
                f"RUN {w['id']} | {w['name']} | {w['head_sha'][:7]} | "
                f"{w['head_branch']} | {w['status']} | {w['conclusion']}"
            )

    c = requests.get(f"{base}/code-scanning/alerts?state=open&per_page=50", headers=headers, timeout=15)
    out["code_scanning"]["http"] = c.status_code
    if c.status_code == 200:
        alerts = c.json()
        out["code_scanning"]["open_count"] = len(alerts)
        out["code_scanning"]["alerts"] = [
            {
                "number": a["number"],
                "rule_id": a["rule"]["id"],
                "severity": a["rule"].get("security_severity_level"),
                "path": a["most_recent_instance"]["location"]["path"],
                "start_line": a["most_recent_instance"]["location"]["start_line"],
            }
            for a in alerts
        ]
        print(f"\nCODEQL OPEN ALERTS: {len(alerts)}")
        for a in out["code_scanning"]["alerts"]:
            print(f"  #{a['number']} {a['rule_id']} ({a['severity']}) {a['path']}:{a['start_line']}")
    else:
        out["code_scanning"]["message"] = c.text[:200]
        print(f"\nCODEQL HTTP {c.status_code}: {c.text[:160]}")

    p = requests.get(f"{base}/pulls?state=open&per_page=20", headers=headers, timeout=15)
    out["open_prs_http"] = p.status_code
    if p.status_code == 200:
        for pr in p.json():
            out["open_prs"].append(
                {
                    "number": pr["number"],
                    "title": pr["title"],
                    "head": pr["head"]["ref"],
                    "base": pr["base"]["ref"],
                    "html_url": pr["html_url"],
                }
            )
            print(f"\nPR #{pr['number']}: {pr['title']} ({pr['head']['ref']} -> {pr['base']['ref']})")

    out_path = ROOT / "evidence" / "security" / "github_ci_and_codeql_status.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
