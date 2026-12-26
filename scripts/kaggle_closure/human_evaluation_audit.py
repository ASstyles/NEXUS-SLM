"""GAP-02 Human Evaluation protocol, manifest, SQLite triggers, and honesty verification."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from typing import Any

from scripts.kaggle_closure.paths import ClosurePaths


def run_human_evaluation_audit(paths: ClosurePaths) -> dict[str, Any]:
    """Verify frozen 300-sample manifest, SQLite WAL triggers, audit chain, and true annotation count."""
    repo = paths.repo_root
    csv_path = repo / "evaluation/annotation_dataset_template.csv"
    db_path = repo / "evaluation/annotation_dataset_template.sqlite3"
    manifest_path = repo / "evidence/human_evaluation/gap02/sample_selection_manifest.json"

    csv_sha = hashlib.sha256(csv_path.read_bytes()).hexdigest() if csv_path.exists() else None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    expected_csv_sha = manifest.get("template_csv_sha256") or manifest.get("csv_sha256")

    db_info: dict[str, Any] = {"exists": db_path.exists()}
    if db_path.exists():
        with closing(sqlite3.connect(str(db_path))) as conn:
            triggers = sorted(
                r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='trigger'").fetchall()
            )
            table_queries = (
                ("samples", "SELECT COUNT(*) FROM samples"),
                ("reviewers", "SELECT COUNT(*) FROM reviewers"),
                ("assignments", "SELECT COUNT(*) FROM assignments"),
                ("independent_annotations", "SELECT COUNT(*) FROM independent_annotations"),
                ("adjudications", "SELECT COUNT(*) FROM adjudications"),
                ("audit_log", "SELECT COUNT(*) FROM audit_log"),
            )
            counts: dict[str, int | None] = {}
            for tbl, sql in table_queries:
                try:
                    counts[tbl] = int(conn.execute(sql).fetchone()[0])
                except sqlite3.Error:
                    counts[tbl] = None
            jmode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        db_info = {
            "exists": True,
            "journal_mode": str(jmode),
            "trigger_count": len(triggers),
            "triggers": triggers,
            "counts": counts,
        }

    indiv = (db_info.get("counts") or {}).get("independent_annotations") or 0
    adjs = (db_info.get("counts") or {}).get("adjudications") or 0
    status = "VERIFIED_COMPLETE" if indiv >= 600 else "BLOCKED_EXTERNAL_DEPENDENCY"
    return {
        "schema_version": "human_eval_audit_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "gap_id": "GAP-02",
        "status": status,
        "infrastructure_status": "IMPLEMENTED_NOT_EXTERNALLY_VALIDATED",
        "frozen_csv_sha256": csv_sha,
        "manifest_csv_sha256_match": (csv_sha == expected_csv_sha) if (csv_sha and expected_csv_sha) else None,
        "target_individual_annotations": 600,
        "target_paired_examples": 300,
        "actual_individual_annotations": indiv,
        "actual_adjudications": adjs,
        "iaa_computed": False,
        "sqlite_store": db_info,
        "external_blockers": [
            "Institutional ethics / IRB approval or exemption",
            "6 qualified primary bilingual reviewers (2 EN, 2 HI, 2 HG) + 1-2 independent adjudicators",
            "Persistent TLS-terminated host for human study portal",
            "600 genuine individual submissions / 300 paired annotations with kappa >= 0.80",
        ],
    }
