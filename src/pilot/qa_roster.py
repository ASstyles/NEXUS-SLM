"""Operational QA Reviewer Roster & Review Operations for NEXUS-SLM Shadow Pilot (GAP-04F).

Strictly separates operational shadow prediction review and incident-response staffing from
GAP-02 offline research annotation workflows (`evaluation/canonical_store.py`).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from src.utils.config import VALID_PILOT_ENVIRONMENTS

VALID_QA_ROLES = ("shadow_reviewer", "shadow_lead", "incident_responder")
VALID_QA_SCOPES = tuple(list(VALID_PILOT_ENVIRONMENTS) + ["ALL"])
DISALLOWED_SYNTHETIC_QA_TOKENS = (
    "qwen",
    "smollm",
    "gpt",
    "llm",
    "synthetic",
    "heuristic",
    "model_",
    "claude",
    "gemini",
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _hash_token(token: str, *, salt_hex: Optional[str] = None) -> tuple[str, str]:
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", token.encode("utf-8"), salt, 120_000).hex()
    return salt.hex(), digest


def validate_qa_reviewer_id(reviewer_id: Optional[str]) -> tuple[bool, str]:
    raw = (reviewer_id or "").strip()
    if not raw:
        return False, "Missing reviewer_id."
    low = raw.lower()
    for bad in DISALLOWED_SYNTHETIC_QA_TOKENS:
        if bad in low:
            return False, f"Prohibited synthetic/model token '{bad}' in reviewer_id '{raw}'."
    if not re.match(r"^[A-Za-z0-9_.-]{3,64}$", raw):
        return False, f"Invalid pseudonymous QA reviewer_id '{raw}'."
    return True, "ok"


class ShadowQARoster:
    """SQLite-backed operational QA reviewer roster with PBKDF2-HMAC-SHA256 tokens and scope checks."""

    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS qa_roster (
                    roster_entry_id TEXT PRIMARY KEY,
                    reviewer_id TEXT UNIQUE NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('shadow_reviewer', 'shadow_lead', 'incident_responder')),
                    assignment_scope TEXT NOT NULL,
                    languages_json TEXT NOT NULL,
                    review_sla_hours INTEGER NOT NULL DEFAULT 24,
                    active INTEGER NOT NULL DEFAULT 1,
                    token_salt TEXT NOT NULL,
                    token_hash TEXT NOT NULL,
                    onboarded_at TEXT NOT NULL,
                    authorized_by TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS qa_roster_audit (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_utc TEXT NOT NULL,
                    actor_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    details_json TEXT NOT NULL
                );
                """
            )

    def register_reviewer(
        self,
        *,
        reviewer_id: str,
        role: str,
        assignment_scope: str = "AUTHORIZED_STAGING",
        languages: Optional[List[str]] = None,
        review_sla_hours: int = 24,
        authorized_by: str = "ops_admin",
    ) -> Dict[str, Any]:
        ok, msg = validate_qa_reviewer_id(reviewer_id)
        if not ok:
            raise PermissionError(msg)
        if role not in VALID_QA_ROLES:
            raise ValueError(f"Unsupported QA role '{role}'. Expected one of {VALID_QA_ROLES}.")
        scope = assignment_scope.strip().upper()
        if scope not in VALID_QA_SCOPES:
            raise ValueError(f"Unsupported assignment_scope '{scope}'. Expected one of {VALID_QA_SCOPES}.")
        if review_sla_hours < 1 or review_sla_hours > 168:
            raise ValueError("review_sla_hours must be between 1 and 168.")

        rid = reviewer_id.strip()
        token = f"nxs_qa_{secrets.token_urlsafe(24)}"
        salt_hex, token_hash = _hash_token(token)
        entry_id = f"qar_{uuid.uuid4().hex[:12]}"
        now = _utc_now_iso()
        langs = sorted({str(x).strip().lower() for x in (languages or ["english", "hindi", "hinglish"]) if str(x).strip()})

        with self._connect() as conn:
            existing = conn.execute("SELECT 1 FROM qa_roster WHERE reviewer_id = ?", (rid,)).fetchone()
            if existing is not None:
                raise ValueError(f"QA reviewer '{rid}' is already registered.")
            conn.execute(
                """
                INSERT INTO qa_roster (
                    roster_entry_id, reviewer_id, role, assignment_scope, languages_json,
                    review_sla_hours, active, token_salt, token_hash, onboarded_at, authorized_by
                ) VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?)
                """,
                (entry_id, rid, role, scope, json.dumps(langs), int(review_sla_hours), salt_hex, token_hash, now, authorized_by),
            )
            conn.execute(
                "INSERT INTO qa_roster_audit (timestamp_utc, actor_id, action, details_json) VALUES (?, ?, ?, ?)",
                (now, authorized_by, "REGISTER_QA_REVIEWER", json.dumps({"reviewer_id": rid, "role": role, "scope": scope})),
            )
        return {
            "roster_entry_id": entry_id,
            "reviewer_id": rid,
            "role": role,
            "assignment_scope": scope,
            "languages": langs,
            "review_sla_hours": int(review_sla_hours),
            "api_token": token,
            "onboarded_at": now,
        }

    def authenticate_reviewer(
        self,
        token: str,
        *,
        required_scope: Optional[str] = None,
        allowed_roles: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        if not token or not token.strip():
            raise PermissionError("Missing QA reviewer authentication token.")
        tok = token.strip()
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM qa_roster WHERE active = 1").fetchall()
        for r in rows:
            _, actual = _hash_token(tok, salt_hex=r["token_salt"])
            if hmac.compare_digest(actual, r["token_hash"]):
                if allowed_roles and r["role"] not in allowed_roles:
                    raise PermissionError(f"QA role '{r['role']}' not authorized for {allowed_roles}.")
                if required_scope and r["assignment_scope"] not in {required_scope, "ALL"}:
                    raise PermissionError(
                        f"QA reviewer scope '{r['assignment_scope']}' is not authorized for '{required_scope}'."
                    )
                return {
                    "reviewer_id": r["reviewer_id"],
                    "role": r["role"],
                    "assignment_scope": r["assignment_scope"],
                    "languages": json.loads(r["languages_json"]),
                }
        raise PermissionError("Invalid or deactivated QA reviewer token.")

    def revoke_reviewer(
        self,
        *,
        reviewer_id: str,
        authorized_by: str = "ops_admin",
        reason: str = "access_revoked",
    ) -> Dict[str, Any]:
        """Deactivate a QA reviewer and record an immutable audit entry."""
        rid = (reviewer_id or "").strip()
        if not rid:
            raise ValueError("reviewer_id is required for revocation.")
        now = _utc_now_iso()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT reviewer_id, active FROM qa_roster WHERE reviewer_id = ?",
                (rid,),
            ).fetchone()
            if row is None:
                raise ValueError(f"QA reviewer '{rid}' not found.")
            already_inactive = not bool(row["active"])
            if not already_inactive:
                conn.execute("UPDATE qa_roster SET active = 0 WHERE reviewer_id = ?", (rid,))
            conn.execute(
                "INSERT INTO qa_roster_audit (timestamp_utc, actor_id, action, details_json) VALUES (?, ?, ?, ?)",
                (
                    now,
                    authorized_by,
                    "REVOKE_QA_REVIEWER",
                    json.dumps({"reviewer_id": rid, "reason": str(reason)[:240], "already_inactive": already_inactive}),
                ),
            )
        return {
            "reviewer_id": rid,
            "active": False,
            "already_inactive": already_inactive,
            "revoked_at": now,
            "reason": str(reason)[:240],
        }

    def get_roster_summary(self) -> Dict[str, Any]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT reviewer_id, role, assignment_scope, languages_json, review_sla_hours, active, onboarded_at FROM qa_roster ORDER BY onboarded_at ASC"
            ).fetchall()
        by_role: Dict[str, int] = {r: 0 for r in VALID_QA_ROLES}
        by_scope: Dict[str, int] = {}
        active_members: List[Dict[str, Any]] = []
        for row in rows:
            if row["active"]:
                by_role[row["role"]] = by_role.get(row["role"], 0) + 1
                by_scope[row["assignment_scope"]] = by_scope.get(row["assignment_scope"], 0) + 1
                active_members.append(
                    {
                        "reviewer_id": row["reviewer_id"],
                        "role": row["role"],
                        "assignment_scope": row["assignment_scope"],
                        "languages": json.loads(row["languages_json"]),
                        "review_sla_hours": row["review_sla_hours"],
                        "onboarded_at": row["onboarded_at"],
                    }
                )
        return {
            "active_reviewer_count": len(active_members),
            "by_role": by_role,
            "by_scope": by_scope,
            "staffing_ready": by_role.get("shadow_reviewer", 0) >= 1 and by_role.get("shadow_lead", 0) >= 1,
            "members": active_members,
        }
