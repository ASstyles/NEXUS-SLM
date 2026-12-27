"""Canonical SQLite-backed Human Evaluation Store for NEXUS-SLM (Phase 3).

Consolidates sample management, RBAC reviewer authentication, blind assignment,
save-and-resume drafts, immutable independent annotations (enforced via SQLite
UNIQUE constraints), separate third-party adjudications, finalized reference
labels, questionable-annotation flagging, hash-chained audit logs, and
CSV/JSON/JSONL exports.
"""

from __future__ import annotations

import csv
import hashlib
import hmac
import json
import os
import random
import secrets
import shutil
import sqlite3
import tempfile
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence

from evaluation.inter_annotator_agreement import (
    CSV_COLUMNS,
    SENTIMENTS,
    VALID_EVAL_LANGUAGES,
    evaluate_human_annotation_csv,
    load_annotation_csv,
    parse_bool_str,
    validate_annotator_provenance,
    write_annotation_template_csv,
)
from src.pilot.privacy_redactor import PrivacyRedactor
from src.utils.constants import CATEGORIES, PRIORITIES

LABEL_SCHEMA_VERSION = "v2.2.0"
VALID_ROLES = {"annotator_a", "annotator_b", "adjudicator", "study_admin"}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _hash_token(token: str, salt_hex: Optional[str] = None) -> tuple[str, str]:
    salt = bytes.fromhex(salt_hex) if salt_hex else os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", token.encode("utf-8"), salt, 120_000).hex()
    return salt.hex(), digest


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


class CanonicalAnnotationStore:
    """Single canonical persistence backend combining SQLite integrity with CSV compatibility."""

    def __init__(
        self,
        csv_path: Path | str = "evaluation/annotation_dataset_template.csv",
        db_path: Optional[Path | str] = None,
    ) -> None:
        self.csv_path = Path(csv_path)
        if not self.csv_path.exists():
            write_annotation_template_csv(self.csv_path)
        self.db_path = Path(db_path) if db_path else self.csv_path.with_suffix(".sqlite3")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._redactor = PrivacyRedactor()
        self._csv_sync_lock = threading.RLock()
        self._init_db()
        self._hydrate_from_csv_if_empty()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA busy_timeout = 15000;")
        conn.execute("PRAGMA journal_mode = WAL;")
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
                CREATE TABLE IF NOT EXISTS samples (
                    sample_id TEXT PRIMARY KEY,
                    anonymized_ticket_text TEXT NOT NULL,
                    dataset_version TEXT NOT NULL,
                    split_identifier TEXT NOT NULL,
                    cohort TEXT NOT NULL,
                    sampling_metadata_json TEXT NOT NULL,
                    model_version TEXT,
                    hidden_ground_truth_json TEXT NOT NULL,
                    hidden_prediction_json TEXT NOT NULL,
                    annotation_status TEXT NOT NULL DEFAULT 'PENDING'
                );

                CREATE TABLE IF NOT EXISTS reviewers (
                    annotator_pseudonymous_id TEXT PRIMARY KEY,
                    role TEXT NOT NULL,
                    languages_json TEXT NOT NULL,
                    token_salt TEXT NOT NULL,
                    token_hash TEXT NOT NULL,
                    consent_acknowledged INTEGER NOT NULL,
                    consent_version TEXT NOT NULL DEFAULT 'v2.2.0',
                    coi_declared INTEGER NOT NULL DEFAULT 0,
                    no_ai_agreed INTEGER NOT NULL DEFAULT 0,
                    eligibility_verified INTEGER NOT NULL DEFAULT 0,
                    qualification_score INTEGER,
                    qualification_safety_passed INTEGER,
                    created_at TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'ACTIVE',
                    expires_at TEXT
                );

                CREATE TABLE IF NOT EXISTS assignments (
                    assignment_id TEXT PRIMARY KEY,
                    sample_id TEXT NOT NULL REFERENCES samples(sample_id) ON DELETE CASCADE,
                    annotator_pseudonymous_id TEXT NOT NULL,
                    slot TEXT NOT NULL CHECK(slot IN ('annotator_a', 'annotator_b')),
                    assigned_at TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'ASSIGNED',
                    display_order INTEGER NOT NULL DEFAULT 0,
                    UNIQUE(sample_id, slot),
                    UNIQUE(sample_id, annotator_pseudonymous_id)
                );

                CREATE TABLE IF NOT EXISTS annotation_drafts (
                    sample_id TEXT NOT NULL REFERENCES samples(sample_id) ON DELETE CASCADE,
                    annotator_pseudonymous_id TEXT NOT NULL,
                    slot TEXT NOT NULL CHECK(slot IN ('annotator_a', 'annotator_b')),
                    draft_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY(sample_id, annotator_pseudonymous_id)
                );

                CREATE TABLE IF NOT EXISTS independent_annotations (
                    annotation_id TEXT PRIMARY KEY,
                    sample_id TEXT NOT NULL REFERENCES samples(sample_id) ON DELETE CASCADE,
                    annotator_pseudonymous_id TEXT NOT NULL,
                    slot TEXT NOT NULL CHECK(slot IN ('annotator_a', 'annotator_b')),
                    label_schema_version TEXT NOT NULL,
                    category TEXT NOT NULL,
                    priority TEXT NOT NULL,
                    language TEXT,
                    sentiment TEXT,
                    requires_human INTEGER,
                    annotator_notes TEXT NOT NULL DEFAULT '',
                    annotation_timestamp TEXT NOT NULL,
                    completion_status TEXT NOT NULL DEFAULT 'SUBMITTED',
                    flagged_questionable INTEGER NOT NULL DEFAULT 0,
                    flag_reason TEXT NOT NULL DEFAULT '',
                    UNIQUE(sample_id, slot),
                    UNIQUE(sample_id, annotator_pseudonymous_id)
                );

                CREATE TABLE IF NOT EXISTS adjudications (
                    adjudication_id TEXT PRIMARY KEY,
                    sample_id TEXT UNIQUE NOT NULL REFERENCES samples(sample_id) ON DELETE CASCADE,
                    adjudicator_pseudonymous_id TEXT NOT NULL,
                    final_category TEXT NOT NULL,
                    final_priority TEXT NOT NULL,
                    final_language TEXT,
                    final_sentiment TEXT,
                    final_requires_human INTEGER,
                    reasoning TEXT NOT NULL,
                    adjudication_timestamp TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS reference_labels (
                    sample_id TEXT PRIMARY KEY REFERENCES samples(sample_id) ON DELETE CASCADE,
                    source_type TEXT NOT NULL CHECK(source_type IN ('CONSENSUS_AGREED', 'ADJUDICATED')),
                    final_category TEXT NOT NULL,
                    final_priority TEXT NOT NULL,
                    final_language TEXT,
                    final_sentiment TEXT,
                    final_requires_human INTEGER,
                    reference_timestamp TEXT NOT NULL,
                    label_schema_version TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS audit_log (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_utc TEXT NOT NULL,
                    actor_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    sample_id TEXT,
                    details_json TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    entry_hash TEXT NOT NULL
                );
                """
            )
            rev_cols = {r["name"] for r in conn.execute("PRAGMA table_info(reviewers)").fetchall()}
            if "status" not in rev_cols:
                conn.execute("ALTER TABLE reviewers ADD COLUMN status TEXT NOT NULL DEFAULT 'ACTIVE'")
            if "expires_at" not in rev_cols:
                conn.execute("ALTER TABLE reviewers ADD COLUMN expires_at TEXT")
            if "consent_version" not in rev_cols:
                conn.execute("ALTER TABLE reviewers ADD COLUMN consent_version TEXT NOT NULL DEFAULT 'v2.2.0'")
            if "coi_declared" not in rev_cols:
                conn.execute("ALTER TABLE reviewers ADD COLUMN coi_declared INTEGER NOT NULL DEFAULT 0")
            if "no_ai_agreed" not in rev_cols:
                conn.execute("ALTER TABLE reviewers ADD COLUMN no_ai_agreed INTEGER NOT NULL DEFAULT 0")
            if "eligibility_verified" not in rev_cols:
                conn.execute("ALTER TABLE reviewers ADD COLUMN eligibility_verified INTEGER NOT NULL DEFAULT 0")
            if "qualification_score" not in rev_cols:
                conn.execute("ALTER TABLE reviewers ADD COLUMN qualification_score INTEGER")
            if "qualification_safety_passed" not in rev_cols:
                conn.execute("ALTER TABLE reviewers ADD COLUMN qualification_safety_passed INTEGER")
            asgn_cols = {r["name"] for r in conn.execute("PRAGMA table_info(assignments)").fetchall()}
            if "display_order" not in asgn_cols:
                conn.execute("ALTER TABLE assignments ADD COLUMN display_order INTEGER NOT NULL DEFAULT 0")
            # Database-level immutability triggers preserving original independent submissions,
            # adjudications, and the tamper-evident audit log.
            conn.executescript(
                """
                CREATE TRIGGER IF NOT EXISTS trg_independent_annotations_no_delete
                BEFORE DELETE ON independent_annotations
                BEGIN
                    SELECT RAISE(ABORT, 'independent_annotations rows are immutable and cannot be deleted');
                END;

                CREATE TRIGGER IF NOT EXISTS trg_independent_annotations_immutable_labels
                BEFORE UPDATE OF annotation_id, sample_id, annotator_pseudonymous_id, slot,
                                 label_schema_version, category, priority, language, sentiment,
                                 requires_human, annotator_notes, annotation_timestamp
                ON independent_annotations
                BEGIN
                    SELECT RAISE(ABORT, 'original independent annotation labels and metadata are immutable');
                END;

                CREATE TRIGGER IF NOT EXISTS trg_adjudications_no_update
                BEFORE UPDATE ON adjudications
                BEGIN
                    SELECT RAISE(ABORT, 'adjudications rows are immutable and cannot be modified');
                END;

                CREATE TRIGGER IF NOT EXISTS trg_adjudications_no_delete
                BEFORE DELETE ON adjudications
                BEGIN
                    SELECT RAISE(ABORT, 'adjudications rows are immutable and cannot be deleted');
                END;

                CREATE TRIGGER IF NOT EXISTS trg_audit_log_no_update
                BEFORE UPDATE ON audit_log
                BEGIN
                    SELECT RAISE(ABORT, 'audit_log rows are append-only and cannot be modified');
                END;

                CREATE TRIGGER IF NOT EXISTS trg_audit_log_no_delete
                BEFORE DELETE ON audit_log
                BEGIN
                    SELECT RAISE(ABORT, 'audit_log rows are append-only and cannot be deleted');
                END;
                """
            )

    def _append_audit(
        self,
        conn: sqlite3.Connection,
        actor_id: str,
        action: str,
        sample_id: Optional[str],
        details: Dict[str, Any],
    ) -> str:
        # Acquire write lock before reading audit chain head to prevent concurrent prev_hash fork races.
        if not conn.in_transaction:
            conn.execute("BEGIN IMMEDIATE")
        row = conn.execute("SELECT entry_hash FROM audit_log ORDER BY seq DESC LIMIT 1").fetchone()
        prev_hash = row["entry_hash"] if row else ("0" * 64)
        ts = _utc_now()
        payload = {
            "timestamp_utc": ts,
            "actor_id": actor_id,
            "action": action,
            "sample_id": sample_id,
            "details": details,
            "prev_hash": prev_hash,
        }
        entry_hash = hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()
        conn.execute(
            """
            INSERT INTO audit_log (timestamp_utc, actor_id, action, sample_id, details_json, prev_hash, entry_hash)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (ts, actor_id, action, sample_id, json.dumps(details, ensure_ascii=False), prev_hash, entry_hash),
        )
        return entry_hash

    def verify_audit_chain(self) -> Dict[str, Any]:
        expected_prev = "0" * 64
        count = 0
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT timestamp_utc, actor_id, action, sample_id, details_json, prev_hash, entry_hash "
                "FROM audit_log ORDER BY seq ASC"
            )
            for idx, r in enumerate(cur):
                count += 1
                if not hmac.compare_digest(str(r["prev_hash"]), expected_prev):
                    return {"valid": False, "entries": count, "broken_at_index": idx}
                payload = {
                    "timestamp_utc": r["timestamp_utc"],
                    "actor_id": r["actor_id"],
                    "action": r["action"],
                    "sample_id": r["sample_id"],
                    "details": json.loads(r["details_json"]),
                    "prev_hash": r["prev_hash"],
                }
                computed = hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()
                if not hmac.compare_digest(computed, str(r["entry_hash"])):
                    return {"valid": False, "entries": count, "broken_at_index": idx}
                expected_prev = str(r["entry_hash"])
        return {"valid": True, "entries": count, "head_hash": expected_prev}

    def _hydrate_from_csv_if_empty(self) -> None:
        csv_rows = load_annotation_csv(self.csv_path)
        if not csv_rows:
            return
        with self._connect() as conn:
            cnt = conn.execute("SELECT COUNT(*) AS c FROM samples").fetchone()["c"]
            if cnt > 0:
                return
            for r in csv_rows:
                sid = r["sample_id"]
                clean_txt, _ = self._redactor.redact_sensitive_data(r.get("anonymized_ticket", ""))
                gt = {
                    "category": r.get("ground_truth_category", ""),
                    "priority": r.get("ground_truth_priority", ""),
                    "language": r.get("ground_truth_language", ""),
                    "sentiment": r.get("ground_truth_sentiment", "UNANNOTATED_IN_UPSTREAM_V5"),
                    "requires_human": parse_bool_str(r.get("ground_truth_requires_human")),
                }
                pred = {
                    "category": r.get("nexus_slm_pred_category", ""),
                    "priority": r.get("nexus_slm_pred_priority", ""),
                    "language": r.get("nexus_slm_pred_language", "NOT_LOGGED_IN_RUN"),
                    "requires_human": parse_bool_str(r.get("nexus_slm_pred_requires_human")),
                    "confidence": r.get("nexus_slm_confidence", ""),
                }
                meta = {"cohort": r.get("cohort", ""), "seed": 42}
                status = (r.get("adjudication_status") or "PENDING").strip() or "PENDING"
                conn.execute(
                    """
                    INSERT INTO samples (
                        sample_id, anonymized_ticket_text, dataset_version, split_identifier,
                        cohort, sampling_metadata_json, model_version,
                        hidden_ground_truth_json, hidden_prediction_json, annotation_status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        sid,
                        clean_txt,
                        "dataset_v5",
                        r.get("split", "natural_test"),
                        r.get("cohort", ""),
                        json.dumps(meta),
                        "hing_roberta_cls_s42",
                        json.dumps(gt),
                        json.dumps(pred),
                        status,
                    ),
                )
                # Hydrate any existing genuine annotations from CSV without fabricating
                for slot in ("annotator_a", "annotator_b"):
                    aid = (r.get(f"{slot}_id") or "").strip()
                    if aid and (r.get(f"{slot}_category") or "").strip():
                        conn.execute(
                            """
                            INSERT OR IGNORE INTO independent_annotations (
                                annotation_id, sample_id, annotator_pseudonymous_id, slot,
                                label_schema_version, category, priority, language, sentiment,
                                requires_human, annotator_notes, annotation_timestamp, completion_status
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'SUBMITTED')
                            """,
                            (
                                f"ann_{uuid.uuid4().hex[:12]}",
                                sid,
                                aid,
                                slot,
                                LABEL_SCHEMA_VERSION,
                                r.get(f"{slot}_category", ""),
                                r.get(f"{slot}_priority", ""),
                                r.get(f"{slot}_language", ""),
                                r.get(f"{slot}_sentiment", ""),
                                1 if parse_bool_str(r.get(f"{slot}_requires_human")) else 0,
                                "",
                                r.get(f"{slot}_timestamp") or _utc_now(),
                            ),
                        )
                if status in {"AGREED", "ADJUDICATED"} and (r.get("human_annotation_category") or "").strip():
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO reference_labels (
                            sample_id, source_type, final_category, final_priority, final_language,
                            final_sentiment, final_requires_human, reference_timestamp, label_schema_version
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            sid,
                            "ADJUDICATED" if status == "ADJUDICATED" else "CONSENSUS_AGREED",
                            r["human_annotation_category"],
                            r["human_annotation_priority"],
                            r.get("human_annotation_language", ""),
                            r.get("human_annotation_sentiment", ""),
                            1 if parse_bool_str(r.get("human_annotation_requires_human")) else 0,
                            r.get("annotation_timestamp") or _utc_now(),
                            LABEL_SCHEMA_VERSION,
                        ),
                    )
            self._append_audit(conn, "system", "HYDRATE_SAMPLES", None, {"count": len(csv_rows)})

    def _sync_csv_from_db(self) -> None:
        """Persist current canonical SQLite state back to CSV atomically and thread-safely."""
        with self._csv_sync_lock:
            with self._connect() as conn:
                samples = conn.execute("SELECT * FROM samples ORDER BY rowid ASC").fetchall()
                ann_rows = conn.execute("SELECT * FROM independent_annotations").fetchall()
                adj_rows = conn.execute("SELECT * FROM adjudications").fetchall()
                ref_rows = conn.execute("SELECT * FROM reference_labels").fetchall()

            ann_map: Dict[tuple[str, str], sqlite3.Row] = {(r["sample_id"], r["slot"]): r for r in ann_rows}
            adj_map: Dict[str, sqlite3.Row] = {r["sample_id"]: r for r in adj_rows}
            ref_map: Dict[str, sqlite3.Row] = {r["sample_id"]: r for r in ref_rows}

            out_rows: List[Dict[str, str]] = []
            for s in samples:
                sid = s["sample_id"]
                gt = json.loads(s["hidden_ground_truth_json"])
                pred = json.loads(s["hidden_prediction_json"])
                a = ann_map.get((sid, "annotator_a"))
                b = ann_map.get((sid, "annotator_b"))
                adj = adj_map.get(sid)
                ref = ref_map.get(sid)
                final_actor = ""
                final_ts = ""
                if adj is not None:
                    final_actor = adj["adjudicator_pseudonymous_id"]
                    final_ts = adj["adjudication_timestamp"]
                elif ref is not None and a is not None and b is not None:
                    final_actor = f"{a['annotator_pseudonymous_id']}+{b['annotator_pseudonymous_id']}"
                    final_ts = ref["reference_timestamp"]

                out_rows.append({
                    "sample_id": sid,
                    "split": s["split_identifier"],
                    "cohort": s["cohort"],
                    "anonymized_ticket": s["anonymized_ticket_text"],
                    "ground_truth_category": str(gt.get("category", "")),
                    "ground_truth_priority": str(gt.get("priority", "")),
                    "ground_truth_language": str(gt.get("language", "")),
                    "ground_truth_sentiment": str(gt.get("sentiment", "UNANNOTATED_IN_UPSTREAM_V5")),
                    "ground_truth_requires_human": str(bool(gt.get("requires_human"))).lower() if gt.get("requires_human") is not None else "",
                    "nexus_slm_pred_category": str(pred.get("category", "")),
                    "nexus_slm_pred_priority": str(pred.get("priority", "")),
                    "nexus_slm_pred_language": str(pred.get("language", "")),
                    "nexus_slm_pred_requires_human": (
                        str(bool(pred["requires_human"])).lower() if pred.get("requires_human") is not None else ""
                    ),
                    "nexus_slm_confidence": str(pred.get("confidence", "")),
                    "human_annotation_category": ref["final_category"] if ref else "",
                    "human_annotation_priority": ref["final_priority"] if ref else "",
                    "human_annotation_language": (ref["final_language"] or "") if ref else "",
                    "human_annotation_sentiment": (ref["final_sentiment"] or "") if ref else "",
                    "human_annotation_requires_human": (
                        str(bool(ref["final_requires_human"])).lower() if ref is not None else ""
                    ),
                    "annotator_a_id": a["annotator_pseudonymous_id"] if a else "",
                    "annotator_a_category": a["category"] if a else "",
                    "annotator_a_priority": a["priority"] if a else "",
                    "annotator_a_language": (a["language"] or "") if a else "",
                    "annotator_a_sentiment": (a["sentiment"] or "") if a else "",
                    "annotator_a_requires_human": str(bool(a["requires_human"])).lower() if a else "",
                    "annotator_a_timestamp": a["annotation_timestamp"] if a else "",
                    "annotator_b_id": b["annotator_pseudonymous_id"] if b else "",
                    "annotator_b_category": b["category"] if b else "",
                    "annotator_b_priority": b["priority"] if b else "",
                    "annotator_b_language": (b["language"] or "") if b else "",
                    "annotator_b_sentiment": (b["sentiment"] or "") if b else "",
                    "annotator_b_requires_human": str(bool(b["requires_human"])).lower() if b else "",
                    "annotator_b_timestamp": b["annotation_timestamp"] if b else "",
                    "annotator_id": final_actor,
                    "annotation_timestamp": final_ts,
                    "adjudication_status": s["annotation_status"],
                    "adjudication_notes": adj["reasoning"] if adj else "",
                })

            self.csv_path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix=".ann_sync_", suffix=".csv.tmp", dir=str(self.csv_path.parent))
            tmp = Path(tmp_name)
            try:
                with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
                    writer.writeheader()
                    for row in out_rows:
                        writer.writerow({col: row.get(col, "") for col in CSV_COLUMNS})
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp, self.csv_path)
            except Exception:
                if tmp.exists():
                    try:
                        tmp.unlink()
                    except OSError:
                        pass
                raise

    def onboard_reviewer(
        self,
        *,
        annotator_id: str,
        role: str,
        languages: Optional[List[str]] = None,
        consent_acknowledged: bool = True,
        consent_version: str = "v2.2.0",
        coi_declared: bool = False,
        no_ai_agreed: bool = False,
        eligibility_verified: bool = False,
        qualification_score: Optional[int] = None,
        qualification_safety_passed: Optional[bool] = None,
        token_ttl_hours: Optional[float] = None,
        expires_at: Optional[str] = None,
        enforce_qualification: bool = False,
    ) -> Dict[str, Any]:
        ok, msg = validate_annotator_provenance(annotator_id)
        if not ok:
            raise PermissionError(msg)
        if role not in VALID_ROLES:
            raise ValueError(f"Unsupported role '{role}'. Expected one of {sorted(VALID_ROLES)}.")
        if not consent_acknowledged:
            raise ValueError("Explicit consent acknowledgement is required to onboard an annotator.")
        if qualification_score is not None and not (0 <= int(qualification_score) <= 10):
            raise ValueError("qualification_score must be between 0 and 10.")
        if enforce_qualification and role in {"annotator_a", "annotator_b", "adjudicator"}:
            qual_errors: List[str] = []
            if not coi_declared:
                qual_errors.append("coi_declared=True is required")
            if not no_ai_agreed:
                qual_errors.append("no_ai_agreed=True is required")
            if not eligibility_verified:
                qual_errors.append("eligibility_verified=True is required")
            if qualification_score is None or int(qualification_score) < 8:
                qual_errors.append("qualification_score>=8 is required")
            if qualification_safety_passed is not True:
                qual_errors.append("qualification_safety_passed=True is required")
            if qual_errors:
                raise ValueError(
                    f"Reviewer '{annotator_id}' failed strict onboarding qualification gates: "
                    + "; ".join(qual_errors)
                )

        clean_langs = [str(x).strip().lower() for x in (languages or ["english"]) if str(x).strip()]
        if not clean_langs:
            raise ValueError("At least one language cohort qualification is required.")

        token = f"nxs_rev_{secrets.token_urlsafe(24)}"
        salt_hex, token_hash = _hash_token(token)
        now_dt = datetime.now(timezone.utc)
        now = now_dt.isoformat()
        exp_iso: Optional[str] = None
        if expires_at is not None:
            parsed_exp = datetime.fromisoformat(expires_at.replace("Z", "+00:00"))
            if parsed_exp.tzinfo is None:
                parsed_exp = parsed_exp.replace(tzinfo=timezone.utc)
            exp_iso = parsed_exp.isoformat()
        elif token_ttl_hours is not None:
            exp_iso = (now_dt + timedelta(hours=float(token_ttl_hours))).isoformat()

        qual_safety_int: Optional[int] = None if qualification_safety_passed is None else (1 if qualification_safety_passed else 0)
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT 1 FROM reviewers WHERE annotator_pseudonymous_id = ?",
                (annotator_id,),
            ).fetchone()
            if existing is not None:
                raise ValueError(f"Reviewer '{annotator_id}' is already onboarded.")
            conn.execute(
                """
                INSERT INTO reviewers (
                    annotator_pseudonymous_id, role, languages_json, token_salt, token_hash,
                    consent_acknowledged, consent_version, coi_declared, no_ai_agreed,
                    eligibility_verified, qualification_score, qualification_safety_passed,
                    created_at, status, expires_at
                ) VALUES (?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?, ?, ?, 'ACTIVE', ?)
                """,
                (
                    annotator_id,
                    role,
                    json.dumps(clean_langs),
                    salt_hex,
                    token_hash,
                    (consent_version or "v2.2.0").strip()[:32],
                    1 if coi_declared else 0,
                    1 if no_ai_agreed else 0,
                    1 if eligibility_verified else 0,
                    int(qualification_score) if qualification_score is not None else None,
                    qual_safety_int,
                    now,
                    exp_iso,
                ),
            )
            self._append_audit(
                conn,
                "study_admin",
                "ONBOARD_REVIEWER",
                None,
                {
                    "annotator_id": annotator_id,
                    "role": role,
                    "languages": clean_langs,
                    "consent_version": (consent_version or "v2.2.0").strip()[:32],
                    "coi_declared": bool(coi_declared),
                    "no_ai_agreed": bool(no_ai_agreed),
                    "eligibility_verified": bool(eligibility_verified),
                    "qualification_score": int(qualification_score) if qualification_score is not None else None,
                    "qualification_safety_passed": qualification_safety_passed,
                    "expires_at": exp_iso,
                },
            )
        return {
            "annotator_id": annotator_id,
            "role": role,
            "languages": clean_langs,
            "api_token": token,
            "consent_version": (consent_version or "v2.2.0").strip()[:32],
            "created_at": now,
            "expires_at": exp_iso,
            "status": "ACTIVE",
        }

    def revoke_reviewer_token(self, *, annotator_id: str, reason: str = "admin_revocation") -> Dict[str, Any]:
        """Revoke a reviewer's authentication token without deleting submitted annotations."""
        ok, msg = validate_annotator_provenance(annotator_id)
        if not ok:
            raise PermissionError(msg)
        clean_reason = (reason or "admin_revocation").strip()[:300]
        # Replace stored salt/hash with random non-returnable bytes so even the old token can never verify.
        dead_salt, dead_hash = _hash_token(secrets.token_urlsafe(32))
        with self._connect() as conn:
            rev = conn.execute(
                "SELECT annotator_pseudonymous_id, status FROM reviewers WHERE annotator_pseudonymous_id = ?",
                (annotator_id,),
            ).fetchone()
            if rev is None:
                raise KeyError(f"Unknown reviewer '{annotator_id}'.")
            new_status = rev["status"] if rev["status"] == "WITHDRAWN" else "REVOKED"
            conn.execute(
                "UPDATE reviewers SET status = ?, token_salt = ?, token_hash = ? WHERE annotator_pseudonymous_id = ?",
                (new_status, dead_salt, dead_hash, annotator_id),
            )
            self._append_audit(
                conn,
                "study_admin",
                "REVOKE_REVIEWER_TOKEN",
                None,
                {"annotator_id": annotator_id, "reason": clean_reason, "new_status": new_status},
            )
        return {"annotator_id": annotator_id, "status": new_status, "reason": clean_reason}

    def rotate_reviewer_token(self, *, annotator_id: str, token_ttl_hours: Optional[float] = 336.0) -> Dict[str, Any]:
        """Issue a fresh scoped token for an active reviewer, immediately invalidating the previous token."""
        ok, msg = validate_annotator_provenance(annotator_id)
        if not ok:
            raise PermissionError(msg)
        token = f"nxs_rev_{secrets.token_urlsafe(24)}"
        salt_hex, token_hash = _hash_token(token)
        now_dt = datetime.now(timezone.utc)
        exp_iso = (now_dt + timedelta(hours=float(token_ttl_hours))).isoformat() if token_ttl_hours is not None else None
        with self._connect() as conn:
            rev = conn.execute(
                "SELECT annotator_pseudonymous_id, status FROM reviewers WHERE annotator_pseudonymous_id = ?",
                (annotator_id,),
            ).fetchone()
            if rev is None:
                raise KeyError(f"Unknown reviewer '{annotator_id}'.")
            if rev["status"] == "WITHDRAWN":
                raise PermissionError(f"Cannot rotate token for withdrawn reviewer '{annotator_id}'.")
            conn.execute(
                "UPDATE reviewers SET status = 'ACTIVE', token_salt = ?, token_hash = ?, expires_at = ? WHERE annotator_pseudonymous_id = ?",
                (salt_hex, token_hash, exp_iso, annotator_id),
            )
            self._append_audit(
                conn,
                "study_admin",
                "ROTATE_REVIEWER_TOKEN",
                None,
                {"annotator_id": annotator_id, "expires_at": exp_iso},
            )
        return {"annotator_id": annotator_id, "api_token": token, "status": "ACTIVE", "expires_at": exp_iso}

    def authenticate_reviewer(self, token: str, allowed_roles: Optional[List[str]] = None) -> Dict[str, Any]:
        if not token or not token.strip():
            raise PermissionError("Missing reviewer authentication token.")
        tok = token.strip()
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM reviewers").fetchall()
        now_dt = datetime.now(timezone.utc)
        for r in rows:
            _, actual = _hash_token(tok, salt_hex=r["token_salt"])
            if hmac.compare_digest(actual, r["token_hash"]):
                rev_status = (r["status"] if "status" in r.keys() else "ACTIVE") or "ACTIVE"
                if rev_status != "ACTIVE":
                    raise PermissionError(f"Reviewer '{r['annotator_pseudonymous_id']}' is {rev_status} and cannot access the portal.")
                exp_raw = r["expires_at"] if "expires_at" in r.keys() else None
                if exp_raw:
                    exp_dt = datetime.fromisoformat(str(exp_raw).replace("Z", "+00:00"))
                    if exp_dt.tzinfo is None:
                        exp_dt = exp_dt.replace(tzinfo=timezone.utc)
                    if now_dt >= exp_dt:
                        raise PermissionError("Reviewer session token has expired.")
                if allowed_roles and r["role"] not in allowed_roles:
                    raise PermissionError(f"Role '{r['role']}' is not authorized for {allowed_roles}.")
                return {
                    "annotator_id": r["annotator_pseudonymous_id"],
                    "role": r["role"],
                    "languages": json.loads(r["languages_json"]),
                    "status": rev_status,
                }
        raise PermissionError("Invalid reviewer token.")

    def withdraw_reviewer(self, *, annotator_id: str, reason: str = "voluntary_withdrawal") -> Dict[str, Any]:
        """Withdraw a reviewer, revoke auth, release unsubmitted slots, and preserve submitted annotations immutably."""
        ok, msg = validate_annotator_provenance(annotator_id)
        if not ok:
            raise PermissionError(msg)
        clean_reason = (reason or "voluntary_withdrawal").strip()[:300]
        with self._connect() as conn:
            rev = conn.execute(
                "SELECT annotator_pseudonymous_id, status FROM reviewers WHERE annotator_pseudonymous_id = ?",
                (annotator_id,),
            ).fetchone()
            if rev is None:
                raise KeyError(f"Unknown reviewer '{annotator_id}'.")
            unsubmitted = conn.execute(
                "SELECT COUNT(*) AS c FROM assignments WHERE annotator_pseudonymous_id = ? AND status != 'SUBMITTED'",
                (annotator_id,),
            ).fetchone()["c"]
            submitted = conn.execute(
                "SELECT COUNT(*) AS c FROM independent_annotations WHERE annotator_pseudonymous_id = ?",
                (annotator_id,),
            ).fetchone()["c"]
            conn.execute(
                "UPDATE reviewers SET status = 'WITHDRAWN' WHERE annotator_pseudonymous_id = ?",
                (annotator_id,),
            )
            conn.execute(
                "DELETE FROM assignments WHERE annotator_pseudonymous_id = ? AND status != 'SUBMITTED'",
                (annotator_id,),
            )
            conn.execute(
                "DELETE FROM annotation_drafts WHERE annotator_pseudonymous_id = ?",
                (annotator_id,),
            )
            self._append_audit(
                conn,
                "study_admin",
                "WITHDRAW_REVIEWER",
                None,
                {
                    "annotator_id": annotator_id,
                    "reason": clean_reason,
                    "released_assignments": unsubmitted,
                    "preserved_submissions": submitted,
                },
            )
        return {
            "annotator_id": annotator_id,
            "status": "WITHDRAWN",
            "released_assignments": unsubmitted,
            "preserved_submissions": submitted,
        }

    def assign_sample(
        self,
        *,
        sample_id: str,
        annotator_id: str,
        slot: str,
        enforce_cohort_match: bool = False,
    ) -> Dict[str, Any]:
        ok, msg = validate_annotator_provenance(annotator_id)
        if not ok:
            raise PermissionError(msg)
        if slot not in {"annotator_a", "annotator_b"}:
            raise ValueError("slot must be 'annotator_a' or 'annotator_b'.")
        aid = f"asgn_{uuid.uuid4().hex[:12]}"
        now = _utc_now()
        with self._connect() as conn:
            sample = conn.execute("SELECT cohort FROM samples WHERE sample_id = ?", (sample_id,)).fetchone()
            if sample is None:
                raise KeyError(f"Unknown sample_id '{sample_id}'.")
            rev = conn.execute(
                "SELECT role, languages_json, COALESCE(status, 'ACTIVE') AS status FROM reviewers WHERE annotator_pseudonymous_id = ?",
                (annotator_id,),
            ).fetchone()
            if rev is not None:
                if rev["status"] != "ACTIVE":
                    raise PermissionError(f"Reviewer '{annotator_id}' is {rev['status']} and cannot be assigned samples.")
                if rev["role"] not in {"annotator_a", "annotator_b"}:
                    raise PermissionError(f"Role '{rev['role']}' cannot be assigned primary annotation slots.")
                if enforce_cohort_match:
                    langs = {str(x).strip().lower() for x in json.loads(rev["languages_json"] or "[]")}
                    cohort = str(sample["cohort"] or "").strip().lower()
                    if cohort and langs and cohort not in langs and "all" not in langs:
                        raise PermissionError(
                            f"Reviewer '{annotator_id}' languages {sorted(langs)} do not match sample cohort '{cohort}'."
                        )
            elif enforce_cohort_match:
                raise KeyError(f"Unknown reviewer '{annotator_id}'. Onboard before assigning samples.")
            try:
                conn.execute(
                    """
                    INSERT INTO assignments (assignment_id, sample_id, annotator_pseudonymous_id, slot, assigned_at, status)
                    VALUES (?, ?, ?, ?, ?, 'ASSIGNED')
                    """,
                    (aid, sample_id, annotator_id, slot, now),
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError(f"Assignment conflict for {sample_id} ({slot} / {annotator_id}): {exc}") from exc
            self._append_audit(conn, "study_admin", "ASSIGN_SAMPLE", sample_id, {"annotator_id": annotator_id, "slot": slot})
        return {"assignment_id": aid, "sample_id": sample_id, "annotator_id": annotator_id, "slot": slot, "assigned_at": now}

    def accept_assignment(self, *, sample_id: str, annotator_id: str) -> Dict[str, Any]:
        """Explicitly acknowledge acceptance of an assigned blind sample before drafting/submitting."""
        ok, msg = validate_annotator_provenance(annotator_id)
        if not ok:
            raise PermissionError(msg)
        with self._connect() as conn:
            asgn = conn.execute(
                "SELECT assignment_id, slot, status FROM assignments WHERE sample_id = ? AND annotator_pseudonymous_id = ?",
                (sample_id, annotator_id),
            ).fetchone()
            if asgn is None:
                raise KeyError(f"No assignment exists for sample '{sample_id}' and annotator '{annotator_id}'.")
            new_status = "ACCEPTED" if asgn["status"] == "ASSIGNED" else asgn["status"]
            if new_status != asgn["status"]:
                conn.execute(
                    "UPDATE assignments SET status = ? WHERE assignment_id = ?",
                    (new_status, asgn["assignment_id"]),
                )
            self._append_audit(
                conn,
                annotator_id,
                "ACCEPT_ASSIGNMENT",
                sample_id,
                {"assignment_id": asgn["assignment_id"], "slot": asgn["slot"], "status": new_status},
            )
        return {
            "assignment_id": asgn["assignment_id"],
            "sample_id": sample_id,
            "annotator_id": annotator_id,
            "slot": asgn["slot"],
            "status": new_status,
        }

    def assign_balanced_cohort(
        self,
        *,
        seed: int = 42,
        target_cohorts: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Assign unassigned blind slots across qualified annotators with randomized sample order and workload balance."""
        rng = random.Random(int(seed))
        cohorts_filter = {c.strip().lower() for c in target_cohorts} if target_cohorts else None

        with self._connect() as conn:
            revs = conn.execute(
                "SELECT annotator_pseudonymous_id, role, languages_json FROM reviewers WHERE COALESCE(status, 'ACTIVE') = 'ACTIVE'"
            ).fetchall()
            samples = conn.execute("SELECT sample_id, cohort FROM samples ORDER BY rowid ASC").fetchall()
            existing_asgn = conn.execute("SELECT sample_id, slot, annotator_pseudonymous_id FROM assignments").fetchall()
            existing_anns = conn.execute("SELECT sample_id, slot, annotator_pseudonymous_id FROM independent_annotations").fetchall()
            existing_counts_rows = conn.execute(
                "SELECT annotator_pseudonymous_id, COUNT(*) AS c FROM assignments GROUP BY annotator_pseudonymous_id"
            ).fetchall()

            load: Dict[str, int] = {r["annotator_pseudonymous_id"]: 0 for r in revs}
            for cr in existing_counts_rows:
                load[cr["annotator_pseudonymous_id"]] = int(cr["c"] or 0)

            qual_by_id: Dict[str, set[str]] = {}
            role_by_id: Dict[str, str] = {}
            for r in revs:
                rid = r["annotator_pseudonymous_id"]
                role_by_id[rid] = r["role"]
                qual_by_id[rid] = {str(x).strip().lower() for x in json.loads(r["languages_json"] or "[]")}

            occupied_slot: Dict[tuple[str, str], str] = {}
            for row in list(existing_asgn) + list(existing_anns):
                occupied_slot[(row["sample_id"], row["slot"])] = row["annotator_pseudonymous_id"]

            sample_list = [
                (s["sample_id"], str(s["cohort"] or "").strip().lower())
                for s in samples
                if not cohorts_filter or str(s["cohort"] or "").strip().lower() in cohorts_filter
            ]
            rng.shuffle(sample_list)

            assigned_slots = 0
            samples_touched: set[str] = set()
            unassignable_samples: List[str] = []
            now = _utc_now()

            for sid, cohort in sample_list:
                # Qualified annotators can serve either role if they hold annotator_a/annotator_b role and cohort qualification
                for slot in ("annotator_a", "annotator_b"):
                    if (sid, slot) in occupied_slot:
                        continue
                    other = "annotator_b" if slot == "annotator_a" else "annotator_a"
                    other_id = occupied_slot.get((sid, other))
                    candidates = [
                        rid
                        for rid, rrole in role_by_id.items()
                        if rrole in {"annotator_a", "annotator_b"}
                        and rid != other_id
                        and (cohort in qual_by_id.get(rid, set()) or "all" in qual_by_id.get(rid, set()))
                    ]
                    if not candidates:
                        unassignable_samples.append(f"{sid}:{slot}")
                        continue
                    # Prefer role matching slot on tie, lowest workload first
                    candidates.sort(key=lambda rid: (load.get(rid, 0), 0 if role_by_id.get(rid) == slot else 1, rid))
                    chosen = candidates[0]
                    aid = f"asgn_{uuid.uuid4().hex[:12]}"
                    disp_ord = rng.randint(1, 10_000_000)
                    conn.execute(
                        """
                        INSERT INTO assignments (assignment_id, sample_id, annotator_pseudonymous_id, slot, assigned_at, status, display_order)
                        VALUES (?, ?, ?, ?, ?, 'ASSIGNED', ?)
                        """,
                        (aid, sid, chosen, slot, now, disp_ord),
                    )
                    occupied_slot[(sid, slot)] = chosen
                    load[chosen] = load.get(chosen, 0) + 1
                    assigned_slots += 1
                    samples_touched.add(sid)

            self._append_audit(
                conn,
                "study_admin",
                "ASSIGN_BALANCED_COHORT",
                None,
                {"seed": seed, "assigned_slots": assigned_slots, "samples_touched": len(samples_touched)},
            )
        return {
            "seed": seed,
            "assigned_slots": assigned_slots,
            "samples_touched": len(samples_touched),
            "unassignable_slots": unassignable_samples,
            "workload_by_reviewer": load,
        }

    @staticmethod
    def _redact_blind_sample(row: sqlite3.Row, slot: str, draft: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Strictly strip ground truth, model predictions, and other annotator labels."""
        return {
            "sample_id": row["sample_id"],
            "split": row["split_identifier"],
            "cohort": row["cohort"],
            "anonymized_ticket": row["anonymized_ticket_text"],
            "adjudication_status": row["annotation_status"],
            "assigned_slot": slot,
            "draft": draft,
        }

    def get_assigned_queue(self, annotator_id: str) -> List[Dict[str, Any]]:
        ok, msg = validate_annotator_provenance(annotator_id)
        if not ok:
            raise PermissionError(msg)
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT s.*, a.slot, a.status AS assign_status, d.draft_json
                FROM assignments a
                JOIN samples s ON s.sample_id = a.sample_id
                LEFT JOIN annotation_drafts d
                    ON d.sample_id = a.sample_id AND d.annotator_pseudonymous_id = a.annotator_pseudonymous_id
                WHERE a.annotator_pseudonymous_id = ? AND a.status != 'SUBMITTED'
                ORDER BY a.display_order ASC, a.assigned_at ASC
                """,
                (annotator_id,),
            ).fetchall()
        return [
            self._redact_blind_sample(r, r["slot"], json.loads(r["draft_json"]) if r["draft_json"] else None)
            for r in rows
        ]

    def get_next_blind_sample(self, annotator_id: str, slot: str = "auto") -> Optional[Dict[str, Any]]:
        ok, msg = validate_annotator_provenance(annotator_id)
        if not ok:
            raise PermissionError(msg)
        if slot not in {"auto", "annotator_a", "annotator_b"}:
            raise ValueError(f"Unsupported slot '{slot}'.")

        # Prefer explicitly assigned pending item first
        assigned = self.get_assigned_queue(annotator_id)
        for item in assigned:
            if slot == "auto" or item["assigned_slot"] == slot:
                return item

        with self._connect() as conn:
            rev = conn.execute(
                "SELECT languages_json, COALESCE(status, 'ACTIVE') AS status FROM reviewers WHERE annotator_pseudonymous_id = ?",
                (annotator_id,),
            ).fetchone()
            qualified_langs: Optional[set[str]] = None
            if rev is not None:
                if rev["status"] != "ACTIVE":
                    raise PermissionError(f"Reviewer '{annotator_id}' is {rev['status']} and cannot access blind samples.")
                qualified_langs = {str(x).strip().lower() for x in json.loads(rev["languages_json"] or "[]")}
            samples = conn.execute("SELECT * FROM samples ORDER BY rowid ASC").fetchall()
            ann_rows = conn.execute("SELECT sample_id, slot, annotator_pseudonymous_id FROM independent_annotations").fetchall()
            asgn_rows = conn.execute("SELECT sample_id, slot, annotator_pseudonymous_id FROM assignments").fetchall()
            draft_rows = conn.execute(
                "SELECT sample_id, draft_json FROM annotation_drafts WHERE annotator_pseudonymous_id = ?",
                (annotator_id,),
            ).fetchall()

        taken_by_slot: Dict[tuple[str, str], str] = {}
        for r in ann_rows:
            taken_by_slot[(r["sample_id"], r["slot"])] = r["annotator_pseudonymous_id"]
        for r in asgn_rows:
            taken_by_slot.setdefault((r["sample_id"], r["slot"]), r["annotator_pseudonymous_id"])
        drafts = {r["sample_id"]: json.loads(r["draft_json"]) for r in draft_rows}

        cand_slots = ("annotator_a", "annotator_b") if slot == "auto" else (slot,)
        for s in samples:
            sid = s["sample_id"]
            cohort = str(s["cohort"] or "").strip().lower()
            if qualified_langs is not None and "all" not in qualified_langs and cohort not in qualified_langs:
                continue
            for sl in cand_slots:
                other = "annotator_b" if sl == "annotator_a" else "annotator_a"
                other_id = taken_by_slot.get((sid, other))
                cur_id = taken_by_slot.get((sid, sl))
                if not cur_id and other_id != annotator_id:
                    return self._redact_blind_sample(s, sl, drafts.get(sid))
        return None

    def save_draft(
        self,
        *,
        sample_id: str,
        annotator_id: str,
        slot: str,
        draft_payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        ok, msg = validate_annotator_provenance(annotator_id)
        if not ok:
            raise PermissionError(msg)
        if slot not in {"annotator_a", "annotator_b"}:
            raise ValueError("slot must be 'annotator_a' or 'annotator_b'.")
        now = _utc_now()
        with self._connect() as conn:
            if conn.execute("SELECT 1 FROM samples WHERE sample_id = ?", (sample_id,)).fetchone() is None:
                raise KeyError(f"Unknown sample_id '{sample_id}'.")
            rev = conn.execute(
                "SELECT COALESCE(status, 'ACTIVE') AS status FROM reviewers WHERE annotator_pseudonymous_id = ?",
                (annotator_id,),
            ).fetchone()
            if rev is not None and rev["status"] != "ACTIVE":
                raise PermissionError(f"Reviewer '{annotator_id}' is {rev['status']} and cannot save drafts.")
            asgn = conn.execute(
                "SELECT annotator_pseudonymous_id FROM assignments WHERE sample_id = ? AND slot = ?",
                (sample_id, slot),
            ).fetchone()
            if asgn is not None and asgn["annotator_pseudonymous_id"] != annotator_id:
                raise PermissionError(
                    f"Sample '{sample_id}' slot '{slot}' is assigned to '{asgn['annotator_pseudonymous_id']}', not '{annotator_id}'."
                )
            existing_ann = conn.execute(
                "SELECT 1 FROM independent_annotations WHERE sample_id = ? AND (slot = ? OR annotator_pseudonymous_id = ?)",
                (sample_id, slot, annotator_id),
            ).fetchone()
            if existing_ann is not None:
                raise ValueError(f"Sample '{sample_id}' already has an immutable submission for '{slot}' or '{annotator_id}'.")
            conn.execute(
                """
                INSERT INTO annotation_drafts (sample_id, annotator_pseudonymous_id, slot, draft_json, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(sample_id, annotator_pseudonymous_id)
                DO UPDATE SET slot = excluded.slot, draft_json = excluded.draft_json, updated_at = excluded.updated_at
                """,
                (sample_id, annotator_id, slot, json.dumps(draft_payload), now),
            )
            conn.execute(
                "UPDATE assignments SET status = 'DRAFT' WHERE sample_id = ? AND annotator_pseudonymous_id = ?",
                (sample_id, annotator_id),
            )
            self._append_audit(conn, annotator_id, "SAVE_DRAFT", sample_id, {"slot": slot})
        return {"sample_id": sample_id, "annotator_id": annotator_id, "slot": slot, "updated_at": now}

    def get_draft(self, *, sample_id: str, annotator_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT draft_json, updated_at FROM annotation_drafts WHERE sample_id = ? AND annotator_pseudonymous_id = ?",
                (sample_id, annotator_id),
            ).fetchone()
        if row is None:
            return None
        return {"sample_id": sample_id, "draft": json.loads(row["draft_json"]), "updated_at": row["updated_at"]}

    def submit_blind_annotation(
        self,
        *,
        sample_id: str,
        annotator_id: str,
        slot: str,
        category: str,
        priority: str,
        language: Optional[str],
        sentiment: Optional[str],
        requires_human: Optional[bool],
        notes: str = "",
        submitted_at: Optional[str] = None,
        require_all_five: bool = False,
        server_generated_timestamp_only: bool = False,
    ) -> Dict[str, Any]:
        ok, msg = validate_annotator_provenance(annotator_id)
        if not ok:
            raise PermissionError(msg)
        if slot not in {"annotator_a", "annotator_b"}:
            raise ValueError("slot must be 'annotator_a' or 'annotator_b'.")
        if category not in CATEGORIES:
            raise ValueError(f"Invalid category '{category}'.")
        if priority not in PRIORITIES:
            raise ValueError(f"Invalid priority '{priority}'.")
        if require_all_five and (not language or not str(language).strip()):
            raise ValueError("language is required for submission.")
        if language is not None and language not in VALID_EVAL_LANGUAGES:
            raise ValueError(f"Invalid language '{language}'.")
        if require_all_five and (not sentiment or not str(sentiment).strip()):
            raise ValueError("sentiment is required for submission.")
        if sentiment is not None and sentiment not in SENTIMENTS:
            raise ValueError(f"Invalid sentiment '{sentiment}'.")
        if requires_human is None:
            raise ValueError("requires_human must be a boolean.")
        if server_generated_timestamp_only and submitted_at is not None:
            raise ValueError("Client-supplied timestamps are not permitted; timestamps are server-generated UTC.")

        now_dt = datetime.now(timezone.utc)
        if submitted_at is not None:
            try:
                parsed_ts = datetime.fromisoformat(submitted_at.replace("Z", "+00:00"))
            except ValueError as exc:
                raise ValueError(f"Invalid ISO-8601 annotation timestamp '{submitted_at}'.") from exc
            if parsed_ts.tzinfo is None:
                parsed_ts = parsed_ts.replace(tzinfo=timezone.utc)
            if parsed_ts.year < 2024 or parsed_ts > (now_dt + timedelta(minutes=5)):
                raise ValueError(f"Timestamp '{submitted_at}' is outside valid collection bounds.")
            now = parsed_ts.isoformat()
        else:
            now = now_dt.isoformat()
        ann_id = f"ann_{uuid.uuid4().hex[:12]}"
        clean_notes = PrivacyRedactor.redact_sensitive_data((notes or "").strip()[:500])[0]
        other_slot = "annotator_b" if slot == "annotator_a" else "annotator_a"

        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            sample = conn.execute("SELECT 1 FROM samples WHERE sample_id = ?", (sample_id,)).fetchone()
            if sample is None:
                raise KeyError(f"Unknown sample_id '{sample_id}'.")

            rev = conn.execute(
                "SELECT role, COALESCE(status, 'ACTIVE') AS status FROM reviewers WHERE annotator_pseudonymous_id = ?",
                (annotator_id,),
            ).fetchone()
            if rev is not None and rev["status"] != "ACTIVE":
                raise PermissionError(f"Reviewer '{annotator_id}' is {rev['status']} and cannot submit annotations.")

            # Enforce explicit assignment if assignments exist for this (sample_id, slot)
            asgn = conn.execute(
                "SELECT annotator_pseudonymous_id FROM assignments WHERE sample_id = ? AND slot = ?",
                (sample_id, slot),
            ).fetchone()
            if asgn is not None and asgn["annotator_pseudonymous_id"] != annotator_id:
                raise PermissionError(
                    f"Sample '{sample_id}' slot '{slot}' is assigned to '{asgn['annotator_pseudonymous_id']}', not '{annotator_id}'."
                )

            other_ann = conn.execute(
                "SELECT * FROM independent_annotations WHERE sample_id = ? AND slot = ?",
                (sample_id, other_slot),
            ).fetchone()
            if other_ann is not None and other_ann["annotator_pseudonymous_id"] == annotator_id:
                raise PermissionError("Same annotator cannot submit both Annotator A and Annotator B labels.")

            try:
                conn.execute(
                    """
                    INSERT INTO independent_annotations (
                        annotation_id, sample_id, annotator_pseudonymous_id, slot,
                        label_schema_version, category, priority, language, sentiment,
                        requires_human, annotator_notes, annotation_timestamp, completion_status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'SUBMITTED')
                    """,
                    (
                        ann_id,
                        sample_id,
                        annotator_id,
                        slot,
                        LABEL_SCHEMA_VERSION,
                        category,
                        priority,
                        language,
                        sentiment,
                        1 if requires_human else 0,
                        clean_notes,
                        now,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError(f"{sample_id} already has an immutable submission for {slot} or {annotator_id}.") from exc

            # Clear draft and mark assignment submitted
            conn.execute(
                "DELETE FROM annotation_drafts WHERE sample_id = ? AND annotator_pseudonymous_id = ?",
                (sample_id, annotator_id),
            )
            conn.execute(
                "UPDATE assignments SET status = 'SUBMITTED' WHERE sample_id = ? AND annotator_pseudonymous_id = ?",
                (sample_id, annotator_id),
            )

            # Determine consensus or disagreement without mutating independent_annotations
            if other_ann is None:
                new_status = "AWAITING_SECOND_ANNOTATOR"
            else:
                disagrees = any([
                    other_ann["category"] != category,
                    other_ann["priority"] != priority,
                    (other_ann["language"] or "") != (language or ""),
                    (other_ann["sentiment"] or "") != (sentiment or ""),
                    bool(other_ann["requires_human"]) != bool(requires_human),
                ])
                if disagrees:
                    new_status = "PENDING_ADJUDICATION"
                else:
                    new_status = "AGREED"
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO reference_labels (
                            sample_id, source_type, final_category, final_priority, final_language,
                            final_sentiment, final_requires_human, reference_timestamp, label_schema_version
                        ) VALUES (?, 'CONSENSUS_AGREED', ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            sample_id,
                            category,
                            priority,
                            language,
                            sentiment,
                            1 if requires_human else 0,
                            now,
                            LABEL_SCHEMA_VERSION,
                        ),
                    )
            conn.execute("UPDATE samples SET annotation_status = ? WHERE sample_id = ?", (new_status, sample_id))
            self._append_audit(
                conn,
                annotator_id,
                "SUBMIT_BLIND_ANNOTATION",
                sample_id,
                {"annotation_id": ann_id, "slot": slot, "new_status": new_status},
            )

        self._sync_csv_from_db()
        return {
            "annotation_id": ann_id,
            "sample_id": sample_id,
            "slot": slot,
            "adjudication_status": new_status,
            "timestamp": now,
        }

    def flag_annotation(
        self,
        *,
        annotation_id: str,
        admin_id: str,
        reason: str,
    ) -> Dict[str, Any]:
        if not reason or len(reason.strip()) < 5:
            raise ValueError("A flag reason (>= 5 characters) is required.")
        with self._connect() as conn:
            row = conn.execute(
                "SELECT sample_id FROM independent_annotations WHERE annotation_id = ?",
                (annotation_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown annotation_id '{annotation_id}'.")
            conn.execute(
                """
                UPDATE independent_annotations
                SET flagged_questionable = 1, flag_reason = ?, completion_status = 'FLAGGED'
                WHERE annotation_id = ?
                """,
                (reason.strip()[:500], annotation_id),
            )
            self._append_audit(
                conn,
                admin_id,
                "FLAG_QUESTIONABLE_ANNOTATION",
                row["sample_id"],
                {"annotation_id": annotation_id, "reason": reason.strip()[:500]},
            )
        return {"annotation_id": annotation_id, "sample_id": row["sample_id"], "flagged_questionable": True}

    def get_adjudication_queue(self, adjudicator_id: str) -> List[Dict[str, Any]]:
        ok, msg = validate_annotator_provenance(adjudicator_id)
        if not ok:
            raise PermissionError(msg)
        with self._connect() as conn:
            samples = conn.execute(
                "SELECT * FROM samples WHERE annotation_status = 'PENDING_ADJUDICATION' ORDER BY rowid ASC"
            ).fetchall()
            queue: List[Dict[str, Any]] = []
            for s in samples:
                sid = s["sample_id"]
                anns = conn.execute(
                    "SELECT * FROM independent_annotations WHERE sample_id = ?",
                    (sid,),
                ).fetchall()
                by_slot = {a["slot"]: a for a in anns}
                a = by_slot.get("annotator_a")
                b = by_slot.get("annotator_b")
                if a is None or b is None:
                    continue
                if adjudicator_id in {a["annotator_pseudonymous_id"], b["annotator_pseudonymous_id"]}:
                    continue
                queue.append({
                    "sample_id": sid,
                    "cohort": s["cohort"],
                    "anonymized_ticket": s["anonymized_ticket_text"],
                    "annotator_a": {
                        "category": a["category"],
                        "priority": a["priority"],
                        "language": a["language"],
                        "sentiment": a["sentiment"],
                        "requires_human": bool(a["requires_human"]),
                        "notes": a["annotator_notes"],
                    },
                    "annotator_b": {
                        "category": b["category"],
                        "priority": b["priority"],
                        "language": b["language"],
                        "sentiment": b["sentiment"],
                        "requires_human": bool(b["requires_human"]),
                        "notes": b["annotator_notes"],
                    },
                })
        return queue

    def submit_adjudication(
        self,
        *,
        sample_id: str,
        adjudicator_id: str,
        category: str,
        priority: str,
        language: Optional[str],
        sentiment: Optional[str],
        requires_human: bool,
        notes: str = "",
        require_all_five: bool = False,
        require_reasoning: bool = False,
    ) -> Dict[str, Any]:
        ok, msg = validate_annotator_provenance(adjudicator_id)
        if not ok:
            raise PermissionError(msg)
        if category not in CATEGORIES:
            raise ValueError(f"Invalid category '{category}'.")
        if priority not in PRIORITIES:
            raise ValueError(f"Invalid priority '{priority}'.")
        if require_all_five and (not language or not str(language).strip()):
            raise ValueError("language is required for adjudication.")
        if language is not None and language not in VALID_EVAL_LANGUAGES:
            raise ValueError(f"Invalid language '{language}'.")
        if require_all_five and (not sentiment or not str(sentiment).strip()):
            raise ValueError("sentiment is required for adjudication.")
        if sentiment is not None and sentiment not in SENTIMENTS:
            raise ValueError(f"Invalid sentiment '{sentiment}'.")
        if require_reasoning and len((notes or "").strip()) < 10:
            raise ValueError("Adjudication reasoning (>= 10 characters) is required.")

        now = _utc_now()
        adj_id = f"adj_{uuid.uuid4().hex[:12]}"
        reasoning = (notes or "Adjudicated per rubric").strip()[:1000]

        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            sample = conn.execute("SELECT annotation_status FROM samples WHERE sample_id = ?", (sample_id,)).fetchone()
            if sample is None:
                raise KeyError(f"Unknown sample_id '{sample_id}'.")
            if sample["annotation_status"] != "PENDING_ADJUDICATION":
                raise ValueError(f"Sample '{sample_id}' is not in PENDING_ADJUDICATION status.")
            anns = conn.execute(
                "SELECT annotator_pseudonymous_id FROM independent_annotations WHERE sample_id = ?",
                (sample_id,),
            ).fetchall()
            if adjudicator_id in {r["annotator_pseudonymous_id"] for r in anns}:
                raise PermissionError("Adjudicator must be independent from both Annotator A and Annotator B.")
            rev = conn.execute(
                "SELECT role, COALESCE(status, 'ACTIVE') AS status FROM reviewers WHERE annotator_pseudonymous_id = ?",
                (adjudicator_id,),
            ).fetchone()
            if rev is not None:
                if rev["status"] != "ACTIVE":
                    raise PermissionError(f"Adjudicator '{adjudicator_id}' is {rev['status']} and cannot submit adjudications.")
                if rev["role"] != "adjudicator":
                    raise PermissionError(f"Reviewer '{adjudicator_id}' has role '{rev['role']}', not 'adjudicator'.")

            safe_reasoning = PrivacyRedactor.redact_sensitive_data((reasoning or "").strip()[:1000])[0]
            conn.execute(
                """
                INSERT INTO adjudications (
                    adjudication_id, sample_id, adjudicator_pseudonymous_id,
                    final_category, final_priority, final_language, final_sentiment,
                    final_requires_human, reasoning, adjudication_timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (adj_id, sample_id, adjudicator_id, category, priority, language, sentiment, 1 if requires_human else 0, safe_reasoning, now),
            )
            conn.execute(
                """
                INSERT OR REPLACE INTO reference_labels (
                    sample_id, source_type, final_category, final_priority, final_language,
                    final_sentiment, final_requires_human, reference_timestamp, label_schema_version
                ) VALUES (?, 'ADJUDICATED', ?, ?, ?, ?, ?, ?, ?)
                """,
                (sample_id, category, priority, language, sentiment, 1 if requires_human else 0, now, LABEL_SCHEMA_VERSION),
            )
            conn.execute("UPDATE samples SET annotation_status = 'ADJUDICATED' WHERE sample_id = ?", (sample_id,))
            self._append_audit(
                conn,
                adjudicator_id,
                "SUBMIT_ADJUDICATION",
                sample_id,
                {"adjudication_id": adj_id, "final_category": category, "final_priority": priority},
            )

        self._sync_csv_from_db()
        return {
            "adjudication_id": adj_id,
            "sample_id": sample_id,
            "adjudicator_id": adjudicator_id,
            "adjudication_status": "ADJUDICATED",
            "timestamp": now,
        }

    def export_records(
        self,
        *,
        fmt: str = "json",
        include_model_predictions: bool = False,
    ) -> str:
        """Export structured human evaluation dataset deterministically in csv, json, or jsonl."""
        if fmt not in {"csv", "json", "jsonl"}:
            raise ValueError(f"Unsupported export format '{fmt}'.")

        self._sync_csv_from_db()
        with self._connect() as conn:
            samples = conn.execute("SELECT * FROM samples ORDER BY rowid ASC").fetchall()
            anns = conn.execute("SELECT * FROM independent_annotations ORDER BY slot ASC").fetchall()
            adjs = conn.execute("SELECT * FROM adjudications").fetchall()
            refs = conn.execute("SELECT * FROM reference_labels").fetchall()
            assigns = conn.execute("SELECT sample_id, slot, status FROM assignments ORDER BY slot ASC").fetchall()

        assign_by_s: Dict[str, Dict[str, str]] = {}
        for asgn in assigns:
            assign_by_s.setdefault(asgn["sample_id"], {})[asgn["slot"]] = asgn["status"]

        anns_by_s: Dict[str, List[Dict[str, Any]]] = {}
        ann_by_slot: Dict[tuple[str, str], sqlite3.Row] = {}
        for a in anns:
            ann_by_slot[(a["sample_id"], a["slot"])] = a
            anns_by_s.setdefault(a["sample_id"], []).append({
                "annotation_id": a["annotation_id"],
                "slot": a["slot"],
                "annotator_pseudonymous_id": a["annotator_pseudonymous_id"],
                "label_schema_version": a["label_schema_version"],
                "category": a["category"],
                "priority": a["priority"],
                "language": a["language"],
                "sentiment": a["sentiment"],
                "requires_human": bool(a["requires_human"]),
                "annotator_notes": a["annotator_notes"],
                "annotation_timestamp": a["annotation_timestamp"],
                "completion_status": a["completion_status"],
                "flagged_questionable": bool(a["flagged_questionable"]),
            })
        adj_by_s = {r["sample_id"]: dict(r) for r in adjs}
        ref_by_s = {r["sample_id"]: dict(r) for r in refs}

        if fmt == "csv":
            rows = load_annotation_csv(self.csv_path)
            base_cols = (
                list(CSV_COLUMNS)
                if include_model_predictions
                else [c for c in CSV_COLUMNS if not c.startswith("nexus_slm_pred_") and c != "nexus_slm_confidence"]
            )
            extra_cols = [
                "dataset_version",
                "label_schema_version",
                "assignment_status",
                "annotator_a_annotation_id",
                "annotator_b_annotation_id",
                "adjudication_id",
            ]
            out_cols = base_cols + [c for c in extra_cols if c not in base_cols]
            import io

            buf = io.StringIO()
            w = csv.DictWriter(buf, fieldnames=out_cols)
            w.writeheader()
            sample_meta = {s["sample_id"]: s for s in samples}
            for r in rows:
                sid = r["sample_id"]
                sm = sample_meta.get(sid)
                aa = ann_by_slot.get((sid, "annotator_a"))
                ab = ann_by_slot.get((sid, "annotator_b"))
                adj_row = adj_by_s.get(sid)
                asgn_dict = assign_by_s.get(sid)
                asgn_state = (
                    ",".join(f"{k}:{v}" for k, v in sorted(asgn_dict.items()))
                    if asgn_dict
                    else "UNASSIGNED"
                )
                enriched = dict(r)
                enriched["dataset_version"] = sm["dataset_version"] if sm else "dataset_v5"
                enriched["label_schema_version"] = LABEL_SCHEMA_VERSION
                enriched["assignment_status"] = asgn_state
                enriched["annotator_a_annotation_id"] = aa["annotation_id"] if aa else ""
                enriched["annotator_b_annotation_id"] = ab["annotation_id"] if ab else ""
                enriched["adjudication_id"] = adj_row["adjudication_id"] if adj_row else ""
                w.writerow({c: enriched.get(c, "") for c in out_cols})
            return buf.getvalue()

        records: List[Dict[str, Any]] = []
        for s in samples:
            sid = s["sample_id"]
            rec: Dict[str, Any] = {
                "sample_id": sid,
                "anonymized_ticket_text": s["anonymized_ticket_text"],
                "dataset_version": s["dataset_version"],
                "label_schema_version": LABEL_SCHEMA_VERSION,
                "split_identifier": s["split_identifier"],
                "cohort": s["cohort"],
                "sampling_metadata": json.loads(s["sampling_metadata_json"]),
                "assignment_status": assign_by_s.get(sid, {}),
                "annotation_status": s["annotation_status"],
                "independent_annotations": anns_by_s.get(sid, []),
                "adjudication": adj_by_s.get(sid),
                "final_reference_label": ref_by_s.get(sid),
            }
            if include_model_predictions:
                rec["model_version"] = s["model_version"]
                rec["nexus_slm_prediction"] = json.loads(s["hidden_prediction_json"])
            records.append(rec)

        if fmt == "jsonl":
            return "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + ("\n" if records else "")
        return json.dumps({"schema_version": LABEL_SCHEMA_VERSION, "count": len(records), "records": records}, indent=2, ensure_ascii=False) + "\n"

    def export_verified_bundle(
        self,
        *,
        fmt: str = "json",
        include_model_predictions: bool = False,
    ) -> Dict[str, Any]:
        """Return deterministic export content paired with SHA-256 checksum and audit-chain integrity metadata."""
        content = self.export_records(fmt=fmt, include_model_predictions=include_model_predictions)
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
        chain = self.verify_audit_chain()
        with self._connect() as conn:
            sample_cnt = int(conn.execute("SELECT COUNT(*) AS c FROM samples").fetchone()["c"] or 0)
            indiv_cnt = int(conn.execute("SELECT COUNT(*) AS c FROM independent_annotations").fetchone()["c"] or 0)
            adj_cnt = int(conn.execute("SELECT COUNT(*) AS c FROM adjudications").fetchone()["c"] or 0)
            flagged_cnt = int(
                conn.execute("SELECT COUNT(*) AS c FROM independent_annotations WHERE flagged_questionable = 1").fetchone()["c"] or 0
            )
            bad_actors = []
            for r in conn.execute("SELECT DISTINCT annotator_pseudonymous_id FROM independent_annotations").fetchall():
                ok_id, reason = validate_annotator_provenance(r["annotator_pseudonymous_id"])
                if not ok_id:
                    bad_actors.append(reason)
        return {
            "schema_version": LABEL_SCHEMA_VERSION,
            "generated_at_utc": _utc_now(),
            "format": fmt,
            "include_model_predictions": bool(include_model_predictions),
            "content_sha256": digest,
            "content_bytes": len(content.encode("utf-8")),
            "sample_count": sample_cnt,
            "individual_submission_count": indiv_cnt,
            "adjudication_count": adj_cnt,
            "flagged_record_count": flagged_cnt,
            "synthetic_provenance_errors": bad_actors,
            "audit_chain": chain,
            "integrity_verified": bool(chain.get("valid")) and len(bad_actors) == 0,
            "content": content,
        }

    def get_reviewer_self_progress(self, annotator_id: str) -> Dict[str, Any]:
        """Return strictly the caller's own workload counters without exposing peer progress."""
        ok, msg = validate_annotator_provenance(annotator_id)
        if not ok:
            raise PermissionError(msg)
        with self._connect() as conn:
            rev = conn.execute(
                "SELECT annotator_pseudonymous_id, role, languages_json, COALESCE(status, 'ACTIVE') AS status, expires_at FROM reviewers WHERE annotator_pseudonymous_id = ?",
                (annotator_id,),
            ).fetchone()
            assigned = conn.execute(
                "SELECT COUNT(*) AS c FROM assignments WHERE annotator_pseudonymous_id = ?",
                (annotator_id,),
            ).fetchone()["c"]
            accepted = conn.execute(
                "SELECT COUNT(*) AS c FROM assignments WHERE annotator_pseudonymous_id = ? AND status IN ('ACCEPTED', 'DRAFT', 'SUBMITTED')",
                (annotator_id,),
            ).fetchone()["c"]
            drafts = conn.execute(
                "SELECT COUNT(*) AS c FROM annotation_drafts WHERE annotator_pseudonymous_id = ?",
                (annotator_id,),
            ).fetchone()["c"]
            submitted = conn.execute(
                "SELECT COUNT(*) AS c FROM independent_annotations WHERE annotator_pseudonymous_id = ?",
                (annotator_id,),
            ).fetchone()["c"]
            outstanding = conn.execute(
                "SELECT COUNT(*) AS c FROM assignments WHERE annotator_pseudonymous_id = ? AND status != 'SUBMITTED'",
                (annotator_id,),
            ).fetchone()["c"]
            adjudicated = conn.execute(
                "SELECT COUNT(*) AS c FROM adjudications WHERE adjudicator_pseudonymous_id = ?",
                (annotator_id,),
            ).fetchone()["c"]
        return {
            "annotator_id": annotator_id,
            "role": rev["role"] if rev else None,
            "languages": json.loads(rev["languages_json"]) if rev else [],
            "status": rev["status"] if rev else "UNKNOWN",
            "expires_at": rev["expires_at"] if rev else None,
            "assigned_count": int(assigned),
            "accepted_count": int(accepted),
            "drafts_started": int(drafts),
            "submitted_count": int(submitted),
            "outstanding_count": int(outstanding),
            "adjudications_submitted": int(adjudicated),
        }

    def get_progress_summary(self, *, sync_csv: bool = False) -> Dict[str, Any]:
        if sync_csv:
            self._sync_csv_from_db()
        summary = evaluate_human_annotation_csv(self.csv_path, db_path=self.db_path)
        with self._connect() as conn:
            asgn_total = conn.execute("SELECT COUNT(*) AS c FROM assignments").fetchone()["c"]
            samples_asgn = conn.execute("SELECT COUNT(DISTINCT sample_id) AS c FROM assignments").fetchone()["c"]
            asgn_accepted = conn.execute(
                "SELECT COUNT(*) AS c FROM assignments WHERE status IN ('ACCEPTED', 'DRAFT', 'SUBMITTED')"
            ).fetchone()["c"]
            asgn_outstanding = conn.execute(
                "SELECT COUNT(*) AS c FROM assignments WHERE status != 'SUBMITTED'"
            ).fetchone()["c"]
            drafts_cnt = conn.execute("SELECT COUNT(*) AS c FROM annotation_drafts").fetchone()["c"]
            first_anns = conn.execute(
                "SELECT COUNT(DISTINCT sample_id) AS c FROM independent_annotations"
            ).fetchone()["c"]
            total_individual = conn.execute("SELECT COUNT(*) AS c FROM independent_annotations").fetchone()["c"]
            adj_completed = conn.execute("SELECT COUNT(*) AS c FROM adjudications").fetchone()["c"]
            flagged = conn.execute(
                "SELECT COUNT(*) AS c FROM independent_annotations WHERE flagged_questionable = 1"
            ).fetchone()["c"]
            rejected = conn.execute(
                "SELECT COUNT(*) AS c FROM samples WHERE annotation_status = 'REJECTED'"
            ).fetchone()["c"]
            rev_rows = conn.execute(
                "SELECT role, COALESCE(status, 'ACTIVE') AS status FROM reviewers"
            ).fetchall()
        onboarded_total = len(rev_rows)
        active_primary = sum(1 for r in rev_rows if r["status"] == "ACTIVE" and r["role"] in {"annotator_a", "annotator_b"})
        active_adj = sum(1 for r in rev_rows if r["status"] == "ACTIVE" and r["role"] == "adjudicator")
        withdrawn_cnt = sum(1 for r in rev_rows if r["status"] == "WITHDRAWN")
        revoked_cnt = sum(1 for r in rev_rows if r["status"] == "REVOKED")

        summary["assignments_created"] = asgn_total
        summary["samples_assigned"] = samples_asgn
        summary["assignments_accepted"] = asgn_accepted
        summary["outstanding_assignments_count"] = asgn_outstanding
        summary["drafts_started_count"] = drafts_cnt
        summary["first_annotations_completed"] = first_anns
        summary["total_individual_submissions"] = total_individual
        summary["adjudications_completed"] = adj_completed
        summary["flagged_questionable_count"] = flagged
        summary["rejected_count"] = rejected
        summary["onboarded_reviewers_total"] = onboarded_total
        summary["active_primary_reviewers"] = active_primary
        summary["active_adjudicators"] = active_adj
        summary["withdrawn_reviewers_count"] = withdrawn_cnt
        summary["revoked_reviewers_count"] = revoked_cnt
        summary["audit_chain"] = self.verify_audit_chain()
        summary["storage_backend"] = "sqlite_canonical+csv_sync"
        return summary

    def list_reviewers(self) -> List[Dict[str, Any]]:
        """List non-secret reviewer metadata and workload counts."""
        with self._connect() as conn:
            revs = conn.execute(
                """
                SELECT
                    annotator_pseudonymous_id, role, languages_json, consent_acknowledged,
                    COALESCE(consent_version, 'v2.2.0') AS consent_version,
                    COALESCE(coi_declared, 0) AS coi_declared,
                    COALESCE(no_ai_agreed, 0) AS no_ai_agreed,
                    COALESCE(eligibility_verified, 0) AS eligibility_verified,
                    qualification_score,
                    qualification_safety_passed,
                    created_at, COALESCE(status, 'ACTIVE') AS status, expires_at
                FROM reviewers ORDER BY created_at ASC
                """
            ).fetchall()
            asgn_counts = dict(
                conn.execute(
                    "SELECT annotator_pseudonymous_id, COUNT(*) AS c FROM assignments GROUP BY annotator_pseudonymous_id"
                ).fetchall()
            )
            acc_counts = dict(
                conn.execute(
                    "SELECT annotator_pseudonymous_id, COUNT(*) AS c FROM assignments WHERE status IN ('ACCEPTED', 'DRAFT', 'SUBMITTED') GROUP BY annotator_pseudonymous_id"
                ).fetchall()
            )
            out_counts = dict(
                conn.execute(
                    "SELECT annotator_pseudonymous_id, COUNT(*) AS c FROM assignments WHERE status != 'SUBMITTED' GROUP BY annotator_pseudonymous_id"
                ).fetchall()
            )
            draft_counts = dict(
                conn.execute(
                    "SELECT annotator_pseudonymous_id, COUNT(*) AS c FROM annotation_drafts GROUP BY annotator_pseudonymous_id"
                ).fetchall()
            )
            sub_counts = dict(
                conn.execute(
                    "SELECT annotator_pseudonymous_id, COUNT(*) AS c FROM independent_annotations GROUP BY annotator_pseudonymous_id"
                ).fetchall()
            )
        return [
            {
                "annotator_id": r["annotator_pseudonymous_id"],
                "role": r["role"],
                "languages": json.loads(r["languages_json"]),
                "consent_acknowledged": bool(r["consent_acknowledged"]),
                "consent_version": r["consent_version"],
                "coi_declared": bool(r["coi_declared"]),
                "no_ai_agreed": bool(r["no_ai_agreed"]),
                "eligibility_verified": bool(r["eligibility_verified"]),
                "qualification_score": r["qualification_score"],
                "qualification_safety_passed": (
                    None if r["qualification_safety_passed"] is None else bool(r["qualification_safety_passed"])
                ),
                "created_at": r["created_at"],
                "status": r["status"],
                "expires_at": r["expires_at"],
                "assigned_count": int(asgn_counts.get(r["annotator_pseudonymous_id"], 0)),
                "accepted_assignments": int(acc_counts.get(r["annotator_pseudonymous_id"], 0)),
                "drafts_started": int(draft_counts.get(r["annotator_pseudonymous_id"], 0)),
                "submitted_count": int(sub_counts.get(r["annotator_pseudonymous_id"], 0)),
                "outstanding_assignments": int(out_counts.get(r["annotator_pseudonymous_id"], 0)),
            }
            for r in revs
        ]

    def log_export_event(
        self,
        *,
        fmt: str,
        include_model_predictions: bool,
        actor_id: str = "study_admin",
    ) -> str:
        """Append an immutable EXPORT_RECORDS entry to the SHA-256 hash-chained audit log."""
        with self._connect() as conn:
            return self._append_audit(
                conn,
                actor_id,
                "EXPORT_RECORDS",
                None,
                {"format": fmt, "include_model_predictions": bool(include_model_predictions)},
            )

    def backup_store(self, backup_db_path: Path | str) -> Dict[str, Any]:
        """Create a consistent SQLite online backup with SHA-256 verification."""
        dst = Path(backup_db_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        src_conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        dst_conn = sqlite3.connect(str(dst), timeout=15.0)
        try:
            src_conn.backup(dst_conn)
        finally:
            dst_conn.close()
            src_conn.close()
        sha = hashlib.sha256(dst.read_bytes()).hexdigest()
        return {"backup_db_path": str(dst), "sha256": sha, "created_at": _utc_now()}

    @classmethod
    def restore_store(
        cls,
        backup_db_path: Path | str,
        *,
        csv_path: Path | str,
        target_db_path: Optional[Path | str] = None,
        expected_sha256: Optional[str] = None,
    ) -> "CanonicalAnnotationStore":
        """Restore a CanonicalAnnotationStore from an online SQLite backup and verify audit chain."""
        src = Path(backup_db_path)
        if not src.exists():
            raise FileNotFoundError(f"Backup database not found: {src}")
        actual_sha = hashlib.sha256(src.read_bytes()).hexdigest()
        if expected_sha256 and actual_sha != expected_sha256:
            raise ValueError(f"Backup SHA-256 mismatch: expected {expected_sha256}, got {actual_sha}")
        dst_db = Path(target_db_path) if target_db_path else Path(csv_path).with_suffix(".sqlite3")
        dst_db.parent.mkdir(parents=True, exist_ok=True)
        # Remove stale WAL/SHM sidecars so prior uncheckpointed frames cannot replay over the restored snapshot.
        for suffix in ("-wal", "-shm"):
            sidecar = Path(f"{dst_db}{suffix}")
            if sidecar.exists():
                sidecar.unlink()
        shutil.copy2(src, dst_db)
        store = cls(csv_path=csv_path, db_path=dst_db)
        store._sync_csv_from_db()
        chain = store.verify_audit_chain()
        if not chain.get("valid"):
            raise ValueError(f"Restored backup failed audit chain verification: {chain}")
        return store
