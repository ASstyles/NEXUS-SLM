#!/usr/bin/env python3
"""Reproducible SQLite & WAL database performance, concurrency, and reliability study.

Compares NEXUS-SLM's current ShadowPipeline SQLite configuration against tuned
SQLite WAL options, a dedicated serialized single-writer queue, and batched
ingestion transactions using strictly isolated temporary databases.

Outputs JSON evidence to:
  evidence/performance/db_wal_optimization_study.json

Zero repository databases or data files are mutated.
"""

from __future__ import annotations

import asyncio
import gc
import hashlib
import hmac
import json
import math
import os
import platform
import queue
import random
import sqlite3
import sys
import tempfile
import threading
import time
import tracemalloc
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing, contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import psutil

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

OUTPUT_JSON = REPO_ROOT / "evidence" / "performance" / "db_wal_optimization_study.json"
LIVE_CLOSURE_JSON = REPO_ROOT / "evidence" / "performance" / "live_closure_benchmark.json"

SCHEMA_DDL = """
CREATE TABLE IF NOT EXISTS shadow_predictions (
    record_id TEXT PRIMARY KEY,
    idempotency_key TEXT NOT NULL,
    ticket_id TEXT NOT NULL,
    environment_mode TEXT NOT NULL,
    hmac_key_version TEXT NOT NULL,
    model_version TEXT NOT NULL,
    dataset_version TEXT NOT NULL,
    status TEXT NOT NULL,
    inference_mode TEXT NOT NULL,
    predicted_category TEXT,
    predicted_priority TEXT,
    predicted_language TEXT,
    confidence REAL,
    confidence_status TEXT,
    output_validity INTEGER NOT NULL DEFAULT 1,
    requires_human INTEGER NOT NULL,
    escalation_reason TEXT,
    safety_risk_tier TEXT,
    error_code TEXT,
    error_msg TEXT,
    latency_ms REAL,
    processing_attempts INTEGER NOT NULL DEFAULT 1,
    review_status TEXT NOT NULL DEFAULT 'PENDING_REVIEW',
    created_at TEXT NOT NULL,
    UNIQUE(environment_mode, idempotency_key)
);

CREATE TABLE IF NOT EXISTS shadow_escalations (
    escalation_id TEXT PRIMARY KEY,
    record_id TEXT NOT NULL,
    ticket_id TEXT NOT NULL,
    environment_mode TEXT NOT NULL,
    escalation_reason TEXT NOT NULL,
    safety_risk_tier TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS shadow_reviews (
    review_id TEXT PRIMARY KEY,
    ticket_id TEXT NOT NULL,
    environment_mode TEXT NOT NULL,
    reviewer_id TEXT NOT NULL,
    agreed_with_prediction INTEGER NOT NULL,
    override INTEGER NOT NULL,
    corrected_category TEXT,
    corrected_priority TEXT,
    corrected_language TEXT,
    corrected_requires_human INTEGER,
    disagreement_reason TEXT,
    escalated_to_lead INTEGER NOT NULL DEFAULT 0,
    notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS shadow_events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp_utc TEXT NOT NULL,
    environment_mode TEXT NOT NULL,
    event_type TEXT NOT NULL,
    ticket_id TEXT,
    details_json TEXT NOT NULL,
    prev_hash TEXT NOT NULL,
    entry_hash TEXT NOT NULL
);
"""

PROPOSED_INDEXES_DDL = """
CREATE INDEX IF NOT EXISTS idx_shadow_pred_env_status_created
    ON shadow_predictions(environment_mode, review_status, created_at);
CREATE INDEX IF NOT EXISTS idx_shadow_pred_env_ticket
    ON shadow_predictions(environment_mode, ticket_id);
CREATE INDEX IF NOT EXISTS idx_shadow_pred_env_created
    ON shadow_predictions(environment_mode, created_at);
CREATE INDEX IF NOT EXISTS idx_shadow_esc_env_created
    ON shadow_escalations(environment_mode, created_at);
CREATE INDEX IF NOT EXISTS idx_shadow_rev_env
    ON shadow_reviews(environment_mode);
"""

IMMUTABILITY_TRIGGERS_DDL = """
CREATE TRIGGER IF NOT EXISTS trg_shadow_events_no_update
BEFORE UPDATE ON shadow_events
BEGIN
    SELECT RAISE(ABORT, 'shadow_events rows are append-only and cannot be modified');
END;

CREATE TRIGGER IF NOT EXISTS trg_shadow_events_no_delete
BEFORE DELETE ON shadow_events
BEGIN
    SELECT RAISE(ABORT, 'shadow_events rows are append-only and cannot be deleted');
END;
"""

CATEGORIES = [
    "billing_issue",
    "payment_failure",
    "refund_request",
    "account_access",
    "delivery_delay",
    "technical_bug",
    "general_query",
]
PRIORITIES = ["low", "medium", "high", "critical"]
LANGUAGES = ["english", "hindi", "hinglish"]
ENV_MODE = "LOCAL_SIMULATION"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _percentile(sorted_vals: List[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return round(float(sorted_vals[0]), 4)
    idx = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return round(float(sorted_vals[lo]), 4)
    frac = idx - lo
    return round(float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac), 4)


def _stats(latencies_ms: List[float], wall_s: float, errors: int, total_ops: int) -> Dict[str, Any]:
    s = sorted(latencies_ms)
    return {
        "ops_total": total_ops,
        "ops_ok": len(s),
        "error_count": errors,
        "error_rate": round(errors / max(1, total_ops), 4),
        "wall_seconds": round(wall_s, 4),
        "throughput_ops_per_sec": round(len(s) / max(1e-9, wall_s), 2),
        "p50_ms": _percentile(s, 50.0),
        "p95_ms": _percentile(s, 95.0),
        "p99_ms": _percentile(s, 99.0),
        "mean_ms": round(sum(s) / max(1, len(s)), 4) if s else 0.0,
        "max_ms": round(s[-1], 4) if s else 0.0,
    }


def _db_sizes_mb(db_path: Path) -> Dict[str, float]:
    main_b = db_path.stat().st_size if db_path.exists() else 0
    wal_p = Path(f"{db_path}-wal")
    shm_p = Path(f"{db_path}-shm")
    wal_b = wal_p.stat().st_size if wal_p.exists() else 0
    shm_b = shm_p.stat().st_size if shm_p.exists() else 0
    return {
        "db_mb": round(main_b / (1024 * 1024), 4),
        "wal_mb": round(wal_b / (1024 * 1024), 4),
        "shm_mb": round(shm_b / (1024 * 1024), 4),
        "total_mb": round((main_b + wal_b + shm_b) / (1024 * 1024), 4),
    }


def _rss_mb(proc: psutil.Process) -> float:
    return round(proc.memory_info().rss / (1024 * 1024), 2)


def _make_record(i: int, base_dt: datetime, rng: random.Random, env_mode: str = ENV_MODE) -> Dict[str, Any]:
    ts = (base_dt + timedelta(seconds=i)).isoformat()
    req_human = 1 if (i % 3 == 0) else 0
    rid = f"shw_{i:08d}_{rng.getrandbits(24):06x}"
    tid = f"anon_{hashlib.sha256(f'{env_mode}:{i}'.encode()).hexdigest()[:24]}"
    idem = hashlib.sha256(f"{env_mode}:{tid}:{i}".encode()).hexdigest()
    return {
        "record_id": rid,
        "idempotency_key": idem,
        "ticket_id": tid,
        "environment_mode": env_mode,
        "hmac_key_version": "v1",
        "model_version": "nexus-v5",
        "dataset_version": "dataset_v5",
        "status": "COMPLETED",
        "inference_mode": "heuristic_fallback",
        "predicted_category": CATEGORIES[i % len(CATEGORIES)],
        "predicted_priority": PRIORITIES[i % len(PRIORITIES)],
        "predicted_language": LANGUAGES[i % len(LANGUAGES)],
        "confidence": None,
        "confidence_status": "unavailable",
        "output_validity": 1,
        "requires_human": req_human,
        "escalation_reason": "policy_escalation" if req_human else None,
        "safety_risk_tier": "high" if (req_human and i % 6 == 0) else ("medium" if req_human else "none"),
        "error_code": None,
        "error_msg": None,
        "latency_ms": round(rng.uniform(0.5, 2.5), 2),
        "processing_attempts": 1,
        "review_status": "PENDING_REVIEW" if (i % 5 != 0) else "REVIEWED",
        "created_at": ts,
    }


def _insert_record(
    conn: sqlite3.Connection,
    rec: Dict[str, Any],
    *,
    with_audit: bool = True,
    cached_prev_hash: Optional[str] = None,
) -> Optional[str]:
    conn.execute(
        """
        INSERT INTO shadow_predictions (
            record_id, idempotency_key, ticket_id, environment_mode, hmac_key_version,
            model_version, dataset_version, status, inference_mode,
            predicted_category, predicted_priority, predicted_language,
            confidence, confidence_status, output_validity, requires_human,
            escalation_reason, safety_risk_tier, error_code, error_msg,
            latency_ms, processing_attempts, review_status, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(environment_mode, idempotency_key) DO NOTHING
        """,
        (
            rec["record_id"],
            rec["idempotency_key"],
            rec["ticket_id"],
            rec["environment_mode"],
            rec["hmac_key_version"],
            rec["model_version"],
            rec["dataset_version"],
            rec["status"],
            rec["inference_mode"],
            rec["predicted_category"],
            rec["predicted_priority"],
            rec["predicted_language"],
            rec["confidence"],
            rec["confidence_status"],
            rec["output_validity"],
            rec["requires_human"],
            rec["escalation_reason"],
            rec["safety_risk_tier"],
            rec["error_code"],
            rec["error_msg"],
            rec["latency_ms"],
            rec["processing_attempts"],
            rec["review_status"],
            rec["created_at"],
        ),
    )
    if rec["requires_human"]:
        conn.execute(
            """
            INSERT INTO shadow_escalations (
                escalation_id, record_id, ticket_id, environment_mode,
                escalation_reason, safety_risk_tier, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                f"esc_{uuid.uuid4().hex[:14]}",
                rec["record_id"],
                rec["ticket_id"],
                rec["environment_mode"],
                str(rec["escalation_reason"] or "policy_escalation"),
                str(rec["safety_risk_tier"] or "medium"),
                rec["created_at"],
            ),
        )
    if not with_audit:
        return cached_prev_hash
    if cached_prev_hash is not None:
        prev_hash = cached_prev_hash
    else:
        row = conn.execute("SELECT entry_hash FROM shadow_events ORDER BY seq DESC LIMIT 1").fetchone()
        prev_hash = row[0] if row else ("0" * 64)
    ts = rec["created_at"]
    details = {
        "record_id": rec["record_id"],
        "requires_human": bool(rec["requires_human"]),
        "output_validity": bool(rec["output_validity"]),
        "attempts": rec["processing_attempts"],
    }
    payload = {
        "timestamp_utc": ts,
        "environment_mode": rec["environment_mode"],
        "event_type": f"SHADOW_{rec['status']}",
        "ticket_id": rec["ticket_id"],
        "details": details,
        "prev_hash": prev_hash,
    }
    entry_hash = hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()
    conn.execute(
        """
        INSERT INTO shadow_events (
            timestamp_utc, environment_mode, event_type, ticket_id, details_json, prev_hash, entry_hash
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            ts,
            rec["environment_mode"],
            f"SHADOW_{rec['status']}",
            rec["ticket_id"],
            json.dumps(details, ensure_ascii=False),
            prev_hash,
            entry_hash,
        ),
    )
    return entry_hash


def _open_baseline(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def _open_tuned(
    db_path: Path,
    *,
    read_only: bool = False,
    synchronous: str = "NORMAL",
    check_same_thread: bool = True,
) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), timeout=5.0, isolation_level=None, check_same_thread=check_same_thread)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.execute("PRAGMA busy_timeout=5000;")
    conn.execute(f"PRAGMA synchronous={synchronous};")
    conn.execute("PRAGMA mmap_size=268435456;")
    conn.execute("PRAGMA cache_size=-32000;")
    conn.execute("PRAGMA temp_store=MEMORY;")
    conn.execute("PRAGMA wal_autocheckpoint=1000;")
    if read_only:
        conn.execute("PRAGMA query_only=ON;")
    return conn


def _init_db_file(db_path: Path, *, tuned: bool = False, with_indexes: bool = False, with_triggers: bool = False) -> None:
    conn = sqlite3.connect(str(db_path), timeout=15.0)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    if tuned:
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA mmap_size=268435456;")
        conn.execute("PRAGMA cache_size=-32000;")
        conn.execute("PRAGMA temp_store=MEMORY;")
    conn.executescript(SCHEMA_DDL)
    if with_indexes:
        conn.executescript(PROPOSED_INDEXES_DDL)
    if with_triggers:
        conn.executescript(IMMUTABILITY_TRIGGERS_DDL)
    conn.commit()
    conn.close()


class _SerializedWriter:
    """Dedicated single-writer thread with tuned WAL pragmas and per-thread readers."""

    def __init__(self, db_path: Path, *, with_audit: bool = True) -> None:
        self.db_path = db_path
        self.with_audit = with_audit
        self._q: queue.Queue = queue.Queue()
        self._stop = object()
        self._prev_hash: Optional[str] = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        conn = _open_tuned(self.db_path)
        try:
            row = conn.execute("SELECT entry_hash FROM shadow_events ORDER BY seq DESC LIMIT 1").fetchone()
            self._prev_hash = row[0] if row else ("0" * 64)
            while True:
                item = self._q.get()
                if item is self._stop:
                    self._q.task_done()
                    break
                rec, fut_event, result_box = item
                t0 = time.perf_counter()
                try:
                    conn.execute("BEGIN IMMEDIATE")
                    self._prev_hash = _insert_record(
                        conn,
                        rec,
                        with_audit=self.with_audit,
                        cached_prev_hash=self._prev_hash,
                    )
                    conn.execute("COMMIT")
                    result_box["ok"] = True
                except Exception as exc:
                    try:
                        conn.execute("ROLLBACK")
                    except Exception:
                        pass
                    result_box["ok"] = False
                    result_box["error"] = repr(exc)
                finally:
                    result_box["latency_ms"] = (time.perf_counter() - t0) * 1000.0
                    fut_event.set()
                    self._q.task_done()
        finally:
            conn.close()

    def submit_write(self, rec: Dict[str, Any]) -> Tuple[bool, float, Optional[str]]:
        ev = threading.Event()
        box: Dict[str, Any] = {}
        t0 = time.perf_counter()
        self._q.put((rec, ev, box))
        ev.wait()
        total_ms = (time.perf_counter() - t0) * 1000.0
        return bool(box.get("ok")), total_ms, box.get("error")

    def close(self) -> None:
        self._q.put(self._stop)
        self._thread.join(timeout=10.0)


def _query_plan_summary(conn: sqlite3.Connection, sql: str, params: Tuple[Any, ...] = ()) -> List[str]:
    rows = conn.execute(f"EXPLAIN QUERY PLAN {sql}", params).fetchall()
    return [str(r[-1]) for r in rows]


def _read_pragma_snapshot(conn: sqlite3.Connection) -> Dict[str, Any]:
    pragmas = [
        "journal_mode",
        "synchronous",
        "busy_timeout",
        "cache_size",
        "mmap_size",
        "wal_autocheckpoint",
        "temp_store",
        "page_size",
        "foreign_keys",
    ]
    out: Dict[str, Any] = {}
    for p in pragmas:
        row = conn.execute(f"PRAGMA {p};").fetchone()
        out[p] = row[0] if row else None
    return out


def _verify_chain_fetchall(db_path: Path) -> Dict[str, Any]:
    t0 = time.perf_counter()
    tracemalloc.start()
    conn = sqlite3.connect(str(db_path), timeout=15.0)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute("SELECT * FROM shadow_events ORDER BY seq ASC").fetchall()
        expected_prev = "0" * 64
        valid = True
        broken_at = None
        for idx, r in enumerate(rows):
            if r["prev_hash"] != expected_prev:
                valid = False
                broken_at = idx
                break
            payload = {
                "timestamp_utc": r["timestamp_utc"],
                "environment_mode": r["environment_mode"],
                "event_type": r["event_type"],
                "ticket_id": r["ticket_id"],
                "details": json.loads(r["details_json"]),
                "prev_hash": r["prev_hash"],
            }
            computed = hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()
            if computed != r["entry_hash"]:
                valid = False
                broken_at = idx
                break
            expected_prev = r["entry_hash"]
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        conn.close()
    return {
        "method": "fetchall_current",
        "entries": len(rows),
        "valid": valid,
        "broken_at_index": broken_at,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        "tracemalloc_peak_kb": round(peak_bytes / 1024.0, 2),
        "head_hash": expected_prev,
    }


def _verify_chain_streaming(db_path: Path) -> Dict[str, Any]:
    t0 = time.perf_counter()
    tracemalloc.start()
    conn = sqlite3.connect(str(db_path), timeout=15.0)
    conn.row_factory = sqlite3.Row
    count = 0
    valid = True
    broken_at = None
    expected_prev = "0" * 64
    try:
        cur = conn.execute(
            "SELECT timestamp_utc, environment_mode, event_type, ticket_id, details_json, prev_hash, entry_hash "
            "FROM shadow_events ORDER BY seq ASC"
        )
        for idx, r in enumerate(cur):
            count += 1
            if not hmac.compare_digest(r["prev_hash"], expected_prev):
                valid = False
                broken_at = idx
                break
            payload = {
                "timestamp_utc": r["timestamp_utc"],
                "environment_mode": r["environment_mode"],
                "event_type": r["event_type"],
                "ticket_id": r["ticket_id"],
                "details": json.loads(r["details_json"]),
                "prev_hash": r["prev_hash"],
            }
            computed = hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()
            if not hmac.compare_digest(computed, r["entry_hash"]):
                valid = False
                broken_at = idx
                break
            expected_prev = r["entry_hash"]
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        conn.close()
    return {
        "method": "streaming_cursor_compare_digest",
        "entries": count,
        "valid": valid,
        "broken_at_index": broken_at,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        "tracemalloc_peak_kb": round(peak_bytes / 1024.0, 2),
        "head_hash": expected_prev,
    }


def _seed_records(db_path: Path, n: int, *, tuned: bool = True, with_indexes: bool = False) -> Tuple[List[Dict[str, Any]], float]:
    base_dt = datetime(2026, 12, 1, 0, 0, 0, tzinfo=timezone.utc)
    rng = random.Random(42)
    recs = [_make_record(i, base_dt, rng) for i in range(n)]
    _init_db_file(db_path, tuned=tuned, with_indexes=with_indexes)
    conn = _open_tuned(db_path) if tuned else _open_baseline(db_path)
    t0 = time.perf_counter()
    prev_hash = "0" * 64
    if tuned:
        conn.execute("BEGIN IMMEDIATE")
    for r in recs:
        prev_hash = _insert_record(conn, r, with_audit=True, cached_prev_hash=prev_hash)
    if tuned:
        conn.execute("COMMIT")
    else:
        conn.commit()
    wall_s = time.perf_counter() - t0
    conn.close()
    return recs, wall_s


def run_scale_study(proc: psutil.Process) -> Dict[str, Any]:
    """Compare baseline, tuned, serialized writer, and batched writes at 100 / 1,000 / 5,000 rows."""
    sizes = [100, 1000, 5000]
    results: Dict[str, Any] = {}
    base_dt = datetime(2026, 12, 1, 0, 0, 0, tzinfo=timezone.utc)

    for n in sizes:
        rng = random.Random(1000 + n)
        records = [_make_record(i, base_dt, rng) for i in range(n)]
        # Keep baseline 5000 at 1 measured run if slow; 100/1000 at 2-3 reps
        reps = 3 if n <= 100 else (2 if n == 1000 else 1)
        size_out: Dict[str, Any] = {"repeats": reps, "configs": {}}

        # (a) Baseline: new connection + PRAGMA journal_mode=WAL + synchronous=FULL per op
        best_base: List[Dict[str, Any]] = []
        for rep in range(reps):
            with tempfile.TemporaryDirectory() as td:
                db = Path(td) / "shadow_store.sqlite3"
                _init_db_file(db, tuned=False, with_indexes=False)
                lats: List[float] = []
                errs = 0
                rss0 = _rss_mb(proc)
                t0 = time.perf_counter()
                for rec in records:
                    op0 = time.perf_counter()
                    try:
                        conn = _open_baseline(db)
                        try:
                            _insert_record(conn, rec, with_audit=True)
                            conn.commit()
                        finally:
                            conn.close()
                        lats.append((time.perf_counter() - op0) * 1000.0)
                    except sqlite3.Error:
                        errs += 1
                wall = time.perf_counter() - t0
                rss1 = _rss_mb(proc)
                entry = _stats(lats, wall, errs, n)
                entry["storage"] = _db_sizes_mb(db)
                entry["rss_delta_mb"] = round(rss1 - rss0, 2)
                best_base.append(entry)
        size_out["configs"]["a_baseline_per_op_conn_full_sync"] = _median_run(best_base)

        # (a2) Per-op connection + synchronous=NORMAL + busy_timeout=5000 + mmap_size (isolates pragma gain vs connection reuse)
        best_a2: List[Dict[str, Any]] = []
        for rep in range(reps):
            with tempfile.TemporaryDirectory() as td:
                db = Path(td) / "shadow_store.sqlite3"
                _init_db_file(db, tuned=True, with_indexes=True)
                lats = []
                errs = 0
                rss0 = _rss_mb(proc)
                t0 = time.perf_counter()
                for rec in records:
                    op0 = time.perf_counter()
                    try:
                        conn = _open_tuned(db)
                        try:
                            conn.execute("BEGIN IMMEDIATE")
                            _insert_record(conn, rec, with_audit=True)
                            conn.execute("COMMIT")
                        finally:
                            conn.close()
                        lats.append((time.perf_counter() - op0) * 1000.0)
                    except sqlite3.Error:
                        errs += 1
                wall = time.perf_counter() - t0
                rss1 = _rss_mb(proc)
                entry = _stats(lats, wall, errs, n)
                entry["storage"] = _db_sizes_mb(db)
                entry["rss_delta_mb"] = round(rss1 - rss0, 2)
                best_a2.append(entry)
        size_out["configs"]["a2_per_op_conn_normal_sync"] = _median_run(best_a2)

        # (b0) Persistent connection + synchronous=FULL (isolates synchronous=FULL vs NORMAL with persistent conn)
        best_b0: List[Dict[str, Any]] = []
        for rep in range(reps):
            with tempfile.TemporaryDirectory() as td:
                db = Path(td) / "shadow_store.sqlite3"
                _init_db_file(db, tuned=True, with_indexes=True)
                conn = _open_tuned(db, synchronous="FULL")
                lats = []
                errs = 0
                rss0 = _rss_mb(proc)
                t0 = time.perf_counter()
                try:
                    for rec in records:
                        op0 = time.perf_counter()
                        try:
                            conn.execute("BEGIN IMMEDIATE")
                            _insert_record(conn, rec, with_audit=True)
                            conn.execute("COMMIT")
                            lats.append((time.perf_counter() - op0) * 1000.0)
                        except sqlite3.Error:
                            try:
                                conn.execute("ROLLBACK")
                            except Exception:
                                pass
                            errs += 1
                finally:
                    wall = time.perf_counter() - t0
                    conn.close()
                rss1 = _rss_mb(proc)
                entry = _stats(lats, wall, errs, n)
                entry["storage"] = _db_sizes_mb(db)
                entry["rss_delta_mb"] = round(rss1 - rss0, 2)
                best_b0.append(entry)
        size_out["configs"]["b0_persist_conn_full_sync"] = _median_run(best_b0)

        # (b) Tuned pragmas: persistent conn, synchronous=NORMAL, busy_timeout=5000, mmap_size=256MB, cache=-32000, BEGIN IMMEDIATE, indexes
        best_tuned: List[Dict[str, Any]] = []
        for rep in range(reps):
            with tempfile.TemporaryDirectory() as td:
                db = Path(td) / "shadow_store.sqlite3"
                _init_db_file(db, tuned=True, with_indexes=True)
                conn = _open_tuned(db)
                lats = []
                errs = 0
                rss0 = _rss_mb(proc)
                t0 = time.perf_counter()
                try:
                    for rec in records:
                        op0 = time.perf_counter()
                        try:
                            conn.execute("BEGIN IMMEDIATE")
                            _insert_record(conn, rec, with_audit=True)
                            conn.execute("COMMIT")
                            lats.append((time.perf_counter() - op0) * 1000.0)
                        except sqlite3.Error:
                            try:
                                conn.execute("ROLLBACK")
                            except Exception:
                                pass
                            errs += 1
                finally:
                    wall = time.perf_counter() - t0
                    conn.close()
                rss1 = _rss_mb(proc)
                entry = _stats(lats, wall, errs, n)
                entry["storage"] = _db_sizes_mb(db)
                entry["rss_delta_mb"] = round(rss1 - rss0, 2)
                best_tuned.append(entry)
        size_out["configs"]["b_tuned_pragmas_persistent_conn"] = _median_run(best_tuned)

        # (c) Serialized single-writer queue (dedicated writer thread + cached chain head)
        best_ser: List[Dict[str, Any]] = []
        for rep in range(reps):
            with tempfile.TemporaryDirectory() as td:
                db = Path(td) / "shadow_store.sqlite3"
                _init_db_file(db, tuned=True, with_indexes=True)
                writer = _SerializedWriter(db, with_audit=True)
                lats = []
                errs = 0
                rss0 = _rss_mb(proc)
                t0 = time.perf_counter()
                for rec in records:
                    ok, op_ms, _ = writer.submit_write(rec)
                    if ok:
                        lats.append(op_ms)
                    else:
                        errs += 1
                wall = time.perf_counter() - t0
                writer.close()
                rss1 = _rss_mb(proc)
                entry = _stats(lats, wall, errs, n)
                entry["storage"] = _db_sizes_mb(db)
                entry["rss_delta_mb"] = round(rss1 - rss0, 2)
                best_ser.append(entry)
        size_out["configs"]["c_serialized_single_writer"] = _median_run(best_ser)

        # (d) Batched transactions: commit every 10 and 25 rows
        for batch_sz in (10, 25):
            best_bat: List[Dict[str, Any]] = []
            for rep in range(reps):
                with tempfile.TemporaryDirectory() as td:
                    db = Path(td) / "shadow_store.sqlite3"
                    _init_db_file(db, tuned=True, with_indexes=True)
                    conn = _open_tuned(db)
                    batch_lats: List[float] = []
                    errs = 0
                    rss0 = _rss_mb(proc)
                    t0 = time.perf_counter()
                    prev_hash: Optional[str] = "0" * 64
                    try:
                        for start in range(0, n, batch_sz):
                            chunk = records[start : start + batch_sz]
                            b0 = time.perf_counter()
                            try:
                                conn.execute("BEGIN IMMEDIATE")
                                for rec in chunk:
                                    prev_hash = _insert_record(conn, rec, with_audit=True, cached_prev_hash=prev_hash)
                                conn.execute("COMMIT")
                                per_row_ms = ((time.perf_counter() - b0) * 1000.0) / len(chunk)
                                batch_lats.extend([per_row_ms] * len(chunk))
                            except sqlite3.Error:
                                try:
                                    conn.execute("ROLLBACK")
                                except Exception:
                                    pass
                                errs += len(chunk)
                    finally:
                        wall = time.perf_counter() - t0
                        conn.close()
                    rss1 = _rss_mb(proc)
                    entry = _stats(batch_lats, wall, errs, n)
                    entry["batch_size"] = batch_sz
                    entry["storage"] = _db_sizes_mb(db)
                    entry["rss_delta_mb"] = round(rss1 - rss0, 2)
                    best_bat.append(entry)
            size_out["configs"][f"d_batched_{batch_sz}_rows"] = _median_run(best_bat)

        results[str(n)] = size_out
        print(
            f"[scale n={n}] base={size_out['configs']['a_baseline_per_op_conn_full_sync']['throughput_ops_per_sec']} ops/s "
            f"| per_op_normal={size_out['configs']['a2_per_op_conn_normal_sync']['throughput_ops_per_sec']} ops/s "
            f"| persist_full={size_out['configs']['b0_persist_conn_full_sync']['throughput_ops_per_sec']} ops/s "
            f"| tuned_persist={size_out['configs']['b_tuned_pragmas_persistent_conn']['throughput_ops_per_sec']} ops/s "
            f"| serial={size_out['configs']['c_serialized_single_writer']['throughput_ops_per_sec']} ops/s "
            f"| batch10={size_out['configs']['d_batched_10_rows']['throughput_ops_per_sec']} ops/s "
            f"| batch25={size_out['configs']['d_batched_25_rows']['throughput_ops_per_sec']} ops/s",
            flush=True,
        )
    return results


def _median_run(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    if len(runs) == 1:
        r = dict(runs[0])
        r["all_repeats_ops_per_sec"] = [r["throughput_ops_per_sec"]]
        return r
    ordered = sorted(runs, key=lambda x: x["throughput_ops_per_sec"])
    med = dict(ordered[len(ordered) // 2])
    med["all_repeats_ops_per_sec"] = [r["throughput_ops_per_sec"] for r in runs]
    return med


def run_concurrency_study(proc: psutil.Process) -> Dict[str, Any]:
    """Compare c=1,2,4,8 concurrent writers for baseline, tuned, and serialized writer (total=320 writes)."""
    total_ops = 320
    concurrencies = [1, 2, 4, 8]
    base_dt = datetime(2026, 12, 2, 0, 0, 0, tzinfo=timezone.utc)
    rng = random.Random(2026)
    records = [_make_record(i, base_dt, rng) for i in range(total_ops)]
    out: Dict[str, Any] = {"total_ops_per_scenario": total_ops, "results": {}}

    for c in concurrencies:
        c_key = f"c{c}"
        out["results"][c_key] = {}

        # (a) Baseline: per-op connect + deferred BEGIN + synchronous=FULL (no retry)
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "shadow_store.sqlite3"
            _init_db_file(db, tuned=False, with_indexes=False)
            lats: List[float] = []
            errors = 0
            busy_errors = 0
            error_samples: List[str] = []
            lock = threading.Lock()
            rss0 = _rss_mb(proc)
            t0 = time.perf_counter()

            def _do_base(rec: Dict[str, Any]) -> None:
                nonlocal errors, busy_errors
                op0 = time.perf_counter()
                try:
                    conn = _open_baseline(db)
                    try:
                        _insert_record(conn, rec, with_audit=True)
                        conn.commit()
                    finally:
                        conn.close()
                    dt_ms = (time.perf_counter() - op0) * 1000.0
                    with lock:
                        lats.append(dt_ms)
                except sqlite3.OperationalError as exc:
                    with lock:
                        errors += 1
                        if "locked" in str(exc).lower() or "busy" in str(exc).lower():
                            busy_errors += 1
                        if len(error_samples) < 3:
                            error_samples.append(str(exc))
                except sqlite3.Error as exc:
                    with lock:
                        errors += 1
                        if len(error_samples) < 3:
                            error_samples.append(str(exc))

            with ThreadPoolExecutor(max_workers=c) as ex:
                list(ex.map(_do_base, records))
            wall = time.perf_counter() - t0
            st = _stats(lats, wall, errors, total_ops)
            st["busy_or_locked_errors"] = busy_errors
            st["error_samples"] = error_samples
            st["storage"] = _db_sizes_mb(db)
            st["rss_delta_mb"] = round(_rss_mb(proc) - rss0, 2)
            out["results"][c_key]["a_baseline_deferred_full"] = st

        # (b) Tuned: thread-local persistent conn + BEGIN IMMEDIATE + busy_timeout=5000 + synchronous=NORMAL
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "shadow_store.sqlite3"
            _init_db_file(db, tuned=True, with_indexes=True)
            tls = threading.local()
            all_conns: List[sqlite3.Connection] = []
            conn_lock = threading.Lock()
            lats = []
            errors = 0
            busy_errors = 0
            lock = threading.Lock()
            rss0 = _rss_mb(proc)
            t0 = time.perf_counter()

            def _get_conn() -> sqlite3.Connection:
                cn = getattr(tls, "conn", None)
                if cn is None:
                    # Each thread owns its own connection; check_same_thread=False solely permits main-thread close after pool exit.
                    cn = _open_tuned(db, check_same_thread=False)
                    tls.conn = cn
                    with conn_lock:
                        all_conns.append(cn)
                return cn

            def _do_tuned(rec: Dict[str, Any]) -> None:
                nonlocal errors, busy_errors
                op0 = time.perf_counter()
                cn = _get_conn()
                try:
                    cn.execute("BEGIN IMMEDIATE")
                    _insert_record(cn, rec, with_audit=True)
                    cn.execute("COMMIT")
                    dt_ms = (time.perf_counter() - op0) * 1000.0
                    with lock:
                        lats.append(dt_ms)
                except sqlite3.OperationalError as exc:
                    try:
                        cn.execute("ROLLBACK")
                    except Exception:
                        pass
                    with lock:
                        errors += 1
                        if "locked" in str(exc).lower() or "busy" in str(exc).lower():
                            busy_errors += 1
                except sqlite3.Error:
                    try:
                        cn.execute("ROLLBACK")
                    except Exception:
                        pass
                    with lock:
                        errors += 1

            with ThreadPoolExecutor(max_workers=c) as ex:
                list(ex.map(_do_tuned, records))
            wall = time.perf_counter() - t0
            for cn in all_conns:
                cn.close()
            st = _stats(lats, wall, errors, total_ops)
            st["busy_or_locked_errors"] = busy_errors
            st["storage"] = _db_sizes_mb(db)
            st["rss_delta_mb"] = round(_rss_mb(proc) - rss0, 2)
            out["results"][c_key]["b_tuned_immediate_normal"] = st

        # (c) Serialized single-writer queue
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "shadow_store.sqlite3"
            _init_db_file(db, tuned=True, with_indexes=True)
            writer = _SerializedWriter(db, with_audit=True)
            lats = []
            errors = 0
            lock = threading.Lock()
            rss0 = _rss_mb(proc)
            t0 = time.perf_counter()

            def _do_ser(rec: Dict[str, Any]) -> None:
                nonlocal errors
                ok, op_ms, _ = writer.submit_write(rec)
                with lock:
                    if ok:
                        lats.append(op_ms)
                    else:
                        errors += 1

            with ThreadPoolExecutor(max_workers=c) as ex:
                list(ex.map(_do_ser, records))
            wall = time.perf_counter() - t0
            writer.close()
            st = _stats(lats, wall, errors, total_ops)
            st["busy_or_locked_errors"] = 0
            st["storage"] = _db_sizes_mb(db)
            st["rss_delta_mb"] = round(_rss_mb(proc) - rss0, 2)
            out["results"][c_key]["c_serialized_single_writer"] = st

        print(
            f"[concurrency {c_key}] base={out['results'][c_key]['a_baseline_deferred_full']['throughput_ops_per_sec']} ops/s "
            f"(busy={out['results'][c_key]['a_baseline_deferred_full']['busy_or_locked_errors']}) "
            f"| tuned={out['results'][c_key]['b_tuned_immediate_normal']['throughput_ops_per_sec']} ops/s "
            f"(busy={out['results'][c_key]['b_tuned_immediate_normal']['busy_or_locked_errors']}) "
            f"| serial={out['results'][c_key]['c_serialized_single_writer']['throughput_ops_per_sec']} ops/s",
            flush=True,
        )
    return out


def run_mixed_rw_study(proc: psutil.Process) -> Dict[str, Any]:
    """80% reads / 20% writes workload on pre-seeded 1,000-row DB across c=1, 4, 8 (500 total ops)."""
    seed_n = 1000
    total_ops = 500
    concurrencies = [1, 4, 8]
    base_dt = datetime(2026, 12, 3, 0, 0, 0, tzinfo=timezone.utc)
    rng = random.Random(31415)
    ops: List[Tuple[str, Any]] = []
    for i in range(total_ops):
        if i % 5 == 0:
            ops.append(("write", _make_record(seed_n + i, base_dt, rng)))
        else:
            ops.append(("read", i % 3))

    out: Dict[str, Any] = {"seed_rows": seed_n, "total_ops": total_ops, "read_pct": 80, "write_pct": 20, "results": {}}
    read_sqls = [
        ("SELECT 1 FROM shadow_predictions WHERE environment_mode = ? AND idempotency_key = ? LIMIT 1", (ENV_MODE, "missing_key")),
        (
            "SELECT record_id, ticket_id, predicted_category, created_at FROM shadow_predictions "
            "WHERE environment_mode = ? AND review_status = 'PENDING_REVIEW' ORDER BY created_at ASC LIMIT 50",
            (ENV_MODE,),
        ),
        (
            "SELECT COUNT(*) FROM shadow_predictions WHERE environment_mode = ? AND review_status = 'PENDING_REVIEW'",
            (ENV_MODE,),
        ),
    ]

    for c in concurrencies:
        c_key = f"c{c}"
        out["results"][c_key] = {}

        # (a) Baseline (unindexed, per-op conn, FULL sync)
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "shadow_store.sqlite3"
            _seed_records(db, seed_n, tuned=True, with_indexes=False)
            lats_all: List[float] = []
            lats_r: List[float] = []
            lats_w: List[float] = []
            errors = 0
            busy = 0
            lock = threading.Lock()
            rss0 = _rss_mb(proc)
            t0 = time.perf_counter()

            def _do_mixed_base(op: Tuple[str, Any]) -> None:
                nonlocal errors, busy
                kind, payload = op
                op0 = time.perf_counter()
                try:
                    conn = _open_baseline(db)
                    try:
                        if kind == "write":
                            _insert_record(conn, payload, with_audit=True)
                            conn.commit()
                        else:
                            sql, params = read_sqls[payload]
                            conn.execute(sql, params).fetchall()
                    finally:
                        conn.close()
                    dt = (time.perf_counter() - op0) * 1000.0
                    with lock:
                        lats_all.append(dt)
                        (lats_w if kind == "write" else lats_r).append(dt)
                except sqlite3.OperationalError as exc:
                    with lock:
                        errors += 1
                        if "locked" in str(exc).lower() or "busy" in str(exc).lower():
                            busy += 1
                except sqlite3.Error:
                    with lock:
                        errors += 1

            with ThreadPoolExecutor(max_workers=c) as ex:
                list(ex.map(_do_mixed_base, ops))
            wall = time.perf_counter() - t0
            st = _stats(lats_all, wall, errors, total_ops)
            st["read_p50_ms"] = _percentile(sorted(lats_r), 50.0)
            st["read_p95_ms"] = _percentile(sorted(lats_r), 95.0)
            st["write_p50_ms"] = _percentile(sorted(lats_w), 50.0)
            st["write_p95_ms"] = _percentile(sorted(lats_w), 95.0)
            st["busy_or_locked_errors"] = busy
            st["rss_delta_mb"] = round(_rss_mb(proc) - rss0, 2)
            out["results"][c_key]["a_baseline_unindexed"] = st

        # (b) Tuned (indexed, thread-local conn, NORMAL sync, BEGIN IMMEDIATE)
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "shadow_store.sqlite3"
            _seed_records(db, seed_n, tuned=True, with_indexes=True)
            tls = threading.local()
            conns: List[sqlite3.Connection] = []
            c_lock = threading.Lock()
            lats_all, lats_r, lats_w = [], [], []
            errors = 0
            busy = 0
            lock = threading.Lock()
            rss0 = _rss_mb(proc)
            t0 = time.perf_counter()

            def _get_cn() -> sqlite3.Connection:
                cn = getattr(tls, "conn", None)
                if cn is None:
                    cn = _open_tuned(db, check_same_thread=False)
                    tls.conn = cn
                    with c_lock:
                        conns.append(cn)
                return cn

            def _do_mixed_tuned(op: Tuple[str, Any]) -> None:
                nonlocal errors, busy
                kind, payload = op
                op0 = time.perf_counter()
                cn = _get_cn()
                try:
                    if kind == "write":
                        cn.execute("BEGIN IMMEDIATE")
                        _insert_record(cn, payload, with_audit=True)
                        cn.execute("COMMIT")
                    else:
                        sql, params = read_sqls[payload]
                        cn.execute(sql, params).fetchall()
                    dt = (time.perf_counter() - op0) * 1000.0
                    with lock:
                        lats_all.append(dt)
                        (lats_w if kind == "write" else lats_r).append(dt)
                except sqlite3.OperationalError as exc:
                    if kind == "write":
                        try:
                            cn.execute("ROLLBACK")
                        except Exception:
                            pass
                    with lock:
                        errors += 1
                        if "locked" in str(exc).lower() or "busy" in str(exc).lower():
                            busy += 1
                except sqlite3.Error:
                    with lock:
                        errors += 1

            with ThreadPoolExecutor(max_workers=c) as ex:
                list(ex.map(_do_mixed_tuned, ops))
            wall = time.perf_counter() - t0
            for cn in conns:
                cn.close()
            st = _stats(lats_all, wall, errors, total_ops)
            st["read_p50_ms"] = _percentile(sorted(lats_r), 50.0)
            st["read_p95_ms"] = _percentile(sorted(lats_r), 95.0)
            st["write_p50_ms"] = _percentile(sorted(lats_w), 50.0)
            st["write_p95_ms"] = _percentile(sorted(lats_w), 95.0)
            st["busy_or_locked_errors"] = busy
            st["rss_delta_mb"] = round(_rss_mb(proc) - rss0, 2)
            out["results"][c_key]["b_tuned_indexed"] = st

        # (c) Serialized writer + indexed read-only thread-local connections
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "shadow_store.sqlite3"
            _seed_records(db, seed_n, tuned=True, with_indexes=True)
            writer = _SerializedWriter(db, with_audit=True)
            tls = threading.local()
            rconns: List[sqlite3.Connection] = []
            c_lock = threading.Lock()
            lats_all, lats_r, lats_w = [], [], []
            errors = 0
            lock = threading.Lock()
            rss0 = _rss_mb(proc)
            t0 = time.perf_counter()

            def _get_rcn() -> sqlite3.Connection:
                cn = getattr(tls, "rconn", None)
                if cn is None:
                    cn = _open_tuned(db, read_only=True, check_same_thread=False)
                    tls.rconn = cn
                    with c_lock:
                        rconns.append(cn)
                return cn

            def _do_mixed_ser(op: Tuple[str, Any]) -> None:
                nonlocal errors
                kind, payload = op
                if kind == "write":
                    ok, dt, _ = writer.submit_write(payload)
                    with lock:
                        if ok:
                            lats_all.append(dt)
                            lats_w.append(dt)
                        else:
                            errors += 1
                else:
                    op0 = time.perf_counter()
                    try:
                        sql, params = read_sqls[payload]
                        _get_rcn().execute(sql, params).fetchall()
                        dt = (time.perf_counter() - op0) * 1000.0
                        with lock:
                            lats_all.append(dt)
                            lats_r.append(dt)
                    except sqlite3.Error:
                        with lock:
                            errors += 1

            with ThreadPoolExecutor(max_workers=c) as ex:
                list(ex.map(_do_mixed_ser, ops))
            wall = time.perf_counter() - t0
            writer.close()
            for cn in rconns:
                cn.close()
            st = _stats(lats_all, wall, errors, total_ops)
            st["read_p50_ms"] = _percentile(sorted(lats_r), 50.0)
            st["read_p95_ms"] = _percentile(sorted(lats_r), 95.0)
            st["write_p50_ms"] = _percentile(sorted(lats_w), 50.0)
            st["write_p95_ms"] = _percentile(sorted(lats_w), 95.0)
            st["busy_or_locked_errors"] = 0
            st["rss_delta_mb"] = round(_rss_mb(proc) - rss0, 2)
            out["results"][c_key]["c_serialized_writer_indexed_ro"] = st

        print(
            f"[mixed 80/20 {c_key}] base={out['results'][c_key]['a_baseline_unindexed']['throughput_ops_per_sec']} ops/s "
            f"(busy={out['results'][c_key]['a_baseline_unindexed']['busy_or_locked_errors']}) "
            f"| tuned={out['results'][c_key]['b_tuned_indexed']['throughput_ops_per_sec']} ops/s "
            f"| serial={out['results'][c_key]['c_serialized_writer_indexed_ro']['throughput_ops_per_sec']} ops/s",
            flush=True,
        )
    return out


def run_query_plans_and_index_study() -> Dict[str, Any]:
    """Run EXPLAIN QUERY PLAN and measure exact query latency before vs after proposed indexes at 5,000 rows."""
    n = 5000
    queries: List[Dict[str, Any]] = [
        {
            "id": "Q1_idempotency_lookup",
            "sql": "SELECT 1 FROM shadow_predictions WHERE environment_mode = ? AND idempotency_key = ? LIMIT 1",
            "params": (ENV_MODE, "0" * 64),
            "kind": "read",
        },
        {
            "id": "Q2_pending_review_queue_limit50",
            "sql": (
                "SELECT record_id, ticket_id, environment_mode, model_version, inference_mode, "
                "predicted_category, predicted_priority, predicted_language, confidence, "
                "output_validity, requires_human, safety_risk_tier, review_status, created_at "
                "FROM shadow_predictions WHERE environment_mode = ? AND review_status = 'PENDING_REVIEW' "
                "ORDER BY created_at ASC LIMIT 50"
            ),
            "params": (ENV_MODE,),
            "kind": "read",
        },
        {
            "id": "Q3_pending_backlog_count",
            "sql": "SELECT COUNT(*) FROM shadow_predictions WHERE environment_mode = ? AND review_status = 'PENDING_REVIEW'",
            "params": (ENV_MODE,),
            "kind": "read",
        },
        {
            "id": "Q4_per_env_totals",
            "sql": "SELECT environment_mode, COUNT(*) AS c FROM shadow_predictions GROUP BY environment_mode",
            "params": (),
            "kind": "read",
        },
        {
            "id": "Q5_update_review_status",
            "sql": "UPDATE shadow_predictions SET review_status = 'REVIEWED' WHERE ticket_id = ? AND environment_mode = ?",
            "params": ("anon_nonexistent_ticket_id", ENV_MODE),
            "kind": "write",
        },
        {
            "id": "Q6_purge_predictions",
            "sql": "DELETE FROM shadow_predictions WHERE environment_mode = ? AND created_at < ?",
            "params": (ENV_MODE, "2020-01-01T00:00:00+00:00"),
            "kind": "write",
        },
        {
            "id": "Q7_hydrate_predictions",
            "sql": "SELECT * FROM shadow_predictions WHERE environment_mode = ? ORDER BY rowid ASC",
            "params": (ENV_MODE,),
            "kind": "read",
        },
        {
            "id": "Q8_purge_escalations",
            "sql": "DELETE FROM shadow_escalations WHERE environment_mode = ? AND created_at < ?",
            "params": (ENV_MODE, "2020-01-01T00:00:00+00:00"),
            "kind": "write",
        },
        {
            "id": "Q9_hydrate_reviews",
            "sql": "SELECT agreed_with_prediction FROM shadow_reviews WHERE environment_mode = ?",
            "params": (ENV_MODE,),
            "kind": "read",
        },
        {
            "id": "Q10_audit_chain_head",
            "sql": "SELECT entry_hash FROM shadow_events ORDER BY seq DESC LIMIT 1",
            "params": (),
            "kind": "read",
        },
        {
            "id": "Q11_audit_chain_full_scan",
            "sql": "SELECT * FROM shadow_events ORDER BY seq ASC",
            "params": (),
            "kind": "read",
        },
    ]

    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "qp.sqlite3"
        recs, _ = _seed_records(db, n, tuned=True, with_indexes=False)
        # Replace one lookup key with a real ticket_id for realistic Q5 update
        real_tid = recs[n // 2]["ticket_id"]
        real_idem = recs[n // 2]["idempotency_key"]
        for q in queries:
            if q["id"] == "Q1_idempotency_lookup":
                q["params"] = (ENV_MODE, real_idem)
            elif q["id"] == "Q5_update_review_status":
                q["params"] = (real_tid, ENV_MODE)

        conn = _open_tuned(db)
        # Insert 500 sample reviews so Q9 is non-trivial
        conn.execute("BEGIN IMMEDIATE")
        for i in range(500):
            conn.execute(
                """
                INSERT INTO shadow_reviews (
                    review_id, ticket_id, environment_mode, reviewer_id, agreed_with_prediction,
                    override, notes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, '', ?)
                """,
                (f"rev_{i:06d}", recs[i]["ticket_id"], ENV_MODE, "rev_human_01", 1 if i % 4 != 0 else 0, 0 if i % 4 != 0 else 1, recs[i]["created_at"]),
            )
        conn.execute("COMMIT")

        results = {}
        iters = 30
        for q in queries:
            plan_before = _query_plan_summary(conn, q["sql"], q["params"])
            lats_before = []
            for _ in range(iters):
                t0 = time.perf_counter()
                if q["kind"] == "write":
                    conn.execute("BEGIN IMMEDIATE")
                    conn.execute(q["sql"], q["params"])
                    conn.execute("ROLLBACK")
                else:
                    conn.execute(q["sql"], q["params"]).fetchall()
                lats_before.append((time.perf_counter() - t0) * 1000.0)
            results[q["id"]] = {
                "before_plan": plan_before,
                "before_p50_ms": _percentile(sorted(lats_before), 50.0),
                "before_p95_ms": _percentile(sorted(lats_before), 95.0),
            }

        # Apply proposed indexes and ANALYZE
        idx_t0 = time.perf_counter()
        conn.executescript(PROPOSED_INDEXES_DDL)
        conn.execute("ANALYZE;")
        idx_build_ms = round((time.perf_counter() - idx_t0) * 1000.0, 3)

        storage_before_after = _db_sizes_mb(db)
        for q in queries:
            plan_after = _query_plan_summary(conn, q["sql"], q["params"])
            lats_after = []
            for _ in range(iters):
                t0 = time.perf_counter()
                if q["kind"] == "write":
                    conn.execute("BEGIN IMMEDIATE")
                    conn.execute(q["sql"], q["params"])
                    conn.execute("ROLLBACK")
                else:
                    conn.execute(q["sql"], q["params"]).fetchall()
                lats_after.append((time.perf_counter() - t0) * 1000.0)
            results[q["id"]]["after_plan"] = plan_after
            results[q["id"]]["after_p50_ms"] = _percentile(sorted(lats_after), 50.0)
            results[q["id"]]["after_p95_ms"] = _percentile(sorted(lats_after), 95.0)
            b = results[q["id"]]["before_p50_ms"]
            a = results[q["id"]]["after_p50_ms"]
            results[q["id"]]["speedup_x_p50"] = round(b / max(1e-6, a), 2)
        conn.close()

    return {
        "rows_predictions": n,
        "rows_reviews": 500,
        "iterations_per_query": iters,
        "index_build_plus_analyze_ms": idx_build_ms,
        "storage_after_indexes": storage_before_after,
        "queries": results,
    }


def run_audit_chain_study() -> Dict[str, Any]:
    """Measure hash-chain write overhead and full verification latency/memory at 100, 1,000, 5,000 rows."""
    sizes = [100, 1000, 5000]
    base_dt = datetime(2026, 12, 4, 0, 0, 0, tzinfo=timezone.utc)
    out: Dict[str, Any] = {}

    for n in sizes:
        rng = random.Random(777 + n)
        recs = [_make_record(i, base_dt, rng) for i in range(n)]
        with tempfile.TemporaryDirectory() as td:
            db_no_audit = Path(td) / "no_audit.sqlite3"
            db_audit = Path(td) / "with_audit.sqlite3"
            _init_db_file(db_no_audit, tuned=True, with_indexes=True)
            _init_db_file(db_audit, tuned=True, with_indexes=True)

            # Median of 3 runs to suppress transient Windows NTFS/WAL flush jitter
            no_audit_runs: List[float] = []
            with_audit_runs: List[float] = []
            sz_no_audit: Dict[str, float] = {}
            sz_audit: Dict[str, float] = {}
            for _ in range(3):
                db_na = Path(td) / f"no_audit_{uuid.uuid4().hex[:6]}.sqlite3"
                db_wa = Path(td) / f"with_audit_{uuid.uuid4().hex[:6]}.sqlite3"
                _init_db_file(db_na, tuned=True, with_indexes=True)
                _init_db_file(db_wa, tuned=True, with_indexes=True)

                cn0 = _open_tuned(db_na)
                t0 = time.perf_counter()
                cn0.execute("BEGIN IMMEDIATE")
                for r in recs:
                    _insert_record(cn0, r, with_audit=False)
                cn0.execute("COMMIT")
                no_audit_runs.append(time.perf_counter() - t0)
                sz_no_audit = _db_sizes_mb(db_na)
                cn0.close()

                cn1 = _open_tuned(db_wa)
                t1 = time.perf_counter()
                cn1.execute("BEGIN IMMEDIATE")
                for r in recs:
                    _insert_record(cn1, r, with_audit=True, cached_prev_hash=None)
                cn1.execute("COMMIT")
                with_audit_runs.append(time.perf_counter() - t1)
                sz_audit = _db_sizes_mb(db_wa)
                cn1.close()
                db_audit = db_wa

            no_audit_s = sorted(no_audit_runs)[1]
            with_audit_s = sorted(with_audit_runs)[1]

            # Verify both methods (3 reps median? do 3 reps for <=1000, 2 for 5000)
            gc.collect()
            vf_cur = _verify_chain_fetchall(db_audit)
            gc.collect()
            vf_str = _verify_chain_streaming(db_audit)

            out[str(n)] = {
                "batched_write_without_audit_ms": round(no_audit_s * 1000.0, 2),
                "batched_write_with_audit_ms": round(with_audit_s * 1000.0, 2),
                "audit_write_overhead_pct": round(((with_audit_s - no_audit_s) / max(1e-9, no_audit_s)) * 100.0, 2),
                "audit_per_row_overhead_us": round(((with_audit_s - no_audit_s) * 1e6) / n, 2),
                "storage_without_audit": sz_no_audit,
                "storage_with_audit": sz_audit,
                "verify_fetchall_current": vf_cur,
                "verify_streaming_cursor": vf_str,
            }
            print(
                f"[audit n={n}] write_overhead={out[str(n)]['audit_write_overhead_pct']}% "
                f"| verify_fetchall={vf_cur['latency_ms']}ms ({vf_cur['tracemalloc_peak_kb']} KB) "
                f"| verify_stream={vf_str['latency_ms']}ms ({vf_str['tracemalloc_peak_kb']} KB)",
                flush=True,
            )
    return out


def run_reliability_and_recovery_study() -> Dict[str, Any]:
    """Verify rollback recovery, WAL checkpointing (PASSIVE/TRUNCATE), online backup/restore, and tamper detection."""
    out: Dict[str, Any] = {}

    # 1. Crash/rollback atomicity + WAL reopen integrity
    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "rollback.sqlite3"
        recs, _ = _seed_records(db, 100, tuned=True, with_indexes=True)
        conn = _open_tuned(db)
        simulated_crash_ok = False
        try:
            conn.execute("BEGIN IMMEDIATE")
            bad = _make_record(99999, datetime(2026, 12, 5, tzinfo=timezone.utc), random.Random(9))
            _insert_record(conn, bad, with_audit=True)
            raise RuntimeError("Simulated mid-transaction crash")
        except RuntimeError:
            conn.execute("ROLLBACK")
            simulated_crash_ok = True
        conn.close()

        conn2 = _open_tuned(db)
        pred_cnt = int(conn2.execute("SELECT COUNT(*) FROM shadow_predictions").fetchone()[0])
        evt_cnt = int(conn2.execute("SELECT COUNT(*) FROM shadow_events").fetchone()[0])
        ic = conn2.execute("PRAGMA integrity_check;").fetchone()[0]
        conn2.close()
        vf = _verify_chain_streaming(db)
        out["rollback_and_reopen_recovery"] = {
            "simulated_crash_caught": simulated_crash_ok,
            "predictions_after_rollback": pred_cnt,
            "audit_events_after_rollback": evt_cnt,
            "no_orphaned_rows": (pred_cnt == 100 and evt_cnt == 100),
            "integrity_check": ic,
            "audit_chain_valid": vf["valid"],
        }

    # 2. WAL checkpoint behavior (PASSIVE vs TRUNCATE) at 5,000 rows
    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "ckpt.sqlite3"
        _seed_records(db, 5000, tuned=True, with_indexes=True)
        before_sz = _db_sizes_mb(db)
        conn = _open_tuned(db)
        t0 = time.perf_counter()
        p_res = conn.execute("PRAGMA wal_checkpoint(PASSIVE);").fetchone()
        p_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        after_passive_sz = _db_sizes_mb(db)

        t1 = time.perf_counter()
        t_res = conn.execute("PRAGMA wal_checkpoint(TRUNCATE);").fetchone()
        t_ms = round((time.perf_counter() - t1) * 1000.0, 3)
        after_truncate_sz = _db_sizes_mb(db)
        conn.close()
        out["wal_checkpoint_5000_rows"] = {
            "before_sizes": before_sz,
            "passive": {"busy": p_res[0], "log_frames": p_res[1], "checkpointed_frames": p_res[2], "latency_ms": p_ms, "sizes_after": after_passive_sz},
            "truncate": {"busy": t_res[0], "log_frames": t_res[1], "checkpointed_frames": t_res[2], "latency_ms": t_ms, "sizes_after": after_truncate_sz},
        }

    # 3. Online backup + restore + verification timing at 100 / 1,000 / 5,000 rows
    backup_results: Dict[str, Any] = {}
    for n in (100, 1000, 5000):
        with tempfile.TemporaryDirectory() as td:
            src_db = Path(td) / "src.sqlite3"
            bak_db = Path(td) / "backup.sqlite3"
            rst_db = Path(td) / "restored.sqlite3"
            _seed_records(src_db, n, tuned=True, with_indexes=True)
            t0 = time.perf_counter()
            with closing(sqlite3.connect(str(src_db), timeout=15.0)) as src, closing(
                sqlite3.connect(str(bak_db), timeout=15.0)
            ) as dst:
                src.backup(dst)
            backup_ms = round((time.perf_counter() - t0) * 1000.0, 3)

            t1 = time.perf_counter()
            with closing(sqlite3.connect(str(bak_db), timeout=15.0)) as src, closing(
                sqlite3.connect(str(rst_db), timeout=15.0)
            ) as dst:
                src.backup(dst)
            restore_ms = round((time.perf_counter() - t1) * 1000.0, 3)

            vf = _verify_chain_streaming(rst_db)
            backup_results[str(n)] = {
                "backup_ms": backup_ms,
                "restore_ms": restore_ms,
                "verify_ms": vf["latency_ms"],
                "total_roundtrip_ms": round(backup_ms + restore_ms + vf["latency_ms"], 3),
                "restored_valid": vf["valid"],
                "restored_entries": vf["entries"],
                "backup_size": _db_sizes_mb(bak_db),
            }
    out["online_backup_and_restore"] = backup_results

    # 4. Tamper detection (without triggers) vs immutability enforcement (with triggers)
    with tempfile.TemporaryDirectory() as td:
        db_no_trg = Path(td) / "no_trg.sqlite3"
        _seed_records(db_no_trg, 100, tuned=True, with_indexes=True)
        conn = _open_tuned(db_no_trg)
        conn.execute("UPDATE shadow_events SET details_json = '{\"tampered\":true}' WHERE seq = 42")
        conn.close()
        tamper_res = _verify_chain_streaming(db_no_trg)

        db_with_trg = Path(td) / "with_trg.sqlite3"
        _init_db_file(db_with_trg, tuned=True, with_indexes=True, with_triggers=True)
        conn_t = _open_tuned(db_with_trg)
        conn_t.execute("BEGIN IMMEDIATE")
        _insert_record(conn_t, _make_record(0, datetime(2026, 12, 5, tzinfo=timezone.utc), random.Random(1)), with_audit=True)
        conn_t.execute("COMMIT")
        upd_blocked = False
        del_blocked = False
        try:
            conn_t.execute("UPDATE shadow_events SET details_json = '{}' WHERE seq = 1")
        except sqlite3.IntegrityError:
            upd_blocked = True
        try:
            conn_t.execute("DELETE FROM shadow_events WHERE seq = 1")
        except sqlite3.IntegrityError:
            del_blocked = True
        conn_t.close()

        out["tamper_detection_and_immutability"] = {
            "without_triggers_tamper_allowed": True,
            "chain_verifier_caught_tamper": (not tamper_res["valid"]),
            "caught_at_index": tamper_res["broken_at_index"],
            "with_triggers_update_blocked": upd_blocked,
            "with_triggers_delete_blocked": del_blocked,
        }

    return out


async def _run_live_asgi_check() -> Dict[str, Any]:
    """Quick reproducible in-process ASGI check on current HEAD using isolated temp SQLite WAL."""
    import httpx

    # Save & restore env cleanly BEFORE importing api.main (which validates config at import time)
    old_env = {k: os.environ.get(k) for k in ("NEXUS_ENV", "NEXUS_ADMIN_KEY", "NEXUS_FALLBACK_ONLY", "NEXUS_SHADOW_LOG_DIR")}
    os.environ["NEXUS_ENV"] = "test"
    os.environ["NEXUS_ADMIN_KEY"] = "nexus-test-environment-key-min-32-chars-long"
    os.environ["NEXUS_FALLBACK_ONLY"] = "true"
    headers = {"Authorization": f"Bearer {os.environ['NEXUS_ADMIN_KEY']}"}

    from src.utils.config import reload_config
    reload_config()
    from api.main import app
    from api.shadow import reset_shadow_pipeline, set_shadow_pipeline
    from src.pilot.shadow_pipeline import ShadowPipeline

    # Relax rate limiter for benchmark only using the repository's public helper
    from api.middleware import reset_active_rate_limiter
    if app.middleware_stack is None:
        app.middleware_stack = app.build_middleware_stack()
    reset_active_rate_limiter(limit_per_minute=10000)

    results = []
    try:
        with tempfile.TemporaryDirectory() as td:
            os.environ["NEXUS_SHADOW_LOG_DIR"] = td
            pipe = ShadowPipeline(
                predictor_fn=None,
                audit_log_path=str(Path(td) / "esc.jsonl"),
                predictions_log_path=str(Path(td) / "pred.jsonl"),
                reviews_log_path=str(Path(td) / "rev.jsonl"),
                db_path=str(Path(td) / "shadow_store.sqlite3"),
                environment_mode="LOCAL_SIMULATION",
                authorization_granted=False,
                pseudonymize=True,
                hmac_salt="local-bench-ephemeral-hmac-salt-min-32-chars",
            )
            set_shadow_pipeline(pipe)
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                async def _bench(name: str, method: str, url: str, payloads: List[Optional[Dict[str, Any]]], conc: int, warmup: int) -> Dict[str, Any]:
                    # Warmup with distinct IDs so timed requests never hit idempotency cache drops
                    for w in range(warmup):
                        if method == "GET":
                            await client.get(url, headers=headers)
                        else:
                            wp = dict(payloads[w % len(payloads)] or {})
                            if "ticket_id" in wp:
                                wp["ticket_id"] = f"warmup_{name}_{w}"
                            await client.post(url, json=wp, headers=headers)
                    sem = asyncio.Semaphore(conc)
                    lats: List[float] = []
                    errs = 0
                    statuses: Dict[str, int] = {}

                    async def _one(i: int) -> None:
                        nonlocal errs
                        async with sem:
                            p = payloads[i % len(payloads)]
                            t0 = time.perf_counter()
                            try:
                                if method == "GET":
                                    resp = await client.get(url, headers=headers)
                                else:
                                    resp = await client.post(url, json=p, headers=headers)
                                dt = (time.perf_counter() - t0) * 1000.0
                                sk = str(resp.status_code)
                                statuses[sk] = statuses.get(sk, 0) + 1
                                if resp.status_code == 200:
                                    lats.append(dt)
                                else:
                                    errs += 1
                            except Exception:
                                errs += 1

                    wt0 = time.perf_counter()
                    await asyncio.gather(*[_one(i) for i in range(len(payloads))])
                    wall = time.perf_counter() - wt0
                    st = _stats(lats, wall, errs, len(payloads))
                    st["scenario"] = name
                    st["concurrency"] = conc
                    st["warmup_excluded"] = warmup
                    st["status_counts"] = statuses
                    return st

                results.append(await _bench("get_health_c1", "GET", "/health", [None] * 60, 1, 10))
                pred_bodies = [
                    {"text": "My payment failed twice on order 12345 and amount was deducted."},
                    {"text": "मेरा ऑर्डर अभी तक डिलीवर नहीं हुआ है, कृपया मदद करें।"},
                    {"text": "Mera refund abhi tak nahi aaya bhai, please urgent check karo."},
                ]
                results.append(await _bench("post_predict_fallback_c1", "POST", "/predict", pred_bodies * 20, 1, 9))
                shadow_bodies_c1 = [
                    {"ticket_id": f"bench_c1_{i}", "text": pred_bodies[i % 3]["text"], "process_immediately": True}
                    for i in range(40)
                ]
                results.append(await _bench("post_shadow_ingest_c1", "POST", "/shadow/ingest", shadow_bodies_c1, 1, 6))
                shadow_bodies_c4 = [
                    {"ticket_id": f"bench_c4_{i}", "text": pred_bodies[i % 3]["text"], "process_immediately": True}
                    for i in range(40)
                ]
                results.append(await _bench("post_shadow_ingest_c4", "POST", "/shadow/ingest", shadow_bodies_c4, 4, 6))
            chain_verify = pipe.verify_audit_chain()
            wal_sizes = _db_sizes_mb(Path(td) / "shadow_store.sqlite3")
    finally:
        reset_shadow_pipeline()
        reset_active_rate_limiter(limit_per_minute=120)
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    return {"asgi_scenarios": results, "audit_chain_verification": chain_verify, "storage": wal_sizes}


def main() -> None:
    proc = psutil.Process(os.getpid())
    print("=== NEXUS-SLM SQLite & WAL Optimization Study ===", flush=True)

    # Capture environment and pragma snapshots
    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "pragma_probe.sqlite3"
        _init_db_file(db, tuned=False)
        cn_b = _open_baseline(db)
        baseline_pragmas = _read_pragma_snapshot(cn_b)
        compile_opts = [
            r[0]
            for r in cn_b.execute("PRAGMA compile_options;").fetchall()
            if any(k in r[0] for k in ("WAL", "MMAP", "THREADSAFE", "SYNCHRONOUS", "JSON", "FTS5"))
        ]
        cn_b.close()

        cn_t = _open_tuned(db)
        tuned_pragmas = _read_pragma_snapshot(cn_t)
        cn_t.close()

    env_info = {
        "python_version": platform.python_version(),
        "sqlite_version": sqlite3.sqlite_version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count_logical": os.cpu_count(),
        "cpu_count_physical": psutil.cpu_count(logical=False),
        "ram_total_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "ram_available_gb": round(psutil.virtual_memory().available / (1024**3), 2),
        "sqlite_compile_options_relevant": compile_opts,
    }

    print("[1/6] Running scale study (100 / 1,000 / 5,000 rows)...", flush=True)
    scale_study = run_scale_study(proc)

    print("[2/6] Running concurrency study (c=1, 2, 4, 8)...", flush=True)
    concurrency_study = run_concurrency_study(proc)

    print("[3/6] Running mixed 80% read / 20% write study...", flush=True)
    mixed_rw_study = run_mixed_rw_study(proc)

    print("[4/6] Running EXPLAIN QUERY PLAN and index speedup study (5,000 rows)...", flush=True)
    query_plan_study = run_query_plans_and_index_study()

    print("[5/6] Running audit hash-chain overhead and verification study...", flush=True)
    audit_chain_study = run_audit_chain_study()

    print("[6/6] Running rollback, checkpoint, backup/restore, tamper, and live ASGI check...", flush=True)
    reliability_study = run_reliability_and_recovery_study()
    live_asgi = asyncio.run(_run_live_asgi_check())

    # Include delta comparison vs existing live_closure_benchmark.json if present
    prev_live_ref = None
    if LIVE_CLOSURE_JSON.exists():
        prev_data = json.loads(LIVE_CLOSURE_JSON.read_text(encoding="utf-8"))
        prev_live_ref = {
            "generated_at_utc": prev_data.get("generated_at_utc"),
            "scenarios": prev_data.get("asgi_scenarios", []),
        }

    report = {
        "schema_version": "nexus_db_wal_optimization_study_v1",
        "generated_at_utc": _utc_now_iso(),
        "measurement_scope": "local_temp_sqlite_wal_benchmark_and_in_process_asgi",
        "disclaimer": (
            "Measured locally on Windows CPU using isolated tempfile.TemporaryDirectory() SQLite WAL databases. "
            "Not a networked multi-node production SLA claim. Zero repository database files were mutated."
        ),
        "environment": env_info,
        "pragma_comparison": {
            "baseline_shadow_pipeline": baseline_pragmas,
            "tuned_sqlite_wal": tuned_pragmas,
        },
        "scale_study": scale_study,
        "concurrency_study": concurrency_study,
        "mixed_read_write_80_20_study": mixed_rw_study,
        "query_plans_and_index_study": query_plan_study,
        "audit_chain_study": audit_chain_study,
        "reliability_and_recovery": reliability_study,
        "live_asgi_check_current_head": live_asgi,
        "reference_live_closure_benchmark": prev_live_ref,
    }

    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved report -> {OUTPUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
