"""Production shadow inference pipeline for NEXUS-SLM pilot execution.

Provides failure-isolated, asynchronous, non-blocking mirror of production tickets.
Guarantees:
1. Zero automated execution of consequential customer-facing actions.
2. Complete failure isolation (timeouts, malformed outputs, and crashes never interrupt primary triage).
3. PII and secret sanitization prior to inference and observability logging.
4. Persistent HMAC-SHA256 pseudonymization & webhook signature verification (fail-closed in staging/prod).
5. Transactional SQLite persistence (`shadow_store.sqlite3`) + atomic JSONL sync + hash-chained audit trail.
6. Environment separation across LOCAL_SIMULATION, AUTHORIZED_STAGING, and AUTHORIZED_PRODUCTION_SHADOW.
7. Privacy-preserving operational observability and bounded retention purging.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import math
import os
import re
import secrets
import sqlite3
import threading
import time
import uuid
from collections import Counter, OrderedDict, deque
from contextlib import closing, contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Iterator, List, Optional, Tuple

import psutil

from src.inference.policy import HumanEscalationPolicy
from src.inference.rules import get_fallback_prediction
from src.pilot.privacy_redactor import PrivacyRedactor
from src.utils.config import VALID_PILOT_ENVIRONMENTS, validate_hmac_secret
from src.utils.constants import CATEGORIES, LANGUAGES, PRIORITIES
from src.utils.logger import get_logger

logger = get_logger(__name__)

VALID_PILOT_ENVIRONMENT_MODES = VALID_PILOT_ENVIRONMENTS

# Normalized reference category prior (uniform prior across 14 classes until empirical window stabilizes)
DEFAULT_CATEGORY_PRIOR: Dict[str, float] = {cat: 1.0 / len(CATEGORIES) for cat in CATEGORIES}

_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _percentile(sorted_vals: List[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return round(float(sorted_vals[0]), 2)
    idx = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return round(float(sorted_vals[lo]), 2)
    frac = idx - lo
    return round(float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac), 2)


def _compute_psi(expected: Dict[str, float], actual_counts: Counter, labels: List[str]) -> Optional[float]:
    total = sum(actual_counts.values())
    if total < 20:
        return None
    eps = 1e-6
    psi = 0.0
    for lbl in labels:
        e = max(eps, float(expected.get(lbl, eps)))
        a = max(eps, float(actual_counts.get(lbl, 0)) / float(total))
        psi += (a - e) * math.log(a / e)
    return round(float(psi), 4)


class ShadowPipeline:
    """Asynchronous, failure-isolated, SQLite-persisted shadow pilot inference runner."""

    def __init__(
        self,
        predictor_fn: Optional[Callable[[str], Any]] = None,
        max_queue_size: int = 500,
        timeout_seconds: float = 3.0,
        dedup_cache_size: int = 10000,
        audit_log_path: str = "experiments/artifacts/shadow_escalations.jsonl",
        predictions_log_path: str = "experiments/artifacts/shadow_predictions.jsonl",
        reviews_log_path: str = "experiments/artifacts/shadow_reviews.jsonl",
        sampling_rate: float = 1.0,
        pseudonymize: bool = False,
        hmac_salt: Optional[str] = None,
        model_version: str = "nexus-v5",
        dataset_version: str = "dataset_v5",
        environment_mode: Optional[str] = None,
        authorization_granted: bool = False,
        telemetry_window_size: int = 2000,
        hmac_key_version: Optional[str] = None,
        previous_hmac_salt: Optional[str] = None,
        require_persistent_hmac: Optional[bool] = None,
        db_path: Optional[str] = None,
        max_inference_retries: int = 0,
    ):
        self.predictor_fn = predictor_fn
        self.max_queue_size = max(1, int(max_queue_size))
        self.timeout_seconds = max(0.05, float(timeout_seconds))
        self.dedup_cache_size = max(1, int(dedup_cache_size))
        self.sampling_rate = max(0.0, min(1.0, float(sampling_rate)))
        self.pseudonymize = bool(pseudonymize)
        self.model_version = model_version
        self.dataset_version = dataset_version
        self.max_inference_retries = max(0, min(2, int(max_inference_retries)))

        env_raw = environment_mode or os.getenv("NEXUS_PILOT_ENVIRONMENT_MODE") or "LOCAL_SIMULATION"
        env_mode = env_raw.strip().upper()
        if env_mode not in VALID_PILOT_ENVIRONMENT_MODES:
            raise ValueError(f"Invalid environment_mode '{env_mode}'. Must be one of {VALID_PILOT_ENVIRONMENT_MODES}")
        self.environment_mode = env_mode
        self.authorization_granted = bool(authorization_granted)

        # Resolve persistent HMAC secret management (fail-closed in staging/production or when required)
        strict_hmac_env = os.environ.get("NEXUS_PILOT_REQUIRE_PERSISTENT_HMAC", "").strip().lower() in {
            "1",
            "true",
            "yes",
        }
        enforce_persistent = (
            bool(require_persistent_hmac)
            if require_persistent_hmac is not None
            else (
                self.environment_mode in {"AUTHORIZED_STAGING", "AUTHORIZED_PRODUCTION_SHADOW"}
                or self.authorization_granted
                or strict_hmac_env
            )
        )
        self.hmac_key_version = (
            hmac_key_version or os.environ.get("NEXUS_PILOT_HMAC_KEY_VERSION", "v1")
        ).strip() or "v1"

        supplied_salt = (hmac_salt if hmac_salt is not None else os.environ.get("NEXUS_PILOT_HMAC_SALT", "")).strip()
        if enforce_persistent:
            validated_salt = validate_hmac_secret(supplied_salt, context=self.environment_mode)
            self._hmac_salt = validated_salt.encode("utf-8")
            self.hmac_salt_source = "explicit_arg" if hmac_salt is not None else "env_persistent"
            self.is_persistent_hmac = True
        elif supplied_salt:
            self._hmac_salt = supplied_salt.encode("utf-8")
            self.hmac_salt_source = "explicit_arg" if hmac_salt is not None else "env_persistent"
            self.is_persistent_hmac = len(supplied_salt) >= 16
        else:
            # Permitted strictly for isolated LOCAL_SIMULATION runs when no secret is supplied
            self._hmac_salt = secrets.token_hex(16).encode("utf-8")
            self.hmac_salt_source = "ephemeral_local_simulation_only"
            self.is_persistent_hmac = False
            logger.warning(
                "ShadowPipeline initialized with ephemeral local HMAC salt (%s mode); prohibited in staging/production.",
                self.environment_mode,
            )

        prev_salt_raw = (
            previous_hmac_salt
            if previous_hmac_salt is not None
            else os.environ.get("NEXUS_PILOT_HMAC_SALT_PREVIOUS", "")
        ).strip()
        self._previous_hmac_salt: Optional[bytes] = prev_salt_raw.encode("utf-8") if prev_salt_raw else None

        self.audit_log_path = Path(audit_log_path)
        self.predictions_log_path = Path(predictions_log_path)
        self.reviews_log_path = Path(reviews_log_path)
        self.audit_log_path.parent.mkdir(parents=True, exist_ok=True)
        self.predictions_log_path.parent.mkdir(parents=True, exist_ok=True)
        self.reviews_log_path.parent.mkdir(parents=True, exist_ok=True)

        self.db_path = Path(db_path) if db_path else (self.predictions_log_path.parent / "shadow_store.sqlite3")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self.queue: asyncio.Queue = asyncio.Queue(maxsize=self.max_queue_size)
        self._dedup_cache: OrderedDict[str, float] = OrderedDict()
        self._dedup_lock = threading.Lock()
        self._log_lock = threading.RLock()
        self._sqlite_synchronous = os.environ.get("NEXUS_SHADOW_SQLITE_SYNCHRONOUS", "NORMAL").strip().upper()
        if self._sqlite_synchronous not in {"OFF", "NORMAL", "FULL", "EXTRA"}:
            self._sqlite_synchronous = "NORMAL"
        self._persistent_conn_enabled = os.environ.get("NEXUS_SHADOW_PERSISTENT_CONN", "false").strip().lower() in {
            "1",
            "true",
            "yes",
        }
        self._local = threading.local()
        self._open_conns: List[sqlite3.Connection] = []
        self._conns_lock = threading.Lock()
        self._is_running = False
        self._latencies_ms: Deque[float] = deque(maxlen=telemetry_window_size)
        self._confidences: Deque[float] = deque(maxlen=telemetry_window_size)
        self._uncertainties: Deque[float] = deque(maxlen=telemetry_window_size)
        self._category_counts: Counter = Counter()
        self._priority_counts: Counter = Counter()
        self._language_counts: Counter = Counter()
        self._confidence_bins: Counter = Counter()
        self._last_processed_at: Optional[str] = None

        # Operational metrics counters (isolated per environment_mode)
        self.metrics: Dict[str, int] = {
            "total_ingested": 0,
            "authorized_requests": 0,
            "valid_requests": 0,
            "rejected_requests": 0,
            "sampled_out": 0,
            "processed_success": 0,
            "duplicates_dropped": 0,
            "idempotent_replays": 0,
            "backpressure_drops": 0,
            "timeouts": 0,
            "errors": 0,
            "unsupported_inputs": 0,
            "escalations_logged": 0,
            "reviews_logged": 0,
            "human_overrides": 0,
            "audit_write_failures": 0,
            "prediction_write_failures": 0,
            "db_write_failures": 0,
        }

        self._init_db()
        self._hydrate_state_from_db()

    # ==========================================================================
    # 0. TRANSACTIONAL SQLITE STORAGE & RESTART RECOVERY
    # ==========================================================================
    def _configure_conn(self, conn: sqlite3.Connection, *, set_wal: bool = False) -> None:
        conn.row_factory = sqlite3.Row
        if set_wal:
            conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=15000;")
        conn.execute(f"PRAGMA synchronous={self._sqlite_synchronous};")
        conn.execute("PRAGMA temp_store=MEMORY;")
        conn.execute("PRAGMA cache_size=-32000;")
        conn.execute("PRAGMA mmap_size=268435456;")

    def close(self) -> None:
        """Close any cached thread-local SQLite connections cleanly."""
        with self._conns_lock:
            for c in self._open_conns:
                try:
                    c.close()
                except sqlite3.Error:
                    pass
            self._open_conns.clear()
        self._local = threading.local()

    @contextmanager
    def _connect(self, *, set_wal: bool = False) -> Iterator[sqlite3.Connection]:
        if self._persistent_conn_enabled and not set_wal:
            conn: Optional[sqlite3.Connection] = getattr(self._local, "conn", None)
            if conn is None:
                conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
                self._configure_conn(conn, set_wal=False)
                with self._conns_lock:
                    self._open_conns.append(conn)
                self._local.conn = conn
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            return

        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        self._configure_conn(conn, set_wal=set_wal)
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect(set_wal=True) as conn:
            conn.executescript(
                """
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
            )
            existing_cols = {
                str(r["name"]) for r in conn.execute("PRAGMA table_info(shadow_reviews)").fetchall()
            }
            if "disagreement_reason" not in existing_cols:
                conn.execute("ALTER TABLE shadow_reviews ADD COLUMN disagreement_reason TEXT")
            if "escalated_to_lead" not in existing_cols:
                conn.execute("ALTER TABLE shadow_reviews ADD COLUMN escalated_to_lead INTEGER NOT NULL DEFAULT 0")
            # Secondary indexes & audit-log immutability triggers (Agent 6 DB/WAL optimization study)
            conn.executescript(
                """
                CREATE INDEX IF NOT EXISTS idx_shadow_preds_env_created
                    ON shadow_predictions(environment_mode, created_at);
                CREATE INDEX IF NOT EXISTS idx_shadow_preds_env_review
                    ON shadow_predictions(environment_mode, review_status, created_at);
                CREATE INDEX IF NOT EXISTS idx_shadow_preds_idem
                    ON shadow_predictions(idempotency_key);
                CREATE INDEX IF NOT EXISTS idx_shadow_preds_ticket_env
                    ON shadow_predictions(ticket_id, environment_mode);
                CREATE INDEX IF NOT EXISTS idx_shadow_reviews_env_created
                    ON shadow_reviews(environment_mode, created_at);
                CREATE INDEX IF NOT EXISTS idx_shadow_escalations_env_created
                    ON shadow_escalations(environment_mode, created_at);
                CREATE TRIGGER IF NOT EXISTS trg_shadow_events_no_update
                BEFORE UPDATE ON shadow_events
                BEGIN
                    SELECT RAISE(ABORT, 'shadow_events audit log is append-only');
                END;
                CREATE TRIGGER IF NOT EXISTS trg_shadow_events_no_delete
                BEFORE DELETE ON shadow_events
                BEGIN
                    SELECT RAISE(ABORT, 'shadow_events audit log is append-only');
                END;
                """
            )

    def _append_audit_event(
        self,
        conn: sqlite3.Connection,
        event_type: str,
        ticket_id: Optional[str],
        details: Dict[str, Any],
    ) -> str:
        # Acquire SQLite write lock before reading chain head to eliminate concurrent prev_hash fork races.
        if not conn.in_transaction:
            conn.execute("BEGIN IMMEDIATE")
        row = conn.execute("SELECT entry_hash FROM shadow_events ORDER BY seq DESC LIMIT 1").fetchone()
        prev_hash = row["entry_hash"] if row else ("0" * 64)
        ts = _utc_now_iso()
        payload = {
            "timestamp_utc": ts,
            "environment_mode": self.environment_mode,
            "event_type": event_type,
            "ticket_id": ticket_id,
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
            (ts, self.environment_mode, event_type, ticket_id, json.dumps(details, ensure_ascii=False), prev_hash, entry_hash),
        )
        return entry_hash

    def verify_audit_chain(self) -> Dict[str, Any]:
        """Verify tamper evidence across the SQLite shadow_events hash chain (O(1) streaming RAM)."""
        expected_prev = "0" * 64
        count = 0
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT timestamp_utc, environment_mode, event_type, ticket_id, details_json, prev_hash, entry_hash "
                "FROM shadow_events ORDER BY seq ASC"
            )
            for idx, r in enumerate(cur):
                count += 1
                if not hmac.compare_digest(str(r["prev_hash"]), expected_prev):
                    return {"valid": False, "entries": count, "broken_at_index": idx}
                payload = {
                    "timestamp_utc": r["timestamp_utc"],
                    "environment_mode": r["environment_mode"],
                    "event_type": r["event_type"],
                    "ticket_id": r["ticket_id"],
                    "details": json.loads(r["details_json"]),
                    "prev_hash": r["prev_hash"],
                }
                computed = hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()
                if not hmac.compare_digest(computed, str(r["entry_hash"])):
                    return {"valid": False, "entries": count, "broken_at_index": idx}
                expected_prev = str(r["entry_hash"])
        return {"valid": True, "entries": count, "head_hash": expected_prev}

    def _hydrate_state_from_db(self) -> None:
        """Restore persisted telemetry counters and dedup keys strictly for this environment_mode."""
        try:
            with self._connect() as conn:
                pred_rows = conn.execute(
                    "SELECT * FROM shadow_predictions WHERE environment_mode = ? ORDER BY rowid ASC",
                    (self.environment_mode,),
                ).fetchall()
                rev_rows = conn.execute(
                    "SELECT agreed_with_prediction FROM shadow_reviews WHERE environment_mode = ?",
                    (self.environment_mode,),
                ).fetchall()
        except sqlite3.Error as exc:
            self.metrics["db_write_failures"] += 1
            logger.error("Failed to hydrate shadow state from SQLite: %s", exc)
            return

        for r in pred_rows:
            idem = r["idempotency_key"]
            if len(self._dedup_cache) >= self.dedup_cache_size:
                self._dedup_cache.popitem(last=False)
            self._dedup_cache[idem] = time.time()

            st = r["status"]
            if st == "COMPLETED":
                self.metrics["processed_success"] += 1
            elif st == "TIMEOUT":
                self.metrics["timeouts"] += 1
            else:
                self.metrics["errors"] += 1
            if not bool(r["output_validity"]):
                self.metrics["unsupported_inputs"] += 1
            if bool(r["requires_human"]):
                self.metrics["escalations_logged"] += 1

            self._record_telemetry(
                {
                    "latency_ms": r["latency_ms"],
                    "confidence": r["confidence"],
                    "predicted_category": r["predicted_category"],
                    "predicted_priority": r["predicted_priority"],
                    "predicted_language": r["predicted_language"],
                    "timestamp": r["created_at"],
                }
            )

        for rv in rev_rows:
            self.metrics["reviews_logged"] += 1
            if not bool(rv["agreed_with_prediction"]):
                self.metrics["human_overrides"] += 1

    # ==========================================================================
    # 1. HMAC PSEUDONYMIZATION, SIGNATURE VERIFICATION & KEY ROTATION
    # ==========================================================================
    @staticmethod
    def _hmac_digest(key: bytes, message: str) -> str:
        return hmac.new(key, message.encode("utf-8"), hashlib.sha256).hexdigest()

    def pseudonymize_ticket_id(self, raw_ticket_id: str) -> str:
        """Compute deterministic salted HMAC-SHA256 pseudonym for partner ticket IDs."""
        digest = self._hmac_digest(self._hmac_salt, raw_ticket_id)
        return f"anon_{digest[:24]}"

    def verify_ticket_pseudonym(self, raw_ticket_id: str, candidate_pseudonym: str) -> Dict[str, Any]:
        """Constant-time verification against current and optional previous rotation key."""
        expected_cur = self.pseudonymize_ticket_id(raw_ticket_id)
        if hmac.compare_digest(expected_cur, candidate_pseudonym):
            return {"matched": True, "key_version": self.hmac_key_version, "rotated_previous": False}
        if self._previous_hmac_salt is not None:
            expected_prev = f"anon_{self._hmac_digest(self._previous_hmac_salt, raw_ticket_id)[:24]}"
            if hmac.compare_digest(expected_prev, candidate_pseudonym):
                return {"matched": True, "key_version": "previous", "rotated_previous": True}
        return {"matched": False, "key_version": self.hmac_key_version, "rotated_previous": False}

    def compute_payload_signature(self, ticket_id: str, text: str, timestamp: str = "") -> str:
        """Compute canonical HMAC-SHA256 signature (`v1=<hex>`) for inbound shadow webhook verification."""
        canonical = f"{ticket_id}\n{timestamp}\n{text}"
        return f"{self.hmac_key_version}={self._hmac_digest(self._hmac_salt, canonical)}"

    def verify_payload_signature(self, ticket_id: str, text: str, signature: str, timestamp: str = "") -> bool:
        """Verify inbound webhook signature in constant time (supports active & previous rotation keys)."""
        if not signature or not signature.strip():
            return False
        sig = signature.strip()
        canonical = f"{ticket_id}\n{timestamp}\n{text}"
        cur_sig = f"{self.hmac_key_version}={self._hmac_digest(self._hmac_salt, canonical)}"
        cur_raw = self._hmac_digest(self._hmac_salt, canonical)
        if hmac.compare_digest(sig, cur_sig) or hmac.compare_digest(sig, cur_raw):
            return True
        if self._previous_hmac_salt is not None:
            prev_raw = self._hmac_digest(self._previous_hmac_salt, canonical)
            if hmac.compare_digest(sig, f"previous={prev_raw}") or hmac.compare_digest(sig, prev_raw):
                return True
            prefix, sep, digest_part = sig.partition("=")
            if sep == "=" and re.match(r"^v\d+$", prefix) and hmac.compare_digest(digest_part, prev_raw):
                return True
        return False

    # ==========================================================================
    # 2. SAFETY ENFORCEMENT — ZERO CUSTOMER ACTION CAPABILITY
    # ==========================================================================
    def execute_customer_action(self, *args, **kwargs):
        """Strict safety invariant: shadow pipeline is structurally barred from fulfilling actions."""
        raise PermissionError(
            "CRITICAL SAFETY VIOLATION: NEXUS-SLM is operating in shadow mode. "
            "Autonomous execution of customer-impacting actions is prohibited."
        )

    # ==========================================================================
    # 3. INGESTION, VALIDATION, IDEMPOTENCY & DEDUPLICATION (NON-BLOCKING)
    # ==========================================================================
    def _is_idempotent_duplicate_in_db(self, idempotency_key: str) -> bool:
        try:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT 1 FROM shadow_predictions WHERE environment_mode = ? AND idempotency_key = ? LIMIT 1",
                    (self.environment_mode, idempotency_key),
                ).fetchone()
                return row is not None
        except sqlite3.Error as exc:
            self.metrics["db_write_failures"] += 1
            logger.error("SQLite idempotency lookup failed: %s", exc)
            return False

    def ingest_ticket(
        self,
        ticket_id: str,
        text: str,
        metadata: Optional[Dict[str, Any]] = None,
        idempotency_key: Optional[str] = None,
    ) -> Tuple[str, bool]:
        """
        Validate, redact, deduplicate, and enqueue a shadow ticket without blocking.
        Returns (status_code, accepted_bool).
        """
        self.metrics["total_ingested"] += 1

        # Fail-closed authorization guard: staging/production ingestion requires explicit authorization
        if self.environment_mode in {"AUTHORIZED_STAGING", "AUTHORIZED_PRODUCTION_SHADOW"} and not self.authorization_granted:
            self.metrics["rejected_requests"] += 1
            logger.warning(
                "Shadow ingestion blocked (fail-closed): %s requires authorization_granted=True.",
                self.environment_mode,
            )
            return "AUTHORIZATION_REQUIRED", False

        if (
            not isinstance(ticket_id, str)
            or not isinstance(text, str)
            or not ticket_id.strip()
            or len(ticket_id.strip()) > 128
            or _CONTROL_CHAR_RE.search(ticket_id)
            or not text.strip()
            or "\x00" in text
        ):
            self.metrics["rejected_requests"] += 1
            logger.warning("Rejected invalid shadow ingestion payload in %s.", self.environment_mode)
            return "INVALID_INPUT", False

        clean_tid = ticket_id.strip()
        self.metrics["authorized_requests"] += 1
        self.metrics["valid_requests"] += 1
        effective_id = self.pseudonymize_ticket_id(clean_tid) if self.pseudonymize else clean_tid

        if self.sampling_rate < 1.0:
            bucket = int(hashlib.sha256(effective_id.encode("utf-8")).hexdigest()[:8], 16) / float(0xFFFFFFFF)
            if bucket > self.sampling_rate:
                self.metrics["sampled_out"] += 1
                return "SAMPLED_OUT", False

        idem_raw = (
            idempotency_key.strip()
            if (isinstance(idempotency_key, str) and idempotency_key.strip())
            else f"{self.environment_mode}:{effective_id}:{text.strip()}"
        )
        content_hash = hashlib.sha256(idem_raw.encode("utf-8")).hexdigest()

        with self._dedup_lock:
            if content_hash in self._dedup_cache or self._is_idempotent_duplicate_in_db(content_hash):
                self.metrics["duplicates_dropped"] += 1
                self.metrics["idempotent_replays"] += 1
                logger.warning("Duplicate/idempotent shadow ticket dropped: %s", effective_id)
                return "DUPLICATE_DROPPED", False

            # PII / Secret Redaction prior to queue & storage
            redacted_text, redactions = PrivacyRedactor.redact_sensitive_data(text)
            sanitized_meta = (
                PrivacyRedactor.sanitize_metadata(metadata)
                if hasattr(PrivacyRedactor, "sanitize_metadata")
                else (metadata or {})
            )

            payload = {
                "record_id": f"shw_{uuid.uuid4().hex[:16]}",
                "idempotency_key": content_hash,
                "ticket_id": effective_id,
                "redacted_text": redacted_text,
                "metadata": sanitized_meta,
                "redaction_counts": redactions,
                "ingest_timestamp": _utc_now_iso(),
            }

            try:
                self.queue.put_nowait(payload)
            except asyncio.QueueFull:
                self.metrics["backpressure_drops"] += 1
                logger.error("Shadow queue overflow: dropping ticket %s to protect system stability.", effective_id)
                return "BACKPRESSURE_DROPPED", False

            # Record in dedup cache only after enqueue succeeds so dropped tickets can be retried cleanly.
            if len(self._dedup_cache) >= self.dedup_cache_size:
                self._dedup_cache.popitem(last=False)
            self._dedup_cache[content_hash] = time.time()
            return "ENQUEUED", True

    # ==========================================================================
    # 4. ASYNCHRONOUS INFERENCE WORKER WITH TIMEOUT, BOUNDED RETRY & ISOLATION
    # ==========================================================================
    def _persist_record_to_db(self, record: Dict[str, Any]) -> bool:
        try:
            with self._connect() as conn:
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
                        record["record_id"],
                        record["idempotency_key"],
                        record["ticket_id"],
                        record["environment_mode"],
                        record["hmac_key_version"],
                        record["model_version"],
                        record["dataset_version"],
                        record["status"],
                        record.get("inference_mode", "isolated_failure"),
                        record.get("predicted_category"),
                        record.get("predicted_priority"),
                        record.get("predicted_language"),
                        record.get("confidence"),
                        record.get("confidence_status"),
                        1 if record.get("output_validity", True) else 0,
                        1 if record.get("requires_human") else 0,
                        record.get("escalation_reason"),
                        record.get("safety_risk_tier"),
                        record.get("error_code"),
                        record.get("error_msg"),
                        record.get("latency_ms"),
                        record.get("processing_attempts", 1),
                        "PENDING_REVIEW",
                        record["timestamp"],
                    ),
                )
                if record.get("requires_human"):
                    conn.execute(
                        """
                        INSERT INTO shadow_escalations (
                            escalation_id, record_id, ticket_id, environment_mode,
                            escalation_reason, safety_risk_tier, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            f"esc_{uuid.uuid4().hex[:14]}",
                            record["record_id"],
                            record["ticket_id"],
                            record["environment_mode"],
                            str(record.get("escalation_reason") or "policy_escalation"),
                            str(record.get("safety_risk_tier") or "medium"),
                            record["timestamp"],
                        ),
                    )
                self._append_audit_event(
                    conn,
                    event_type=f"SHADOW_{record['status']}",
                    ticket_id=record["ticket_id"],
                    details={
                        "record_id": record["record_id"],
                        "requires_human": bool(record.get("requires_human")),
                        "output_validity": bool(record.get("output_validity", True)),
                        "attempts": record.get("processing_attempts", 1),
                    },
                )
            return True
        except sqlite3.Error as exc:
            self.metrics["db_write_failures"] += 1
            logger.error("Failed persisting shadow prediction to SQLite: %s", exc)
            return False

    async def process_item(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Processes a single shadow ticket with strict timeout, bounded retry, and failure isolation."""
        ticket_id = str(payload["ticket_id"])
        text = str(payload["redacted_text"])
        record_id = str(payload.get("record_id") or f"shw_{uuid.uuid4().hex[:16]}")
        idem_key = str(
            payload.get("idempotency_key")
            or hashlib.sha256(f"{self.environment_mode}:{ticket_id}:{text.strip()}".encode("utf-8")).hexdigest()
        )
        t0 = time.perf_counter()
        attempts = 0
        output_validity = True

        if self.predictor_fn is None:
            attempts = 1
            fb = get_fallback_prediction(text)
            pred_cat = fb["category"]
            pred_prio = fb["priority"]
            pred_lang = fb["language"]
            conf = fb.get("confidence")
            conf_status = "deterministic_fallback"
            inf_mode = "heuristic"
            latency = (time.perf_counter() - t0) * 1000
        else:
            last_error: Optional[Exception] = None
            pred = None
            timed_out = False
            while attempts <= self.max_inference_retries:
                attempts += 1
                try:
                    pred = await asyncio.wait_for(
                        asyncio.to_thread(self.predictor_fn, text),
                        timeout=self.timeout_seconds,
                    )
                    last_error = None
                    break
                except asyncio.TimeoutError:
                    timed_out = True
                    break
                except Exception as exc:
                    last_error = exc
                    if attempts > self.max_inference_retries:
                        break

            if timed_out:
                self.metrics["timeouts"] += 1
                logger.warning("Shadow inference timed out (> %.2fs) for %s", self.timeout_seconds, ticket_id)
                err_rec = {
                    "record_id": record_id,
                    "idempotency_key": idem_key,
                    "ticket_id": ticket_id,
                    "environment_mode": self.environment_mode,
                    "hmac_key_version": self.hmac_key_version,
                    "model_version": self.model_version,
                    "dataset_version": self.dataset_version,
                    "status": "TIMEOUT",
                    "inference_mode": "isolated_timeout",
                    "error_code": "INFERENCE_TIMEOUT",
                    "requires_human": True,
                    "escalation_reason": "inference_timeout_isolation",
                    "safety_risk_tier": "high",
                    "output_validity": False,
                    "processing_attempts": attempts,
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
                    "timestamp": _utc_now_iso(),
                }
                self.metrics["escalations_logged"] += 1
                if not self._write_escalation_audit(err_rec):
                    err_rec["audit_persisted"] = False
                self._write_prediction(err_rec)
                err_rec["db_persisted"] = self._persist_record_to_db(err_rec)
                return err_rec

            if last_error is not None:
                self.metrics["errors"] += 1
                safe_err, _ = PrivacyRedactor.redact_sensitive_data(str(last_error))
                logger.error("Shadow inference failed for %s: %s", ticket_id, safe_err[:200])
                err_rec = {
                    "record_id": record_id,
                    "idempotency_key": idem_key,
                    "ticket_id": ticket_id,
                    "environment_mode": self.environment_mode,
                    "hmac_key_version": self.hmac_key_version,
                    "model_version": self.model_version,
                    "dataset_version": self.dataset_version,
                    "status": "ERROR",
                    "inference_mode": "isolated_error",
                    "error_code": type(last_error).__name__,
                    "error_msg": safe_err[:300],
                    "requires_human": True,
                    "escalation_reason": "inference_failure_isolation",
                    "safety_risk_tier": "high",
                    "output_validity": False,
                    "processing_attempts": attempts,
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
                    "timestamp": _utc_now_iso(),
                }
                self.metrics["escalations_logged"] += 1
                if not self._write_escalation_audit(err_rec):
                    err_rec["audit_persisted"] = False
                self._write_prediction(err_rec)
                err_rec["db_persisted"] = self._persist_record_to_db(err_rec)
                return err_rec

            raw_cat = getattr(pred, "category", "general_query")
            raw_prio = getattr(pred, "priority", "medium")
            raw_lang = getattr(pred, "language", "english")
            conf = getattr(pred, "confidence", None)
            conf_status = getattr(
                pred,
                "confidence_status",
                "calibrated_neural" if conf is not None else "uncalibrated_heuristic",
            )
            inf_mode = getattr(pred, "inference_mode", "neural")
            latency = getattr(pred, "latency_ms", (time.perf_counter() - t0) * 1000)

            pred_cat = str(raw_cat) if str(raw_cat) in CATEGORIES else "general_query"
            pred_prio = str(raw_prio) if str(raw_prio) in PRIORITIES else "medium"
            pred_lang = str(raw_lang) if str(raw_lang) in LANGUAGES else "english"
            if (
                str(raw_cat) not in CATEGORIES
                or str(raw_prio) not in PRIORITIES
                or str(raw_lang) not in LANGUAGES
            ):
                output_validity = False
                self.metrics["unsupported_inputs"] += 1

        safe_conf = None
        conf_invalid = False
        if conf is not None:
            if isinstance(conf, (int, float)) and not isinstance(conf, bool):
                fconf = float(conf)
                if math.isfinite(fconf) and 0.0 <= fconf <= 1.0:
                    safe_conf = round(fconf, 4)
                else:
                    conf_invalid = True
            else:
                conf_invalid = True
        if conf_invalid:
            output_validity = False
            self.metrics["unsupported_inputs"] += 1

        # Layer C OR-gate safety escalation (never downgrades deterministic Layer A; catches self-harm & semantic risk)
        layered = HumanEscalationPolicy.evaluate_layered_escalation(
            text=text,
            category=pred_cat,
            priority=pred_prio,
            language=pred_lang,
            raw_confidence=safe_conf,
            is_parse_error=not output_validity,
            inference_mode=inf_mode,
        )
        req_human = bool(layered["requires_human"])
        esc_reason = str(layered["escalation_reason"])
        final_cat = str(layered["category"])
        final_prio = str(layered["priority"])

        record = {
            "record_id": record_id,
            "idempotency_key": idem_key,
            "ticket_id": ticket_id,
            "environment_mode": self.environment_mode,
            "hmac_key_version": self.hmac_key_version,
            "status": "COMPLETED",
            "model_version": self.model_version,
            "dataset_version": self.dataset_version,
            "inference_mode": "neural" if inf_mode == "neural" else "heuristic_fallback",
            "predicted_category": final_cat,
            "predicted_priority": final_prio,
            "predicted_language": pred_lang,
            "confidence": safe_conf,
            "confidence_status": "unavailable_or_invalid" if conf_invalid else conf_status,
            "output_validity": output_validity,
            "requires_human": req_human,
            "escalation_reason": esc_reason,
            "safety_risk_tier": layered["safety_risk_tier"],
            "processing_attempts": attempts,
            "latency_ms": round(float(latency), 2),
            "timestamp": _utc_now_iso(),
        }

        if req_human:
            self.metrics["escalations_logged"] += 1
            if not self._write_escalation_audit(record):
                record["audit_persisted"] = False

        self._write_prediction(record)
        record["db_persisted"] = self._persist_record_to_db(record)
        self.metrics["processed_success"] += 1
        self._record_telemetry(record)
        return record

    def _record_telemetry(self, record: Dict[str, Any]) -> None:
        lat = record.get("latency_ms")
        if isinstance(lat, (int, float)):
            self._latencies_ms.append(float(lat))
        conf = record.get("confidence")
        if isinstance(conf, (int, float)):
            c = float(conf)
            self._confidences.append(c)
            self._uncertainties.append(round(1.0 - c, 4))
            if c < 0.50:
                self._confidence_bins["lt_0.50"] += 1
            elif c < 0.70:
                self._confidence_bins["0.50_0.70"] += 1
            elif c < 0.85:
                self._confidence_bins["0.70_0.85"] += 1
            elif c < 0.95:
                self._confidence_bins["0.85_0.95"] += 1
            else:
                self._confidence_bins["ge_0.95"] += 1
        if record.get("predicted_category"):
            self._category_counts[str(record["predicted_category"])] += 1
        if record.get("predicted_priority"):
            self._priority_counts[str(record["predicted_priority"])] += 1
        if record.get("predicted_language"):
            self._language_counts[str(record["predicted_language"])] += 1
        self._last_processed_at = str(record.get("timestamp"))

    # ==========================================================================
    # 5. HUMAN REVIEW & NON-MIXING ENVIRONMENT OBSERVABILITY
    # ==========================================================================
    def record_human_review(
        self,
        *,
        ticket_id: str,
        reviewer_id: str,
        agreed_with_prediction: bool,
        corrected_category: Optional[str] = None,
        corrected_priority: Optional[str] = None,
        corrected_language: Optional[str] = None,
        corrected_requires_human: Optional[bool] = None,
        notes: str = "",
        disagreement_reason: Optional[str] = None,
        escalated_to_lead: bool = False,
    ) -> Dict[str, Any]:
        """Log human shadow review feedback without modifying upstream support workflow."""
        if not reviewer_id or not reviewer_id.strip():
            raise ValueError("reviewer_id is required.")
        if corrected_category is not None and corrected_category not in CATEGORIES:
            raise ValueError(f"Invalid corrected_category '{corrected_category}'.")
        if corrected_priority is not None and corrected_priority not in PRIORITIES:
            raise ValueError(f"Invalid corrected_priority '{corrected_priority}'.")
        if corrected_language is not None and corrected_language not in LANGUAGES:
            raise ValueError(f"Invalid corrected_language '{corrected_language}'.")

        effective_id = (
            self.pseudonymize_ticket_id(ticket_id)
            if (self.pseudonymize and not ticket_id.startswith("anon_"))
            else ticket_id
        )
        safe_notes, _ = PrivacyRedactor.redact_sensitive_data(notes[:500])
        safe_reason = (disagreement_reason or "").strip()[:200] or None
        review_id = f"rev_{uuid.uuid4().hex[:14]}"
        now = _utc_now_iso()
        review_rec = {
            "review_id": review_id,
            "ticket_id": effective_id,
            "reviewer_id": reviewer_id.strip(),
            "agreed_with_prediction": bool(agreed_with_prediction),
            "override": not bool(agreed_with_prediction),
            "corrected_category": corrected_category,
            "corrected_priority": corrected_priority,
            "corrected_language": corrected_language,
            "corrected_requires_human": corrected_requires_human,
            "disagreement_reason": safe_reason,
            "escalated_to_lead": bool(escalated_to_lead),
            "notes": safe_notes,
            "timestamp": now,
            "environment_mode": self.environment_mode,
        }
        with self._log_lock:
            self._rotate_log_if_needed(self.reviews_log_path)
            with open(self.reviews_log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(review_rec) + "\n")

        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO shadow_reviews (
                        review_id, ticket_id, environment_mode, reviewer_id, agreed_with_prediction,
                        override, corrected_category, corrected_priority, corrected_language,
                        corrected_requires_human, disagreement_reason, escalated_to_lead, notes, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        review_id,
                        effective_id,
                        self.environment_mode,
                        reviewer_id.strip(),
                        1 if agreed_with_prediction else 0,
                        0 if agreed_with_prediction else 1,
                        corrected_category,
                        corrected_priority,
                        corrected_language,
                        (1 if corrected_requires_human else 0) if corrected_requires_human is not None else None,
                        safe_reason,
                        1 if escalated_to_lead else 0,
                        safe_notes,
                        now,
                    ),
                )
                conn.execute(
                    "UPDATE shadow_predictions SET review_status = 'REVIEWED' WHERE ticket_id = ? AND environment_mode = ?",
                    (effective_id, self.environment_mode),
                )
                self._append_audit_event(
                    conn,
                    event_type="HUMAN_REVIEW",
                    ticket_id=effective_id,
                    details={"review_id": review_id, "override": not bool(agreed_with_prediction)},
                )
        except sqlite3.Error as exc:
            self.metrics["db_write_failures"] += 1
            logger.error("Failed persisting shadow review to SQLite: %s", exc)

        self.metrics["reviews_logged"] += 1
        if not agreed_with_prediction:
            self.metrics["human_overrides"] += 1
        return review_rec

    def get_pending_review_queue(self, *, limit: int = 50) -> List[Dict[str, Any]]:
        """Return sanitized pseudonymized predictions awaiting operational QA review (never returns raw ticket text)."""
        bounded = max(1, min(500, int(limit)))
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT record_id, ticket_id, environment_mode, model_version, inference_mode,
                       predicted_category, predicted_priority, predicted_language, confidence,
                       output_validity, requires_human, safety_risk_tier, review_status, created_at
                FROM shadow_predictions
                WHERE environment_mode = ? AND review_status = 'PENDING_REVIEW'
                ORDER BY created_at ASC
                LIMIT ?
                """,
                (self.environment_mode, bounded),
            ).fetchall()
        return [
            {
                "record_id": r["record_id"],
                "ticket_id": r["ticket_id"],
                "environment_mode": r["environment_mode"],
                "model_version": r["model_version"],
                "inference_mode": r["inference_mode"],
                "predicted_category": r["predicted_category"],
                "predicted_priority": r["predicted_priority"],
                "predicted_language": r["predicted_language"],
                "confidence": r["confidence"],
                "output_validity": bool(r["output_validity"]),
                "requires_human": bool(r["requires_human"]),
                "safety_risk_tier": r["safety_risk_tier"],
                "review_status": r["review_status"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def _query_env_backlog_and_totals(self) -> Tuple[int, Dict[str, int]]:
        backlog = 0
        env_counts: Dict[str, int] = {m: 0 for m in VALID_PILOT_ENVIRONMENT_MODES}
        try:
            with self._connect() as conn:
                b_row = conn.execute(
                    "SELECT COUNT(*) AS c FROM shadow_predictions WHERE environment_mode = ? AND review_status = 'PENDING_REVIEW'",
                    (self.environment_mode,),
                ).fetchone()
                backlog = int(b_row["c"] or 0) if b_row else 0
                for r in conn.execute(
                    "SELECT environment_mode, COUNT(*) AS c FROM shadow_predictions GROUP BY environment_mode"
                ).fetchall():
                    env_counts[str(r["environment_mode"])] = int(r["c"] or 0)
        except sqlite3.Error:
            pass
        return backlog, env_counts

    def get_operational_metrics(self) -> Dict[str, Any]:
        """Return privacy-preserving operational telemetry isolated strictly to self.environment_mode."""
        processed_ok = int(self.metrics["processed_success"])
        failed = int(self.metrics["errors"]) + int(self.metrics["timeouts"])
        attempted = processed_ok + failed
        sorted_lat = sorted(self._latencies_ms)
        confs = list(self._confidences)
        uncerts = list(self._uncertainties)
        reviews_n = int(self.metrics["reviews_logged"])
        overrides_n = int(self.metrics["human_overrides"])

        proc = psutil.Process(os.getpid())
        mem_mb = round(proc.memory_info().rss / (1024 * 1024), 2)
        cpu_pct = round(float(psutil.cpu_percent(interval=None)), 2)

        is_prod_running = self.environment_mode == "AUTHORIZED_PRODUCTION_SHADOW" and self.authorization_granted
        status_banner = (
            "RUNNING IN AUTHORIZED PRODUCTION SHADOW MODE"
            if is_prod_running
            else "READY FOR AUTHORIZED DEPLOYMENT — NOT YET RUNNING IN PRODUCTION"
        )
        pending_backlog, per_env_totals = self._query_env_backlog_and_totals()
        res_failures = (
            int(self.metrics["audit_write_failures"])
            + int(self.metrics["prediction_write_failures"])
            + int(self.metrics["db_write_failures"])
        )

        return {
            "environment_mode": self.environment_mode,
            "authorization_granted": self.authorization_granted,
            "deployment_status": status_banner,
            "model_version": self.model_version,
            "dataset_version": self.dataset_version,
            "customer_action_blocked": True,
            "last_processed_at": self._last_processed_at,
            "hmac_persistence": {
                "is_persistent": self.is_persistent_hmac,
                "salt_source": self.hmac_salt_source,
                "key_version": self.hmac_key_version,
                "rotation_previous_key_loaded": self._previous_hmac_salt is not None,
            },
            "counts": dict(self.metrics),
            "per_environment_prediction_counts": per_env_totals,
            "successful_inference_rate": round(processed_ok / attempted, 4) if attempted else None,
            "failed_inference_rate": round(failed / attempted, 4) if attempted else None,
            "unsupported_input_rate": (
                round(int(self.metrics["unsupported_inputs"]) / attempted, 4) if attempted else None
            ),
            "latency_ms": {
                "sample_count": len(sorted_lat),
                "p50": _percentile(sorted_lat, 50.0) if sorted_lat else None,
                "p95": _percentile(sorted_lat, 95.0) if sorted_lat else None,
                "p99": _percentile(sorted_lat, 99.0) if sorted_lat else None,
                "mean": round(sum(sorted_lat) / len(sorted_lat), 2) if sorted_lat else None,
                "max": round(sorted_lat[-1], 2) if sorted_lat else None,
            },
            "confidence_distribution": {
                "scored_count": len(confs),
                "mean": round(sum(confs) / len(confs), 4) if confs else None,
                "min": round(min(confs), 4) if confs else None,
                "max": round(max(confs), 4) if confs else None,
                "mean_uncertainty": round(sum(uncerts) / len(uncerts), 4) if uncerts else None,
                "buckets": dict(self._confidence_bins),
            },
            "human_review": {
                "reviews_logged": reviews_n,
                "human_overrides": overrides_n,
                "disagreement_counts": overrides_n,
                "pending_review_backlog": pending_backlog,
                "human_override_rate": round(overrides_n / reviews_n, 4) if reviews_n else None,
            },
            "prediction_distribution": {
                "category": dict(self._category_counts),
                "priority": dict(self._priority_counts),
                "language": dict(self._language_counts),
            },
            "drift_indicators": {
                "category_psi_vs_uniform": _compute_psi(DEFAULT_CATEGORY_PRIOR, self._category_counts, list(CATEGORIES)),
                "psi_min_sample_threshold": 20,
            },
            "resource_utilization": {
                "cpu_percent": cpu_pct,
                "process_rss_mb": mem_mb,
                "queue_depth": self.queue.qsize(),
                "queue_capacity": self.max_queue_size,
                "service_available": True,
                "resource_failures": res_failures,
            },
        }

    # ==========================================================================
    # 6. BOUNDED LOGGING & RETENTION ENFORCEMENT
    # ==========================================================================
    def _rotate_log_if_needed(self, log_path: Path, max_bytes: int = 10 * 1024 * 1024) -> None:
        if log_path.exists() and log_path.stat().st_size >= max_bytes:
            backup = log_path.with_name(f"{log_path.name}.1")
            os.replace(log_path, backup)

    def _write_escalation_audit(self, record: Dict[str, Any]) -> bool:
        """Persists escalation audit event safely without raising to upstream callers."""
        try:
            with self._log_lock:
                self._rotate_log_if_needed(self.audit_log_path)
                with open(self.audit_log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record) + "\n")
            return True
        except Exception as e:
            self.metrics["audit_write_failures"] += 1
            logger.error("Failed to append shadow escalation record: %s", e)
            return False

    def _write_prediction(self, record: Dict[str, Any]) -> bool:
        """Persists bounded shadow prediction record safely."""
        try:
            with self._log_lock:
                self._rotate_log_if_needed(self.predictions_log_path)
                with open(self.predictions_log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record) + "\n")
            return True
        except Exception as e:
            self.metrics["prediction_write_failures"] += 1
            logger.error("Failed to append shadow prediction: %s", e)
            return False

    def purge_expired_records(self, retention_days: int = 30) -> Dict[str, int]:
        """Enforce log & SQLite retention by pruning records older than retention_days atomically."""
        cutoff_dt = datetime.now(timezone.utc) - timedelta(days=max(1, int(retention_days)))
        cutoff_iso = cutoff_dt.isoformat()
        removed: Dict[str, int] = {
            "predictions_removed": 0,
            "escalations_removed": 0,
            "reviews_jsonl_removed": 0,
            "db_rows_removed": 0,
            "reviews_removed": 0,
            "rotated_backups_removed": 0,
        }
        with self._log_lock:
            for key, log_path in (
                ("predictions_removed", self.predictions_log_path),
                ("escalations_removed", self.audit_log_path),
                ("reviews_jsonl_removed", self.reviews_log_path),
            ):
                rotated_backup = log_path.with_name(f"{log_path.name}.1")
                if rotated_backup.exists():
                    try:
                        mtime_dt = datetime.fromtimestamp(rotated_backup.stat().st_mtime, tz=timezone.utc)
                        if mtime_dt < cutoff_dt:
                            rotated_backup.unlink()
                            removed["rotated_backups_removed"] += 1
                    except OSError:
                        pass
                if not log_path.exists():
                    continue
                kept_lines = []
                for raw in log_path.read_text(encoding="utf-8").splitlines():
                    if not raw.strip():
                        continue
                    try:
                        rec = json.loads(raw)
                        ts_raw = rec.get("timestamp")
                        if ts_raw:
                            ts = datetime.fromisoformat(str(ts_raw).replace("Z", "+00:00"))
                            if ts.tzinfo is None:
                                ts = ts.replace(tzinfo=timezone.utc)
                            if ts < cutoff_dt:
                                removed[key] += 1
                                continue
                    except Exception:
                        pass
                    kept_lines.append(raw)
                tmp_path = log_path.with_suffix(".tmp")
                tmp_path.write_text(("\n".join(kept_lines) + "\n") if kept_lines else "", encoding="utf-8")
                os.replace(tmp_path, log_path)

        try:
            with self._connect() as conn:
                cur_p = conn.execute(
                    "DELETE FROM shadow_predictions WHERE environment_mode = ? AND created_at < ?",
                    (self.environment_mode, cutoff_iso),
                )
                cur_e = conn.execute(
                    "DELETE FROM shadow_escalations WHERE environment_mode = ? AND created_at < ?",
                    (self.environment_mode, cutoff_iso),
                )
                cur_r = conn.execute(
                    "DELETE FROM shadow_reviews WHERE environment_mode = ? AND created_at < ?",
                    (self.environment_mode, cutoff_iso),
                )
                removed["reviews_removed"] = int(cur_r.rowcount or 0)
                removed["db_rows_removed"] = int(cur_p.rowcount or 0) + int(cur_e.rowcount or 0) + removed["reviews_removed"]
                self._append_audit_event(
                    conn,
                    event_type="RETENTION_PURGE",
                    ticket_id=None,
                    details={"retention_days": retention_days, "removed": removed},
                )
        except sqlite3.Error as exc:
            self.metrics["db_write_failures"] += 1
            logger.error("SQLite retention purge failed: %s", exc)
        return removed

    def backup_database(self, backup_path: Path | str) -> Dict[str, Any]:
        """Create an online consistent SQLite WAL backup and verify its audit chain."""
        dest = Path(backup_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with (
            closing(sqlite3.connect(str(self.db_path), timeout=15.0)) as src,
            closing(sqlite3.connect(str(dest), timeout=15.0)) as dst,
        ):
            src.backup(dst)
        return self.verify_backup(dest)

    @staticmethod
    def verify_backup(backup_path: Path | str) -> Dict[str, Any]:
        """Verify restored/backed-up SQLite database tables and audit hash chain."""
        p = Path(backup_path)
        if not p.exists():
            return {"valid": False, "error": f"Missing backup DB: {p}"}
        expected_prev = "0" * 64
        audit_entries = 0
        with closing(sqlite3.connect(str(p), timeout=15.0)) as conn:
            conn.row_factory = sqlite3.Row
            pred_cnt = int(conn.execute("SELECT COUNT(*) AS c FROM shadow_predictions").fetchone()["c"] or 0)
            rev_cnt = int(conn.execute("SELECT COUNT(*) AS c FROM shadow_reviews").fetchone()["c"] or 0)
            cur = conn.execute(
                "SELECT timestamp_utc, environment_mode, event_type, ticket_id, details_json, prev_hash, entry_hash "
                "FROM shadow_events ORDER BY seq ASC"
            )
            for idx, r in enumerate(cur):
                audit_entries += 1
                if not hmac.compare_digest(str(r["prev_hash"]), expected_prev):
                    return {"valid": False, "broken_at_index": idx, "predictions": pred_cnt, "reviews": rev_cnt}
                payload = {
                    "timestamp_utc": r["timestamp_utc"],
                    "environment_mode": r["environment_mode"],
                    "event_type": r["event_type"],
                    "ticket_id": r["ticket_id"],
                    "details": json.loads(r["details_json"]),
                    "prev_hash": r["prev_hash"],
                }
                computed = hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()
                if not hmac.compare_digest(computed, str(r["entry_hash"])):
                    return {"valid": False, "broken_at_index": idx, "predictions": pred_cnt, "reviews": rev_cnt}
                expected_prev = str(r["entry_hash"])
        return {
            "valid": True,
            "backup_path": str(p),
            "predictions": pred_cnt,
            "reviews": rev_cnt,
            "audit_entries": audit_entries,
        }
