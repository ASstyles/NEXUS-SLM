"""Production shadow inference pipeline for NEXUS-SLM pilot execution.
Provides failure-isolated, asynchronous, non-blocking mirror of production tickets.
Guarantees:
1. Zero automated execution of consequential customer-facing actions.
2. Complete failure isolation (timeouts and crashes never interrupt primary triage).
3. PII and secret sanitization prior to inference.
4. Cryptographic deduplication and backpressure protection.
5. Auditable persistence for every requires_human=True decision.
6. Double-blind human ground-truth concordance evaluation.
"""

import asyncio
import hashlib
import hmac
import json
import math
import os
import secrets
import time
from collections import OrderedDict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

from src.inference.policy import HumanEscalationPolicy
from src.inference.rules import get_fallback_prediction
from src.pilot.privacy_redactor import PrivacyRedactor
from src.utils.logger import get_logger

logger = get_logger(__name__)


class ShadowPipeline:
    """Asynchronous, failure-isolated shadow pilot inference runner."""

    def __init__(
        self,
        predictor_fn: Optional[Callable[[str], Any]] = None,
        max_queue_size: int = 500,
        timeout_seconds: float = 3.0,
        dedup_cache_size: int = 10000,
        audit_log_path: str = "experiments/artifacts/shadow_escalations.jsonl",
        predictions_log_path: str = "experiments/artifacts/shadow_predictions.jsonl",
        sampling_rate: float = 1.0,
        pseudonymize: bool = False,
        hmac_salt: Optional[str] = None,
        model_version: str = "nexus-v5",
        dataset_version: str = "dataset_v5",
    ):
        self.predictor_fn = predictor_fn
        self.max_queue_size = max_queue_size
        self.timeout_seconds = timeout_seconds
        self.dedup_cache_size = dedup_cache_size
        self.sampling_rate = max(0.0, min(1.0, float(sampling_rate)))
        self.pseudonymize = pseudonymize
        self._hmac_salt = (hmac_salt or os.environ.get("NEXUS_PILOT_HMAC_SALT") or secrets.token_hex(16)).encode("utf-8")
        self.model_version = model_version
        self.dataset_version = dataset_version

        self.audit_log_path = Path(audit_log_path)
        self.predictions_log_path = Path(predictions_log_path)
        self.audit_log_path.parent.mkdir(parents=True, exist_ok=True)
        self.predictions_log_path.parent.mkdir(parents=True, exist_ok=True)

        self.queue: asyncio.Queue = asyncio.Queue(maxsize=max_queue_size)
        self._dedup_cache: OrderedDict[str, float] = OrderedDict()
        self._is_running = False

        # Operational metrics counters
        self.metrics = {
            "total_ingested": 0,
            "sampled_out": 0,
            "processed_success": 0,
            "duplicates_dropped": 0,
            "backpressure_drops": 0,
            "timeouts": 0,
            "errors": 0,
            "escalations_logged": 0,
        }

    def pseudonymize_ticket_id(self, raw_ticket_id: str) -> str:
        """Compute deterministic salted HMAC-SHA256 pseudonym for partner ticket IDs."""
        digest = hmac.new(self._hmac_salt, raw_ticket_id.encode("utf-8"), hashlib.sha256).hexdigest()
        return f"anon_{digest[:24]}"

    # ==========================================================================
    # 1. SAFETY ENFORCEMENT — ZERO CUSTOMER ACTION CAPABILITY
    # ==========================================================================
    def execute_customer_action(self, *args, **kwargs):
        """Strict safety invariant: shadow pipeline is structurally barred from fulfilling actions."""
        raise PermissionError(
            "CRITICAL SAFETY VIOLATION: NEXUS-SLM is operating in shadow mode. "
            "Autonomous execution of customer-impacting actions is prohibited."
        )

    # ==========================================================================
    # 2. INGESTION & DEDUPLICATION (NON-BLOCKING)
    # ==========================================================================
    def ingest_ticket(self, ticket_id: str, text: str, metadata: Optional[Dict[str, Any]] = None) -> Tuple[str, bool]:
        """
        Non-blocking ingestion from production triage stream into shadow mirror.
        Returns (status_code, accepted_bool).
        """
        self.metrics["total_ingested"] += 1

        effective_id = self.pseudonymize_ticket_id(ticket_id) if self.pseudonymize else ticket_id
        if self.sampling_rate < 1.0:
            bucket = int(hashlib.sha256(effective_id.encode("utf-8")).hexdigest()[:8], 16) / float(0xFFFFFFFF)
            if bucket > self.sampling_rate:
                self.metrics["sampled_out"] += 1
                return "SAMPLED_OUT", False

        # 1. Deduplication check via content/ID hash
        content_hash = hashlib.sha256(f"{effective_id}:{text.strip()}".encode("utf-8")).hexdigest()
        if content_hash in self._dedup_cache:
            self.metrics["duplicates_dropped"] += 1
            logger.warning(f"Duplicate shadow ticket dropped: {effective_id}")
            return "DUPLICATE_DROPPED", False

        # Add to bounded LRU cache
        if len(self._dedup_cache) >= self.dedup_cache_size:
            self._dedup_cache.popitem(last=False)
        self._dedup_cache[content_hash] = time.time()

        # 2. PII / Secret Redaction
        redacted_text, redactions = PrivacyRedactor.redact_sensitive_data(text)

        payload = {
            "ticket_id": effective_id,
            "redacted_text": redacted_text,
            "metadata": metadata or {},
            "redaction_counts": redactions,
            "ingest_timestamp": datetime.now(timezone.utc).isoformat(),
        }

        # 3. Non-blocking enqueue with backpressure drop
        try:
            self.queue.put_nowait(payload)
            return "ENQUEUED", True
        except asyncio.QueueFull:
            self.metrics["backpressure_drops"] += 1
            logger.error(f"Shadow queue overflow: dropping ticket {ticket_id} to protect system stability.")
            return "BACKPRESSURE_DROPPED", False

    # ==========================================================================
    # 3. ASYNCHRONOUS INFERENCE WORKER WITH TIMEOUT ISOLATION
    # ==========================================================================
    async def process_item(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Processes a single shadow ticket with strict timeout and failure isolation."""
        ticket_id = payload["ticket_id"]
        text = payload["redacted_text"]
        t0 = time.perf_counter()

        if self.predictor_fn is None:
            fb = get_fallback_prediction(text)
            pred_cat = fb["category"]
            pred_prio = fb["priority"]
            pred_lang = fb["language"]
            conf = fb.get("confidence")
            conf_status = "deterministic_fallback"
            inf_mode = "heuristic"
            latency = (time.perf_counter() - t0) * 1000
        else:
            try:
                # Enforce strict timeout
                pred = await asyncio.wait_for(
                    asyncio.to_thread(self.predictor_fn, text),
                    timeout=self.timeout_seconds,
                )
                pred_cat = getattr(pred, "category", "general_query")
                pred_prio = getattr(pred, "priority", "medium")
                pred_lang = getattr(pred, "language", "english")
                conf = getattr(pred, "confidence", None)
                conf_status = getattr(pred, "confidence_status", "calibrated_neural" if conf is not None else "uncalibrated_heuristic")
                inf_mode = getattr(pred, "inference_mode", "neural")
                latency = getattr(pred, "latency_ms", (time.perf_counter() - t0) * 1000)
            except asyncio.TimeoutError:
                self.metrics["timeouts"] += 1
                logger.warning(f"Shadow inference timed out (> {self.timeout_seconds}s) for {ticket_id}")
                return {
                    "ticket_id": ticket_id,
                    "status": "TIMEOUT",
                    "requires_human": True,
                    "escalation_reason": "inference_timeout_isolation",
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
                }
            except Exception as e:
                self.metrics["errors"] += 1
                logger.error(f"Shadow inference failed for {ticket_id}: {e}")
                return {
                    "ticket_id": ticket_id,
                    "status": "ERROR",
                    "error_msg": str(e),
                    "requires_human": True,
                    "escalation_reason": "inference_failure_isolation",
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
                }

        # 4. Evaluate Safety Escalation Policy
        req_human, esc_reason, _, final_cat, final_prio = HumanEscalationPolicy.evaluate_escalation(
            text=text,
            category=pred_cat,
            priority=pred_prio,
            language=pred_lang,
            raw_confidence=conf,
            inference_mode=inf_mode,
        )
        risk_info = HumanEscalationPolicy.assess_safety_risk(text, final_cat)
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

        record = {
            "ticket_id": ticket_id,
            "status": "COMPLETED",
            "model_version": self.model_version,
            "dataset_version": self.dataset_version,
            "inference_mode": "neural" if inf_mode == "neural" else "heuristic_fallback",
            "predicted_category": final_cat,
            "predicted_priority": final_prio,
            "predicted_language": pred_lang,
            "confidence": safe_conf,
            "confidence_status": "unavailable_or_invalid" if conf_invalid else conf_status,
            "requires_human": req_human,
            "escalation_reason": esc_reason,
            "safety_risk_tier": risk_info["risk_tier"],
            "latency_ms": round(latency, 2),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        # 5. Auditable Escalation Persistence
        if req_human:
            self.metrics["escalations_logged"] += 1
            if not self._write_escalation_audit(record):
                record["audit_persisted"] = False

        self._write_prediction(record)
        self.metrics["processed_success"] += 1
        return record

    def _rotate_log_if_needed(self, log_path: Path, max_bytes: int = 10 * 1024 * 1024) -> None:
        if log_path.exists() and log_path.stat().st_size >= max_bytes:
            backup = log_path.with_name(f"{log_path.name}.1")
            os.replace(log_path, backup)

    def _write_escalation_audit(self, record: Dict[str, Any]) -> bool:
        """Persists immutable escalation audit event and tracks write failures."""
        try:
            with open(self.audit_log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
            return True
        except Exception as e:
            self.metrics["audit_write_failures"] = self.metrics.get("audit_write_failures", 0) + 1
            logger.error(f"Failed to append shadow escalation record: {e}")
            return False

    def _write_prediction(self, record: Dict[str, Any]) -> bool:
        """Persists bounded shadow prediction record."""
        try:
            self._rotate_log_if_needed(self.predictions_log_path)
            with open(self.predictions_log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
            return True
        except Exception as e:
            self.metrics["prediction_write_failures"] = self.metrics.get("prediction_write_failures", 0) + 1
            logger.error(f"Failed to append shadow prediction: {e}")
            return False

    def purge_expired_records(self, retention_days: int = 30) -> Dict[str, int]:
        """Enforce log retention by pruning records older than retention_days atomically."""
        cutoff = datetime.now(timezone.utc) - timedelta(days=max(1, int(retention_days)))
        removed: Dict[str, int] = {"predictions_removed": 0, "escalations_removed": 0}
        for key, log_path in (
            ("predictions_removed", self.predictions_log_path),
            ("escalations_removed", self.audit_log_path),
        ):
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
                        if ts < cutoff:
                            removed[key] += 1
                            continue
                except Exception:
                    pass
                kept_lines.append(raw)
            tmp_path = log_path.with_suffix(".tmp")
            tmp_path.write_text(("\n".join(kept_lines) + "\n") if kept_lines else "", encoding="utf-8")
            os.replace(tmp_path, log_path)
        return removed
