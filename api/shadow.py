"""FastAPI Shadow Mode Router for NEXUS-SLM Pilot Readiness.

Provides failure-isolated, non-mutating ticket mirroring endpoints:
  - GET  /shadow/health   -> Minimal non-sensitive public liveness check
  - GET  /shadow/status   -> Admin-protected readiness, HMAC persistence & environment banner
  - POST /shadow/ingest   -> Admin/signature-validated PII-scrubbed isolated shadow inference
  - POST /shadow/review   -> Admin-protected human reviewer concordance / override logging
  - GET  /shadow/metrics  -> Admin-protected latency P50/P95/P99, drift, backlog & resource metrics
  - POST /shadow/purge    -> Admin-protected retention enforcement across JSONL + SQLite
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Response, status
from pydantic import BaseModel, Field, field_validator

from api.auth import verify_admin_access
from src.pilot.qa_roster import ShadowQARoster
from src.pilot.shadow_pipeline import ShadowPipeline

router = APIRouter(prefix="/shadow", tags=["Shadow Pilot"])

_shadow_pipeline_instance: Optional[ShadowPipeline] = None
_predictor_resolver: Optional[Callable[[], Optional[Callable[[str], Any]]]] = None


def set_shadow_predictor_resolver(resolver: Optional[Callable[[], Optional[Callable[[str], Any]]]]) -> None:
    """Register a thread-safe callback returning an active synchronous predictor callable."""
    global _predictor_resolver
    _predictor_resolver = resolver


def set_shadow_pipeline(pipeline: Optional[ShadowPipeline]) -> None:
    """Override the singleton ShadowPipeline instance (primarily for tests/staging wiring)."""
    global _shadow_pipeline_instance
    _shadow_pipeline_instance = pipeline


def reset_shadow_pipeline() -> None:
    """Reset the cached ShadowPipeline singleton cleanly."""
    global _shadow_pipeline_instance
    _shadow_pipeline_instance = None


def get_shadow_pipeline() -> ShadowPipeline:
    """Lazily initialize and return the singleton ShadowPipeline instance."""
    global _shadow_pipeline_instance
    if _shadow_pipeline_instance is None:
        log_dir = Path(os.getenv("NEXUS_SHADOW_LOG_DIR", "experiments/artifacts/shadow"))
        sampling = float(os.getenv("NEXUS_SHADOW_SAMPLING_RATE", "1.0"))
        env_mode = os.getenv("NEXUS_PILOT_ENVIRONMENT_MODE", "LOCAL_SIMULATION")
        authorized = os.getenv("NEXUS_PILOT_AUTHORIZED", "false").strip().lower() in {"1", "true", "yes"}
        retries = int(os.getenv("NEXUS_SHADOW_MAX_RETRIES", "0"))
        _shadow_pipeline_instance = ShadowPipeline(
            audit_log_path=str(log_dir / "shadow_escalations.jsonl"),
            predictions_log_path=str(log_dir / "shadow_predictions.jsonl"),
            reviews_log_path=str(log_dir / "shadow_reviews.jsonl"),
            sampling_rate=sampling,
            pseudonymize=True,
            environment_mode=env_mode,
            authorization_granted=authorized,
            max_inference_retries=retries,
        )
    if _predictor_resolver is not None:
        try:
            _shadow_pipeline_instance.predictor_fn = _predictor_resolver()
        except Exception:
            pass
    return _shadow_pipeline_instance


class ShadowIngestRequest(BaseModel):
    ticket_id: str = Field(..., min_length=1, max_length=128, description="Source support ticket identifier")
    text: str = Field(..., min_length=1, max_length=10000, description="Support ticket body (redacted before inference)")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Optional non-customer routing metadata")
    idempotency_key: Optional[str] = Field(default=None, max_length=128, description="Optional caller idempotency key")
    process_immediately: bool = Field(
        default=True,
        description="Execute non-blocking isolated shadow inference immediately when true",
    )

    @field_validator("ticket_id", "text")
    @classmethod
    def _reject_blank_or_control(cls, v: str) -> str:
        if "\x00" in v:
            raise ValueError("Null bytes are not permitted in shadow payloads.")
        if not v.strip():
            raise ValueError("Field must contain non-whitespace content.")
        return v


class ShadowReviewRequest(BaseModel):
    ticket_id: str = Field(..., min_length=1, max_length=128)
    reviewer_id: str = Field(..., min_length=2, max_length=64)
    agreed_with_prediction: bool
    corrected_category: Optional[str] = None
    corrected_priority: Optional[str] = None
    corrected_language: Optional[str] = None
    corrected_requires_human: Optional[bool] = None
    disagreement_reason: Optional[str] = Field(default=None, max_length=200)
    escalated_to_lead: bool = False
    notes: str = Field(default="", max_length=500)


class ShadowQARosterRegisterRequest(BaseModel):
    reviewer_id: str = Field(..., min_length=3, max_length=64)
    role: str = Field(default="shadow_reviewer")
    assignment_scope: str = Field(default="AUTHORIZED_STAGING")
    languages: list[str] = Field(default_factory=lambda: ["english", "hindi", "hinglish"])
    review_sla_hours: int = Field(default=24, ge=1, le=168)


class ShadowQARosterRevokeRequest(BaseModel):
    reviewer_id: str = Field(..., min_length=3, max_length=64)
    reason: str = Field(default="access_revoked", max_length=240)


class ShadowPurgeRequest(BaseModel):
    retention_days: int = Field(default=30, ge=1, le=3650)


@router.get("/health", summary="Minimal non-sensitive public health check for shadow router")
async def shadow_health():
    """Public liveness check exposing zero secrets, customer identifiers, or operational metrics."""
    return {
        "status": "ok",
        "shadow_mode": True,
        "customer_action_blocked": True,
        "pii_redaction_enabled": True,
    }


@router.get(
    "/status",
    summary="Shadow pilot readiness and safety guarantees (admin protected)",
    dependencies=[Depends(verify_admin_access)],
)
async def shadow_status():
    pipeline = get_shadow_pipeline()
    metrics = pipeline.get_operational_metrics()
    return {
        "deployment_status": metrics["deployment_status"],
        "environment_mode": metrics["environment_mode"],
        "authorization_granted": metrics["authorization_granted"],
        "customer_action_blocked": True,
        "pii_redaction_enabled": True,
        "hmac_pseudonymization_enabled": bool(pipeline.pseudonymize),
        "hmac_persistence": metrics["hmac_persistence"],
        "sampling_rate": pipeline.sampling_rate,
        "retention_days_default": int(os.getenv("NEXUS_SHADOW_RETENTION_DAYS", "30")),
        "queue_depth": metrics["resource_utilization"]["queue_depth"],
        "queue_capacity": metrics["resource_utilization"]["queue_capacity"],
        "total_ingested": metrics["counts"]["total_ingested"],
        "per_environment_prediction_counts": metrics["per_environment_prediction_counts"],
    }


@router.post(
    "/ingest",
    summary="Ingest ticket into non-mutating shadow pipeline",
    dependencies=[Depends(verify_admin_access)],
)
async def shadow_ingest(
    req: ShadowIngestRequest,
    response: Response,
    x_nexus_signature: Optional[str] = Header(default=None, alias="X-Nexus-Signature"),
    x_nexus_timestamp: Optional[str] = Header(default=None, alias="X-Nexus-Timestamp"),
):
    pipeline = get_shadow_pipeline()

    require_sig = os.getenv("NEXUS_PILOT_REQUIRE_SIGNATURE", "false").strip().lower() in {"1", "true", "yes"}
    if require_sig and not x_nexus_signature:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing required X-Nexus-Signature header.",
            headers={"X-Nexus-Shadow-Mode": "true", "X-Nexus-Ticket-Mutated": "false"},
        )
    if x_nexus_signature is not None:
        if not pipeline.verify_payload_signature(
            req.ticket_id,
            req.text,
            x_nexus_signature,
            timestamp=x_nexus_timestamp or "",
        ):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Invalid webhook payload signature.",
                headers={"X-Nexus-Shadow-Mode": "true", "X-Nexus-Ticket-Mutated": "false"},
            )

    status_code, accepted = pipeline.ingest_ticket(
        ticket_id=req.ticket_id,
        text=req.text,
        metadata=req.metadata,
        idempotency_key=req.idempotency_key,
    )
    response.headers["X-Nexus-Shadow-Mode"] = "true"
    response.headers["X-Nexus-Ticket-Mutated"] = "false"

    if status_code == "AUTHORIZATION_REQUIRED":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                f"Shadow ingestion blocked (fail-closed authorization guard): "
                f"environment_mode={pipeline.environment_mode} requires NEXUS_PILOT_AUTHORIZED=true."
            ),
            headers={"X-Nexus-Shadow-Mode": "true", "X-Nexus-Ticket-Mutated": "false"},
        )

    result: Optional[Dict[str, Any]] = None
    if accepted and req.process_immediately:
        payload = await pipeline.queue.get()
        try:
            result = await pipeline.process_item(payload)
        finally:
            pipeline.queue.task_done()

    return {
        "ingest_status": status_code,
        "accepted": accepted,
        "customer_ticket_mutated": False,
        "environment_mode": pipeline.environment_mode,
        "shadow_prediction": result,
    }


@router.post(
    "/review",
    summary="Log human reviewer decision on a shadow ticket",
    dependencies=[Depends(verify_admin_access)],
)
async def shadow_review(
    req: ShadowReviewRequest,
    response: Response,
    x_nexus_qa_token: Optional[str] = Header(default=None, alias="X-Nexus-QA-Token"),
):
    pipeline = get_shadow_pipeline()
    non_mut_headers = {"X-Nexus-Shadow-Mode": "true", "X-Nexus-Ticket-Mutated": "false"}
    response.headers.update(non_mut_headers)
    reviewer_id = req.reviewer_id
    if pipeline.environment_mode in {"AUTHORIZED_STAGING", "AUTHORIZED_PRODUCTION_SHADOW"}:
        if not x_nexus_qa_token:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Missing X-Nexus-QA-Token header required for authorized shadow reviews.",
                headers=non_mut_headers,
            )
        qa_db_path = Path(pipeline.db_path).parent / "qa_roster.sqlite3"
        try:
            actor = ShadowQARoster(qa_db_path).authenticate_reviewer(
                x_nexus_qa_token,
                required_scope=pipeline.environment_mode,
                allowed_roles=["shadow_reviewer", "shadow_lead"],
            )
        except PermissionError as exc:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=str(exc),
                headers=non_mut_headers,
            ) from exc
        if actor["reviewer_id"] != req.reviewer_id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Authenticated X-Nexus-QA-Token does not match supplied reviewer_id.",
                headers=non_mut_headers,
            )
        reviewer_id = actor["reviewer_id"]
    try:
        record = pipeline.record_human_review(
            ticket_id=req.ticket_id,
            reviewer_id=reviewer_id,
            agreed_with_prediction=req.agreed_with_prediction,
            corrected_category=req.corrected_category,
            corrected_priority=req.corrected_priority,
            corrected_language=req.corrected_language,
            corrected_requires_human=req.corrected_requires_human,
            disagreement_reason=req.disagreement_reason,
            escalated_to_lead=req.escalated_to_lead,
            notes=req.notes,
        )
        return {"status": "RECORDED", "review": record}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc), headers=non_mut_headers) from exc


@router.get(
    "/review/queue",
    summary="List pseudonymized pending predictions awaiting QA review (admin protected)",
    dependencies=[Depends(verify_admin_access)],
)
async def shadow_review_queue(limit: int = Query(default=50, ge=1, le=500)):
    pipeline = get_shadow_pipeline()
    return {
        "environment_mode": pipeline.environment_mode,
        "queue": pipeline.get_pending_review_queue(limit=limit),
    }


@router.post(
    "/roster/register",
    summary="Register an authorized operational QA reviewer (admin protected)",
    dependencies=[Depends(verify_admin_access)],
)
async def shadow_roster_register(req: ShadowQARosterRegisterRequest):
    pipeline = get_shadow_pipeline()
    roster = ShadowQARoster(pipeline.db_path.parent / "qa_roster.sqlite3")
    try:
        return roster.register_reviewer(**req.model_dump())
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get(
    "/roster/status",
    summary="Inspect operational QA reviewer roster staffing metrics (admin protected)",
    dependencies=[Depends(verify_admin_access)],
)
async def shadow_roster_status():
    pipeline = get_shadow_pipeline()
    roster = ShadowQARoster(pipeline.db_path.parent / "qa_roster.sqlite3")
    return roster.get_roster_summary()


@router.post(
    "/roster/revoke",
    summary="Revoke an operational QA reviewer token (admin protected)",
    dependencies=[Depends(verify_admin_access)],
)
async def shadow_roster_revoke(req: ShadowQARosterRevokeRequest):
    pipeline = get_shadow_pipeline()
    roster = ShadowQARoster(pipeline.db_path.parent / "qa_roster.sqlite3")
    try:
        return roster.revoke_reviewer(reviewer_id=req.reviewer_id, reason=req.reason)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get(
    "/audit/verify",
    summary="Verify SQLite WAL shadow_events SHA-256 hash chain integrity (admin protected)",
    dependencies=[Depends(verify_admin_access)],
)
async def shadow_audit_verify(response: Response):
    pipeline = get_shadow_pipeline()
    response.headers["X-Nexus-Shadow-Mode"] = "true"
    response.headers["X-Nexus-Ticket-Mutated"] = "false"
    check = pipeline.verify_backup(pipeline.db_path)
    return {
        "environment_mode": pipeline.environment_mode,
        "customer_action_blocked": True,
        "audit_chain": check,
    }


@router.get(
    "/metrics",
    summary="Shadow pipeline observability and drift metrics (admin protected)",
    dependencies=[Depends(verify_admin_access)],
)
async def shadow_metrics():
    pipeline = get_shadow_pipeline()
    return pipeline.get_operational_metrics()


@router.post(
    "/purge",
    summary="Enforce shadow log data retention policy",
    dependencies=[Depends(verify_admin_access)],
)
async def shadow_purge(req: ShadowPurgeRequest):
    pipeline = get_shadow_pipeline()
    removed = pipeline.purge_expired_records(retention_days=req.retention_days)
    return {"status": "PURGED", "retention_days": req.retention_days, "removed": removed}
