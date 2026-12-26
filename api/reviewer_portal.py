"""Authenticated RBAC FastAPI router for the Human Eval V2 independent research portal."""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Query, status
from pydantic import BaseModel, Field

from api.auth import verify_admin_access
from nexus.human_eval_portal import HumanEvalPortalStore

ROOT = Path(__file__).resolve().parents[1]

router = APIRouter(prefix="/human-eval/v2", tags=["Human Evaluation V2 Portal"])


def get_portal_store() -> HumanEvalPortalStore:
    base_dir = Path(os.environ.get("NEXUS_HUMAN_EVAL_V2_DIR", str(ROOT / "data/human_eval_v2")))
    return HumanEvalPortalStore(base_dir)


@router.get("/canonical/status", summary="Consolidated canonical 300-sample blind evaluation status")
async def get_canonical_human_eval_status():
    """Bridge legacy /human-eval/v2 router to the canonical SQLite+CSV 300-sample evaluation store."""
    from evaluation.canonical_store import CanonicalAnnotationStore

    csv_p = Path(os.environ.get("NEXUS_CANONICAL_EVAL_CSV", str(ROOT / "evaluation/annotation_dataset_template.csv")))
    store = CanonicalAnnotationStore(csv_p)
    summary = store.get_progress_summary()
    # Match hardened /api/status redaction: omit local filesystem path and internal audit head hash.
    summary.pop("csv_path", None)
    ac = summary.get("audit_chain")
    if isinstance(ac, dict):
        summary["audit_chain"] = {"valid": bool(ac.get("valid")), "entries": int(ac.get("entries", 0))}
    return summary


def _require_reviewer(
    allowed_roles: List[str],
    x_reviewer_token: Optional[str],
    store: HumanEvalPortalStore,
):
    if not x_reviewer_token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing X-Reviewer-Token authentication header.",
        )
    try:
        return store.authenticate(x_reviewer_token, allowed_roles=allowed_roles)
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc))


class ReviewerOnboardRequest(BaseModel):
    reviewer_id: str = Field(..., min_length=3, max_length=64)
    role: str = Field(..., description="author | annotator_a | annotator_b | adjudicator | study_admin")
    languages: List[str] = Field(default_factory=lambda: ["english"])
    consent_acknowledged: bool
    consent_version: str = "v2.0.0"
    organization_tag: str = "external_independent"


class AuthoredScenarioRequest(BaseModel):
    text: str = Field(..., min_length=12, max_length=4000)
    language: str
    cohort: str = "natural_distribution"
    partition: str = "sealed_final_eval"
    challenge_stratum: str = "standard"
    source_channel: str = "independent_human_authoring"


class BlindAnnotationRequest(BaseModel):
    scenario_id: str
    category: str
    priority: str
    language: str
    safety_risk_tier: str
    escalation_required: bool
    annotator_confidence: int = Field(default=4, ge=1, le=5)
    notes: str = ""


class AdjudicationRequest(BaseModel):
    scenario_id: str
    final_category: str
    final_priority: str
    final_language: str
    final_safety_risk_tier: str
    final_escalation_required: bool
    rationale: str = Field(..., min_length=10, max_length=2000)


@router.get("/status")
async def get_human_eval_status(
    min_scenarios: int = Query(default=300, ge=1, le=5000),
    min_kappa: float = Query(default=0.80, ge=0.0, le=1.0),
):
    """Return aggregate Human Eval V2 cohort readiness & IAA status without exposing sealed texts/labels."""
    store = get_portal_store()
    summary = store.evaluate_status(min_scenarios=min_scenarios, min_kappa=min_kappa)
    return {
        "status": summary["status"],
        "rubric_version": summary["rubric_version"],
        "authored_scenarios": summary["authored_scenarios"],
        "sealed_partition_scenarios": summary["sealed_partition_scenarios"],
        "paired_annotations": summary["paired_annotations"],
        "adjudicated_or_agreed_final_count": summary["adjudicated_or_agreed_final_count"],
        "onboarded_reviewers": summary["onboarded_reviewers"],
        "gate_checks": summary["gate_checks"],
        "audit_chain": summary["audit_chain"],
    }


@router.post("/reviewers/onboard", dependencies=[Depends(verify_admin_access)])
async def onboard_reviewer_endpoint(req: ReviewerOnboardRequest):
    store = get_portal_store()
    try:
        return store.onboard_reviewer(
            reviewer_id=req.reviewer_id,
            role=req.role,
            languages=req.languages,
            consent_acknowledged=req.consent_acknowledged,
            consent_version=req.consent_version,
            organization_tag=req.organization_tag,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))


@router.post("/scenarios")
async def submit_scenario_endpoint(
    req: AuthoredScenarioRequest,
    x_reviewer_token: Optional[str] = Header(default=None, alias="X-Reviewer-Token"),
):
    store = get_portal_store()
    actor = _require_reviewer(["author", "study_admin"], x_reviewer_token, store)
    try:
        return store.submit_authored_scenario(
            author_id=actor["reviewer_id"],
            text=req.text,
            language=req.language,
            cohort=req.cohort,
            partition=req.partition,
            challenge_stratum=req.challenge_stratum,
            source_channel=req.source_channel,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))


@router.get("/packet")
async def get_blind_packet_endpoint(
    limit: int = Query(default=50, ge=1, le=500),
    x_reviewer_token: Optional[str] = Header(default=None, alias="X-Reviewer-Token"),
):
    store = get_portal_store()
    actor = _require_reviewer(["annotator_a", "annotator_b"], x_reviewer_token, store)
    items = store.get_blind_packet_for_reviewer(
        reviewer_id=actor["reviewer_id"],
        role=actor["role"],
        limit=limit,
    )
    return {"reviewer_id": actor["reviewer_id"], "role": actor["role"], "count": len(items), "items": items}


@router.post("/annotations")
async def submit_blind_annotation_endpoint(
    req: BlindAnnotationRequest,
    x_reviewer_token: Optional[str] = Header(default=None, alias="X-Reviewer-Token"),
):
    store = get_portal_store()
    actor = _require_reviewer(["annotator_a", "annotator_b"], x_reviewer_token, store)
    try:
        return store.submit_blind_annotation(
            reviewer_id=actor["reviewer_id"],
            role=actor["role"],
            scenario_id=req.scenario_id,
            category=req.category,
            priority=req.priority,
            language=req.language,
            safety_risk_tier=req.safety_risk_tier,
            escalation_required=req.escalation_required,
            annotator_confidence=req.annotator_confidence,
            notes=req.notes,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))


@router.get("/adjudication/queue")
async def get_adjudication_queue_endpoint(
    x_reviewer_token: Optional[str] = Header(default=None, alias="X-Reviewer-Token"),
):
    store = get_portal_store()
    actor = _require_reviewer(["adjudicator"], x_reviewer_token, store)
    items = store.get_adjudication_queue(actor["reviewer_id"])
    return {"adjudicator_id": actor["reviewer_id"], "pending_count": len(items), "items": items}


@router.post("/adjudication")
async def submit_adjudication_endpoint(
    req: AdjudicationRequest,
    x_reviewer_token: Optional[str] = Header(default=None, alias="X-Reviewer-Token"),
):
    store = get_portal_store()
    actor = _require_reviewer(["adjudicator"], x_reviewer_token, store)
    try:
        return store.submit_adjudication(
            adjudicator_id=actor["reviewer_id"],
            scenario_id=req.scenario_id,
            final_category=req.final_category,
            final_priority=req.final_priority,
            final_language=req.final_language,
            final_safety_risk_tier=req.final_safety_risk_tier,
            final_escalation_required=req.final_escalation_required,
            rationale=req.rationale,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))


@router.get("/audit/verify", dependencies=[Depends(verify_admin_access)])
async def verify_audit_endpoint(
    min_scenarios: int = Query(default=300, ge=1, le=5000),
    min_kappa: float = Query(default=0.80, ge=0.0, le=1.0),
):
    store = get_portal_store()
    return store.evaluate_status(min_scenarios=min_scenarios, min_kappa=min_kappa)


@router.post("/seal", dependencies=[Depends(verify_admin_access)])
async def seal_export_endpoint(
    min_scenarios: int = Query(default=300, ge=1, le=5000),
    min_kappa: float = Query(default=0.80, ge=0.0, le=1.0),
):
    store = get_portal_store()
    try:
        return store.export_sealed(min_scenarios=min_scenarios, min_kappa=min_kappa)
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))
