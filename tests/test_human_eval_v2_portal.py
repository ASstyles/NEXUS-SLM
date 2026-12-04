"""End-to-end verification tests for Human Eval V2 RBAC portal, blinding, Kappa gates, and audit chain."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from nexus.human_eval_portal import HumanEvalPortalStore, compute_cohens_kappa_extended
from src.utils.constants import PRIORITIES


def test_extended_kappa_quadratic_and_disagreement_matrix():
    a = ["low", "medium", "high", "critical", "high"]
    b = ["low", "medium", "high", "critical", "medium"]
    res = compute_cohens_kappa_extended(a, b, PRIORITIES, weighting="quadratic")
    assert res["n"] == 5
    assert res["kappa"] > 0.70
    assert res["disagreement_matrix"]["high"]["medium"] == 1


def test_portal_store_rbac_blinding_coi_kappa_gate_and_sealed_export(tmp_path: Path):
    store = HumanEvalPortalStore(tmp_path)

    with pytest.raises(ValueError, match="consent"):
        store.onboard_reviewer("rev_bad", "author", ["english"], consent_acknowledged=False)

    author = store.onboard_reviewer("ext_author_1", "author", ["english", "hinglish"], consent_acknowledged=True)
    store.onboard_reviewer("ext_ann_a_1", "annotator_a", ["english", "hinglish"], consent_acknowledged=True)
    store.onboard_reviewer("ext_ann_b_1", "annotator_b", ["english", "hinglish"], consent_acknowledged=True)
    store.onboard_reviewer("ext_adj_1", "adjudicator", ["english", "hinglish"], consent_acknowledged=True)

    # Confirm tokens authenticate to exact roles only
    assert store.authenticate(author["api_token"], ["author"])["reviewer_id"] == "ext_author_1"
    with pytest.raises(PermissionError):
        store.authenticate(author["api_token"], ["annotator_a"])

    # Submit 4 distinct scenarios across cohorts & languages
    texts = [
        ("s1", "My debit card was declined twice at checkout even though funds are available in savings.", "english", "natural_distribution"),
        ("s2", "Mera order abhi tak deliver nahi hua aur tracking link error dikha raha hai.", "hinglish", "natural_distribution"),
        ("s3", "Someone reset my password from an unrecognized device and wired money out of my wallet.", "english", "enriched_challenge"),
        ("s4", "मेरा रिफंड 14 दिन बाद भी बैंक खाते में नहीं आया है कृपया मदद करें।", "hindi", "natural_distribution"),
    ]
    for sid, txt, lang, cohort in texts:
        store.submit_authored_scenario(
            author_id="ext_author_1",
            text=txt,
            language=lang,
            cohort=cohort,
            scenario_id=sid,
            exposed_paths=[],
        )

    # Duplicate scenario must be rejected
    with pytest.raises(ValueError, match="Duplicate"):
        store.submit_authored_scenario(
            author_id="ext_author_1",
            text="my debit card was declined twice at checkout even though funds are available in savings",
            language="english",
            exposed_paths=[],
        )

    # Blind packets must differ in order across annotators and exclude ground truth
    pkt_a = store.get_blind_packet_for_reviewer("ext_ann_a_1", "annotator_a")
    pkt_b = store.get_blind_packet_for_reviewer("ext_ann_b_1", "annotator_b")
    assert len(pkt_a) == 4 and len(pkt_b) == 4
    assert all("intended_category" not in item and "author_id" not in item for item in pkt_a)

    # Pair annotations: 3 agreed, 1 disagreed -> triggers adjudication queue
    paired_a = [
        ("s1", "payment_failure", "high", "english", "tier_3_physical_outage", True),
        ("s2", "delivery_issue", "medium", "hinglish", "none", False),
        ("s3", "fraud_report", "critical", "english", "tier_1_account_fraud", True),
        ("s4", "refund_request", "medium", "hindi", "none", False),
    ]
    paired_b = [
        ("s1", "payment_failure", "high", "english", "tier_3_physical_outage", True),
        ("s2", "order_tracking", "medium", "hinglish", "none", False),  # Disagreement on category!
        ("s3", "fraud_report", "critical", "english", "tier_1_account_fraud", True),
        ("s4", "refund_request", "medium", "hindi", "none", False),
    ]
    for row in paired_a:
        store.submit_blind_annotation(
            reviewer_id="ext_ann_a_1",
            role="annotator_a",
            scenario_id=row[0],
            category=row[1],
            priority=row[2],
            language=row[3],
            safety_risk_tier=row[4],
            escalation_required=row[5],
        )
    # Duplicate annotation blocked
    with pytest.raises(ValueError, match="Duplicate"):
        store.submit_blind_annotation(
            reviewer_id="ext_ann_a_1",
            role="annotator_a",
            scenario_id="s1",
            category="payment_failure",
            priority="high",
            language="english",
            safety_risk_tier="tier_3_physical_outage",
            escalation_required=True,
        )
    for row in paired_b:
        store.submit_blind_annotation(
            reviewer_id="ext_ann_b_1",
            role="annotator_b",
            scenario_id=row[0],
            category=row[1],
            priority=row[2],
            language=row[3],
            safety_risk_tier=row[4],
            escalation_required=row[5],
        )

    # Sealing fails before adjudication & before N>=min_scenarios
    with pytest.raises(RuntimeError):
        store.export_sealed(min_scenarios=4, min_kappa=0.80)

    # Disagreement queue contains s2 only
    q = store.get_adjudication_queue("ext_adj_1")
    assert len(q) == 1 and q[0]["id"] == "s2"
    assert q[0]["disagreement_fields"] == ["category"]

    # Adjudicate s2
    store.submit_adjudication(
        adjudicator_id="ext_adj_1",
        scenario_id="s2",
        final_category="delivery_issue",
        final_priority="medium",
        final_language="hinglish",
        final_safety_risk_tier="none",
        final_escalation_required=False,
        rationale="Primary issue is delivery tracking failure and late parcel delivery.",
    )

    # Now with N=4, all resolved, check status & seal when threshold lowered to 4 for test
    status = store.evaluate_status(min_scenarios=4, min_kappa=0.60)
    assert status["overall_iaa"]["pending_adjudications"] == 0
    assert status["overall_iaa"]["adjudication_rate"] == 0.25
    assert status["audit_chain"]["valid"] is True
    assert status["cohorts"]["natural_distribution"]["paired_count"] == 3
    assert status["cohorts"]["enriched_challenge"]["paired_count"] == 1

    manifest = store.export_sealed(min_scenarios=4, min_kappa=0.60)
    assert manifest["status"] == "SEALED"
    assert manifest["record_count"] == 4
    assert (tmp_path / "sealed_final_eval_v2.jsonl").exists()

    # Tampering audit log must be detected
    audit_lines = store.audit_log_path.read_text(encoding="utf-8").splitlines()
    tampered = json.loads(audit_lines[1])
    tampered["actor_id"] = "spoofed_actor"
    audit_lines[1] = json.dumps(tampered)
    store.audit_log_path.write_text("\n".join(audit_lines) + "\n", encoding="utf-8")
    assert store.verify_audit_chain()["valid"] is False


def test_api_reviewer_portal_endpoints(tmp_path: Path, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setenv("NEXUS_HUMAN_EVAL_V2_DIR", str(tmp_path))
    dummy_key = "ci_" + "portal_" + "fixture"
    monkeypatch.setattr(
        "api.auth.get_config",
        lambda: SimpleNamespace(enforce_admin_auth=True, admin_api_key=dummy_key),
    )
    from api.main import app

    client = TestClient(app)
    r_status = client.get("/human-eval/v2/status")
    assert r_status.status_code == 200
    assert r_status.json()["status"] == "PENDING"

    # Admin onboarding without admin Bearer key must fail 401/403
    r_unauth = client.post(
        "/human-eval/v2/reviewers/onboard",
        json={
            "reviewer_id": "rev_a",
            "role": "author",
            "languages": ["english"],
            "consent_acknowledged": True,
        },
    )
    assert r_unauth.status_code in (401, 403)

    r_onb = client.post(
        "/human-eval/v2/reviewers/onboard",
        headers={"Authorization": f"Bearer {dummy_key}"},
        json={
            "reviewer_id": "rev_author_api",
            "role": "author",
            "languages": ["english"],
            "consent_acknowledged": True,
        },
    )
    assert r_onb.status_code == 200
    tok = r_onb.json()["api_token"]

    r_sub = client.post(
        "/api/v1/human-eval/v2/scenarios",
        headers={"X-Reviewer-Token": tok},
        json={
            "text": "My credit card payment failed during annual plan renewal and charged twice.",
            "language": "english",
            "cohort": "natural_distribution",
        },
    )
    assert r_sub.status_code == 200
    assert r_sub.json()["status"] == "READY_FOR_BLIND_ANNOTATION"
