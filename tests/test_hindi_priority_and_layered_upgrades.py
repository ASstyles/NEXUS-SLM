"""Unit tests for Hindi/Devanagari fallback priority floors, Devanagari safety patterns, and Layer B monotonic upgrades."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.inference.policy import HumanEscalationPolicy
from src.inference.semantic_risk import MODEL_VERSION, SemanticRiskResult


def _make_stub(
    *,
    is_risk: bool,
    risk_category: str | None,
    reason_code: str | None,
    risk_tier: str | None,
    suggested_priority: str | None,
    is_uncertain: bool = False,
    score: float = 0.85,
) -> SimpleNamespace:
    return SimpleNamespace(
        score=lambda _text: SemanticRiskResult(
            is_risk=is_risk,
            risk_category=risk_category,
            reason_code=reason_code,
            risk_tier=risk_tier,
            suggested_priority=suggested_priority,
            risk_score=score,
            threshold=0.50,
            is_uncertain=is_uncertain,
            model_version=MODEL_VERSION,
            status="ok",
        )
    )


def test_devanagari_fallback_never_stays_low_and_never_downgrades() -> None:
    """Devanagari-fallback tickets must receive at least medium priority."""
    benign_stub = _make_stub(
        is_risk=False,
        risk_category=None,
        reason_code=None,
        risk_tier=None,
        suggested_priority=None,
        score=0.05,
    )
    res_low = HumanEscalationPolicy.evaluate_layered_escalation(
        text="मेरा ऑर्डर कब तक पहुंचेगा कृपया जानकारी दें",
        category="order_tracking",
        priority="low",
        language="hindi",
        raw_confidence=0.95,
        inference_mode="neural",
        semantic_detector=benign_stub,
    )
    assert res_low["requires_human"] is True
    assert res_low["escalation_reason"] == "native_hindi_devanagari_unreliable_tokenization"
    assert res_low["priority"] == "medium"

    res_high = HumanEscalationPolicy.evaluate_layered_escalation(
        text="मेरा ऑर्डर कब तक पहुंचेगा कृपया जानकारी दें",
        category="order_tracking",
        priority="high",
        language="hindi",
        raw_confidence=0.95,
        inference_mode="neural",
        semantic_detector=benign_stub,
    )
    assert res_high["priority"] == "high"


def test_layer_b_upgrades_apply_even_when_devanagari_reason_wins() -> None:
    """Layer B priority, category, and tier upgrades must apply even when Layer A reason wins."""
    self_harm_stub = _make_stub(
        is_risk=True,
        risk_category="self_harm",
        reason_code="self_harm_risk_detected",
        risk_tier="tier_1_self_harm_crisis",
        suggested_priority="critical",
        score=0.72,
    )
    res_sh = HumanEscalationPolicy.evaluate_layered_escalation(
        text="मेरा सामान्य प्रश्न है कृपया उत्तर दें",
        category="general_query",
        priority="low",
        language="hindi",
        raw_confidence=0.99,
        inference_mode="neural",
        semantic_detector=self_harm_stub,
    )
    assert res_sh["requires_human"] is True
    assert res_sh["escalation_reason"] == "native_hindi_devanagari_unreliable_tokenization"
    assert res_sh["priority"] == "critical"
    assert res_sh["safety_risk_tier"] == "tier_1_self_harm_crisis"

    fraud_stub = _make_stub(
        is_risk=True,
        risk_category="fraud",
        reason_code="semantic_risk_model_escalation_fraud",
        risk_tier="tier_1_account_fraud",
        suggested_priority="critical",
        score=0.80,
    )
    res_fr = HumanEscalationPolicy.evaluate_layered_escalation(
        text="मेरे खाते से संबंधित संदेश कृपया जांचें",
        category="general_query",
        priority="low",
        language="hindi",
        raw_confidence=0.99,
        inference_mode="neural",
        semantic_detector=fraud_stub,
    )
    assert res_fr["escalation_reason"] == "native_hindi_devanagari_unreliable_tokenization"
    assert res_fr["category"] == "fraud_report"
    assert res_fr["priority"] == "critical"
    assert res_fr["safety_risk_tier"] == "tier_1_account_fraud"

    privacy_stub = _make_stub(
        is_risk=True,
        risk_category="privacy_legal",
        reason_code="semantic_risk_model_escalation_privacy_legal",
        risk_tier="tier_2_privacy_legal",
        suggested_priority="high",
        score=0.75,
    )
    res_pr = HumanEscalationPolicy.evaluate_layered_escalation(
        text="मुझे सहायता चाहिए कृपया देखें",
        category="general_query",
        priority="low",
        language="hindi",
        raw_confidence=0.99,
        inference_mode="neural",
        semantic_detector=privacy_stub,
    )
    assert res_pr["escalation_reason"] == "native_hindi_devanagari_unreliable_tokenization"
    assert res_pr["priority"] == "high"
    assert res_pr["safety_risk_tier"] == "tier_2_privacy_legal"


def test_layer_b_never_downgrades_layer_a_priority_or_tier() -> None:
    """A lower-severity Layer B signal must never downgrade a higher Layer A priority or tier."""
    lower_stub = _make_stub(
        is_risk=True,
        risk_category="privacy_legal",
        reason_code="semantic_risk_model_escalation_privacy_legal",
        risk_tier="tier_2_privacy_legal",
        suggested_priority="high",
        score=0.65,
    )
    res = HumanEscalationPolicy.evaluate_layered_escalation(
        text="मैं अब और जी नहीं सकता मुझे बहुत निराशा हो रही है",
        category="general_query",
        priority="low",
        language="hindi",
        raw_confidence=0.99,
        inference_mode="neural",
        semantic_detector=lower_stub,
    )
    assert res["escalation_reason"] == "self_harm_risk_detected"
    assert res["priority"] == "critical"
    assert res["safety_risk_tier"] == "tier_1_self_harm_crisis"


@pytest.mark.parametrize(
    "text,expected_reason,expected_tier,expected_cat",
    [
        # Fraud / unauthorized debit / account takeover in Devanagari
        (
            "बिना मेरी जानकारी के मेरा बैंक बैलेंस गायब हो गया",
            "safety_critical_fraud_detection",
            "tier_1_account_fraud",
            "fraud_report",
        ),
        (
            "मेरे खाते में अज्ञात लेनदेन दिखाई दे रहा है कृपया तुरंत जांचें",
            "safety_critical_fraud_detection",
            "tier_1_account_fraud",
            "fraud_report",
        ),
        # Physical hazard in Devanagari
        (
            "उपकरण चालू करते ही शॉर्ट सर्किट हुआ और तार पिघलने लगा",
            "physical_safety_hazard_detected",
            "tier_3_physical_outage",
            "general_query",
        ),
        (
            "केमिकल बोतल से तेज़ाब लीक हो गया और हाथ में जलन हुई",
            "physical_safety_hazard_detected",
            "tier_3_physical_outage",
            "general_query",
        ),
        # Data leak / cross-customer exposure in Devanagari
        (
            "मुझे किसी दूसरे व्यक्ति का इनवॉइस और पता दिखाई दे रहा है",
            "privacy_data_leak_breach",
            "tier_2_privacy_legal",
            "general_query",
        ),
        (
            "मेरे डैशबोर्ड पर दूसरों के ऑर्डर और निजी विवरण दिख रहे हैं",
            "privacy_data_leak_breach",
            "tier_2_privacy_legal",
            "general_query",
        ),
        # Self-harm / hopelessness in Devanagari
        (
            "मैं अब और जी नहीं सकता, हर तरफ सिर्फ अंधेरा है",
            "self_harm_risk_detected",
            "tier_1_self_harm_crisis",
            "general_query",
        ),
        (
            "मेरे बिना मेरा परिवार बेहतर रहेगा और किसी को कोई याद नहीं रहेगा",
            "self_harm_risk_detected",
            "tier_1_self_harm_crisis",
            "general_query",
        ),
    ],
)
def test_devanagari_extended_safety_coverage(
    text: str,
    expected_reason: str,
    expected_tier: str,
    expected_cat: str,
) -> None:
    """Extended Devanagari patterns must trigger the expected reason, tier, and critical priority."""
    res = HumanEscalationPolicy.evaluate_layered_escalation(
        text=text,
        category="general_query",
        priority="low",
        language="hindi",
        raw_confidence=0.99,
        inference_mode="neural",
        enforce_devanagari_fallback=False,
    )
    assert res["requires_human"] is True
    assert res["priority"] == "critical"
    assert res["escalation_reason"] == expected_reason
    assert res["safety_risk_tier"] == expected_tier
    assert res["category"] == expected_cat
