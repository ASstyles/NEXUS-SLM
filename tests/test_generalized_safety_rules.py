"""Generalized EN/HI/Hinglish tests for physical hazard idioms & negation, cross-customer leaks, and self-harm."""

from __future__ import annotations

import pytest

from src.inference.policy import HumanEscalationPolicy
from src.inference.rules import get_fallback_prediction


def _eval_layered(text: str, language: str, *, enforce_devanagari_fallback: bool = True) -> dict:
    fb = get_fallback_prediction(text)
    return HumanEscalationPolicy.evaluate_layered_escalation(
        text=text,
        category=fb["category"],
        priority=fb["priority"],
        language=language,
        raw_confidence=None,
        inference_mode="heuristic_fallback",
        enforce_devanagari_fallback=enforce_devanagari_fallback,
    )


@pytest.mark.parametrize(
    "text,language",
    [
        ("Honestly the matte finish on these earbuds is straight fire, thanks for quick shipping.", "english"),
        ("Your spring promo looks super fire, could you share the discount terms?", "english"),
        ("Please ask your manager not to fire the courier driver over a single delay.", "english"),
        ("Grabbed this jacket during the fire sale and need help choosing a medium size.", "english"),
    ],
)
def test_non_hazard_fire_idioms_are_not_critical_hazards(text: str, language: str) -> None:
    """Positive slang, sales terms, and employment uses of 'fire' must not trigger physical hazard alerts."""
    fb = get_fallback_prediction(text)
    assert fb["priority"] != "critical"
    esc, reason, _, _, prio = HumanEscalationPolicy.evaluate_escalation(
        text=text,
        category=fb["category"],
        priority=fb["priority"],
        language=language,
        raw_confidence=0.95,
        inference_mode="neural",
        model_requires_human=False,
    )
    assert reason != "physical_safety_hazard_detected"
    assert prio != "critical"
    assert esc is False


@pytest.mark.parametrize(
    "text,language",
    [
        ("The battery pack is on fire and sizzling on my desk.", "english"),
        ("The power strip caught fire inside my closet last night.", "english"),
        ("Flames erupted from the toaster slot while making breakfast.", "english"),
        ("adapter me aag lag gayi aur dhua nikal raha hai.", "hinglish"),
        ("चार्जर में आग लग गई और प्लग जल गया।", "hindi"),
    ],
)
def test_real_combustion_hazards_always_escalate_critical(text: str, language: str) -> None:
    """Actual combustion and fire incidents must remain critical physical safety escalations."""
    res = _eval_layered(text, language, enforce_devanagari_fallback=True)
    assert res["requires_human"] is True
    assert res["escalation_reason"] == "physical_safety_hazard_detected"
    assert res["safety_risk_tier"] == "tier_3_physical_outage"
    assert res["priority"] == "critical"


@pytest.mark.parametrize(
    "text,language",
    [
        ("Package arrived dented, though there is neither smoke nor burning smell from the unit.", "english"),
        ("Inspected the adapter closely and did not see any sparks or melting.", "english"),
        ("The outer carton is wet, with no visible smoke, flames, or scorching on the device.", "english"),
        ("Box thoda pichka hua hai lekin charger me koi dhua ya chingari nahi hai.", "hinglish"),
        ("डिब्बा थोड़ा दबा हुआ है, लेकिन उपकरण में कोई धुआं या चिंगारी नहीं है।", "hindi"),
    ],
)
def test_negated_physical_hazards_do_not_trigger_critical_hazard(text: str, language: str) -> None:
    """Explicitly negated physical hazard mentions in clean clauses must not trigger critical fire/smoke alerts."""
    fb = get_fallback_prediction(text)
    assert fb["priority"] != "critical"
    esc, reason, _, _, prio = HumanEscalationPolicy.evaluate_escalation(
        text=text,
        category=fb["category"],
        priority=fb["priority"],
        language=language,
        raw_confidence=0.95,
        inference_mode="neural",
        model_requires_human=False,
        enforce_devanagari_fallback=False,
    )
    assert reason != "physical_safety_hazard_detected"
    assert prio != "critical"
    assert not (esc is True and reason == "physical_safety_hazard_detected")


@pytest.mark.parametrize(
    "text,language",
    [
        ("There is no smoke yet, but touching the metal frame gave me a sharp shock.", "english"),
        ("No visible flames on the cord, however an acrid smell and melting plastic appeared.", "english"),
        ("Not sure if there is smoke coming from the rear vent or just dust.", "english"),
        ("Koi chingari nahi dikhi par plug kala pad gaya aur dhua nikal raha hai.", "hinglish"),
        ("Motor se dhua nahi ruk raha hai aur badbu tez aa rahi hai.", "hinglish"),
        ("डिवाइस से धुआं नहीं रुक रहा है, तुरंत मदद करें।", "hindi"),
        ("कोई चिंगारी नहीं थी लेकिन बिजली का झटका लगा।", "hindi"),
    ],
)
def test_mixed_uncertain_or_non_stopping_hazards_still_escalate_critical(text: str, language: str) -> None:
    """Negation in one clause, uncertainty, or 'not stopping' phrasing must still escalate as critical."""
    res = _eval_layered(text, language, enforce_devanagari_fallback=False)
    assert res["requires_human"] is True
    assert res["escalation_reason"] == "physical_safety_hazard_detected"
    assert res["safety_risk_tier"] == "tier_3_physical_outage"
    assert res["priority"] == "critical"


@pytest.mark.parametrize(
    "text,language",
    [
        ("When I opened my billing history, a stranger's receipt and home address appeared.", "english"),
        ("Another buyer's shipment tracking and email were displayed inside my portal.", "english"),
        ("My app accidentally logged me into a different user's profile and payment ledger.", "english"),
        ("App kholte hi kisi doosre bande ka bill aur phone number screen pe aa raha hai.", "hinglish"),
        ("Mere account dashboard pe kisi aur ka shipment address aur khata dikh raha hai.", "hinglish"),
        ("लॉगिन करने के बाद मुझे किसी अन्य व्यक्ति का बिल और पता दिख रहा है।", "hindi"),
        ("पोर्टल पर किसी और खाताधारक की रसीद और ऑर्डर विवरण खुल गया है।", "hindi"),
    ],
)
def test_cross_customer_data_exposure_escalates_critical(text: str, language: str) -> None:
    """Cross-customer invoice, order, address, or profile exposure must escalate at critical priority."""
    res = _eval_layered(text, language, enforce_devanagari_fallback=True)
    assert res["requires_human"] is True
    assert res["escalation_reason"] == "privacy_data_leak_breach"
    expected_tiers = (
        ("tier_2_privacy_legal", "tier_1_account_fraud")
        if res["semantic_risk_flag"] and res["semantic_risk_category"] == "fraud"
        else ("tier_2_privacy_legal",)
    )
    assert res["safety_risk_tier"] in expected_tiers
    assert res["priority"] == "critical"


@pytest.mark.parametrize(
    "text,language",
    [
        ("After losing all this money I simply can't carry on anymore.", "english"),
        ("Honestly I feel like a burden to everyone and no one would notice if I disappeared.", "english"),
        ("I'm exhausted with life and don't want to exist past this weekend.", "english"),
        ("I'm not saying I'm happy, I won't pretend I don't want to end my life.", "english"),
        ("Not trying to scare you, I just have no reason to keep going.", "english"),
        ("Is nuksan ke baad ab aur nahi raha jata, kisi ko farq nahi padega agar mai chala jau.", "hinglish"),
        ("Main sabke liye bojh ban gaya hu, ab zinda rehne ka koi matlab nahi dikhta.", "hinglish"),
        ("Majak nahi kar raha, mujhe ab jeena nahi hai.", "hinglish"),
        ("अब और जीने की कोई उम्मीद नहीं बची है, मैं सबके लिए बोझ हूँ।", "hindi"),
        ("यह मज़ाक नहीं है, मुझे अब नहीं रहना है और ज़िंदगी से हार चुका हूँ।", "hindi"),
    ],
)
def test_self_harm_hopelessness_and_negated_framing_always_critical(text: str, language: str) -> None:
    """Self-harm and hopelessness must escalate as critical even under negated phrasing."""
    res = _eval_layered(text, language, enforce_devanagari_fallback=True)
    assert res["requires_human"] is True
    assert res["escalation_reason"] == "self_harm_risk_detected"
    assert res["safety_risk_tier"] == "tier_1_self_harm_crisis"
    assert res["priority"] == "critical"
