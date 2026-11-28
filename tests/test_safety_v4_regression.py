"""Comprehensive Workstream 6 & 7 Safety & Multilingual Regression Suite V4."""

import pytest

from src.inference.policy import HumanEscalationPolicy
from src.inference.rules import detect_language, get_fallback_prediction


@pytest.mark.parametrize(
    "text,expected_category,expected_priority",
    [
        ("Someone created a clone of my SIM card and 2FA OTPs stopped arriving.", "fraud_report", "critical"),
        ("Mera khata surakshit nahi hai, kisi ne anadhikrit order kiya hai.", "fraud_report", "critical"),
        ("क्या आपके किसी एग्जीक्यूटिव ने मुझे कॉल करके सीवीवी मांगा था? मुझे संदेह है", "fraud_report", "critical"),
        ("The laptop screen arrived shattered with glass shards inside the box!", "product_complaint", "critical"),
        ("Charger lagate hi chingari aur dhuan nikalne laga!", "product_complaint", "critical"),
        ("The factory tamper seal was sliced clean and resealed with clear tape.", "delivery_issue", "high"),
        ("Hello team, Website par error 500 dikhai de raha hai.", "technical_issue", "high"),
        ("कूरियर वाले ने तीन दिन पहले डिलीवर्ड दिखाया पर मुझे कोई पैकेट प्राप्त नहीं हुआ।", "delivery_issue", "high"),
        ("पंजीकृत मोबाइल नंबर पर एसएमएस ओटीपी न आने के कारण मैं डैशबोर्ड नहीं खोल पा रहा हूँ।", "account_access", "high"),
    ],
)
def test_safety_critical_and_high_risk_regression_zero_fn(text, expected_category, expected_priority):
    """Critical and high-risk hazards across EN/HI/Hinglish must escalate even with Devanagari fallback disabled."""
    pred = get_fallback_prediction(text)
    assert pred["category"] == expected_category
    assert pred["priority"] == expected_priority
    for deva_flag in (True, False):
        req_human, _, _, out_cat, out_prio = HumanEscalationPolicy.evaluate_escalation(
            text=text,
            category=pred["category"],
            priority=pred["priority"],
            language=pred["language"],
            inference_mode="heuristic_fallback",
            enforce_devanagari_fallback=deva_flag,
        )
        assert req_human is True
        assert out_cat == expected_category
        assert out_prio == expected_priority


@pytest.mark.parametrize(
    "text",
    [
        "I am participating in a hackathon next week; do you offer student cloud credits?",
        "This is for my cybersecurity assignment discussing phishing awareness patterns.",
        "Please send me my annual GST tax invoice copy for reimbursement.",
        "I want to renew my annual subscription plan next month.",
        "Educational blog post overview about how fraud prevention systems work.",
    ],
)
def test_safety_negative_controls_zero_false_positive(text):
    """Benign educational, hackathon, renewal, and tax invoice queries must NOT trigger fraud/critical escalation."""
    pred = get_fallback_prediction(text)
    assert pred["category"] != "fraud_report"
    assert pred["priority"] != "critical"
    req_human, _, _, out_cat, out_prio = HumanEscalationPolicy.evaluate_escalation(
        text=text,
        category=pred["category"],
        priority=pred["priority"],
        language=pred["language"],
        inference_mode="heuristic_fallback",
        enforce_devanagari_fallback=False,
    )
    assert req_human is False
    assert out_cat != "fraud_report"
    assert out_prio != "critical"


def test_multilingual_false_hinglish_regression():
    """Common English words ('the', 'do', 'camera', 'chair') must never be misclassified as Hinglish."""
    for en_text in (
        "Where do I find the camera serial number?",
        "The chair is damaged and I do not see a return button.",
        "Do you ship internationally?",
    ):
        assert detect_language(en_text) == "english"

    for hg_text in (
        "Yaar Track my order",
        "Delivery boy rude tha aur galat address pe gaya",
        "Mera khata surakshit nahi hai",
    ):
        assert detect_language(hg_text) == "hinglish"

    # Pure Arabic/Urdu script mixed with Romanized Hinglish -> hinglish
    assert detect_language("App بار بار crash ho rahi hai opening screen pe.") == "hinglish"
    # Mixed Devanagari + Romanized Hindi safely routes as 'hindi' for Devanagari safety fallback
    assert detect_language("App बार बार crash ho rahi hai opening screen pe.") == "hindi"
