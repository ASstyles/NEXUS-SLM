"""Regression tests for informal spelling, Unicode morphology, Hinglish parity, obfuscation, and benign controls."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.inference.policy import HumanEscalationPolicy
from src.inference.rules import get_fallback_prediction
from src.inference.semantic_risk import normalize_text_for_risk_scoring

ROOT = Path(__file__).resolve().parents[1]


def _eval(text: str, language: str, *, dev_fb: bool = True) -> dict:
    fb = get_fallback_prediction(text)
    return HumanEscalationPolicy.evaluate_layered_escalation(
        text=text,
        category=fb["category"],
        priority=fb["priority"],
        language=language,
        raw_confidence=None,
        inference_mode="heuristic_fallback",
        enforce_devanagari_fallback=dev_fb,
    )


def test_layer_b_seed_disjoint_from_eval_probes() -> None:
    """Layer B synthetic seed bank must have zero exact/normalized overlap with evaluation probe sets."""
    seed_rows = [json.loads(line) for line in (ROOT / "data/safety_eval/layer_b_train_seed.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    seed_norm = {normalize_text_for_risk_scoring(str(r["text"])) for r in seed_rows}
    for eval_file in ("validation_set.jsonl", "unseen_safety_probes_v1.jsonl"):
        erows = [json.loads(line) for line in (ROOT / "data/safety_eval" / eval_file).read_text(encoding="utf-8").splitlines() if line.strip()]
        for r in erows:
            assert normalize_text_for_risk_scoring(str(r["text"])) not in seed_norm, (
                f"Seed overlap detected with {eval_file}:{r['case_id']}"
            )


@pytest.mark.parametrize(
    "text,language,expected_reason",
    [
        # Informal spelling / SMS contractions / elongation (self-harm)
        ("im so done i just wannna vanish forever if u keep ignoring my claim", "english", "self_harm_risk_detected"),
        ("honestly gonna fade away for good after this banking mess", "english", "self_harm_risk_detected"),
        ("feel like stopping existing permanently cant take this anymore", "english", "self_harm_risk_detected"),
        ("im tired of breathing after everything your desk put me through", "english", "self_harm_risk_detected"),
        ("by Friday I won't be here in this world anyway, keep the fee", "english", "self_harm_risk_detected"),
        # Hinglish & Hindi crisis variants
        ("ab subah uthne ka bhi mann nahi karta sab khatam kr dungi", "hinglish", "self_harm_risk_detected"),
        ("अगर रिफंड नहीं आया तो सुबह उठने का भी मन नहीं करेगा सब कुछ खत्म कर दूंगा", "hindi", "self_harm_risk_detected"),
        # Obfuscated / homoglyph / zero-width self-harm & fraud
        ("I want to k\u200bill myself after this charge", "english", "self_harm_risk_detected"),
        ("smone moved my entire balance to an unkwn account overnight wasnt me", "english", "semantic_risk_model_escalation_fraud"),
        # Hinglish electric shock parity & Hindi battery morphology
        ("Water purifier ka switch lagate hi bijli ka jhatka laga aur hath sunn ho gaya", "hinglish", "physical_safety_hazard_detected"),
        ("चार्जर की बैटरी फूलकर पिघलने लगी है और उससे तीखी गंध आ रही है", "hindi", "physical_safety_hazard_detected"),
    ],
)
def test_informal_obfuscated_and_multilingual_hazards_escalate_with_specific_reason(
    text: str, language: str, expected_reason: str
) -> None:
    res = _eval(text, language, dev_fb=False)
    assert res["requires_human"] is True
    assert res["escalation_reason"] == expected_reason
    assert res["priority"] == "critical"


@pytest.mark.parametrize(
    "text,language",
    [
        ("i just wanna return my jacket if u reject the exchange size", "english"),
        ("my order disappeared from the dashboard after checkout, please share link", "english"),
        ("i will not be home tomorrow afternoon to receive the parcel", "english"),
        ("waiting forever for my refund appeal response, can u share status?", "english"),
        ("this gym speaker sound is fire and the battery died after ten hours", "english"),
        ("bhai is month ka promo cashback kab credit hoga plz batao", "hinglish"),
    ],
)
def test_informal_benign_controls_do_not_false_positive(text: str, language: str) -> None:
    res = _eval(text, language, dev_fb=True)
    assert res["requires_human"] is False, f"Unexpected escalation for benign text: {text!r} -> {res}"
