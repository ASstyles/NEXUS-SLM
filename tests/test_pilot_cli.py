"""Tests for real-world pilot ingestion, extended Indian/financial PII redaction,
shadow-mode execution, triage override logging, and concordance evaluation."""

import asyncio
import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest

from nexus.pilot_cli import (
    _run_shadow_async,
    evaluate_pilot_run,
    ingest_and_anonymize,
    pseudonymize_ticket_id,
    record_triage_override,
    redact_pilot_text,
)
from src.pilot.privacy_redactor import PrivacyRedactor


def test_extended_indian_and_financial_pii_redaction():
    sample = (
        "Email help@domain.in phone +91 9876543210 PAN ABCDE1234F "
        "Aadhaar 1234 5678 9012 OTP is 491023 UPI rahul.sharma@okicici "
        "link https://example.com/reset Bearer eyJhbGciOiJIUzI1NiJ9.abc"
    )
    redacted, counts = redact_pilot_text(sample)
    assert "help@domain.in" not in redacted
    assert "9876543210" not in redacted
    assert "ABCDE1234F" not in redacted
    assert "1234 5678 9012" not in redacted
    assert "491023" not in redacted
    assert "rahul.sharma@okicici" not in redacted
    assert "https://example.com/reset" not in redacted
    assert "eyJhbGciOiJIUzI1NiJ9" not in redacted
    assert counts["pan"] == 1
    assert counts["aadhaar"] == 1
    assert counts["otp"] == 1
    assert counts["upi_vpa"] == 1

    # Shadow pipeline PrivacyRedactor must apply identical Indian PII rules directly
    direct_redacted, direct_counts = PrivacyRedactor.redact_sensitive_data(sample)
    assert direct_redacted == redacted
    assert direct_counts["pan"] == 1


def test_pseudonymize_rejects_default_salt_in_production():
    with patch.dict(os.environ, {"NEXUS_ENV": "production"}, clear=False):
        os.environ.pop("NEXUS_PSEUDONYM_SALT", None)
        with pytest.raises(ValueError, match="NEXUS_PSEUDONYM_SALT"):
            pseudonymize_ticket_id("T-999")


def test_pilot_ingest_shadow_override_and_eval_pipeline(tmp_path: Path):
    raw_in = tmp_path / "raw_partner.jsonl"
    raw_rows = [
        {"ticket_id": "T100", "text": "My credit card declined and email is user1@test.com"},
        {"ticket_id": "T101", "text": "Someone stole my phone and hacked account OTP 123456"},
    ]
    raw_in.write_text("\n".join(json.dumps(r) for r in raw_rows) + "\n", encoding="utf-8")

    anon_out = tmp_path / "anon.jsonl"
    ing = ingest_and_anonymize(raw_in, anon_out, salt="unit_test_salt")
    assert ing["anonymized_written"] == 2
    assert "user1@test.com" not in anon_out.read_text(encoding="utf-8")

    shadow_out = tmp_path / "shadow.jsonl"
    audit_out = tmp_path / "audit.jsonl"
    sh = asyncio.run(_run_shadow_async(anon_out, shadow_out, audit_out, model_mode="heuristic_v3"))
    assert sh["processed_tickets"] == 2
    assert shadow_out.exists()

    # Log human ground truth / overrides for the anonymized IDs
    anon_ids = [json.loads(ln)["ticket_id"] for ln in anon_out.read_text(encoding="utf-8").splitlines()]
    ov_path = tmp_path / "overrides.jsonl"
    record_triage_override(
        ov_path,
        ticket_id=anon_ids[0],
        final_category="payment_failure",
        final_priority="high",
        final_escalation=True,
        override_reason="Confirmed card failure",
    )
    record_triage_override(
        ov_path,
        ticket_id=anon_ids[1],
        final_category="fraud_report",
        final_priority="critical",
        final_escalation=True,
        override_reason="Confirmed account compromise",
    )

    rep_path = tmp_path / "pilot_eval.json"
    ev = evaluate_pilot_run(shadow_out, ov_path, rep_path)
    assert ev["status"] == "EVALUATED"
    assert ev["matched_tickets"] == 2
    assert "category_macro_f1" in ev["classification"]
    assert ev["deployment_recommendation"] == "HOLD_OR_MORE_DATA_NEEDED"
