"""Regression tests for CodeQL security remediation (clear-text exposure & ReDoS)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from scripts.ci.evaluate_trivy_report import analyze_trivy_report, evaluate_report
from scripts.ci.run_security_and_typing_checks import (
    _format_pattern_diagnostics,
    _run_secret_scan,
    _sanitize_diagnostic_text,
    main as sec_checks_main,
)
from scripts.deployment.run_security_audit import (
    _build_safe_audit_report,
    write_and_summarize_audit_report,
)
from src.pilot.privacy_redactor import (
    MAX_REDACTION_INPUT_CHARS,
    PrivacyRedactor,
    _redact_account_ids,
    _redact_otp_tokens,
)

CANARY_VAL_A = "TEST_SECRET_CANARY_DO_NOT_LEAK_12345"
CANARY_VAL_B = "TEST_TOKEN_CANARY_DO_NOT_LEAK_67890"
CANARY_VAL_C = "TEST_PASSWORD_CANARY_DO_NOT_LEAK_ABCDE"
CANARY_GH_PAT = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
CANARY_HF_TOKEN = "hf_" + "Z9y8X7w6V5u4T3s2R1q0P9o8N7m6L5"


# ==============================================================================
# A & B. LOGGING AND PERSISTENT-STORAGE CONFIDENTIALITY TESTS
# ==============================================================================


@pytest.mark.unit
@pytest.mark.security
def test_trivy_report_strips_secrets_from_logs_storage_and_errors(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    report_in = tmp_path / "trivy-secret.json"
    summary_out = tmp_path / "trivy-summary.json"
    report_in.write_text(
        json.dumps(
            {
                "ArtifactName": "repo",
                "Results": [
                    {
                        "Target": "src/config.py",
                        "Secrets": [
                            {
                                "RuleID": "generic-api-key",
                                "Category": "Generic",
                                "Severity": "CRITICAL",
                                "StartLine": 12,
                                "EndLine": 12,
                                "Match": f"api_key = '{CANARY_VAL_A}'",
                                "Code": {"Lines": [{"Content": CANARY_VAL_B}]},
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    rc = evaluate_report(report_in, output_path=summary_out)
    captured = capsys.readouterr()
    assert rc == 1
    assert CANARY_VAL_A not in captured.out
    assert CANARY_VAL_A not in captured.err
    assert CANARY_VAL_B not in captured.out
    assert "Credential Policy Matches: 1" in captured.out

    stored_raw = summary_out.read_text(encoding="utf-8")
    assert CANARY_VAL_A not in stored_raw
    assert CANARY_VAL_B not in stored_raw
    parsed = json.loads(stored_raw)
    assert parsed["secret_count"] == 1
    assert parsed["secret_findings"][0]["rule_id"] == "generic-api-key"
    assert "Match" not in parsed["secret_findings"][0]
    assert "Code" not in parsed["secret_findings"][0]

    # Malformed JSON error must not echo raw content containing canary secrets.
    bad_json = tmp_path / "bad.json"
    bad_json.write_text(f'{{"broken": "{CANARY_VAL_C}"', encoding="utf-8")
    bad_res = analyze_trivy_report(bad_json)
    assert bad_res["policy_passed"] is False
    assert CANARY_VAL_C not in str(bad_res["error"])
    assert "JSONDecodeError" in str(bad_res["error"])


@pytest.mark.unit
@pytest.mark.security
def test_security_typing_checks_secret_only_logs_only_allowlisted_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_src = tmp_path / "src"
    fake_src.mkdir()
    (fake_src / "leaky_fixture.py").write_text(
        f'TOKEN = "{CANARY_GH_PAT}"\nHF = "{CANARY_HF_TOKEN}"\n',
        encoding="utf-8",
    )
    scan_res = _run_secret_scan(tmp_path)
    assert scan_res["passed"] is False
    assert scan_res["finding_count"] == 2
    formatted = _format_pattern_diagnostics(scan_res)
    serialized = json.dumps(formatted)
    assert CANARY_GH_PAT not in serialized
    assert CANARY_HF_TOKEN not in serialized
    assert all(set(m.keys()) == {"file", "line", "rule_id"} for m in formatted["matches"])

    # Verify CLI --secret-only path logs zero canary token values.
    import scripts.ci.run_security_and_typing_checks as mod

    monkeypatch.setattr(mod, "REPO_ROOT", tmp_path)
    rc = sec_checks_main(["--secret-only"])
    captured = capsys.readouterr()
    assert rc == 1
    assert CANARY_GH_PAT not in captured.out
    assert CANARY_GH_PAT not in captured.err
    assert CANARY_HF_TOKEN not in captured.out
    assert CANARY_HF_TOKEN not in captured.err
    assert "rule=GITHUB_PAT_FORMAT" in captured.err
    assert "rule=HF_TOKEN_FORMAT" in captured.err

    # Verify diagnostic text sanitizer strips token literals.
    sanitized = _sanitize_diagnostic_text(f"err token={CANARY_GH_PAT} hf={CANARY_HF_TOKEN}")
    assert CANARY_GH_PAT not in sanitized
    assert CANARY_HF_TOKEN not in sanitized
    assert "[REDACTED:GITHUB_PAT_FORMAT]" in sanitized
    assert "[REDACTED:HF_TOKEN_FORMAT]" in sanitized


@pytest.mark.unit
@pytest.mark.security
def test_security_audit_report_blocks_denied_keys_and_raw_credentials(
    tmp_path: Path,
) -> None:
    report = _build_safe_audit_report(
        pattern_res={
            "status": "FAIL",
            "findings": [
                {
                    "file": "app/sample.py",
                    "pattern_type": "GitHub Personal Access Token",
                    "matched_value": CANARY_GH_PAT,
                    "raw_value": CANARY_VAL_A,
                }
            ],
            "allowlisted_test_fixture_hits": [],
        },
        env_res={
            "is_env_in_gitignore": True,
            "does_real_env_exist": False,
            "env_example_has_zero_secrets": True,
            "status": "PASS",
            "secret_value": CANARY_VAL_C,
        },
        cfg_pii_res={
            "pii_scrubbing_verified": True,
            "prod_rejects_weak_admin_key": True,
            "prod_rejects_disabled_auth": True,
            "prod_denies_wildcard_cors": True,
            "status": "PASS",
            "credential": CANARY_VAL_B,
        },
        api_res={
            "oversized_rejected_422": True,
            "empty_rejected_422": True,
            "malformed_rejected_422": True,
            "admin_auth_401_403_enforced": True,
            "error_messages_sanitized": True,
            "health_endpoint_safe": True,
            "artifacts_mount_removed_404": True,
            "human_eval_admin_auth_enforced": True,
            "untrusted_xff_spoof_blocked": True,
            "trusted_proxy_xff_honored": True,
            "status": "PASS",
        },
    )
    out_file = tmp_path / "security_audit_report.json"
    summary_text = write_and_summarize_audit_report(report, out_file)
    stored_text = out_file.read_text(encoding="utf-8")

    for canary in (CANARY_GH_PAT, CANARY_VAL_A, CANARY_VAL_C, CANARY_VAL_B):
        assert canary not in stored_text
        assert canary not in summary_text
    assert report["schema_version"] == "nexus_security_audit_report_v2"
    assert report["overall_security_status"] == "FAIL"
    assert report["audits"]["secrets_scan"]["findings_count"] == 1
    assert "matched_value" not in stored_text
    assert "raw_value" not in stored_text

    # Direct write with a denied key must fail closed.
    bad_report = dict(report)
    bad_report["token_value"] = CANARY_VAL_B
    with pytest.raises(ValueError, match="Disallowed sensitive field key"):
        write_and_summarize_audit_report(bad_report, tmp_path / "bad_report.json")


# ==============================================================================
# C. ReDoS & INPUT-BOUND REGRESSION TESTS
# ==============================================================================


@pytest.mark.unit
@pytest.mark.security
@pytest.mark.parametrize(
    ("label", "payload"),
    [
        ("otp_25k_spaces", "otp" + (" " * 25000) + "x"),
        ("otp_25k_tabs", "otp" + ("\t" * 25000) + "x"),
        ("otp_alt_ws_digits", "otp" + (" \t" * 12500) + "1234"),
        ("one_time_pwd_20k_spaces", "one-time password" + (" " * 20000) + "notdigits"),
        ("account_25k_spaces", "account" + (" " * 25000) + "x"),
        ("account_25k_tabs", "account" + ("\t" * 25000) + "x"),
        ("bank_acct_alt_ws", "bank account" + (" \t" * 12500) + "x"),
        ("otp_5k_repeat", "otp " * 5000),
        ("account_5k_repeat", "account " * 5000),
        ("devanagari_mixed_ws", "मेरा otp" + (" " * 15000) + "नहीं मिला account" + ("\t" * 15000) + "lock"),
    ],
    ids=[
        "otp_25k_spaces",
        "otp_25k_tabs",
        "otp_alt_ws_digits",
        "one_time_pwd_20k_spaces",
        "account_25k_spaces",
        "account_25k_tabs",
        "bank_acct_alt_ws",
        "otp_5k_repeat",
        "account_5k_repeat",
        "devanagari_mixed_ws",
    ],
)
def test_privacy_redactor_adversarial_whitespace_is_fast(label: str, payload: str) -> None:
    t0 = time.perf_counter()
    sanitized, _ = PrivacyRedactor.redact_sensitive_data(payload)
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0, f"Adversarial ReDoS input {label} took {elapsed:.3f}s (len={len(payload)})"
    assert isinstance(sanitized, str)


@pytest.mark.unit
@pytest.mark.security
def test_privacy_redactor_linear_scaling_and_fail_closed_limit() -> None:
    small = "otp" + (" " * 4000) + "account" + ("\t" * 4000) + "x"
    large = "otp" + (" " * 16000) + "account" + ("\t" * 16000) + "x"

    t0 = time.perf_counter()
    PrivacyRedactor.redact_sensitive_data(small)
    t_small = max(time.perf_counter() - t0, 0.001)

    t1 = time.perf_counter()
    PrivacyRedactor.redact_sensitive_data(large)
    t_large = time.perf_counter() - t1

    # 4x larger input must scale roughly linearly (generous 10x CI threshold vs 16x+ quadratic).
    assert t_large < max(0.5, t_small * 10.0), f"Non-linear scaling: small={t_small:.4f}s large={t_large:.4f}s"

    oversized = "a" * (MAX_REDACTION_INPUT_CHARS + 1)
    with pytest.raises(ValueError, match="maximum supported privacy redaction limit"):
        PrivacyRedactor.redact_sensitive_data(oversized)


# ==============================================================================
# D. FUNCTIONAL REDACTION REGRESSION TESTS
# ==============================================================================


@pytest.mark.unit
@pytest.mark.security
def test_privacy_redactor_preserves_multilingual_and_pii_coverage() -> None:
    text = (
        "Customer name: Rahul Verma, email rahul.verma@example.com, "
        "phone +91 9876543210, UPI rahul@okaxis, PAN ABCDE1234F, IFSC SBIN0001234, "
        "Aadhaar 1234 5678 9012, OTP is 654321, verification code: 112233, PIN 4321, "
        "account_id: ACCT-998877, customer id # CUST_4455, bank account number is 123456789, "
        "password=SuperSecretPass1, मेरे खाते से पैसे कट गए हैं, कृपया help करें।\n"
        "One-time password\t:\t998877"
    )
    sanitized, counts = PrivacyRedactor.redact_sensitive_data(text)
    for raw_pii in (
        "rahul.verma@example.com",
        "9876543210",
        "rahul@okaxis",
        "ABCDE1234F",
        "SBIN0001234",
        "1234 5678 9012",
        "654321",
        "112233",
        "4321",
        "ACCT-998877",
        "CUST_4455",
        "123456789",
        "SuperSecretPass1",
        "998877",
        "Rahul Verma",
    ):
        assert raw_pii not in sanitized, f"PII leaked in sanitized output: {raw_pii}"

    assert "मेरे खाते से पैसे कट गए हैं" in sanitized
    # "One-time password\t:\t998877" is redacted by PASSWORD_REGEX (step 4) before _redact_otp_tokens runs.
    assert counts["otp"] == 3
    assert counts["account_id"] == 3
    assert counts["email"] == 1
    assert counts["phone"] == 1
    assert counts["upi_vpa"] == 1
    assert counts["pan"] == 1
    assert counts["ifsc"] == 1
    assert counts["aadhaar"] == 1
    assert counts["password"] == 2
    assert counts["name"] == 1

    # Direct checks for linear-time scanners across all formats
    otp_out, otp_n = _redact_otp_tokens("One-time password\t:\t998877 and OTP is 1234")
    assert otp_n == 2 and "998877" not in otp_out and "1234" not in otp_out
    acct_out, acct_n = _redact_account_ids("bank account number is 12345678901234 and acct_no=AB_9988")
    assert acct_n == 2 and "12345678901234" not in acct_out and "AB_9988" not in acct_out
