# CodeQL Security Remediation Report

**Repository:** `ASstyles/NEXUS-SLM`  
**Branch:** `feat/nexus-slm-final-evidence-closure`  
**Baseline Commit:** `e9c258d6b1993f57f2a95837d27ed964accdf919`  
**Remediation Commit:** Recorded upon push verification (see PR #44)  
**Scope:** Remediation of all 7 targeted GitHub CodeQL HIGH-severity alerts (zero suppressions, zero excluded files, zero workflow weakening).

> **Note:** This report reflects automated static analysis (CodeQL, Ruff, Mypy, Bandit), secret hygiene scans, and regression testing. It does not represent an external manual penetration test.

---

## 1. Original Seven Targeted CodeQL Alerts

| Alert ID | Rule ID | Severity | File & Line (Baseline) | Source-to-Sink Root Cause | Status |
|---|---|---|---|---|---|
| `#1` | `py/clear-text-storage-sensitive-data` | `error / high` | `scripts/deployment/run_security_audit.py:243` | Entire audit dictionary serialized directly to `experiments/artifacts/security_audit_report.json` without an explicit field allowlist, denied-key guard, or raw-pattern output check. | Fixed (pending GitHub CodeQL re-verify) |
| `#2` | `py/clear-text-logging-sensitive-data` | `error / high` | `scripts/deployment/run_security_audit.py:245` | Entire `report["audits"]` dictionary printed to stdout via `json.dumps(...)` instead of explicit safe scalar diagnostics. | Fixed (pending GitHub CodeQL re-verify) |
| `#15` | `py/polynomial-redos` | `warning / high` | `src/pilot/privacy_redactor.py:119` | `OTP_REGEX` contained adjacent overlapping `\s*` quantifiers around optional `(?:is|:|=)?`, allowing quadratic backtracking on repeated spaces/tabs. | Fixed (pending GitHub CodeQL re-verify) |
| `#17` | `py/clear-text-logging-sensitive-data` | `error / high` | `scripts/ci/evaluate_trivy_report.py:396` | `summary['secret_count']` from Trivy `Secrets` findings was interpolated directly into stdout; error paths also echoed raw JSON exception/item details. | Fixed (pending GitHub CodeQL re-verify) |
| `#18` | `py/clear-text-logging-sensitive-data` | `error / high` | `scripts/ci/run_security_and_typing_checks.py:144` | Raw `secret_report` dict (including regex pattern strings) was dumped directly to `stderr` via `json.dumps(...)`. | Fixed (pending GitHub CodeQL re-verify) |
| `#19` | `py/clear-text-logging-sensitive-data` | `error / high` | `scripts/ci/run_security_and_typing_checks.py:249-260` | Combined summary dict containing `overall_passed` (tainted via `secret_report["passed"]`) and unredacted `mypy_summary` was dumped to stdout. | Fixed (pending GitHub CodeQL re-verify) |
| `#20` | `py/polynomial-redos` | `warning / high` | `src/pilot/privacy_redactor.py:152` | `ACCOUNT_ID_REGEX` contained overlapping `[_\s-]*` / `\s*` quantifiers in branch 1 and `\s*(?:is|:|=)?\s*` in branch 2, causing polynomial backtracking on repeated whitespace. | Fixed (pending GitHub CodeQL re-verify) |

---

## 2. Detailed Fixes Applied

### `scripts/ci/evaluate_trivy_report.py` (Alert `#17`)
- Added `_safe_diag_text()` (printable single-line bounded metadata) and `_safe_nonneg_int()`.
- Added `_sanitize_blocking_item()` explicit allowlist serializer for vulnerability, misconfiguration, and secret findings — explicitly dropping `Match`, `Code`, or any unapproved scanner fields.
- Counted credential policy hits via an independent integer counter (`credential_policy_hits`) and logged `Credential Policy Matches: <int>` cleanly.
- Sanitized `JSONDecodeError` and `_load_exceptions()` error messages so offending JSON lines, raw exception dicts, or credential-bearing URLs cannot leak into logs.

### `scripts/ci/run_security_and_typing_checks.py` (Alerts `#18`, `#19`)
- Replaced raw regex strings in `_run_secret_scan()` with explicit allowlisted rule IDs (`PRIVATE_KEY_HEADER`, `GOOGLE_API_KEY_FORMAT`, `HF_TOKEN_FORMAT`, `GITHUB_PAT_FORMAT`).
- Added `_format_pattern_diagnostics()` and `_sanitize_diagnostic_text()` to ensure neither `--secret-only` stderr diagnostics nor `mypy`/`ruff`/`_check_config_defaults` outputs can leak raw tokens.
- Replaced raw JSON dumps in `main()` with explicit non-sensitive scalar diagnostic lines (`overall_passed`, return codes, integer finding counts, sanitized summaries).

### `scripts/deployment/run_security_audit.py` (Alerts `#1`, `#2`)
- Added `_DENIED_REPORT_KEYS`, `_safe_rel_path()`, `_serialize_finding_metadata()`, `_assert_no_denied_keys()`, and `_assert_no_pattern_values()`.
- Added `_build_safe_audit_report()` (versioned `nexus_security_audit_report_v2`) preserving downstream `audits` keys (`secrets_scan`, `environment_and_gitignore`, `pii_and_config_guards`, `api_security_controls`) while allowlisting strictly booleans, integers, status strings, relative paths, and pattern categories.
- Added `write_and_summarize_audit_report()` which fails closed on any denied key or raw credential pattern match before writing `experiments/artifacts/security_audit_report.json` and emits only concise scalar status lines to stdout.

### `src/pilot/privacy_redactor.py` (Alerts `#15`, `#20`)
- Enforced explicit fail-closed input limit `MAX_REDACTION_INPUT_CHARS = 100_000` (raises `ValueError` on oversized input; never returns unredacted text or drops uninspected suffixes).
- Replaced backtracking `OTP_REGEX` and `ACCOUNT_ID_REGEX` with keyword-anchor regexes (`OTP_LABEL_REGEX`, `ACCOUNT_LABEL_REGEX`, `BANK_ACCOUNT_LABEL_REGEX`) paired with deterministic single-pass Python index scanners (`_redact_otp_tokens()`, `_redact_account_ids()`).
- Because each whitespace scan follows a disjoint keyword match containing no keywords, worst-case runtime is strictly `O(n)` with zero backtracking and no whitespace-padding bypass.

---

## 3. Regression Tests Added

Added [`tests/test_codeql_security_remediation.py`](../../tests/test_codeql_security_remediation.py):
- **Logging & storage confidentiality tests:** synthetic canary secrets (`TEST_SECRET_CANARY_DO_NOT_LEAK_12345`, `TEST_TOKEN_CANARY_DO_NOT_LEAK_67890`, `TEST_PASSWORD_CANARY_DO_NOT_LEAK_ABCDE`, synthetic `ghp_`/`hf_` patterns) verified absent from stdout, stderr, JSON outputs, and error paths.
- **Denied-key fail-closed guard test:** confirms `write_and_summarize_audit_report()` rejects `token_value` and strips `matched_value`/`raw_value`.
- **ReDoS & scaling tests:** 20k–25k repeated spaces/tabs, alternating whitespace, repeated keyword prefixes (`"otp " * 5000`, `"account " * 5000`), Devanagari/Unicode mixed whitespace, linear scaling check (`4x` input vs runtime ratio), and oversized input `ValueError` rejection.
- **Functional redaction tests:** preserves detection for emails, US/Indian `+91` phones, UPI VPAs, PAN, IFSC, Aadhaar, OTPs/PINs (single-line and multiline), account IDs, bank account numbers, passwords, and names alongside Hindi Devanagari text.

---

## 4. Separate Pre-Existing Findings Documented (Out of Scope for the 7 Targeted Alerts)

During Phase 1 & Phase 7 triage on GitHub, the following pre-existing alerts from `main` were also observed and remain documented separately without altering frozen historical builders/endpoints in this targeted remediation:
- **CodeQL Alerts `#9`, `#10`, `#11`** (`py/polynomial-redos`, `warning/high`, `nexus/v4_builder.py:226, 230, 239`): pre-existing on `main` in the frozen Dataset V4 builder (`v4_builder.py` is offline data curation, not exposed on API runtime paths).
- **CodeQL Alerts `#13`, `#14`, `#16`** (`py/stack-trace-exposure`, `error/medium`, `api/main.py:706, 1097, 695`): pre-existing medium-severity alerts on `main`.
