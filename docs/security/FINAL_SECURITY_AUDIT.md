# NEXUS-SLM Final Security Audit

**Audit Date (UTC):** `2026-12-21`  
**Branch:** `feat/nexus-slm-final-evidence-closure`  
**Scope:** Automated static analysis (`ruff`), secret scanning (`run_security_audit.py`), CodeQL taint-flow remediation, PII redaction worst-case timing (`PrivacyRedactor`), authentication/authorization tests, and GAP-02 portal security hardening.

> [!NOTE]
> Live GitHub Code Scanning alert state cannot be queried offline from the local environment. Confirm closed alert status on GitHub after pushing this commit. This report reflects automated static analysis and regression testing, **not** an external manual penetration test.

---

## 1. Tools Executed & Actual Outcomes

| Check / Tool | Target | Measured Outcome |
|---|---|---|
| `python scripts/deployment/run_security_audit.py` | Repo secrets, `.env`/`.gitignore`, PII/config guards, API controls | `PASS` (`findings=0`, `allowlisted_fixtures=4`) |
| `python -m ruff check src api nexus evaluation scripts/deployment/run_security_audit.py` | Core Python + audit script | Re-verified post-fix (`0` errors after `E402` cleanup) |
| `python scripts/ci/check_dependency_sync.py` | `pyproject.toml` vs runtime manifests | `PASS` (`19` core specs synced) |
| `PrivacyRedactor` worst-case timing | 10k digits/spaces/dashes, 20k OTP/account whitespace, 5k address, Devanagari mix | All `< 20 ms` linear (`9.75–18.98 ms` worst case) |
| `tests/test_codeql_security_remediation.py` + `tests/test_gap06_dependency_security.py` + `tests/test_gap07_security_and_typing.py` + `tests/test_security_remediation.py` | Security & CodeQL regression suites | `62 passed`, `2 failed` solely due to `ModuleNotFoundError: No module named 'redis'` in local global Python `3.14` |
| `tests/test_gap02_portal_hardening.py` | Portal WAL, triggers, fail-closed prod auth, headers, rate limiting, token revoke/rotate | `PASS` |
| `npm --prefix dashboard run typecheck && lint && test` | Next.js dashboard | `0` TS errors, `0` ESLint errors, `6/6` tests passed |
| `mypy` | Static type checking | Not installed in local Windows Python `3.14` (enforced in CI) |
| `pip-audit` | Live PyPI CVE lookup | Not executed offline (enforced on connected CI runners) |

---

## 2. Remediations Applied in This Mission

### A. `scripts/deployment/run_security_audit.py` (CodeQL Clear-Text Taint-Flow Clarity + Ruff `E402`)
- Extracted `_match_is_allowlisted_fixture()` and `_scan_file_for_pattern_hits()` so matched regex substrings never leave the inner loop scope.
- Added closed literal allowlist `_PATTERN_LABELS` and `_canonical_rule_label()` mapping rule labels exclusively through fixed literals.
- Added `_format_status_flag()` and `_clone_audit_metrics_for_output()` rebuilding persisted JSON strictly from validated primitives (`bool`, `int`, literal status strings, bounded relative paths) after `_assert_no_denied_keys()` and `_assert_no_pattern_values()`.
- Replaced `sys.path`-induced Ruff `E402` warnings with `# noqa: E402` on the 3 top-level imports.
- **Zero** blanket CodeQL suppressions, disabled queries, or workflow exclusions added.

### B. GAP-02 Annotation Portal (`evaluation/canonical_store.py`, `evaluation/annotation_dashboard.py`, `deploy/annotation_portal/`)
- SQLite `WAL` mode + `busy_timeout = 15000` + `BEFORE UPDATE` / `BEFORE DELETE` immutability triggers on `independent_annotations`, `adjudications`, and `audit_log`.
- Production fail-closed startup guard (`NEXUS_ENV=production` rejects `require_auth=False`).
- `HSTS`, `CSP`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Permissions-Policy`, `Cache-Control: no-store` on `/api/*`.
- Sliding-window rate limiting keyed by truncated SHA-256 token hash (zero plaintext tokens logged); Caddy config drops `X-Reviewer-Token`, `Authorization`, and `Cookie` from access logs.
- Server-generated UTC timestamps & strict 5-label validation on HTTP `/api/submit`; explicit token revoke/rotate endpoints; `textContent`-only UI rendering; memory-only tokens.

---

## 3. Residual Risks & Pre-Existing Items (Honest Disclosure)

1. **Live GitHub Code Scanning API State:** Unverified offline; re-check GitHub UI/CodeQL workflow after push for alerts in `run_security_audit.py`, plus previously documented pre-existing alerts on `main`:
   - `nexus/v4_builder.py` (`py/polynomial-redos` in frozen offline Dataset V4 builder).
   - `api/main.py` (`py/stack-trace-exposure` triage note on `main`; live HTTP handlers already return sanitized trace IDs rather than raw tracebacks).
2. **SBOM Snapshot Age:** Existing `docs/security/sbom_runtime_cyclonedx.json` is dated `2026-12-03` (CycloneDX 1.4, 60 components); regenerate on a connected CI runner alongside `pip-audit` & Trivy image scans.
3. **Local `redis` / `mypy` Gaps:** Two `RedisSlidingWindowRateLimiter` tests failed locally due to missing `redis` package in Python `3.14`; run against live `redis:7.4-alpine` in GitHub Actions CI (`-m redis`).
4. **External Authorization:** Production shadow pilot requires written partner approval, DPA, Vault/KMS secret provisioning, and TLS 1.3 ingress (`4/12` local preflight checks pass).
5. **Heuristic PII Redaction:** Zero regex triggers in `PrivacyRedactor` does **not** mathematically guarantee absence of unstructured personal names or addresses.
