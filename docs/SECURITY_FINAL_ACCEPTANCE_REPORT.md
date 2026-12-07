# NEXUS-SLM — Security & Privacy Final Acceptance Report

> **Scope:** Security controls, authentication & authorization boundaries, PII/secret redaction, fail-closed serving & artifact verification, container supply chain, and static analysis across `api/`, `src/`, `nexus/`, `dashboard/`, and CI workflows.  
> **Verification Status:** `VERIFIED_BY_TEST` (local pytest + `run_security_audit.py` + `run_adversarial_red_team_v5.py` + `bandit` + `ruff`); remote Linux Trivy (`Run #113`) and `CodeQL Security Analysis` (`Run #83` & `#84`) verified `success` on GitHub Actions.

---

## 1. Security Posture Summary

| Control Domain | Verification Method | Verified Outcome | Source / Evidence |
|---|---|---|---|
| **Static Security Analysis (High Severity)** | `bandit -lll -r api src nexus scripts/ci scripts/training/run_remote_research_v5.py` | **`0` High findings** (`0` `#nosec` suppressions) | Direct CLI verification (`18,729` LOC scanned) |
| **Static Security Analysis (Medium Severity)** | `bandit -ll -r api src nexus` | **`22` Medium findings** (`20` `B615` HF `from_pretrained`, `2` `B104` bind `0.0.0.0`); **`0` `B310` URL-open** (`eliminated`) | [`nexus/models_fetch.py`](../nexus/models_fetch.py) rewritten to HTTPS-only `http.client.HTTPSConnection` |
| **Secrets & Repo Hygiene Audit** | `scripts/deployment/run_security_audit.py` | **`PASS`** (`0` leaked secrets; `.env` absent and gitignored) | [`experiments/artifacts/security_audit_report.json`](../experiments/artifacts/security_audit_report.json) |
| **Adversarial & Prompt-Injection Red Team** | `scripts/evaluation/run_adversarial_red_team_v5.py` | **`PASS`** (`14/14` adversarial probes, `6/6` negative controls, `0` PII leaks) | [`experiments/artifacts/safety_red_team_report_v5.json`](../experiments/artifacts/safety_red_team_report_v5.json) |
| **Security & Concurrency Regression Suites** | `pytest tests/test_security_remediation.py tests/test_api_concurrency_and_failure.py` | **`PASS`** (`30` passed + Redis test skipped offline locally; `60`-request concurrent load burst clean) | [`tests/test_security_remediation.py`](../tests/test_security_remediation.py), [`tests/test_api_concurrency_and_failure.py`](../tests/test_api_concurrency_and_failure.py) |
| **Container Image & SAST** | GitHub Actions (`docker-production-smoke` Trivy `0.77.0`, `codeql.yml`) | **`PASS`** (`Run #113` Trivy/Docker & `CodeQL Run #83` `2/2` analyzers `success`) | [`.github/workflows/ci.yml`](../.github/workflows/ci.yml), [`.github/workflows/codeql.yml`](../.github/workflows/codeql.yml) |

---

## 2. Hardening Remediations Closed on This Branch

1. **HTTPS-Only Artifact Transport & Redirect Guard (`nexus/models_fetch.py`):**
   - Replaced `urllib.request.urlopen()` (`Bandit B310`) in `download_and_verify_url()` with `http.client.HTTPSConnection`, validating `scheme == "https"` on both the initial URL and up to `3` redirects, enforcing HTTP `200`, streaming atomically to a `.download` temp file, verifying exact SHA-256 checksums via `verify_file_sha256()`, and atomically replacing targets.
   - Verified with unit tests rejecting `file:///etc/passwd` and plaintext `http://` URLs (`test_models_fetch_rejects_non_https_urls`).
2. **Safe-by-Default HuggingFace Loading (`src/models/loader.py`, `api/main.py`):**
   - Changed `ModelLoader.load_tokenizer()` and `ModelLoader.load_model()` defaults from `trust_remote_code: bool = True` to **`trust_remote_code: bool = False`**.
   - Explicitly passed `trust_remote_code=False` across all GGUF, ONNX, and PEFT/AutoTokenizer/AutoModel paths in `api/main.py` (`load_model_instance`) and `nexus/research_runner.py`.
3. **Fail-Closed `/ready` & `/model/rollback` Controls (`api/main.py`):**
   - `GET /ready` now lazily evaluates `_verify_runtime_manifests()` when invoked without ASGI lifespan startup and fails closed with **HTTP `503`** whenever manifest integrity fails (`not verified`), strict rate limiting is down, or `strict_neural_mode=True` with no neural engine loaded.
   - `POST /model/rollback` loads the target model *before* updating `ACTIVE_VERSION` and raises **HTTP `503`** preserving `previous_version` if `strict_neural_mode=True` and neural weights fail to load.
4. **Expanded Secret/PII Redactor & False-Positive Fix (`src/pilot/privacy_redactor.py`):**
   - Added coverage for AWS keys (`AKIA...`), standalone API keys (`sk-...`), Slack tokens (`xox[baprs]-...`), PEM private keys (`-----BEGIN ... PRIVATE KEY-----`), and Indian IFSC codes (`[A-Z]{4}0[A-Z0-9]{6}`).
   - Fixed `PASSWORD_REGEX` so legitimate fraud complaints such as `"Someone reset my password from an unrecognized device"` do not false-positive trigger redaction while `"password: ..."` / `"password is ..."` still redact cleanly.
5. **Human Eval V2 Portal Intake PII Blocking (`nexus/human_eval_portal.py`):**
   - `submit_authored_scenario()` now fails closed via `PrivacyRedactor.redact_sensitive_data()` before writing unreviewed scenario text to intake storage.

---

## 3. Production Security Architecture & Residual Risks

- **Authentication & Authorization:** `verify_admin_access` enforces `secrets.compare_digest` over Bearer tokens (`401`/`403`), with `AppConfig` refusing production startup on missing, short (`< 32` chars), or known insecure `NEXUS_ADMIN_KEY` values and refusing to disable admin auth in production.
- **CORS & Proxy Spoofing:** Production `AppConfig` fails closed to `allowed_origins=[]` when `ALLOWED_ORIGINS` is unset; `resolve_client_ip()` ignores `X-Forwarded-For` unless `request.client.host` matches `TRUSTED_PROXIES`.
- **Adversarial Input Resilience:** `inspect_prompt_injection()` normalizes text via Unicode `NFKC` and strips `Cf` format/bidi characters (`\u200b`, `\u200c`, `\u202e`) prior to rule and escalation inspection.
- **Documented Residual Risks (Non-Fabricated):**
  - `bandit -ll` retains `20` `B615` medium advisories where HuggingFace repos resolve dynamic revisions dynamically or via local snapshot paths (mitigated operationally via `trust_remote_code=False` and recorded commit SHAs in experiment artifacts) and `2` `B104` warnings on container `0.0.0.0` bind configuration.
  - `npm audit --omit=dev` against `registry.npmjs.org` encountered `HTTP 502` on the sandboxed host proxy during local execution; Next.js container vulnerability scanning is performed by GitHub Actions CI / Trivy.
