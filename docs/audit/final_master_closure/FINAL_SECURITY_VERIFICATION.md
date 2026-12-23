# Final Security, CI/CD, Dependency & Vulnerability Verification

- **Generated (UTC):** `2026-12-23T12:19:00+00:00`
- **Repository:** `ASstyles/NEXUS-SLM`
- **Branch / HEAD:** `feat/nexus-slm-comprehensive-closure` @ `f8ec485`
- **Local Python Environment:** `3.10.11` (`.venv/Scripts/python.exe`)
- **Machine-Readable Evidence:**
  - [`evidence/security/local_security_closure_audit.json`](../../../evidence/security/local_security_closure_audit.json)
  - [`evidence/security/bandit_core.json`](../../../evidence/security/bandit_core.json)
  - [`evidence/security/bandit_scripts.json`](../../../evidence/security/bandit_scripts.json)
  - [`evidence/security/pip_audit_venv.json`](../../../evidence/security/pip_audit_venv.json)
  - [`docs/audit/final_master_closure/DEPENDENCY_AUDIT.json`](DEPENDENCY_AUDIT.json)
  - [`docs/audit/final_master_closure/sbom_venv_cyclonedx.json`](sbom_venv_cyclonedx.json)

> **Remote Verification Notice:** This audit verifies local code, static analysis, dependencies, and configuration at `f8ec485`. Remote GitHub Code Scanning alert closure is **NOT** claimed here; re-query the GitHub API / CodeQL tab after pushing any new commits.

---

## 1. Gate Execution Summary

| Gate | Command | Exit Code | Status | Result |
| --- | --- | ---: | --- | --- |
| **Ruff** | `.venv/Scripts/python.exe -m ruff check src api nexus evaluation scripts/deployment/run_security_audit.py` | `0` | **PASS** | `All checks passed!` |
| **Mypy** | `.venv/Scripts/python.exe -m mypy src api nexus evaluation` | `0` | **PASS** | `Success: no issues found in 96 source files` |
| **Bandit (Core)** | `.venv/Scripts/python.exe -m bandit -r src api nexus evaluation -ll -f json` | `0` | **PASS** | `0` HIGH, `0` MEDIUM (`53` LOW excluded, `0` `nosec`, `33,339` LOC) |
| **Bandit (`scripts/`)** | `.venv/Scripts/python.exe -m bandit -r scripts -ll -f json` | `1` | **TRIAGED** | `0` HIGH, `54` MEDIUM — all `B615` (`159` LOW excluded, `0` `nosec`, `34,923` LOC) |
| **Security Audit Suite** | `.venv/Scripts/python.exe scripts/deployment/run_security_audit.py` | `0` | **PASS** | `pattern_scan_status=PASS` (`0` findings, `4` allowlisted fixtures), env/PII/API checks `PASS` |
| **Dependency Sync** | `.venv/Scripts/python.exe scripts/ci/check_dependency_sync.py` | `0` | **PASS** | `19` core specs and manifest delegations 100% synced with `pyproject.toml` |
| **pip-audit (`.venv`)** | `.venv/Scripts/python.exe -m pip_audit --local --skip-editable -f json` | `1` | **FAIL (4 pkgs)** | `99` entries (`95` unique IDs) across `4` packages (`filelock`, `pillow`, `transformers`, `diskcache`). *(Sandboxed run blocked with HTTP 403; network-enabled run succeeded.)* |
| **CycloneDX SBOM** | `.venv/Scripts/python.exe scripts/ci/generate_offline_sbom.py` | `0` | **PASS** | Regenerated CycloneDX 1.5 SBOM with `122` components (`2026-12-23T12:14:26Z`) |

---

## 2. Bandit `scripts/` Delta vs `docs/security/BANDIT_SCRIPTS_TRIAGE.md`

Count dropped from **`57` -> `54`** (`-4` removed by `f76b67d`, `+1` added by `d65d3e8`):

### Check of the 3 Prior `GENUINE_RISK` Items
1. **`scripts/training/train_qwen25_05b_lora.py:252` (`AutoTokenizer.from_pretrained`) — REMEDIATED.** Now calls `resolve_hf_revision(base_model_id, cfg.get("base_model_revision"))`, passes `revision=base_revision`, and sets `trust_remote_code=False` (line 251 `AutoConfig.from_pretrained` was also remediated the same way).
2. **`scripts/training/train_qwen25_05b_lora.py:285` (`AutoModelForCausalLM.from_pretrained`) — REMEDIATED.** Now passes `revision=base_revision` and `trust_remote_code=False`.
3. **`scripts/optimization/convert_hf_to_gguf.py:199` (`snapshot_download`) — PARTIAL FIX / SILENT BYPASS.** Bandit B615 cleared because `revision=hf_rev` is passed, **but** lines 195–199 wrap `resolve_hf_revision(hf_repo_id)` in `except Exception: hf_rev = None` with no repository allowlist and no required `--revision` flag. An unpinned or arbitrary `--remote` repo silently downloads with `revision=None`.

### Newly Added B615 Finding (Since `f76b67d`)
- **`scripts/analysis/multilingual_classical_and_ensemble_bench.py:344` (`AutoTokenizer.from_pretrained`)** — classified **`FALSE_POSITIVE_WITH_EVIDENCE`** (uses `str(snap_path)`, `local_files_only=True`, `trust_remote_code=False`).

### Updated Classification Totals (`54` B615 Findings)
- `GENUINE_RISK` (Bandit-flagged): `0` *(1 hidden silent-fallback bypass tracked in `convert_hf_to_gguf.py:195-207`)*
- `OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN`: `36` *(down from `37`)*
- `RISK_ACCEPTED_WITH_JUSTIFICATION`: `11`
- `FALSE_POSITIVE_WITH_EVIDENCE`: `7` *(up from `6`)*
- Unscanned notebook generators still emitting `trust_remote_code=True` without `revision=`: `scripts/training/generate_clean_training_notebook.py:208,305` and `scripts/training/generate_clean_training_notebook_v2.py:218,315`.

---

## 3. Dependency Audit (`pip-audit` on Python 3.10 `.venv`)

| Package | Installed | Entries / Unique | Fix Versions | Scope & Impact |
| --- | --- | ---: | --- | --- |
| `filelock` | `4.1.0` | `44` / `44` | `4.2.1`, `4.2.12`, `4.3.0` | Core runtime; `pyproject.toml` already pins `>=4.3.0` for Python `>=3.11` |
| `pillow` | `12.3.0` | `43` / `43` | `13.0.0` | Optional `[training]`; `pyproject.toml` already pins `>=13.0.0` for Python `>=3.11` |
| `transformers` | `4.57.6` | `10` / `7` | `5.0.0`, `5.3.0`, `5.5.0`, `5.10.0`, **`5.25.0`** *(2 unfixed: `PYSEC-2025-217`, `PYSEC-2026-4174`)* | Optional `[neural]`/`[onnx]`/`[llamacpp]`. **`pyproject.toml` pins `>=5.20.2` for Python `>=3.11`, which misses `CVE-2026-145808` (fixed in `5.25.0`)** |
| `diskcache` | `5.6.3` | `2` / `1` | None upstream | `PYSEC-2026-2447` (`CVE-2025-69872`); transitive optional dependency (not in core runtime) |

---

## 4. Historical CodeQL Alerts (`#9, #10, #11, #13, #14, #16`)

| Alert | Rule | File | Local Fix Verification | Remote GitHub Status |
| --- | --- | --- | --- | --- |
| `#9` | `py/polynomial-redos` | `nexus/v4_builder.py` | **VERIFIED** (`f76b67d`: bounded `.{0,120}` / `.{0,80}` in `HIGH_URGENT_CANCEL_PURGE_RE`, replaced `re.sub` with `str.rstrip`) | Pending post-push API re-check |
| `#10` | `py/polynomial-redos` | `nexus/v4_builder.py` | **VERIFIED** (`f76b67d`: replaced `re.split(r"\s+", cleaned)` with linear `cleaned.split()`) | Pending post-push API re-check |
| `#11` | `py/polynomial-redos` | `nexus/v4_builder.py` | **VERIFIED** (`f76b67d`: bounded `\d{1,12}`, `\s{0,4}`, `\d{1,6}` in `has_id_or_amt`) | Pending post-push API re-check |
| `#13` | `py/stack-trace-exposure` | `api/main.py` | **VERIFIED** (`f76b67d`: line 118 logs `exc` server-side and appends constant `"dataset_v5_manifest_parse_error"`) | Pending post-push API re-check |
| `#14` | `py/stack-trace-exposure` | `api/main.py` | **VERIFIED** (`f76b67d`: line 131 logs `exc` server-side and appends constant `"artifact_manifest_parse_error"`) | Pending post-push API re-check |
| `#16` | `py/stack-trace-exposure` | `api/main.py` | **VERIFIED** (full scan of all 17 `except` blocks in `api/main.py`: no raw exception strings or tracebacks returned in HTTP responses; `unhandled_exception_handler` & `predict_ticket` sanitize PII and return only trace `request_id`) | Pending post-push API re-check |

*Note:* Cached file `evidence/security/github_ci_and_codeql_status.json` recorded `http: 200, open_count: 0` from a prior API poll; live GitHub API state must still be re-confirmed after pushing new commits.

---

## 5. CI/CD, Container, TLS, & Application Security Audit

- **GitHub Actions (`.github/workflows/ci.yml`, `codeql.yml`):** `21/21` (`ci.yml`) and `3/3` (`codeql.yml`) actions are pinned to full 40-char commit SHAs; least-privilege permissions (`ci.yml` top-level `contents: read`, `codeql.yml` job-level only); no `pull_request_target` or script injection found. Gaps: `codeql.yml` lacks top-level `permissions: {}` and omits `fix/**`.
- **Root `Dockerfile`:** Strong — digest-pinned `python:3.15-slim-trixie`, multi-stage, strips `pip`/`setuptools`/`wheel`/`ensurepip`, non-root `nexususer` (`10001:10001`), `HEALTHCHECK`, zero baked secrets.
- **`docker-compose.yml`:** Fixed in `f76b67d` (`redis` now bound to `127.0.0.1:6379:6379`). Residual: no Redis `--requirepass`, mutable image tags (`redis:7.4-alpine`, `ghcr.io/mlflow/mlflow:v2.16.2`), `mlflow-server` (`5000:5000`) lacks auth/user/healthcheck, no `read_only: true`, empty `${ADMIN_API_KEY:-}` default (mitigated in prod by `AppConfig.validate()`), `nexus-api-replica` omits Compose-level `/ready` healthcheck.
- **`docker-compose.staging.yml`:** Strong isolation (internal bridge, zero API/Redis host ports, read-only Vault mount, required Redis password, `cap_drop: ALL`, `no-new-privileges`). Residual: mutable `redis`/`nginx` tags, `nginx` starts as root (prefer `nginx-unprivileged`), missing ingress healthcheck, no `read_only: true`, Redis password visible in CLI/env (`docker inspect`).
- **`deploy/nginx/staging_tls13.conf`:** Fixed in `f76b67d` (added `server_tokens off;`, `Referrer-Policy`, `Permissions-Policy`). Strict `TLSv1.3`, HSTS, `nosniff`, `DENY`, `no-store`, `1m` body limit. **New finding:** line 44 uses `$proxy_add_x_forwarded_for` (appends), which combined with `api/middleware.py:37` taking the leftmost IP allows rate-limit bypass via spoofed `X-Forwarded-For` header. Also lacks `limit_req_zone` and CSP.
- **Auth / Core Code (`api/auth.py`, `api/middleware.py`, `api/main.py`, `api/reviewer_portal.py`, `api/shadow.py`, `src/models/loader.py`, `src/utils/security.py`, `nexus/research_runner.py`, `evaluation/ai_judge/adapters.py`):**
  - Constant-time `hmac.compare_digest` in `api/auth.py`, fail-closed `AppConfig.validate()` for production (`>=32`-char non-placeholder secret, empty `ALLOWED_ORIGINS`, `enforce_admin_auth=true`), `allow_credentials` disabled for wildcard CORS, `weights_only=True` on all production `torch.load` calls, zero `trust_remote_code=True` in production, strong Unicode/NFKD/homoglyph normalization in `src/utils/security.py`, strict RBAC + fail-closed HMAC signature verification on `/human-eval/v2` and `/shadow`.
  - Residual/new gaps listed in Section 6 below.

---

## 6. Prioritized Patches Required (Outside Owned Write Paths)

| Priority | File & Lines | Required Patch |
| --- | --- | --- |
| **P0** | `pyproject.toml:69,85,99` | Bump `transformers` floor for `python_version >= '3.11'` from `>=5.20.2,<6.0.0` to **`>=5.25.0,<6.0.0`** to remediate `CVE-2026-145808` (and evaluate Python 3.10 migration away from `4.57.x` / `filelock 4.1.0` / `pillow 12.3.0`). |
| **P1** | `scripts/optimization/convert_hf_to_gguf.py:195-207` | Remove silent `except Exception: hf_rev = None`; add `--revision` CLI flag and fail closed (`sys.exit(1)`) if no explicit or pinned commit SHA resolves for `--remote`. |
| **P1** | `deploy/nginx/staging_tls13.conf:44` & `api/middleware.py:34-40` | Replace `$proxy_add_x_forwarded_for` with `$remote_addr` (matching `deploy/annotation_portal/Caddyfile`) and/or parse the rightmost untrusted hop in `resolve_client_ip()`. |
| **P1** | `api/middleware.py:424-427,513` | Gate `EVALUATION_RUN`, `DISABLE_RATE_LIMIT`, and `DISABLE_CONCURRENCY_LIMIT` behind `not get_config().is_production()` so rate/concurrency limits can never be disabled in prod. |
| **P2** | `src/models/loader.py:11-19`, `nexus/research_runner.py:117-129`, `evaluation/ai_judge/adapters.py:57,160,166` | Pin `HuggingFaceTB/SmolLM-135M-Instruct` and `Qwen/Qwen2.5-1.5B-Instruct` in `KNOWN_PINNED_HF_REVISIONS`; thread `revision=` into `_from_pretrained_safe()`; replace mutable `"main"` default in `adapters.py` and reject `trust_remote_code=True` from YAML. |
| **P2** | `api/main.py:123` & `api/auth.py:40` & `src/utils/config.py:312` | Verify `ep.resolve().is_relative_to(Path.cwd().resolve())` in `_verify_runtime_manifests()`; explicitly reject empty `configured_key` in `verify_admin_access()`; treat `prod`/`staging` env aliases as strict/fail-closed in `AppConfig`. |
| **P2** | `docker-compose.yml`, `docker-compose.staging.yml`, `dashboard/Dockerfile`, `deploy/annotation_portal/*`, `.github/workflows/codeql.yml` | Pin container image digests (`redis`, `nginx`, `node`, `python`, `caddy`, `mlflow`, `trivy`); align `dashboard/Dockerfile` Node version with CI; convert annotation portal Dockerfile to multi-stage; add `permissions: {}` and `fix/**` to `codeql.yml`; add `read_only: true` + `tmpfs: [/tmp]` where feasible; run `triage_bandit_scripts.py` in CI. |
| **P3** | `scripts/training/generate_clean_training_notebook{,_v2}.py` | Change generated `trust_remote_code=True` to `False` and emit pinned `revision=` constants. |
