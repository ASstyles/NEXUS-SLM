# Final Security Assessment (Workstream G + CodeQL Fixes)

**Full Reports:** [`docs/security/FINAL_SECURITY_ASSESSMENT.md`](../../security/FINAL_SECURITY_ASSESSMENT.md), [`docs/security/BANDIT_SCRIPTS_TRIAGE.md`](../../security/BANDIT_SCRIPTS_TRIAGE.md), [`evidence/security/container_and_ci_audit.json`](../../../evidence/security/container_and_ci_audit.json)

## Summary of Verified Controls & Remediations

1. **Production Static Security (`src/`, `api/`, `nexus/`, `evaluation/`):**
   - `bandit -ll`: **`0` findings** (0 HIGH, 0 MEDIUM, 0 `nosec`)
   - `torch.load`: **`3/3` safe** (`map_location="cpu", weights_only=True`)
   - `trust_remote_code=True`: **`0`** in production
2. **All 6 Open GitHub CodeQL Alerts Fixed (zero suppressions):**
   - `api/main.py:118,130` (alerts `#13`, `#14`, `#16` — `py/stack-trace-exposure`): replaced exception `str(exc)` in `_MANIFEST_INTEGRITY_CACHE["issues"]` with static literal error codes while logging details server-side.
   - `nexus/v4_builder.py:161,163,226,230` (alerts `#9`, `#10`, `#11` — HIGH `py/polynomial-redos`): replaced regex trailing strip with `.strip().rstrip("?!.,।").strip()` and bounded quantifiers.
   - *(Remote CodeQL confirmation pending push of this commit.)*
3. **All 57 Bandit `B615` Findings in `scripts/` Triaged:**
   - `GENUINE_RISK`: **`3`** (remediated `train_qwen25_05b_lora.py:252,285` and `convert_hf_to_gguf.py:199` — removed `trust_remote_code=True` and added `resolve_hf_revision`!)
   - `OFFLINE_RESEARCH_SCRIPT_REQUIRES_PIN`: `37` | `RISK_ACCEPTED_WITH_JUSTIFICATION`: `11` | `FALSE_POSITIVE_WITH_EVIDENCE`: `6`
4. **Container & Runtime Hardening Applied:**
   - `src/models/loader.py`: forwarded `revision=` to `load_tokenizer` & `ORTModelForCausalLM.from_pretrained`.
   - `docker-compose.yml`: bound Redis host port to `127.0.0.1:6379:6379`.
   - `deploy/nginx/staging_tls13.conf`: added `server_tokens off;`, `Referrer-Policy`, `Permissions-Policy`.
   - `api/shadow.py`: fail-closed `403` now also includes `X-Nexus-Shadow-Mode: true` and `X-Nexus-Ticket-Mutated: false` headers.
   - `src/utils/hashing.py`: added `\u200d` (ZWJ) stripping in `normalize_text_for_dedup`.
5. **Remaining Lower-Severity Container Items Documented:** Unpinned `node:26-alpine` (`dashboard/Dockerfile`), single-stage `python:3.12-slim` (`Dockerfile.annotation_portal`), mutable `mlflow:v2.16.2` & `nginx:1.27-alpine` tags, and missing `SmolLM`/`Qwen2.5-1.5B` SHAs in `KNOWN_PINNED_HF_REVISIONS`.
