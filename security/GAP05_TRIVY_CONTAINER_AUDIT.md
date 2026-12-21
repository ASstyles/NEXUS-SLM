# GAP-05 Trivy Container Security Audit

**Audit Date (UTC):** `2026-12-14`  
**Local Docker / Trivy Binary Status:** Not installed on Windows laptop (`where.exe docker trivy` empty); workflow, Compose hardening, and policy parser verified locally  
**Live Image Scan Status:** **`PENDING_REMOTE_VERIFICATION`** *(Executes in CI on `ubuntu-latest` once authorized push runs `docker-production-smoke` & `trivy-config-and-secret-scan`)*

---

## 1. Container & Service Inventory Audited

| Artifact | Base Image / Tag | Digest Pinned? | Non-Root User | Health Check | Hardening Findings & Remediations |
|---|---|---|---|---|---|
| [`Dockerfile`](../Dockerfile) (`nexus-slm-api`) | `python:3.15-slim-trixie@sha256:08a4c22c92b79ec821a7ad49768480039ee5b7accac3955228e75366e30abc8e` | **Yes (`sha256`)** | `nexususer` (`10001`) | `HTTP GET /ready` / `/health` | Multi-stage isolation, `apt-get upgrade -y`, strips base `pip`/`setuptools`/`wheel`, defaults `NEXUS_FALLBACK_ONLY=true`. |
| [`dashboard/Dockerfile`](../dashboard/Dockerfile) (`nexus-slm-dashboard`) | `node:26-alpine` | **No (tag only)** | `nextjs` (`10001`) | HTTP `127.0.0.1:3000/` check | Multi-stage isolation, `apk upgrade --no-cache`, strips `npm`/`corepack`/`yarn`. **Finding:** `node:26-alpine` lacks `@sha256:` digest pin (documented for CI registry `buildx imagetools` pinning). |
| [`docker-compose.yml`](../docker-compose.yml) | `redis:7.4-alpine`, `nexus-slm-api`, `nexus-slm-dashboard`, `ghcr.io/mlflow/mlflow:v2.16.2` (`mlops` profile) | No (`7.4-alpine` / `v2.16.2`) | Service defaults / container `USER` | Redis `redis-cli ping`, API `/ready`, Dash `/` | **Finding fixed:** `mlflow-server` lacked `cap_drop: [ALL]`, `security_opt: [no-new-privileges:true]`, and memory limits -> **Added all three in GAP-05** so all Compose services enforce least privilege. |
| [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) Scanners | `ghcr.io/aquasecurity/trivy:0.77.0`, `redis:7.4-alpine` | Semantic version (`0.77.0` verified latest `2026-12-01`) | Containerized | Redis `--health-cmd "redis-cli ping"` | Added dedicated `trivy-config-and-secret-scan` job + image digest & SBOM gates inside `docker-production-smoke`. |

---

## 2. Trivy Scanning Architecture Implemented

1. **Image Vulnerability Scanning (`trivy image`, `ghcr.io/aquasecurity/trivy:0.77.0`):**
   - Scans `nexus-slm-api:builder-ci`, `nexus-slm-api:ci`, and `nexus-slm-dashboard:ci` built from source Dockerfiles.
   - Enforced by [`scripts/ci/evaluate_trivy_report.py`](../scripts/ci/evaluate_trivy_report.py) with `--exceptions security/trivy_exceptions.json`, `--require-digest`, `--sbom`, and structured JSON outputs (`trivy-runtime-summary.json`, `trivy-dashboard-summary.json`).
2. **Configuration Scanning (`trivy config`):**
   - Added standalone `trivy-config-and-secret-scan` CI job scanning `Dockerfile`, `dashboard/Dockerfile`, and `docker-compose.yml` (`trivy-config-report.json`), failing on any unwaived `CRITICAL`/`HIGH` misconfiguration.
3. **Secret Scanning (`trivy fs --scanners secret`):**
   - Scans repository code/configs excluding `tests,data,experiments,models,.venv,node_modules,.next` (`trivy-secret-report.json`), failing immediately if any secret matches.
4. **Container CycloneDX SBOM Separation:**
   - Captures `sbom-runtime.cdx.json` and `sbom-dashboard-container.cdx.json` with source digests and timestamps via `validate_container_sbom`, kept strictly separate from Python package SBOM [`evidence/security/sbom.cdx.json`](../evidence/security/sbom.cdx.json).

---

## 3. Local vs. Remote Verification Boundary

- **Verified Locally:** Policy parsing (`CRITICAL`, fixable `HIGH`, `--fail-unfixed-high`, `--baseline` regression diff, `Misconfigurations`, `Secrets`, `validate_container_sbom`, digest requirement, DB/network outage fail-closed `SCAN_BLOCKED_NETWORK`, expired/malformed waiver rejection), CI YAML job/dependency DAG, and `docker-compose.yml` least-privilege rules.
- **Pending External Execution (`PENDING_REMOTE_VERIFICATION`):** Live `trivy image`, `trivy config`, `trivy fs --scanners secret`, and real Docker image digest generation require GitHub Actions runner (`ubuntu-latest`) with Docker + Trivy DB egress after user-authorized push.
