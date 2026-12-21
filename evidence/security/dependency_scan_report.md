# GAP-06 Evidence Scan Summary

**Timestamp (UTC):** `2026-12-14`  
**Authoritative Artifacts:**
- Core Runtime Hashed Lockfile Audit (`Python 3.14`): [`evidence/security/gap06/pip_audit_lockfile_post.json`](gap06/pip_audit_lockfile_post.json) -> **`0` findings (`43` packages, `SCAN_PASSED_NO_FINDINGS`)**
- Lockfile Policy Output: [`evidence/security/gap06/lockfile_policy_summary.json`](gap06/lockfile_policy_summary.json) -> `"policy_passed": true`
- Next.js Dashboard Audit: [`evidence/security/gap06/npm_audit_dashboard.json`](gap06/npm_audit_dashboard.json) -> **`0` vulnerabilities (`467` packages)**
- Local Python `3.10.11` Mixed `.venv` Post-Upgrade Policy Output: [`evidence/security/dependency_scan.json`](dependency_scan.json) -> `SCAN_COMPLETED_FINDINGS_PRESENT` (`119` packages scanned, `4` vulnerable optional/py3.10-capped packages: `8` CRITICAL, `34` HIGH, `28` MEDIUM, `27` LOW across `97` advisory entries; `policy_passed: false` for full-extras Python `3.10` mixed env)
- CycloneDX SBOM: [`evidence/security/sbom.cdx.json`](sbom.cdx.json) -> `CycloneDX 1.4`, `117` components
- Normalized Inventory: [`evidence/security/dependency_inventory.json`](dependency_inventory.json) -> `118` installed Python packages (`39` declared unique packages) + `16` direct npm (`467` resolved) + `3` container images
