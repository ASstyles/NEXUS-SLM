# Python Runtime Compatibility Report
**Generated (UTC):** `2026-12-26T14:17:51.745069+00:00`  
**Execution Environment:** `LOCAL_WORKSTATION` (is_kaggle=False)  
**Commit SHA:** `07406a2de3d7341a9ce9e0ee600526abce3c91ab`  
**Branch:** `feat/nexus-slm-ultimate-closure`

```json
{
  "schema_version": "dependency_audit_v1",
  "generated_at_utc": "2026-12-26T14:10:35.710620+00:00",
  "production_supported_python": ">=3.11 (container pinned python:3.15-slim-trixie)",
  "python_310_policy": "DEPRECATED_NON_PRODUCTION_RESEARCH_ONLY",
  "legacy_py310_scan_source": "C:\\Users\\avira\\Desktop\\NEXUS-SLM\\evidence\\security\\pip_audit_venv.json",
  "legacy_py310_vulnerable_packages": {
    "diskcache": {
      "installed_version": "5.6.3",
      "vulnerability_count": 2,
      "fixed_versions": []
    },
    "filelock": {
      "installed_version": "4.1.0",
      "vulnerability_count": 44,
      "fixed_versions": [
        "4.2.1",
        "4.2.12",
        "4.3.0"
      ]
    },
    "pillow": {
      "installed_version": "12.3.0",
      "vulnerability_count": 43,
      "fixed_versions": [
        "13.0.0"
      ]
    },
    "transformers": {
      "installed_version": "4.57.6",
      "vulnerability_count": 10,
      "fixed_versions": [
        "5.0.0",
        "5.0.0rc3",
        "5.10.0",
        "5.25.0",
        "5.3.0",
        "5.5.0"
      ]
    }
  },
  "legacy_py310_total_entries": 99,
  "legacy_py310_unique_ids": 95,
  "lockfile_post_audit_present": true,
  "sbom_path": "C:\\Users\\avira\\Desktop\\NEXUS-SLM\\evidence\\security\\sbom.cdx.json",
  "sbom_components_count": 117,
  "note": "Offline runs parse archived scan JSON; refresh pip-audit against live PyPI/OSV when network is enabled."
}
```