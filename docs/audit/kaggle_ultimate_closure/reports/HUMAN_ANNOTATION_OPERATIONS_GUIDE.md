# Human Annotation Operations Guide
**Generated (UTC):** `2026-12-26T14:17:51.745069+00:00`  
**Execution Environment:** `LOCAL_WORKSTATION` (is_kaggle=False)  
**Commit SHA:** `07406a2de3d7341a9ce9e0ee600526abce3c91ab`  
**Branch:** `feat/nexus-slm-ultimate-closure`

- See canonical protocol: `evidence/human_evaluation/human_evaluation_protocol.md`
- Portal deployment stack: `deploy/annotation_portal/docker-compose.annotation.yml` (`evaluation.annotation_dashboard:build_fastapi_app`)
- Strict qualification enforcement (`NEXUS_ENFORCE_REVIEWER_QUALIFICATION=true` / `NEXUS_ENV=production`) validates COI, no-AI agreement, eligibility, score >= 8, and safety pass.
- Exports write immutable `EXPORT_RECORDS` entries into the SHA-256 hash-chained `audit_log`.
