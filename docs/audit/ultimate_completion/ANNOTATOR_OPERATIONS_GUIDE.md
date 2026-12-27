# Annotator Operations Guide

- **Generated (UTC):** `2026-12-27T06:23:24.035105+00:00`
- **Source Branch / Commit:** `feat/nexus-slm-final-completion` @ `b4ead4061b9f6c9e5197c00e3b3c9ab4828453a8` (base `origin/main` @ `b4ead4061b9f6c9e5197c00e3b3c9ab4828453a8`)
- **Execution Environment:** `Windows-10-10.0.26300-SP0` | Python `3.10.11`
- **Verification Command:** `ls evaluation/human_evaluation/`
- **Primary Evidence:** `evidence/human_evaluation/ANNOTATOR_GUIDE.md`, `evidence/human_evaluation/ANNOTATION_ADMIN_GUIDE.md`, `evaluation/human_evaluation/ethics_and_consent/README_ETHICS_AND_CONSENT_PACKAGE.md`

---

- Canonical cohort: `300` frozen PII-clean items (`100` English, `100` Hindi, `100` Hinglish), `6` qualified primary reviewers (`2`/language), `1–2` independent adjudicators, target `kappa >= 0.80`.
- Use existing hardened runbooks: `evidence/human_evaluation/ANNOTATOR_GUIDE.md`, `ANNOTATION_ADMIN_GUIDE.md`, `ANNOTATION_SECURITY.md`, `evaluation/human_evaluation/study_package/`, `recruitment_package/`, and `ethics_and_consent/`.
- Note: Before launching behind Caddy (`deploy/annotation_portal/docker-compose.annotation.yml`), configure explicit `TRUSTED_PROXIES` for the Caddy container IP so rate-limiting stays per-client.
