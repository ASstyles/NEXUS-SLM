# Human Evaluation External Blockers

**Generated (UTC):** `2026-12-27`

| ID | Blocker | Responsible Party | Exact Required Evidence |
|---|---|---|---|
| **HE-EXT-01** | IRB / Ethics approval or exemption | Institutional Ethics Board / Principal Investigator | Written approval or formal exemption letter referencing consent, privacy, self-harm escalation & withdrawal terms |
| **HE-EXT-02** | Approved compensation budget & payment mechanism | Study Sponsor / Institution | Written rate approval (no rushing incentives, pro-rated withdrawal) |
| **HE-EXT-03** | Production TLS 1.3 hosting domain & off-repo form | Coordinator / SRE | Live HTTPS domain running `deploy/annotation_portal/` + encrypted off-repo application form |
| **HE-EXT-04** | Authorized outreach sending | User / Study Coordinator | Send Draft A/B to verified channels in [`RECRUITMENT_TRACKER.csv`](RECRUITMENT_TRACKER.csv) (`0` sent so far) |
| **HE-EXT-05** | 6 qualified primary reviewers + 1–2 adjudicators (`GAP-02`) | External Bilingual Reviewers & Adjudicators | Signed consent, COI, no-AI pledge, language verification, quiz `>=8/10` + `100%` safety |
| **HE-EXT-06** | `600/600` primary submissions / `300/300` pairs + `κ >= 0.80` | Qualified Reviewers & Adjudicators | Live `evaluation/annotation_dataset_template.sqlite3` + verified export + `evaluation/iaa_summary.json` |
| **HE-EXT-07** | Independent V6 evaluation custodian appointment | Independent Lab / Faculty Advisor / QA Lead | Written custodian mandate outside ML developer team |
| **HE-EXT-08** | `>= 2,400` real licensed/consented V6 blind rows (`4,800` double annotations) | Data Partner + Custodian + Qualified Reviewers + Red-Team | Validated `v6_blind_custodian.py validate-cohort` + `check-iaa` (`>=0.80`) + one-use invocation receipt |
