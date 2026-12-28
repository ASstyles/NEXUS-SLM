# Recruitment & Outreach Report (`GAP-02` + `V6`)

**Updated (UTC):** `2026-12-28`  
**Status:** **`BLOCKED_EXTERNAL`** (`12` Wave 1 emails sent: `3` vendor quotes + `9` preliminary academic inquiries; `0` replies; `0` participants enrolled)  
**Machine-Readable Tracker:** [`RECRUITMENT_TRACKER.csv`](RECRUITMENT_TRACKER.csv) (`31` verified public channels: `21` academic/government + `10` professional providers)  
**Tailored Drafts:** [`TAILORED_OUTREACH_PACKETS.md`](TAILORED_OUTREACH_PACKETS.md) · **Pricing & Strategy:** [`PROVIDER_COMPARISON_AND_BUDGET_STRATEGY.md`](PROVIDER_COMPARISON_AND_BUDGET_STRATEGY.md)

---

## 1. Live Recruitment Counters

| Stage | Count | Target |
|---|---:|---:|
| Verified academic/govt institutional channels (`REC-01..21`) | **`21`** | `>= 6` |
| Verified professional human-annotation providers (`PRO-01..10`) | **`10`** | Backup / V6 RFP |
| Independent V6 custodian candidate institutions | **`8`** | `>= 1` appointed |
| External invitations / RFPs actually sent | **`12`** (`3` vendor quotes + `9` preliminary academic inquiries) | Awaiting replies (`19` backup channels `NOT_CONTACTED`) |
| Responses received | **`0`** | — |
| Applications received | **`0`** | `>= 10` (buffer for attrition) |
| Accepted invitations | **`0`** | `7–8` (`GAP-02` primary + adjudicators) |
| Declined invitations | **`0`** | — |
| Verified / qualified primary reviewers | **`0`** | **`6`** (`2` EN, `2` HI, `2` Hinglish) |
| Verified / qualified adjudicators | **`0`** | **`1–2`** |

## 2. Live Verification Audit of Original 13 Prospects (`2026-12-28`)

Every previously listed prospect (`REC-01..REC-13`) was re-verified against live public institutional pages:
- **Corrections fixed:**
  - **`REC-09` IIT Kharagpur CSE:** replaced `office@cse.iitkgp.ac.in` → **`cseoffi@cse.iitkgp.ac.in`** (`+91-3222-282255`).
  - **`REC-10` IIT Kanpur Cognitive Science:** replaced `cgs@iitk.ac.in` → **`office_cgs@iitk.ac.in`** & **`head_cgs@iitk.ac.in`** (`+91-512-259-4007`).
  - **`REC-13` EFL University Hyderabad:** updated phones to verified Registrar (`+91-40-27098225` / `27689000`) & Research Section (`+91-40-27689461`) replacing `27689733`.
  - **`REC-05` JNU Centre for Linguistics:** updated Chair office phone to **`+91-11-26704234`** (verify `chair_linguistics@jnu.ac.in` alias before send).
- **Enrichments added:** `REC-02` IIT Bombay CFILT (`pb@cse.iitb.ac.in` official lab contact), `REC-03` AI4Bharat (`opensource@ai4bharat.org`), `REC-04` UoH CALTS (Dean `+91-40-23133300` alongside CALTS `23133650`), `REC-06` IIIT Delhi (`admin-cse@iiitd.ac.in`, `hod-cse@iiitd.ac.in`), `REC-07` LDC-IL (`ai@ldcil.org`, `+91-821-2345007`), `REC-08` CIIL (`director-ciil@gov.in`), `REC-12` DU Linguistics (`+91-11-27666676`).
- **New academic/NLP additions (`REC-14..21`):** IIT Delhi CSE, IISc Bengaluru CSA/CDS, IIT Patna CSE, IIT Guwahati CSE, IIT Roorkee CSE, BHU Linguistics, IIIT Bangalore CSE, IIT Hyderabad CSE/NLIP Lab.
- **New professional provider additions (`PRO-01..10`):** Prolific (only transparent published pricing), Karya, iMerit, DesiCrew, Cogito Tech, TagX Data, Anolytics, NextWealth, Macgence, Shaip.

*Zero endorsement, partnership, or participation is claimed for any of the 31 organizations (`12` Wave 1 preliminary inquiries/RFPs sent; `19` backup channels remain `NOT_CONTACTED`).*

## 3. Ready-to-Send Package & Automation Status

- **31 org-specific outreach emails & RFPs** generated from the verified tracker into [`TAILORED_OUTREACH_PACKETS.md`](TAILORED_OUTREACH_PACKETS.md) via `scripts/evaluation/human_eval_ops.py render-outreach` (`send_authorized: false`, `sent: false`).
- **Batch applicant screening, PII rejection, anti-synthetic check, quiz scoring, language matching & pairing dry-run** automated via `scripts/evaluation/human_eval_ops.py screen-applicants`.
- **V6 gate audit & anti-premature final report lock** automated via `scripts/evaluation/human_eval_ops.py v6-status-report`.

## 4. Live Outreach & Intake Form Status (`2026-12-28`)

- **All `12` Wave 1 emails SENT via `aviralsangal99@gmail.com` as `Independent Researcher`** (zero `[TBD]` placeholders left; academic emails explicitly state formal ethics/exemption & compensation terms are pending prior to enrollment):
  - **Vendor quotes/grant (`3`):** `PRO-02` Karya (`1a2b8e3752cfcbd6`), `PRO-03` iMerit (`1a2b8e3841405d0a`), `PRO-06` TagX Data (`1a2b8e395fced2fa`).
  - **Academic preliminary feasibility / custodian inquiries (`9`):** `REC-01` IIIT-H LTRC (`1a2b8e7bdb5f26c6`), `REC-02` IIT-B CFILT (`1a2b8e7c074faa76`), `REC-03` AI4Bharat (`1a2b8e7c4db9a83b` — **`To: info@ai4bharat.com` bounced `550 5.1.1 User doesn't exist`, `1a2b8e7f503701b5`; CC `opensource@ai4bharat.org` and `office@dsai.iitm.ac.in` delivered with no bounce**), `REC-04` UoH CALTS (`1a2b8e7d7cdbe31c`), `REC-07` LDC-IL (`1a2b8e7dacb6e7ce`), `REC-12` DU Linguistics (`1a2b8e7df05ece61`), `REC-14` IIT Delhi CSE (`1a2b8e7eeffe2941`), `REC-19` BHU Linguistics (`1a2b8e7f268a91e2`), `REC-21` IIT Hyderabad NLIP Lab (`1a2b8e7f94dce507`).
  - **Replies received as of `2026-12-28T04:53Z`:** `0` human replies (`1` SMTP bounce notification only).
- **Live Off-Repo Google Form (created by user `2026-12-28`):** `https://docs.google.com/forms/d/e/1FAIpQLSdrLY3cS-tOrSFSEHllzJ8UDxkIJ2UcdeXegmg2gJEqHMSN6Q/viewform` (shared for reference in the 9 academic emails).
- **Backup channels (`19`):** Still `NOT_CONTACTED` in [`RECRUITMENT_TRACKER.csv`](RECRUITMENT_TRACKER.csv).

### Remaining External Gates Before Live Annotation
1. **Monitor replies** from the 12 sent emails (`PRO-02/03/06` quotes + `REC-*` preliminary interest & V6 custodian interest).
2. **Complete IEC/IRB ethics or formal exemption confirmation + written compensation/volunteer terms** prior to enrolling any human participant or collecting live annotations.
3. **Provision TLS 1.3 portal domain** (`~$20–$36` for 2 months on DigitalOcean BLR1) and **appoint an independent V6 custodian** before running `GAP-02` or `V6`.
