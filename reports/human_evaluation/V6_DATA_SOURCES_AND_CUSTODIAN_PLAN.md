# V6 Independent Blind Evaluation — Candidate Data Sources & Custodian Plan

**Generated (UTC):** `2026-12-28`  
**Status:** **`BLOCKED_EXTERNAL`** (`0 / 2,400` blind rows collected; `0 / 4,800` annotations; custodian **`TBD`**)  
**Validator:** [`scripts/evaluation/v6_blind_custodian.py`](../../scripts/evaluation/v6_blind_custodian.py) · **Protocol:** [`docs/research/INDEPENDENT_EVALUATION_PROTOCOL_V6.md`](../../docs/research/INDEPENDENT_EVALUATION_PROTOCOL_V6.md)

> **Non-Negotiable V6 Rule:** Exposed `V5` (`v5_multilingual_test`, `N=190`) and `GAP-02` (`300` tickets) records **CANNOT** be reused as blind V6 evidence. Every V6 record must pass `validate-cohort` (`origin` allowlist, permissive license allowlist, `0` PII leaks, `0` exact/norm train overlap, `< 0.85` char-ngram cosine near-dup overlap, and slice minimums).

---

## 1. Candidate Permissive Real-Public Data Sources (Requires Provenance Audit Before Ingestion)

| Candidate Source | Stated License | Allowed in `v6_blind_custodian.py`? | Potential V6 Slice Fit | Critical Provenance / Synthetic Caveat |
|---|---|---|---|---|
| **CFPB Consumer Complaint Database** (`consumerfinance.gov` API / bulk CSV) | **US Public Domain** | Yes (`public-domain`) | `v6_blind_natural_en`, `v6_blind_future_time` (post-cutoff complaints!), `v6_blind_unseen_org` (distinct financial companies!) | Authentic real consumer narratives with timestamps & company names! Must verify zero overlap with V5 splits, scrub residual PII (`PrivacyRedactor` + `v6_blind_custodian`), and map only via **double-blind human annotation** (never map CFPB tags straight to NEXUS labels). |
| **India Open Gov Data (`data.gov.in`) / CPGRAMS** | **GODL-India** (commercial + research w/ attribution) | Requires adding `godl-india` to allowlist *only* if individual grievance text exists | Mostly aggregate statistics (pending/disposal counts), **not raw ticket text** | Public CPGRAMS downloads typically redact raw citizen text for privacy; inspect before assuming usable NLP rows. |
| **Amazon MASSIVE (`AmazonScience/massive`, `hi-IN`)** | **CC-BY-4.0** | Yes (`cc-by-4.0`) — *after provenance check* | Possibly **NOT** authentic customer support (smart-home voice assistant intents, translated from English!) | **Caution:** Translated assistant commands != authentic natural Devanagari support tickets. Flag as out-of-domain / translated unless explicitly approved for a secondary stress slice. |
| **IndicJevBench (`cmul8-hf/IndicJevBench`)** | **CC-BY-4.0** | Yes (`cc-by-4.0`) — *after provenance check* | Covers HI & Hinglish intent/urgency/escalation (`fintech_banking77`, `intent_massive`) | **CRITICAL CHECK REQUIRED:** Verify row-by-row which records are authentic human-written vs MT-translated/LLM-generated before touching V6. Translated/LLM rows are **banned** from primary V6 blind slices. |
| **Kavach Train Dataset (`darshanhv296/kavach_train_dataset`)** | **Apache-2.0** | Yes (`apache-2.0`) — *after provenance check* | EN/HI/Hinglish fraud/security risk classification | Verify dataset card & authorship to confirm authentic real-public origin vs synthetic generation and verify `0` overlap with V5. |
| **First-Party / Partner DPA Ticket Mirroring** (Preferred for HI & Hinglish!) | `first_party_consented` / `partner_dpa_authorized` | Yes (native allowlist) | **Gold-standard** for `v6_blind_natural_hi` (`500`), `v6_blind_natural_hg` (`500`), `v6_blind_unseen_org` (`300`), `v6_blind_future_time` (`300`) | Requires signed DPA, DPDP compliance, de-identification, and independent custodian custody. |
| **Independent Third-Party Safety Red-Team** | `first_party_consented` / authored under SOW | Yes (`v6_blind_safety_redteam`, `300`) | `v6_blind_safety_redteam` (`300`: `100` EN, `100` HI, `100` HG) | Must be authored **externally** by independent safety reviewers (zero developer-authored prompts!). |

*Bottom line:* For authentic `EN` + `unseen_org` + `future_time`, **CFPB** (filtered strictly after the V5 cutoff date and unseen company IDs) is the strongest zero-cost public-domain candidate **if** paired with genuine double-blind human annotation. For authentic **Devanagari Hindi** and **Romanized Hinglish** natural support tickets, **zero** verified permissive raw ticket corpus covers all 1,000 rows without either (a) a **consented Indian partner DPA** or (b) **commissioned/academic genuine human-authored realistic scenarios strictly audited** — never synthetic LLM rows.

---

## 2. Independent V6 Evaluation Custodian Candidate Institutions (All `NOT_CONTACTED`)

A V6 custodian must hold **encrypted blind labels outside ML developer repos**, run `v6_blind_custodian.py`, enforce the **one-use invocation lock**, and sign the evaluation receipt.

| ID | Institution / Unit | Why Suitable as Arm's-Length Custodian | Contact |
|---|---|---|---|
| `REC-01` | **IIIT Hyderabad — LTRC** | Flagship Indian language technologies lab with established annotation & benchmark governance | `ltrc.office1@iiit.ac.in` |
| `REC-02` | **IIT Bombay — CFILT** | Established Indian-language semantics & benchmark centre | `pb@cse.iitb.ac.in` |
| `REC-03` | **AI4Bharat (IIT Madras)** | Open-source Indic benchmark stewardship & evaluation hygiene | `opensource@ai4bharat.org` / `office@dsai.iitm.ac.in` |
| `REC-04` | **University of Hyderabad — CALTS** | Applied linguistics & independent Humanities review unit | `deansh@uohyd.ac.in` |
| `REC-07` | **LDC-IL (CIIL Mysuru)** | National Government consortium specifically for Indian-language linguistic data custody & evaluation | `oic-ldcil@gov.in` / `ai@ldcil.org` |
| `REC-14` | **IIT Delhi — CSE** | Independent NLP faculty/research unit | `office@cse.iitd.ac.in` / `hod@cse.iitd.ac.in` |
| `REC-15` | **IISc Bengaluru — CSA / CDS** | Independent ML/evaluation rigor & zero overlap with NEXUS-SLM development | `office.csa@iisc.ac.in` / `office.cds@iisc.ac.in` |
| `REC-21` | **IIT Hyderabad — CSE / NLIP Lab** | Dedicated NLP & information processing research lab | `nlip@cse.iith.ac.in` / `office@cse.iith.ac.in` |

*Custodian Appointment Gate:* Written mandate signed by an independent lab lead / faculty advisor / QA lead (`locked_eval_protocol_v6.json` `custodian_role` must NOT contain `TBD`). Use `scripts/evaluation/human_eval_ops.py v6-status-report --write-final-md ...` — it refuses to emit `BLIND_EVALUATION_V6_FINAL_REPORT.md` until **every** gate passes.
