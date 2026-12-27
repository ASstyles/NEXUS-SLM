# India Ethics, DPDP Act 2023, Approving Authorities & TLS 1.3 Hosting Guide

**Generated (UTC):** `2026-12-28`  
**Status:** **`BLOCKED_EXTERNAL`** (`0` ethics letters issued; `0` signed consents; `0` production domains provisioned)  
**Existing Templates:** [`evaluation/human_evaluation/study_package/`](../../evaluation/human_evaluation/study_package/) · [`deploy/annotation_portal/`](../../deploy/annotation_portal/)

> **Legal/Ethics Disclaimer:** Operational summary only — not legal advice. Final determinations must be issued in writing by a properly constituted Institutional Ethics Committee (IEC/IRB) and qualified legal/DPO counsel.

---

## 1. Exact Approving Bodies & Sign-Off Roles Needed

| Approval Gate | Exact Responsible Authority | Required Deliverable | Current Status |
|---|---|---|---|
| **IEC / IRB Ethics Determination** | University / Host Institution **Institutional Ethics Committee (IEC)** (or independent IEC registered in India) | Formal written **Exemption Confirmation**, **Expedited Approval**, or **Full Approval** letter referencing protocol `v2.2.1`, consent `v2.2.0`, self-harm content notice & withdrawal policy. **Never self-exempt.** | `NOT_OBTAINED` |
| **Data Protection / DPDP Review** | Study Sponsor **DPO / Legal Counsel** (and partner DPO for V6 first-party tickets) | Written determination on DPDP Act 2023 applicability, **Rule 16 / Second Schedule** research exemption criteria (vs commercial R&D), and third-party dataset licensing for the 105 `GAP-02` rows flagged in `dataset_and_protocol_verification.json` | `NOT_OBTAINED` |
| **Compensation & Payment Approval** | Study Sponsor / PI / Grant Finance Office | Written approved hourly/batch rate (no rushing incentives, pro-rated withdrawal) + payment channel (UPI/bank/PayPal/voucher/Prolific funding) | `NOT_OBTAINED` |
| **Production TLS 1.3 Hosting & Secret Management** | Coordinator / SRE / Infrastructure Owner | DNS domain + cloud VM running `deploy/annotation_portal/docker-compose.annotation.yml` with `NEXUS_ENV=production`, `NEXUS_ADMIN_KEY` (`>=32` chars from secret manager), and Let's Encrypt TLS 1.3 cert via Caddy | `NOT_PROVISIONED` |
| **Off-Repo Encrypted Identity & Consent Vault** | Study Coordinator (PI-designated) | Restricted Google Form / encrypted Drive / institutional REDCap/Nextcloud folder storing real names, emails, and signed consents **outside Git** (pseudonymous IDs only in SQLite/CSV) | `NOT_PROVISIONED` |
| **Independent V6 Custodian Mandate** | Independent Lab / Faculty Advisor / QA Lead (zero ML dev overlap) | Signed arm's-length custodian letter granting exclusive access to V6 blind ground-truth labels and the one-use evaluation lock | `NOT_APPOINTED` |

---

## 2. India Ethics Norms — ICMR National Ethical Guidelines (2017)

1. **Risk Classification:** Under **Section 4** (review procedures) and **Section 9** (social & behavioral sciences), fully anonymized public-domain text labeling can often apply for **Exemption from Review** (*less than minimal risk*) — **ONLY** after submitting the packet (`01_ETHICS_IRB_APPLICATION_EXEMPTION_PACKAGE.md`) to an IEC for formal confirmation.
2. **Dynamic Text-Exposure Risk (Box 9.1):** Because tickets mention fraud, legal threats, harassment, or potential self-harm, reviewers face non-zero psychological discomfort risk even without PII; IECs commonly route this to **Expedited Review** with explicit content warnings, opt-out breaks, crisis helpline links, and voluntary withdrawal.
3. **Coercion Safeguards:** If recruiting students from a university department, participation **must never** affect course grades, assistantships, or employment evaluations.
4. **No Self-Exemption:** Investigators must obtain a written IEC letter before distributing invitations or collecting consent signatures.

---

## 3. India DPDP Act, 2023 & DPDP Rules (`Section 17(2)(b)` / `Rule 16` + Second Schedule)

- **Pure Academic Research vs. Commercial Product Dev:** Under **Section 17(2)(b)** and **Rule 16 / Second Schedule**, notice/consent waivers for research apply **only** when processing is strictly for research, archiving, or statistical purposes — **NOT** commercial product optimization or marketing. If NEXUS-SLM outputs inform a commercial product, standard consent / partner DPA obligations apply.
- **Required Safeguards Even Under Research Exemption:**
  1. Purpose limitation (no secondary commercial profiling).
  2. Reasonable de-identification (`PrivacyRedactor` verified `0/300` residual regex triggers on `GAP-02`, plus `FLAG_QUESTIONABLE:` escalation).
  3. Zero re-identification in published reports or exports (pseudonymous IDs only).
  4. Technical & organizational security (TLS 1.3, salted PBKDF2-HMAC-SHA256 tokens, `Cache-Control: no-store`, header-redacted logs, encrypted backups).
  5. Cross-border transfer compliance (host VM in **India** — e.g., DigitalOcean `BLR1` Bangalore — to avoid cross-border questions for Indian data).
- **Annotator Personal Data:** Names, emails, signed consent forms, and payment details are **personal data** — keep them strictly in encrypted off-repo coordinator storage, minimize retention (`90` days post-study for contact/payout logs; IRB-mandated term for signed consents), and honor withdrawal requests within 24 hours via `POST /api/admin/reviewers/withdraw`.

---

## 4. Production TLS 1.3 Hosting Options (Ready for `deploy/annotation_portal/`)

| Option | Region | Specs | Published Pricing | Notes |
|---|---|---|---|---|
| **DigitalOcean Basic Droplet (`BLR1`)** | **Bengaluru, India** | `1 vCPU / 1 GiB / 25 GB SSD` or `1 vCPU / 2 GiB / 50 GB SSD` | **`$6/mo`** or **`$12/mo`** (per-second billing) | Best default: **India data residency**, predictable cost, runs existing `docker-compose.annotation.yml` + Caddy TLS 1.3 |
| **DigitalOcean Entry (`BLR1`)** | Bengaluru, India | `1 vCPU / 512 MiB / 10 GB SSD` | **`$4/mo`** | Tight for Docker + Caddy + Python; prefer `$6–$12/mo` |
| **Hetzner Cloud (`CPX11`)** | Singapore | `2 vCPU / 2 GB RAM / 40 GB NVMe` | **`~€7.90–€10.00/mo`** (non-EU regional tier) | High CPU/RAM value, non-India residency |
| **TLS 1.3 Certificate** | — | Let's Encrypt via Caddy (`Caddyfile`) | **`$0`** | Automatic renewal; requires public DNS A-record pointing to VM |
| **Custom Domain** | — | e.g., `.org` / `.in` / `.com` | **`~$8–$12/yr`** (estimate) | Required for valid CA TLS 1.3 certificate |

*Estimated total hosting bill for a 2-month GAP-02 collection window:* **`~$20–$36` USD** (VM + domain; Let's Encrypt free).
