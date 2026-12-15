# NEXUS-SLM GAP-04 Operational QA Reviewer Roster & Workflow

**Operational Staffing Status:** `0` active QA reviewers (`staffing_ready = false`; external staffing required)  
**Roster Implementation:** [`src/pilot/qa_roster.py`](file:///c:/Users/avira/Desktop/NEXUS-SLM/src/pilot/qa_roster.py) (`ShadowQARoster`, `qa_roster.sqlite3`)  
**API Endpoints:** `POST /shadow/roster/register`, `GET /shadow/roster/status`, `GET /shadow/review/queue`, `POST /shadow/review` (`api/shadow.py`)

---

## 1. Workflow Separation (Mandatory Boundary)

| Workflow | Code / Store | Purpose | Current State |
|---|---|---|---|
| **1. Offline Research Human Evaluation** | [`evaluation/canonical_store.py`](file:///c:/Users/avira/Desktop/NEXUS-SLM/evaluation/canonical_store.py) (`GAP-02`) | Independent dual-blind labeling of `300` frozen V5 tickets (`hing_roberta_cls` primary comparator, `EXPERIMENTAL_NOT_PROMOTED`) | `BLOCKED_EXTERNAL_ANNOTATORS` (`0 / 300`) |
| **2. Operational Shadow QA Prediction Review** | [`src/pilot/qa_roster.py`](file:///c:/Users/avira/Desktop/NEXUS-SLM/src/pilot/qa_roster.py) + `POST /shadow/review` (`GAP-04F`) | Post-hoc operational auditing of pseudonymized staging/prod shadow predictions | `INFRA_READY / 0_STAFFED` |
| **3. Production Incident Response** | [`GAP04_INCIDENT_RESPONSE_PLAN.md`](file:///c:/Users/avira/Desktop/NEXUS-SLM/pilot/GAP04_INCIDENT_RESPONSE_PLAN.md) (`GAP-04H`) | Pager escalation, kill-switch isolation, secret rotation, and disaster recovery | `DOCUMENTED` (`0` staffed `incident_responder` on-call) |

---

## 2. Role Definitions & Safeguards

- **`shadow_reviewer`:** Inspects pseudonymized tickets via `GET /shadow/review/queue` (which strictly omits raw customer ticket text), logs agreement or corrected labels (`disagreement_reason`, `escalated_to_lead`) via `POST /shadow/review`.
- **`shadow_lead`:** Audits escalated overrides (`escalated_to_lead=true`), monitors override rate thresholds (`> 15%` over `>= 50` reviews), and approves calibration/threshold action items.
- **`incident_responder`:** Executes unilateral webhook isolation, `/model/rollback`, and retention purge procedures.
- **Anti-Synthetic Guard:** `validate_qa_reviewer_id()` blocks model/synthetic reviewer IDs (`qwen`, `gpt`, `llm`, `synthetic`, `heuristic`, `model_`, `claude`, `gemini`) identically to GAP-02, while keeping operational SLA, RBAC scope (`AUTHORIZED_STAGING` vs `AUTHORIZED_PRODUCTION_SHADOW`), and `qa_roster_audit` logs completely separate.
