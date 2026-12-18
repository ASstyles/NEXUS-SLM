"""Canonical blind dual-annotator dashboard & CLI workflow for NEXUS-SLM human evaluation (N = 300).

Delegates persistence to `CanonicalAnnotationStore` (SQLite + CSV synchronization),
enforces strict prediction blindness, RBAC token authentication (when enabled),
save-and-resume drafts, optional annotator notes, questionable-annotation flagging,
third-party adjudication, and validated CSV/JSON/JSONL exports.
"""

from __future__ import annotations

import argparse
import html
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import Depends, Header, Query, Response
from pydantic import BaseModel, Field

from api.auth import verify_admin_access
from evaluation.canonical_store import CanonicalAnnotationStore
from evaluation.inter_annotator_agreement import SENTIMENTS, VALID_EVAL_LANGUAGES
from src.utils.constants import CATEGORIES, PRIORITIES


class BlindAnnotationStore(CanonicalAnnotationStore):
    """Backward-compatible alias backed by the canonical SQLite + CSV annotation store."""


class BlindSubmissionPayload(BaseModel):
    sample_id: str
    annotator_id: str
    slot: str
    category: str
    priority: str
    language: Optional[str] = None
    sentiment: Optional[str] = None
    requires_human: bool
    notes: str = Field(default="", max_length=500)
    submitted_at: Optional[str] = None


class DraftPayload(BaseModel):
    sample_id: str
    annotator_id: str
    slot: str
    draft_payload: Dict[str, Any] = Field(default_factory=dict)


class BlindAdjudicationPayload(BaseModel):
    sample_id: str
    adjudicator_id: str
    category: str
    priority: str
    language: Optional[str] = None
    sentiment: Optional[str] = None
    requires_human: bool
    notes: str = Field(default="", max_length=1000)


class AdminOnboardPayload(BaseModel):
    annotator_id: str
    role: str
    languages: List[str] = Field(default_factory=lambda: ["english"])
    consent_acknowledged: bool = True
    token_ttl_hours: Optional[float] = None


class AdminWithdrawPayload(BaseModel):
    annotator_id: str
    reason: str = Field(default="voluntary_withdrawal", max_length=300)


class AdminAssignPayload(BaseModel):
    sample_id: str
    annotator_id: str
    slot: str


class AdminFlagPayload(BaseModel):
    annotation_id: str
    admin_id: str = "study_admin"
    reason: str = Field(..., min_length=5, max_length=500)


class AssignmentAcceptPayload(BaseModel):
    sample_id: str
    annotator_id: str


class AdminBalancedAssignPayload(BaseModel):
    seed: int = 42
    target_cohorts: Optional[List[str]] = None


def build_fastapi_app(
    csv_path: Path | str = "evaluation/annotation_dataset_template.csv",
    *,
    db_path: Optional[Path | str] = None,
    require_auth: bool = False,
):
    """Create FastAPI web application exposing the canonical blind annotation dashboard."""
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import HTMLResponse

    store = BlindAnnotationStore(csv_path, db_path=db_path)
    app = FastAPI(title="NEXUS-SLM Canonical Blind Human Annotation Portal", version="2.2.0")

    def _authorize_reviewer(
        x_reviewer_token: Optional[str],
        actor_id: Optional[str],
        allowed_roles: List[str],
    ) -> Optional[Dict[str, Any]]:
        if not require_auth:
            return None
        if not x_reviewer_token:
            raise HTTPException(status_code=401, detail="Missing X-Reviewer-Token header.")
        try:
            actor = store.authenticate_reviewer(x_reviewer_token, allowed_roles=allowed_roles)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=html.escape(str(exc))) from exc
        if actor_id and actor["annotator_id"] != actor_id:
            raise HTTPException(status_code=403, detail="Authenticated token does not match supplied annotator_id.")
        return actor

    @app.get("/", response_class=HTMLResponse)
    async def dashboard_home():
        cat_opts = "".join(f'<option value="{c}">{c}</option>' for c in CATEGORIES)
        prio_opts = "".join(f'<option value="{p}">{p}</option>' for p in PRIORITIES)
        lang_opts = "".join(f'<option value="{lang}">{lang}</option>' for lang in VALID_EVAL_LANGUAGES)
        sent_opts = "".join(f'<option value="{s}">{s}</option>' for s in SENTIMENTS)
        return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>NEXUS-SLM Blind Human Evaluation (N=300)</title>
<style>
body {{ font-family: system-ui, sans-serif; max-width: 960px; margin: 2rem auto; padding: 0 1rem; color: #111827; }}
.card {{ border: 1px solid #d1d5db; border-radius: 8px; padding: 1.25rem; margin-bottom: 1.25rem; background: #f9fafb; }}
.ticket {{ background: #ffffff; border: 1px solid #e5e7eb; padding: 1rem; border-radius: 6px; font-size: 1.05rem; margin: 0.75rem 0; white-space: pre-wrap; }}
label {{ display: block; font-weight: 600; margin-top: 0.75rem; }}
select, input, textarea, button {{ padding: 0.45rem 0.65rem; font-size: 0.95rem; margin-top: 0.25rem; }}
textarea {{ width: 100%; box-sizing: border-box; }}
button {{ background: #1d4ed8; color: #fff; border: none; border-radius: 6px; cursor: pointer; margin-top: 1rem; margin-right: 0.5rem; }}
button.secondary {{ background: #4b5563; }}
.notice {{ color: #065f46; font-weight: 600; margin-top: 0.5rem; }}
</style></head>
<body>
<h1>NEXUS-SLM Canonical Blind Human Annotation Portal</h1>
<div id="status" class="card">Loading evaluation status...</div>
<details class="card"><summary><strong>Annotation Guidelines (Blind Protocol v2.2.0)</strong></summary>
<ul>
  <li><strong>Category (14 classes):</strong> Classify primary customer support intent.</li>
  <li><strong>Priority:</strong> critical (fraud/safety/outage) &gt; high (debited failure/lockout) &gt; medium (standard refund/tracking) &gt; low (general query).</li>
  <li><strong>Requires Human:</strong> true for fraud, safety/legal, ledger discrepancy, or severe distress.</li>
  <li><strong>Blindness:</strong> Model predictions and other annotators' labels are hidden during annotation.</li>
</ul>
</details>
<div class="card">
  <label for="annotator_id">Pseudonymous Annotator ID (required, non-synthetic)</label>
  <input id="annotator_id" placeholder="e.g. reviewer_alpha" />
  <label for="reviewer_token">Reviewer Token (required when RBAC is enabled)</label>
  <input id="reviewer_token" type="password" placeholder="Optional in local dev; required in RBAC mode" />
  <br><button onclick="loadNext()">Fetch Next / Assigned Blind Ticket</button>
</div>
<div id="workarea" class="card" style="display:none;">
  <div><strong>Sample ID:</strong> <span id="sample_id"></span> | <strong>Slot:</strong> <span id="slot"></span> | <strong>Cohort:</strong> <span id="cohort"></span></div>
  <div id="ticket_text" class="ticket"></div>
  <label>Category</label><select id="cat">{cat_opts}</select>
  <label>Priority</label><select id="prio">{prio_opts}</select>
  <label>Language</label><select id="lang">{lang_opts}</select>
  <label>Sentiment (ground-truth benchmark)</label><select id="sent">{sent_opts}</select>
  <label>Requires Human Escalation?</label>
  <select id="esc"><option value="false">false</option><option value="true">true</option></select>
  <label>Optional Annotator Notes (max 500 chars)</label>
  <textarea id="notes" rows="2" maxlength="500" placeholder="Optional rationale or ambiguity note"></textarea>
  <br>
  <button class="secondary" onclick="saveDraft()">Save Draft</button>
  <button onclick="submitAnnotation()">Submit Blind Annotation</button>
  <div id="confirm_msg" class="notice"></div>
</div>
<script>
function authHeaders() {{
  const tok = document.getElementById('reviewer_token').value.trim();
  const h = {{'Content-Type': 'application/json'}};
  if (tok) h['X-Reviewer-Token'] = tok;
  return h;
}}
async function refreshStatus() {{
  const res = await fetch('/api/status');
  const d = await res.json();
  document.getElementById('status').innerHTML =
    '<strong>Status:</strong> ' + d.status + '<br>' +
    '<strong>First Annotations:</strong> ' + (d.first_annotations_completed || 0) +
    ' | <strong>Paired:</strong> ' + d.paired_independent_annotations + ' / ' + d.required_annotations +
    ' | <strong>Adjudications:</strong> ' + (d.adjudications_completed || 0) +
    ' | <strong>Pending Adjudication:</strong> ' + d.pending_adjudication_count;
}}
async function loadNext() {{
  const aid = document.getElementById('annotator_id').value.trim();
  const res = await fetch('/api/next?annotator_id=' + encodeURIComponent(aid), {{ headers: authHeaders() }});
  if (!res.ok) {{ alert(await res.text()); return; }}
  const item = await res.json();
  if (!item.sample) {{ alert('No remaining unassigned blind samples for this annotator.'); return; }}
  document.getElementById('sample_id').textContent = item.sample.sample_id;
  document.getElementById('slot').textContent = item.sample.assigned_slot;
  document.getElementById('cohort').textContent = item.sample.cohort || '';
  document.getElementById('ticket_text').textContent = item.sample.anonymized_ticket;
  document.getElementById('confirm_msg').textContent = '';
  if (item.sample.draft) {{
    if (item.sample.draft.category) document.getElementById('cat').value = item.sample.draft.category;
    if (item.sample.draft.priority) document.getElementById('prio').value = item.sample.draft.priority;
    if (item.sample.draft.language) document.getElementById('lang').value = item.sample.draft.language;
    if (item.sample.draft.sentiment) document.getElementById('sent').value = item.sample.draft.sentiment;
    if (typeof item.sample.draft.requires_human === 'boolean') document.getElementById('esc').value = String(item.sample.draft.requires_human);
    if (item.sample.draft.notes) document.getElementById('notes').value = item.sample.draft.notes;
    document.getElementById('confirm_msg').textContent = 'Resumed saved draft.';
  }} else {{
    document.getElementById('notes').value = '';
  }}
  document.getElementById('workarea').style.display = 'block';
}}
async function saveDraft() {{
  const body = {{
    sample_id: document.getElementById('sample_id').textContent,
    annotator_id: document.getElementById('annotator_id').value.trim(),
    slot: document.getElementById('slot').textContent,
    draft_payload: {{
      category: document.getElementById('cat').value,
      priority: document.getElementById('prio').value,
      language: document.getElementById('lang').value,
      sentiment: document.getElementById('sent').value,
      requires_human: document.getElementById('esc').value === 'true',
      notes: document.getElementById('notes').value
    }}
  }};
  const res = await fetch('/api/draft', {{ method: 'POST', headers: authHeaders(), body: JSON.stringify(body) }});
  if (!res.ok) {{ alert(await res.text()); return; }}
  document.getElementById('confirm_msg').textContent = 'Draft saved safely.';
}}
async function submitAnnotation() {{
  const body = {{
    sample_id: document.getElementById('sample_id').textContent,
    annotator_id: document.getElementById('annotator_id').value.trim(),
    slot: document.getElementById('slot').textContent,
    category: document.getElementById('cat').value,
    priority: document.getElementById('prio').value,
    language: document.getElementById('lang').value,
    sentiment: document.getElementById('sent').value,
    requires_human: document.getElementById('esc').value === 'true',
    notes: document.getElementById('notes').value
  }};
  const res = await fetch('/api/submit', {{ method: 'POST', headers: authHeaders(), body: JSON.stringify(body) }});
  if (!res.ok) {{ alert(await res.text()); return; }}
  const out = await res.json();
  document.getElementById('confirm_msg').textContent = 'Submitted ' + out.annotation_id + ' (' + out.adjudication_status + ')';
  await refreshStatus();
  await loadNext();
}}
refreshStatus();
</script>
</body></html>"""

    @app.get("/api/status")
    async def api_status():
        return store.get_progress_summary()

    @app.get("/api/queue")
    async def api_queue(
        annotator_id: str = Query(..., min_length=3),
        x_reviewer_token: Optional[str] = Header(default=None, alias="X-Reviewer-Token"),
    ):
        _authorize_reviewer(x_reviewer_token, annotator_id, ["annotator_a", "annotator_b", "study_admin"])
        try:
            return {"queue": store.get_assigned_queue(annotator_id)}
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=html.escape(str(exc))) from exc

    @app.get("/api/next")
    async def api_next(
        annotator_id: str = Query(..., min_length=3),
        slot: str = Query("auto"),
        x_reviewer_token: Optional[str] = Header(default=None, alias="X-Reviewer-Token"),
    ):
        _authorize_reviewer(x_reviewer_token, annotator_id, ["annotator_a", "annotator_b", "study_admin"])
        try:
            sample = store.get_next_blind_sample(annotator_id=annotator_id, slot=slot)
            return {"sample": sample}
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=html.escape(str(exc))) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=html.escape(str(exc))) from exc

    @app.post("/api/draft")
    async def api_save_draft(
        payload: DraftPayload,
        x_reviewer_token: Optional[str] = Header(default=None, alias="X-Reviewer-Token"),
    ):
        _authorize_reviewer(x_reviewer_token, payload.annotator_id, ["annotator_a", "annotator_b"])
        try:
            return store.save_draft(**payload.model_dump())
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=html.escape(str(exc))) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=html.escape(str(exc))) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=html.escape(str(exc))) from exc

    @app.post("/api/assignments/accept")
    async def api_accept_assignment(
        payload: AssignmentAcceptPayload,
        x_reviewer_token: Optional[str] = Header(default=None, alias="X-Reviewer-Token"),
    ):
        _authorize_reviewer(x_reviewer_token, payload.annotator_id, ["annotator_a", "annotator_b"])
        try:
            return store.accept_assignment(**payload.model_dump())
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=html.escape(str(exc))) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=html.escape(str(exc))) from exc

    @app.post("/api/submit")
    async def api_submit(
        payload: BlindSubmissionPayload,
        x_reviewer_token: Optional[str] = Header(default=None, alias="X-Reviewer-Token"),
    ):
        _authorize_reviewer(x_reviewer_token, payload.annotator_id, ["annotator_a", "annotator_b"])
        try:
            return store.submit_blind_annotation(**payload.model_dump())
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=html.escape(str(exc))) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=html.escape(str(exc))) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=html.escape(str(exc))) from exc

    @app.get("/api/adjudication/queue")
    async def api_adj_queue(
        adjudicator_id: str = Query(..., min_length=3),
        x_reviewer_token: Optional[str] = Header(default=None, alias="X-Reviewer-Token"),
    ):
        _authorize_reviewer(x_reviewer_token, adjudicator_id, ["adjudicator", "study_admin"])
        try:
            return {"queue": store.get_adjudication_queue(adjudicator_id)}
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=html.escape(str(exc))) from exc

    @app.post("/api/adjudication/submit")
    async def api_adj_submit(
        payload: BlindAdjudicationPayload,
        x_reviewer_token: Optional[str] = Header(default=None, alias="X-Reviewer-Token"),
    ):
        _authorize_reviewer(x_reviewer_token, payload.adjudicator_id, ["adjudicator"])
        try:
            return store.submit_adjudication(**payload.model_dump())
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=html.escape(str(exc))) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=html.escape(str(exc))) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=html.escape(str(exc))) from exc

    @app.post("/api/admin/reviewers/onboard", dependencies=[Depends(verify_admin_access)])
    async def api_admin_onboard(payload: AdminOnboardPayload):
        try:
            return store.onboard_reviewer(**payload.model_dump())
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=html.escape(str(exc))) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=html.escape(str(exc))) from exc

    @app.post("/api/admin/reviewers/withdraw", dependencies=[Depends(verify_admin_access)])
    async def api_admin_withdraw(payload: AdminWithdrawPayload):
        try:
            return store.withdraw_reviewer(**payload.model_dump())
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=html.escape(str(exc))) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=html.escape(str(exc))) from exc

    @app.get("/api/admin/reviewers", dependencies=[Depends(verify_admin_access)])
    async def api_admin_list_reviewers():
        return {"reviewers": store.list_reviewers()}

    @app.post("/api/admin/assign", dependencies=[Depends(verify_admin_access)])
    async def api_admin_assign(payload: AdminAssignPayload):
        try:
            return store.assign_sample(**payload.model_dump())
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=html.escape(str(exc))) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=html.escape(str(exc))) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=html.escape(str(exc))) from exc

    @app.post("/api/admin/assign/balanced", dependencies=[Depends(verify_admin_access)])
    async def api_admin_assign_balanced(payload: AdminBalancedAssignPayload):
        return store.assign_balanced_cohort(**payload.model_dump())

    @app.post("/api/admin/flag", dependencies=[Depends(verify_admin_access)])
    async def api_admin_flag(payload: AdminFlagPayload):
        try:
            return store.flag_annotation(**payload.model_dump())
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=html.escape(str(exc))) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=html.escape(str(exc))) from exc

    @app.get("/api/admin/export", dependencies=[Depends(verify_admin_access)])
    async def api_admin_export(
        fmt: str = Query("json"),
        include_model_predictions: bool = Query(False),
    ):
        try:
            content = store.export_records(fmt=fmt, include_model_predictions=include_model_predictions)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=html.escape(str(exc))) from exc
        media = "text/csv" if fmt == "csv" else ("application/x-ndjson" if fmt == "jsonl" else "application/json")
        return Response(content=content, media_type=media)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="NEXUS-SLM Canonical Blind Human Annotation Dashboard")
    parser.add_argument("--csv", default="evaluation/annotation_dataset_template.csv")
    parser.add_argument("--db", default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8510)
    parser.add_argument("--require-auth", action="store_true", help="Enforce X-Reviewer-Token RBAC on reviewer routes")
    parser.add_argument("--cli-status", action="store_true", help="Print status summary and exit")
    args = parser.parse_args()

    store = BlindAnnotationStore(args.csv, db_path=args.db)
    if args.cli_status:
        summary = store.get_progress_summary()
        print(
            f"Status={summary['status']} | "
            f"Paired={summary['paired_independent_annotations']}/{summary['required_annotations']} | "
            f"PendingAdj={summary['pending_adjudication_count']} | "
            f"Backend={summary['storage_backend']}"
        )
        return

    import uvicorn

    app = build_fastapi_app(args.csv, db_path=args.db, require_auth=args.require_auth)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
