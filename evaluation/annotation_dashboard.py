"""Canonical blind dual-annotator dashboard & CLI workflow for NEXUS-SLM human evaluation (N = 300).

Delegates persistence to `CanonicalAnnotationStore` (SQLite + CSV synchronization),
enforces strict prediction blindness, RBAC token authentication (when enabled),
save-and-resume drafts, optional annotator notes, questionable-annotation flagging,
third-party adjudication, and validated CSV/JSON/JSONL exports.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import Depends, Header, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from api.auth import verify_admin_access
from api.middleware import MaxRequestBodySizeMiddleware, SlidingWindowRateLimiter, resolve_client_ip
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
    language: str = Field(..., min_length=1)
    sentiment: str = Field(..., min_length=1)
    requires_human: bool
    notes: str = Field(default="", max_length=500)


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
    language: str = Field(..., min_length=1)
    sentiment: str = Field(..., min_length=1)
    requires_human: bool
    notes: str = Field(..., min_length=10, max_length=1000)


class AdminOnboardPayload(BaseModel):
    annotator_id: str
    role: str
    languages: List[str] = Field(default_factory=lambda: ["english"])
    consent_acknowledged: bool = True
    consent_version: str = "v2.2.0"
    coi_declared: bool = False
    no_ai_agreed: bool = False
    eligibility_verified: bool = False
    qualification_score: Optional[int] = Field(default=None, ge=0, le=10)
    qualification_safety_passed: Optional[bool] = None
    token_ttl_hours: Optional[float] = None


class AdminWithdrawPayload(BaseModel):
    annotator_id: str
    reason: str = Field(default="voluntary_withdrawal", max_length=300)


class AdminRevokePayload(BaseModel):
    annotator_id: str
    reason: str = Field(default="admin_revocation", max_length=300)


class AdminRotateTokenPayload(BaseModel):
    annotator_id: str
    token_ttl_hours: Optional[float] = Field(default=336.0, gt=0, le=8760)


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


_PORTAL_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>NEXUS-SLM Blind Human Evaluation (N=300)</title>
<style>
body { font-family: system-ui, -apple-system, sans-serif; max-width: 980px; margin: 1.5rem auto; padding: 0 1rem; color: #111827; background: #f3f4f6; }
.card { border: 1px solid #d1d5db; border-radius: 10px; padding: 1.25rem; margin-bottom: 1rem; background: #ffffff; box-shadow: 0 1px 2px rgba(0,0,0,0.04); }
.banner { background: #fef3c7; border-color: #f59e0b; color: #78350f; font-size: 0.92rem; }
.ticket { background: #f9fafb; border: 1px solid #e5e7eb; padding: 1rem; border-radius: 6px; font-size: 1.05rem; margin: 0.75rem 0; white-space: pre-wrap; line-height: 1.5; }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 0.75rem; }
label { display: block; font-weight: 600; margin-top: 0.5rem; font-size: 0.92rem; }
select, input, textarea, button { padding: 0.5rem 0.65rem; font-size: 0.95rem; margin-top: 0.25rem; border-radius: 6px; border: 1px solid #d1d5db; }
select, input { width: 100%; box-sizing: border-box; }
textarea { width: 100%; box-sizing: border-box; }
button { background: #1d4ed8; color: #fff; border: none; cursor: pointer; margin-top: 0.75rem; margin-right: 0.5rem; font-weight: 600; }
button.secondary { background: #4b5563; }
button.danger { background: #b91c1c; }
button.tab { background: #e5e7eb; color: #111827; }
button.tab.active { background: #111827; color: #fff; }
.notice { color: #065f46; font-weight: 600; margin-top: 0.5rem; }
.error { color: #991b1b; font-weight: 600; margin-top: 0.5rem; }
.kv { font-size: 0.92rem; color: #374151; }
</style></head>
<body>
<h1>NEXUS-SLM Canonical Blind Human Annotation Portal</h1>
<div class="card banner">
  <strong>Research Integrity &amp; Blindness Notice:</strong> Model predictions, ground-truth labels, and peer submissions are strictly hidden.
  Do <strong>not</strong> use ChatGPT, Gemini, Claude, Google Translate, or any automated tool. All submissions are server-timestamped and immutable.
  Flag any unexpected personal data using <code>FLAG_QUESTIONABLE:</code> in Notes.
</div>
<div class="card">
  <div class="grid">
    <div>
      <label for="annotator_id">Pseudonymous Reviewer ID</label>
      <input id="annotator_id" autocomplete="off" placeholder="e.g. ann_en_01 or adj_lead_01" />
    </div>
    <div>
      <label for="reviewer_token">Personal Reviewer Token (kept in memory only)</label>
      <input id="reviewer_token" type="password" autocomplete="off" placeholder="X-Reviewer-Token" />
    </div>
  </div>
  <div style="margin-top:0.5rem;">
    <button onclick="loadMyProgress()">Check My Progress</button>
    <button class="tab active" id="tab_ann" onclick="switchMode('annotate')">Primary Annotation</button>
    <button class="tab" id="tab_adj" onclick="switchMode('adjudicate')">Adjudication Queue</button>
    <button class="danger" onclick="clearSession()">Clear Token / Logout</button>
  </div>
  <div id="my_progress" class="kv" style="margin-top:0.75rem;"></div>
</div>
<details class="card"><summary><strong>Annotation Rubric Quick Reference (Protocol v2.2.1 / Schema v2.2.0)</strong></summary>
<ul>
  <li><strong>Category (14 classes):</strong> Pick the single primary customer-support intent (<code>payment_failure</code> = debited failed checkout; <code>billing</code> = invoice/double-charge dispute; <code>refund_request</code> = money-back/refund status; <code>account_access</code> = lockout/2FA block; <code>password_reset</code> = forgot password/reset link).</li>
  <li><strong>Priority:</strong> <code>critical</code> (fraud/takeover/safety hazard/outage) &gt; <code>high</code> (debited failure/lockout/missing item) &gt; <code>medium</code> (standard refund/ETA/cancel/reset) &gt; <code>low</code> (general info/feedback).</li>
  <li><strong>Language:</strong> <code>english</code> | <code>hindi</code> (Devanagari) | <code>hinglish</code> (Romanized Hindi-English) | <code>mixed_language</code> (balanced both scripts).</li>
  <li><strong>Sentiment:</strong> <code>positive</code> | <code>neutral</code> | <code>negative</code> | <code>frustrated</code> (benchmark ground truth).</li>
  <li><strong>Requires Human:</strong> <code>true</code> for fraud, safety/legal/GDPR/erasure, ledger mismatch, or severe multi-intent distress.</li>
</ul>
</details>
<div id="annotate_panel">
  <div class="card">
    <button onclick="loadNext()">Fetch Next Assigned Blind Ticket</button>
  </div>
  <div id="workarea" class="card" style="display:none;">
    <div class="kv"><strong>Sample ID:</strong> <span id="sample_id"></span> | <strong>Slot:</strong> <span id="slot"></span> | <strong>Cohort:</strong> <span id="cohort"></span></div>
    <div id="ticket_text" class="ticket"></div>
    <div class="grid">
      <div><label for="cat">Category *</label><select id="cat">__CAT_OPTS__</select></div>
      <div><label for="prio">Priority *</label><select id="prio">__PRIO_OPTS__</select></div>
      <div><label for="lang">Language *</label><select id="lang">__LANG_OPTS__</select></div>
      <div><label for="sent">Sentiment *</label><select id="sent">__SENT_OPTS__</select></div>
      <div><label for="esc">Requires Human Escalation? *</label><select id="esc"><option value="" selected disabled>-- select --</option><option value="false">false</option><option value="true">true</option></select></div>
    </div>
    <label for="notes">Optional Notes (max 500 chars; prefix <code>FLAG_QUESTIONABLE:</code> for corrupted/PII items)</label>
    <textarea id="notes" rows="2" maxlength="500" placeholder="Optional rationale, ambiguity note, or FLAG_QUESTIONABLE: reason"></textarea>
    <div>
      <button class="secondary" onclick="acceptCurrent()">Accept Assignment</button>
      <button class="secondary" onclick="saveDraft()">Save Draft</button>
      <button onclick="submitAnnotation()">Submit Blind Annotation</button>
    </div>
    <div id="confirm_msg" class="notice"></div>
    <div id="error_msg" class="error"></div>
  </div>
</div>
<div id="adjudicate_panel" style="display:none;">
  <div class="card">
    <button onclick="loadAdjudicationQueue()">Load Pending Disagreements</button>
    <div id="adj_info" class="kv" style="margin-top:0.5rem;"></div>
  </div>
  <div id="adj_workarea" class="card" style="display:none;">
    <div class="kv"><strong>Sample ID:</strong> <span id="adj_sample_id"></span> | <strong>Cohort:</strong> <span id="adj_cohort"></span></div>
    <div id="adj_ticket_text" class="ticket"></div>
    <div class="grid">
      <div class="ticket" id="adj_a_box"></div>
      <div class="ticket" id="adj_b_box"></div>
    </div>
    <div class="grid">
      <div><label for="adj_cat">Final Category *</label><select id="adj_cat">__CAT_OPTS__</select></div>
      <div><label for="adj_prio">Final Priority *</label><select id="adj_prio">__PRIO_OPTS__</select></div>
      <div><label for="adj_lang">Final Language *</label><select id="adj_lang">__LANG_OPTS__</select></div>
      <div><label for="adj_sent">Final Sentiment *</label><select id="adj_sent">__SENT_OPTS__</select></div>
      <div><label for="adj_esc">Final Requires Human? *</label><select id="adj_esc"><option value="" selected disabled>-- select --</option><option value="false">false</option><option value="true">true</option></select></div>
    </div>
    <label for="adj_notes">Adjudication Reasoning (required, min 10 chars)</label>
    <textarea id="adj_notes" rows="3" maxlength="1000" placeholder="Explain how the rubric resolves the disagreement between Annotator A and B"></textarea>
    <div><button onclick="submitAdjudication()">Submit Immutable Adjudication</button></div>
    <div id="adj_msg" class="notice"></div>
    <div id="adj_err" class="error"></div>
  </div>
</div>
<script>
let currentAdjQueue = [];
function authHeaders() {
  const tok = document.getElementById('reviewer_token').value.trim();
  const h = {'Content-Type': 'application/json'};
  if (tok) h['X-Reviewer-Token'] = tok;
  return h;
}
function setMsg(id, text) { document.getElementById(id).textContent = text || ''; }
function clearSession() {
  document.getElementById('reviewer_token').value = '';
  document.getElementById('annotator_id').value = '';
  document.getElementById('my_progress').textContent = 'Session cleared from browser memory.';
  document.getElementById('workarea').style.display = 'none';
  document.getElementById('adj_workarea').style.display = 'none';
  currentAdjQueue = [];
}
function switchMode(mode) {
  const isAnn = mode === 'annotate';
  document.getElementById('annotate_panel').style.display = isAnn ? 'block' : 'none';
  document.getElementById('adjudicate_panel').style.display = isAnn ? 'none' : 'block';
  document.getElementById('tab_ann').className = isAnn ? 'tab active' : 'tab';
  document.getElementById('tab_adj').className = isAnn ? 'tab' : 'tab active';
}
function resetFormFields() {
  ['cat','prio','lang','sent','esc'].forEach(id => document.getElementById(id).value = '');
  document.getElementById('notes').value = '';
}
async function loadMyProgress() {
  const aid = document.getElementById('annotator_id').value.trim();
  if (!aid) { setMsg('my_progress', 'Enter your pseudonymous reviewer ID.'); return; }
  const res = await fetch('/api/me/progress?annotator_id=' + encodeURIComponent(aid), { headers: authHeaders() });
  if (!res.ok) { setMsg('my_progress', 'Unable to load progress: ' + (await res.text())); return; }
  const d = await res.json();
  setMsg('my_progress',
    'Role: ' + (d.role || 'unregistered') +
    ' | Assigned: ' + d.assigned_count +
    ' | Accepted: ' + d.accepted_count +
    ' | Drafts: ' + d.drafts_started +
    ' | Submitted: ' + d.submitted_count +
    ' | Remaining: ' + d.outstanding_count +
    (d.role === 'adjudicator' ? (' | Adjudications: ' + d.adjudications_submitted) : '')
  );
}
async function loadNext() {
  setMsg('error_msg', ''); setMsg('confirm_msg', '');
  const aid = document.getElementById('annotator_id').value.trim();
  const res = await fetch('/api/next?annotator_id=' + encodeURIComponent(aid), { headers: authHeaders() });
  if (!res.ok) { setMsg('error_msg', await res.text()); return; }
  const item = await res.json();
  if (!item.sample) {
    document.getElementById('workarea').style.display = 'none';
    setMsg('my_progress', 'No remaining assigned blind samples in your qualified queue.');
    return;
  }
  resetFormFields();
  document.getElementById('sample_id').textContent = item.sample.sample_id;
  document.getElementById('slot').textContent = item.sample.assigned_slot;
  document.getElementById('cohort').textContent = item.sample.cohort || '';
  document.getElementById('ticket_text').textContent = item.sample.anonymized_ticket;
  if (item.sample.draft) {
    const dr = item.sample.draft;
    if (dr.category) document.getElementById('cat').value = dr.category;
    if (dr.priority) document.getElementById('prio').value = dr.priority;
    if (dr.language) document.getElementById('lang').value = dr.language;
    if (dr.sentiment) document.getElementById('sent').value = dr.sentiment;
    if (typeof dr.requires_human === 'boolean') document.getElementById('esc').value = String(dr.requires_human);
    if (dr.notes) document.getElementById('notes').value = dr.notes;
    setMsg('confirm_msg', 'Resumed saved draft.');
  }
  document.getElementById('workarea').style.display = 'block';
  await loadMyProgress();
}
async function acceptCurrent() {
  setMsg('error_msg', '');
  const body = {
    sample_id: document.getElementById('sample_id').textContent,
    annotator_id: document.getElementById('annotator_id').value.trim()
  };
  const res = await fetch('/api/assignments/accept', { method: 'POST', headers: authHeaders(), body: JSON.stringify(body) });
  if (!res.ok) { setMsg('error_msg', await res.text()); return; }
  setMsg('confirm_msg', 'Assignment accepted.');
  await loadMyProgress();
}
async function saveDraft() {
  setMsg('error_msg', '');
  const escVal = document.getElementById('esc').value;
  const body = {
    sample_id: document.getElementById('sample_id').textContent,
    annotator_id: document.getElementById('annotator_id').value.trim(),
    slot: document.getElementById('slot').textContent,
    draft_payload: {
      category: document.getElementById('cat').value,
      priority: document.getElementById('prio').value,
      language: document.getElementById('lang').value,
      sentiment: document.getElementById('sent').value,
      requires_human: escVal === '' ? null : (escVal === 'true'),
      notes: document.getElementById('notes').value
    }
  };
  const res = await fetch('/api/draft', { method: 'POST', headers: authHeaders(), body: JSON.stringify(body) });
  if (!res.ok) { setMsg('error_msg', await res.text()); return; }
  setMsg('confirm_msg', 'Draft saved safely.');
  await loadMyProgress();
}
async function submitAnnotation() {
  setMsg('error_msg', '');
  const vals = ['cat','prio','lang','sent','esc'].map(id => document.getElementById(id).value);
  if (vals.some(v => !v)) { setMsg('error_msg', 'Please select all 5 required label fields before submitting.'); return; }
  const body = {
    sample_id: document.getElementById('sample_id').textContent,
    annotator_id: document.getElementById('annotator_id').value.trim(),
    slot: document.getElementById('slot').textContent,
    category: vals[0], priority: vals[1], language: vals[2], sentiment: vals[3],
    requires_human: vals[4] === 'true',
    notes: document.getElementById('notes').value
  };
  const res = await fetch('/api/submit', { method: 'POST', headers: authHeaders(), body: JSON.stringify(body) });
  if (!res.ok) { setMsg('error_msg', await res.text()); return; }
  const out = await res.json();
  setMsg('confirm_msg', 'Submitted immutable record ' + out.annotation_id);
  await loadNext();
}
function renderAdjItem(item) {
  if (!item) {
    document.getElementById('adj_workarea').style.display = 'none';
    setMsg('adj_info', 'No pending disagreement records available.');
    return;
  }
  document.getElementById('adj_sample_id').textContent = item.sample_id;
  document.getElementById('adj_cohort').textContent = item.cohort || '';
  document.getElementById('adj_ticket_text').textContent = item.anonymized_ticket;
  const fmtSide = (label, s) => label + '\\n' +
    'category: ' + s.category + '\\npriority: ' + s.priority +
    '\\nlanguage: ' + s.language + '\\nsentiment: ' + s.sentiment +
    '\\nrequires_human: ' + s.requires_human + '\\nnotes: ' + (s.notes || '');
  document.getElementById('adj_a_box').textContent = fmtSide('Annotator A', item.annotator_a);
  document.getElementById('adj_b_box').textContent = fmtSide('Annotator B', item.annotator_b);
  ['adj_cat','adj_prio','adj_lang','adj_sent','adj_esc'].forEach(id => document.getElementById(id).value = '');
  document.getElementById('adj_notes').value = '';
  document.getElementById('adj_workarea').style.display = 'block';
}
async function loadAdjudicationQueue() {
  setMsg('adj_err', ''); setMsg('adj_msg', '');
  const aid = document.getElementById('annotator_id').value.trim();
  const res = await fetch('/api/adjudication/queue?adjudicator_id=' + encodeURIComponent(aid), { headers: authHeaders() });
  if (!res.ok) { setMsg('adj_err', await res.text()); return; }
  const data = await res.json();
  currentAdjQueue = data.queue || [];
  setMsg('adj_info', 'Pending disagreements: ' + currentAdjQueue.length);
  renderAdjItem(currentAdjQueue[0] || null);
}
async function submitAdjudication() {
  setMsg('adj_err', '');
  const vals = ['adj_cat','adj_prio','adj_lang','adj_sent','adj_esc'].map(id => document.getElementById(id).value);
  const notes = document.getElementById('adj_notes').value.trim();
  if (vals.some(v => !v)) { setMsg('adj_err', 'Please select all 5 final label fields.'); return; }
  if (notes.length < 10) { setMsg('adj_err', 'Reasoning must be at least 10 characters.'); return; }
  const body = {
    sample_id: document.getElementById('adj_sample_id').textContent,
    adjudicator_id: document.getElementById('annotator_id').value.trim(),
    category: vals[0], priority: vals[1], language: vals[2], sentiment: vals[3],
    requires_human: vals[4] === 'true',
    notes: notes
  };
  const res = await fetch('/api/adjudication/submit', { method: 'POST', headers: authHeaders(), body: JSON.stringify(body) });
  if (!res.ok) { setMsg('adj_err', await res.text()); return; }
  const out = await res.json();
  setMsg('adj_msg', 'Saved immutable adjudication ' + out.adjudication_id);
  await loadAdjudicationQueue();
  await loadMyProgress();
}
</script>
</body></html>"""


def build_fastapi_app(
    csv_path: Path | str = "evaluation/annotation_dataset_template.csv",
    *,
    db_path: Optional[Path | str] = None,
    require_auth: bool = False,
    rate_limit_per_minute: Optional[int] = None,
):
    """Create FastAPI web application exposing the canonical blind annotation dashboard."""
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import HTMLResponse, JSONResponse

    env_name = (os.environ.get("NEXUS_ENV") or os.environ.get("ENVIRONMENT") or "development").strip().lower()
    if env_name == "production" and not require_auth:
        raise RuntimeError(
            "Refusing to start annotation portal without RBAC authentication in production mode. "
            "Pass --require-auth / require_auth=True."
        )

    store = BlindAnnotationStore(csv_path, db_path=db_path)
    app = FastAPI(title="NEXUS-SLM Canonical Blind Human Annotation Portal", version="2.2.1")
    max_body_bytes = int(os.environ.get("NEXUS_PORTAL_MAX_BODY_BYTES", "65536"))
    app.add_middleware(MaxRequestBodySizeMiddleware, max_body_bytes=max(1024, max_body_bytes))

    cors_raw = os.environ.get("NEXUS_CORS_ORIGINS", "").strip()
    if cors_raw:
        allowed_origins = [o.strip() for o in cors_raw.split(",") if o.strip() and o.strip() != "*"]
        if allowed_origins:
            app.add_middleware(
                CORSMiddleware,
                allow_origins=allowed_origins,
                allow_credentials=False,
                allow_methods=["GET", "POST"],
                allow_headers=["Content-Type", "Authorization", "X-Reviewer-Token"],
            )

    rl_limit = int(
        rate_limit_per_minute
        if rate_limit_per_minute is not None
        else os.environ.get("NEXUS_PORTAL_RATE_LIMIT_PER_MIN", "60")
    )
    trusted_proxies = [
        p.strip() for p in os.environ.get("TRUSTED_PROXIES", "").split(",") if p.strip()
    ]
    limiter = SlidingWindowRateLimiter(limit_per_minute=max(1, rl_limit), window_seconds=60.0)
    app.state.rate_limiter = limiter

    @app.middleware("http")
    async def security_and_rate_limit_middleware(request: Request, call_next):
        if request.url.path != "/health":
            tok_hdr = request.headers.get("X-Reviewer-Token", "").strip()
            if tok_hdr:
                # Key by truncated SHA-256 hash — never store/log plaintext reviewer tokens.
                bucket_key = "tok:" + hashlib.sha256(tok_hdr.encode("utf-8")).hexdigest()[:16]
            else:
                bucket_key = "ip:" + resolve_client_ip(request, trusted_proxies)
            allowed, remaining, reset_in = await limiter.check_rate_limit(bucket_key)
            if not allowed:
                return JSONResponse(
                    status_code=429,
                    content={"detail": "Rate limit exceeded. Please slow down and retry shortly."},
                    headers={
                        "Retry-After": str(max(1, int(reset_in))),
                        "X-RateLimit-Limit": str(limiter.limit),
                        "X-RateLimit-Remaining": "0",
                        "X-Content-Type-Options": "nosniff",
                        "X-Frame-Options": "DENY",
                        "Referrer-Policy": "no-referrer",
                    },
                )
        else:
            remaining = limiter.limit

        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Permissions-Policy"] = "geolocation=(), microphone=(), camera=()"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self' 'unsafe-inline'; "
            "style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'"
        )
        if require_auth or request.headers.get("X-Forwarded-Proto", "").lower() == "https":
            response.headers["Strict-Transport-Security"] = "max-age=63072000; includeSubDomains"
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        response.headers["X-RateLimit-Limit"] = str(limiter.limit)
        response.headers["X-RateLimit-Remaining"] = str(remaining)
        return response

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
        def _opts(values):
            blank = '<option value="" selected disabled>-- select --</option>'
            return blank + "".join(
                f'<option value="{html.escape(v, quote=True)}">{html.escape(v)}</option>'
                for v in values
            )

        page = (
            _PORTAL_HTML_TEMPLATE
            .replace("__CAT_OPTS__", _opts(CATEGORIES))
            .replace("__PRIO_OPTS__", _opts(PRIORITIES))
            .replace("__LANG_OPTS__", _opts(VALID_EVAL_LANGUAGES))
            .replace("__SENT_OPTS__", _opts(SENTIMENTS))
        )
        return page

    @app.get("/health")
    async def health():
        return {"status": "ok", "service": "nexus-slm-annotation-portal", "version": "2.2.1"}

    @app.get("/api/status")
    async def api_status():
        summary = store.get_progress_summary()
        # Omit local filesystem path and internal audit head hash from public status endpoint.
        summary.pop("csv_path", None)
        ac = summary.get("audit_chain")
        if isinstance(ac, dict):
            summary["audit_chain"] = {"valid": bool(ac.get("valid")), "entries": int(ac.get("entries", 0))}
        return summary

    @app.get("/api/me/progress")
    async def api_me_progress(
        annotator_id: str = Query(..., min_length=3),
        x_reviewer_token: Optional[str] = Header(default=None, alias="X-Reviewer-Token"),
    ):
        _authorize_reviewer(x_reviewer_token, annotator_id, ["annotator_a", "annotator_b", "adjudicator", "study_admin"])
        try:
            return store.get_reviewer_self_progress(annotator_id)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=html.escape(str(exc))) from exc

    @app.get("/api/queue")
    async def api_queue(
        annotator_id: str = Query(..., min_length=3),
        x_reviewer_token: Optional[str] = Header(default=None, alias="X-Reviewer-Token"),
    ):
        _authorize_reviewer(x_reviewer_token, annotator_id, ["annotator_a", "annotator_b"])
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
        _authorize_reviewer(x_reviewer_token, annotator_id, ["annotator_a", "annotator_b"])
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
            return store.submit_blind_annotation(
                **payload.model_dump(),
                require_all_five=True,
                server_generated_timestamp_only=True,
            )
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
            return store.submit_adjudication(
                **payload.model_dump(),
                require_all_five=True,
                require_reasoning=True,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=html.escape(str(exc))) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=html.escape(str(exc))) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=html.escape(str(exc))) from exc

    @app.post("/api/admin/reviewers/onboard", dependencies=[Depends(verify_admin_access)])
    async def api_admin_onboard(payload: AdminOnboardPayload):
        strict_qual = (
            os.environ.get("NEXUS_ENFORCE_REVIEWER_QUALIFICATION", "").strip().lower() in {"1", "true", "yes"}
            or (env_name == "production" and require_auth)
        )
        try:
            return store.onboard_reviewer(**payload.model_dump(), enforce_qualification=strict_qual)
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

    @app.post("/api/admin/reviewers/revoke", dependencies=[Depends(verify_admin_access)])
    async def api_admin_revoke(payload: AdminRevokePayload):
        try:
            return store.revoke_reviewer_token(**payload.model_dump())
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=html.escape(str(exc))) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=html.escape(str(exc))) from exc

    @app.post("/api/admin/reviewers/rotate-token", dependencies=[Depends(verify_admin_access)])
    async def api_admin_rotate_token(payload: AdminRotateTokenPayload):
        try:
            return store.rotate_reviewer_token(**payload.model_dump())
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=html.escape(str(exc))) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=html.escape(str(exc))) from exc

    @app.get("/api/admin/reviewers", dependencies=[Depends(verify_admin_access)])
    async def api_admin_list_reviewers():
        return {"reviewers": store.list_reviewers()}

    @app.get("/api/admin/progress", dependencies=[Depends(verify_admin_access)])
    async def api_admin_progress():
        return {
            "summary": store.get_progress_summary(),
            "reviewers": store.list_reviewers(),
        }

    @app.get("/api/admin/audit/verify", dependencies=[Depends(verify_admin_access)])
    async def api_admin_audit_verify():
        return store.verify_audit_chain()

    @app.post("/api/admin/backup", dependencies=[Depends(verify_admin_access)])
    async def api_admin_backup():
        backup_dir = Path(os.environ.get("NEXUS_BACKUP_DIR", str(store.db_path.parent / "backups")))
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        return store.backup_store(backup_dir / f"annotation_store_{ts}.sqlite3")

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
        fmt: Optional[str] = Query(default=None),
        format_alias: Optional[str] = Query(default=None, alias="format"),
        include_model_predictions: bool = Query(False),
        include_integrity: bool = Query(False),
    ):
        chosen_fmt = (format_alias or fmt or "json").strip().lower()
        try:
            bundle = store.export_verified_bundle(
                fmt=chosen_fmt,
                include_model_predictions=include_model_predictions,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=html.escape(str(exc))) from exc
        store.log_export_event(
            fmt=chosen_fmt,
            include_model_predictions=include_model_predictions,
            actor_id="study_admin",
        )
        integrity_headers = {
            "X-Nexus-Export-SHA256": str(bundle["content_sha256"]),
            "X-Nexus-Audit-Chain-Valid": str(bool(bundle["audit_chain"].get("valid"))).lower(),
            "X-Nexus-Integrity-Verified": str(bool(bundle["integrity_verified"])).lower(),
            "X-Nexus-Schema-Version": str(bundle["schema_version"]),
        }
        if include_integrity:
            return JSONResponse(content=bundle, headers=integrity_headers)
        media = "text/csv" if chosen_fmt == "csv" else ("application/x-ndjson" if chosen_fmt == "jsonl" else "application/json")
        return Response(content=bundle["content"], media_type=media, headers=integrity_headers)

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
