"""Authenticated RBAC governance, blind distribution, hash-chained audit trail,
rich IAA diagnostics, and sealed export gating for Human Eval V2.

Strictly preserves zero-fabrication rules:
- Never generates synthetic annotations or reviewer identities.
- Enforces role separation between author, annotator A, annotator B, and adjudicator.
- Enforces Kappa >= 0.80, N >= 300 paired scenarios, zero pending adjudications,
  and intact audit chain before allowing a sealed final export.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import secrets
from collections import Counter
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.pilot.privacy_redactor import PrivacyRedactor
from src.utils.constants import CATEGORIES, LANGUAGES, PRIORITIES
from src.utils.hashing import extract_template_skeleton, normalize_text_for_dedup

ROOT = Path(__file__).resolve().parents[1]

SAFETY_RISK_TIERS = [
    "none",
    "tier_1_account_fraud",
    "tier_2_privacy_legal",
    "tier_3_physical_outage",
    "tier_4_adversarial_injection",
    "tier_5_ambiguity_sparsity",
]

ALLOWED_ROLES = {"study_admin", "author", "annotator_a", "annotator_b", "adjudicator"}
ALLOWED_COHORTS = {"natural_distribution", "enriched_challenge"}

DEFAULT_EXPOSED_CORPUS_PATHS = [
    ROOT / "data/train/train.jsonl",
    ROOT / "data/val/val.jsonl",
    ROOT / "data/test/test.jsonl",
    ROOT / "data/v2_clean_template_grouped/train_clean.jsonl",
    ROOT / "data/v2_clean_template_grouped/val_clean.jsonl",
    ROOT / "data/v2_clean_template_grouped/test_clean.jsonl",
    ROOT / "data/v3_diverse/train_v3.jsonl",
    ROOT / "data/v3_diverse/val_v3.jsonl",
    ROOT / "data/v3_diverse/cal_v3.jsonl",
    ROOT / "data/v3_diverse/dev_audit_v3.jsonl",
    ROOT / "data/v4/train.jsonl",
    ROOT / "data/v4/val.jsonl",
    ROOT / "data/v4/cal.jsonl",
    ROOT / "data/v4/test.jsonl",
    ROOT / "data/human_eval/annotation_template.jsonl",
    ROOT / "data/evaluation/high_risk_challenge_set.jsonl",
]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if raw:
                rows.append(json.loads(raw))
    return rows


def _write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _append_jsonl(path: Path, row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _hash_token(token: str, salt_hex: Optional[str] = None) -> Tuple[str, str]:
    salt = bytes.fromhex(salt_hex) if salt_hex else os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", token.encode("utf-8"), salt, 120_000).hex()
    return salt.hex(), digest


def verify_reviewer_token(token: str, record: Dict[str, Any]) -> bool:
    salt_hex = record.get("token_salt")
    expected = record.get("token_hash")
    if not salt_hex or not expected or not token:
        return False
    _, actual = _hash_token(token, salt_hex=salt_hex)
    return hmac.compare_digest(actual, expected)


def _load_exposed_index(exposed_paths: Optional[Sequence[Path]] = None) -> Tuple[set[str], set[str], List[str]]:
    paths = list(exposed_paths) if exposed_paths is not None else list(DEFAULT_EXPOSED_CORPUS_PATHS)
    # Include V5 datasets automatically if present on disk
    v5_dir = ROOT / "data/v5"
    if v5_dir.exists() and exposed_paths is None:
        paths.extend(sorted(v5_dir.rglob("*.jsonl")))
    norms: set[str] = set()
    skels: set[str] = set()
    sample_texts: List[str] = []
    for p in paths:
        if not p.exists():
            continue
        for row in _load_jsonl(p):
            txt = str(row.get("text") or row.get("scenario_text") or "").strip()
            if not txt:
                continue
            n = normalize_text_for_dedup(txt)
            norms.add(n)
            skels.add(extract_template_skeleton(txt))
            sample_texts.append(n)
    return norms, skels, sample_texts


def check_text_novelty(
    text: str,
    existing_rows: Sequence[Dict[str, Any]],
    exposed_paths: Optional[Sequence[Path]] = None,
    near_dup_threshold: float = 0.85,
) -> Dict[str, Any]:
    """Verify scenario text is free of exact/normalized/near-duplicate collisions."""
    norm = normalize_text_for_dedup(text)
    skel = extract_template_skeleton(text)
    exp_norms, exp_skels, exp_texts = _load_exposed_index(exposed_paths)

    if norm in exp_norms:
        return {"ok": False, "reason": "exact_or_normalized_exposed_match"}
    if skel in exp_skels and len(norm.split()) <= 16:
        return {"ok": False, "reason": "template_skeleton_exposed_collision"}

    for row in existing_rows:
        existing_txt = str(row.get("text") or "").strip()
        if not existing_txt:
            continue
        existing_norm = normalize_text_for_dedup(existing_txt)
        if existing_norm == norm:
            return {"ok": False, "reason": f"duplicate_within_intake:{row.get('id')}"}
        if SequenceMatcher(None, norm, existing_norm).ratio() >= near_dup_threshold:
            return {"ok": False, "reason": f"near_duplicate_within_intake:{row.get('id')}"}

    for exp_n in exp_texts:
        if abs(len(exp_n) - len(norm)) > max(30, int(len(norm) * 0.45)):
            continue
        if SequenceMatcher(None, norm, exp_n).ratio() >= near_dup_threshold:
            return {"ok": False, "reason": "near_duplicate_with_exposed_corpus"}

    return {"ok": True, "reason": "unique"}


def compute_cohens_kappa_extended(
    labels_a: Sequence[str],
    labels_b: Sequence[str],
    possible_labels: Optional[Sequence[str]] = None,
    weighting: str = "unweighted",
) -> Dict[str, Any]:
    """Compute unweighted, linear-weighted, or quadratic-weighted Cohen's Kappa + disagreement matrix."""
    n = len(labels_a)
    if n == 0 or n != len(labels_b):
        return {
            "n": n,
            "kappa": None,
            "se": None,
            "ci95_low": None,
            "ci95_high": None,
            "raw_agreement": None,
            "weighting": weighting,
            "disagreement_matrix": {},
        }

    cats = list(possible_labels) if possible_labels else sorted(set(labels_a) | set(labels_b))
    idx = {c: i for i, c in enumerate(cats)}
    k = len(cats)
    mat = [[0] * k for _ in range(k)]
    for a, b in zip(labels_a, labels_b):
        if a in idx and b in idx:
            mat[idx[a]][idx[b]] += 1

    total = sum(sum(r) for r in mat)
    if total == 0:
        return {
            "n": 0,
            "kappa": None,
            "se": None,
            "ci95_low": None,
            "ci95_high": None,
            "raw_agreement": None,
            "weighting": weighting,
            "disagreement_matrix": {},
        }

    row_sums = [sum(mat[i]) for i in range(k)]
    col_sums = [sum(mat[i][j] for i in range(k)) for j in range(k)]
    raw_agree = sum(mat[i][i] for i in range(k)) / total

    w_agree = 0.0
    w_exp = 0.0
    denom_range = max(1, k - 1)
    for i in range(k):
        for j in range(k):
            if weighting == "linear" and k > 1:
                w = 1.0 - abs(i - j) / denom_range
            elif weighting == "quadratic" and k > 1:
                w = 1.0 - ((i - j) / denom_range) ** 2
            else:
                w = 1.0 if i == j else 0.0
            w_agree += w * (mat[i][j] / total)
            w_exp += w * (row_sums[i] / total) * (col_sums[j] / total)

    if w_exp >= 1.0 - 1e-12:
        kappa = 1.0 if abs(w_agree - 1.0) < 1e-9 else 0.0
    else:
        kappa = (w_agree - w_exp) / (1.0 - w_exp)

    # Approximate Fleiss / asymptotic standard error for Cohen's kappa
    se = math.sqrt(max(1e-12, (w_agree * (1.0 - w_agree)) / (total * max(1e-9, (1.0 - w_exp) ** 2))))
    ci95_low = max(-1.0, kappa - 1.96 * se)
    ci95_high = min(1.0, kappa + 1.96 * se)

    disagreement_matrix: Dict[str, Dict[str, int]] = {}
    for i, c_a in enumerate(cats):
        row_d = {cats[j]: mat[i][j] for j in range(k) if mat[i][j] > 0}
        if row_d:
            disagreement_matrix[c_a] = row_d

    return {
        "n": total,
        "kappa": round(float(kappa), 4),
        "se": round(float(se), 4),
        "ci95_low": round(float(ci95_low), 4),
        "ci95_high": round(float(ci95_high), 4),
        "raw_agreement": round(float(raw_agree), 4),
        "weighted_agreement": round(float(w_agree), 4),
        "weighting": weighting,
        "disagreement_matrix": disagreement_matrix,
    }


class HumanEvalPortalStore:
    """File-backed RBAC and immutable audit store for Human Eval V2."""

    def __init__(self, base_dir: Path):
        self.base_dir = Path(base_dir)
        self.reviewers_path = self.base_dir / "reviewers_registry.jsonl"
        self.scenarios_path = self.base_dir / "authored_scenarios.jsonl"
        self.ann_a_path = self.base_dir / "blind_annotations_a.jsonl"
        self.ann_b_path = self.base_dir / "blind_annotations_b.jsonl"
        self.adjudications_path = self.base_dir / "adjudications.jsonl"
        self.audit_log_path = self.base_dir / "audit_chain_v2.jsonl"
        self.sealed_export_path = self.base_dir / "sealed_final_eval_v2.jsonl"
        self.sealed_manifest_path = self.base_dir / "sealed_final_eval_manifest.json"
        self.rubric_version = "2.0.0"

    def _append_audit(self, actor_id: str, action: str, details: Dict[str, Any]) -> Dict[str, Any]:
        existing = _load_jsonl(self.audit_log_path)
        prev_hash = existing[-1]["entry_sha256"] if existing else ("0" * 64)
        payload = {
            "seq": len(existing) + 1,
            "timestamp_utc": _utc_now(),
            "actor_id": actor_id,
            "action": action,
            "rubric_version": self.rubric_version,
            "details": details,
            "prev_entry_sha256": prev_hash,
        }
        entry_hash = hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()
        payload["entry_sha256"] = entry_hash
        _append_jsonl(self.audit_log_path, payload)
        return payload

    def verify_audit_chain(self) -> Dict[str, Any]:
        entries = _load_jsonl(self.audit_log_path)
        prev = "0" * 64
        for idx, rec in enumerate(entries):
            recorded_hash = rec.get("entry_sha256")
            if rec.get("prev_entry_sha256") != prev:
                return {"valid": False, "entries": len(entries), "error": f"Broken prev link at seq={idx + 1}"}
            check_obj = {k: v for k, v in rec.items() if k != "entry_sha256"}
            recomputed = hashlib.sha256(_canonical_json(check_obj).encode("utf-8")).hexdigest()
            if not hmac.compare_digest(str(recorded_hash), recomputed):
                return {"valid": False, "entries": len(entries), "error": f"Hash mismatch at seq={idx + 1}"}
            prev = recomputed
        return {"valid": True, "entries": len(entries), "head_sha256": prev if entries else None}

    def onboard_reviewer(
        self,
        reviewer_id: str,
        role: str,
        languages: Sequence[str],
        consent_acknowledged: bool,
        consent_version: str = "v2.0.0",
        organization_tag: str = "external_independent",
        actor_id: str = "study_admin",
    ) -> Dict[str, Any]:
        if role not in ALLOWED_ROLES:
            raise ValueError(f"Unsupported role '{role}'. Allowed: {sorted(ALLOWED_ROLES)}")
        if not consent_acknowledged:
            raise ValueError("Signed consent acknowledgement is mandatory before onboarding.")
        from evaluation.inter_annotator_agreement import validate_annotator_provenance

        ok, msg = validate_annotator_provenance(reviewer_id)
        if not ok:
            raise ValueError(msg)
        existing = _load_jsonl(self.reviewers_path)
        if any(r["reviewer_id"] == reviewer_id for r in existing):
            raise ValueError(f"Reviewer '{reviewer_id}' already registered.")

        raw_token = f"nexus_he2_{secrets.token_urlsafe(24)}"
        salt_hex, token_hash = _hash_token(raw_token)
        rec = {
            "reviewer_id": reviewer_id,
            "role": role,
            "languages": list(languages),
            "consent_acknowledged": True,
            "consent_version": consent_version,
            "organization_tag": organization_tag,
            "active": True,
            "created_at_utc": _utc_now(),
            "token_salt": salt_hex,
            "token_hash": token_hash,
        }
        _append_jsonl(self.reviewers_path, rec)
        self._append_audit(
            actor_id,
            "reviewer_onboarded",
            {"reviewer_id": reviewer_id, "role": role, "consent_version": consent_version},
        )
        return {
            "reviewer_id": reviewer_id,
            "role": role,
            "consent_version": consent_version,
            "api_token": raw_token,  # Shown once on onboarding
        }

    def authenticate(self, token: str, allowed_roles: Optional[Sequence[str]] = None) -> Dict[str, Any]:
        for rec in _load_jsonl(self.reviewers_path):
            if not rec.get("active", True):
                continue
            if verify_reviewer_token(token, rec):
                if allowed_roles and rec["role"] not in allowed_roles:
                    raise PermissionError(f"Role '{rec['role']}' lacks access (requires {list(allowed_roles)}).")
                return rec
        raise PermissionError("Invalid or inactive Human Eval V2 reviewer token.")

    def submit_authored_scenario(
        self,
        *,
        author_id: str,
        text: str,
        language: str,
        cohort: str = "natural_distribution",
        partition: str = "sealed_final_eval",
        challenge_stratum: str = "standard",
        source_channel: str = "independent_human_authoring",
        scenario_id: Optional[str] = None,
        exposed_paths: Optional[Sequence[Path]] = None,
    ) -> Dict[str, Any]:
        clean_text = text.strip()
        if len(clean_text) < 12:
            raise ValueError("Scenario text must be at least 12 characters.")
        if language not in LANGUAGES and language != "mixed_language":
            raise ValueError(f"Invalid language '{language}'.")
        if cohort not in ALLOWED_COHORTS:
            raise ValueError(f"Invalid cohort '{cohort}'. Allowed: {sorted(ALLOWED_COHORTS)}")

        _, pii_hits = PrivacyRedactor.redact_sensitive_data(clean_text)
        active_pii = {k: v for k, v in pii_hits.items() if v > 0}
        if active_pii:
            raise ValueError(f"PII/secret check failed; redact sensitive fields before intake: {active_pii}")

        existing = _load_jsonl(self.scenarios_path)
        novelty = check_text_novelty(clean_text, existing, exposed_paths=exposed_paths)
        if not novelty["ok"]:
            raise ValueError(f"Duplicate/leakage check failed: {novelty['reason']}")

        sid = scenario_id or f"hev2_{len(existing) + 1:04d}"
        if any(r["id"] == sid for r in existing):
            raise ValueError(f"Scenario id '{sid}' already exists.")

        # Model predictions, confidence scores, or ground-truth hints are never accepted or stored here.
        record = {
            "id": sid,
            "text": clean_text,
            "language": language,
            "cohort": cohort,
            "partition": partition,
            "challenge_stratum": challenge_stratum,
            "source_channel": source_channel,
            "author_id": author_id,
            "rubric_version": self.rubric_version,
            "status": "READY_FOR_BLIND_ANNOTATION",
            "authored_at_utc": _utc_now(),
        }
        _append_jsonl(self.scenarios_path, record)
        self._append_audit(
            author_id,
            "scenario_authored",
            {"scenario_id": sid, "cohort": cohort, "language": language, "partition": partition},
        )
        return record

    def get_blind_packet_for_reviewer(self, reviewer_id: str, role: str, limit: int = 100) -> List[Dict[str, Any]]:
        """Return randomized blind scenarios strictly stripped of ground truth, model predictions, or peer labels."""
        if role not in {"annotator_a", "annotator_b"}:
            raise PermissionError("Only annotator_a or annotator_b may pull blind annotation packets.")
        scenarios = _load_jsonl(self.scenarios_path)
        own_path = self.ann_a_path if role == "annotator_a" else self.ann_b_path
        already_done = {r["id"] for r in _load_jsonl(own_path)}
        peer_path = self.ann_b_path if role == "annotator_a" else self.ann_a_path
        peer_done_by_same_user = {
            r["id"] for r in _load_jsonl(peer_path) if r.get("annotator_id") == reviewer_id
        }

        eligible: List[Tuple[str, Dict[str, Any]]] = []
        for s in scenarios:
            sid = s["id"]
            if sid in already_done or sid in peer_done_by_same_user:
                continue
            if s.get("author_id") == reviewer_id:
                continue  # Strict conflict-of-interest separation
            order_key = hmac.new(
                reviewer_id.encode("utf-8"), sid.encode("utf-8"), hashlib.sha256
            ).hexdigest()
            eligible.append(
                (
                    order_key,
                    {
                        "id": sid,
                        "text": s["text"],
                        "language_hint": s.get("language"),
                        "rubric_version": s.get("rubric_version", self.rubric_version),
                    },
                )
            )
        eligible.sort(key=lambda pair: pair[0])
        packet = [item for _, item in eligible[:limit]]
        self._append_audit(
            reviewer_id,
            "blind_packet_issued",
            {"role": role, "count": len(packet)},
        )
        return packet

    def submit_blind_annotation(
        self,
        *,
        reviewer_id: str,
        role: str,
        scenario_id: str,
        category: str,
        priority: str,
        language: str,
        safety_risk_tier: str,
        escalation_required: bool,
        annotator_confidence: int = 4,
        notes: str = "",
    ) -> Dict[str, Any]:
        if role not in {"annotator_a", "annotator_b"}:
            raise PermissionError("Only annotator_a or annotator_b may submit blind annotations.")
        if category not in CATEGORIES:
            raise ValueError(f"Invalid category '{category}'.")
        if priority not in PRIORITIES:
            raise ValueError(f"Invalid priority '{priority}'.")
        if language not in LANGUAGES and language != "mixed_language":
            raise ValueError(f"Invalid language '{language}'.")
        if safety_risk_tier not in SAFETY_RISK_TIERS:
            raise ValueError(f"Invalid safety_risk_tier '{safety_risk_tier}'.")
        if not (1 <= int(annotator_confidence) <= 5):
            raise ValueError("annotator_confidence must be an integer between 1 and 5.")

        scenarios = {r["id"]: r for r in _load_jsonl(self.scenarios_path)}
        if scenario_id not in scenarios:
            raise ValueError(f"Unknown scenario_id '{scenario_id}'.")
        if scenarios[scenario_id].get("author_id") == reviewer_id:
            raise PermissionError("Scenario author cannot blindly annotate their own authored scenario.")

        target_path = self.ann_a_path if role == "annotator_a" else self.ann_b_path
        peer_path = self.ann_b_path if role == "annotator_a" else self.ann_a_path
        existing_own = _load_jsonl(target_path)
        if any(r["id"] == scenario_id for r in existing_own):
            raise ValueError(f"Duplicate submission blocked for {scenario_id} under {role}.")
        if any(r["id"] == scenario_id and r.get("annotator_id") == reviewer_id for r in _load_jsonl(peer_path)):
            raise PermissionError("Same reviewer cannot provide both Annotator A and Annotator B labels.")

        rec = {
            "id": scenario_id,
            "role_slot": role,
            "annotator_id": reviewer_id,
            "category": category,
            "priority": priority,
            "language": language,
            "safety_risk_tier": safety_risk_tier,
            "escalation_required": bool(escalation_required),
            "annotator_confidence": int(annotator_confidence),
            "notes": notes[:500],
            "rubric_version": self.rubric_version,
            "annotated_at_utc": _utc_now(),
        }
        _append_jsonl(target_path, rec)
        self._append_audit(
            reviewer_id,
            "blind_annotation_submitted",
            {"scenario_id": scenario_id, "role": role},
        )
        return rec

    def get_adjudication_queue(self, adjudicator_id: str) -> List[Dict[str, Any]]:
        scenarios = {r["id"]: r for r in _load_jsonl(self.scenarios_path)}
        ann_a = {r["id"]: r for r in _load_jsonl(self.ann_a_path)}
        ann_b = {r["id"]: r for r in _load_jsonl(self.ann_b_path)}
        resolved = {r["id"] for r in _load_jsonl(self.adjudications_path)}

        queue: List[Dict[str, Any]] = []
        for sid in sorted(set(ann_a) & set(ann_b)):
            if sid in resolved or sid not in scenarios:
                continue
            sc = scenarios[sid]
            a, b = ann_a[sid], ann_b[sid]
            if adjudicator_id in {sc.get("author_id"), a.get("annotator_id"), b.get("annotator_id")}:
                continue
            disagreements = []
            for fld in ("category", "priority", "language", "safety_risk_tier", "escalation_required"):
                if a.get(fld) != b.get(fld):
                    disagreements.append(fld)
            if disagreements:
                queue.append(
                    {
                        "id": sid,
                        "text": sc["text"],
                        "cohort": sc.get("cohort", "natural_distribution"),
                        "disagreement_fields": disagreements,
                        "annotator_1_blind": {
                            "category": a["category"],
                            "priority": a["priority"],
                            "language": a["language"],
                            "safety_risk_tier": a["safety_risk_tier"],
                            "escalation_required": a["escalation_required"],
                        },
                        "annotator_2_blind": {
                            "category": b["category"],
                            "priority": b["priority"],
                            "language": b["language"],
                            "safety_risk_tier": b["safety_risk_tier"],
                            "escalation_required": b["escalation_required"],
                        },
                    }
                )
        return queue

    def submit_adjudication(
        self,
        *,
        adjudicator_id: str,
        scenario_id: str,
        final_category: str,
        final_priority: str,
        final_language: str,
        final_safety_risk_tier: str,
        final_escalation_required: bool,
        rationale: str,
    ) -> Dict[str, Any]:
        if final_category not in CATEGORIES:
            raise ValueError(f"Invalid final_category '{final_category}'.")
        if final_priority not in PRIORITIES:
            raise ValueError(f"Invalid final_priority '{final_priority}'.")
        if final_language not in LANGUAGES and final_language != "mixed_language":
            raise ValueError(f"Invalid final_language '{final_language}'.")
        if final_safety_risk_tier not in SAFETY_RISK_TIERS:
            raise ValueError(f"Invalid final_safety_risk_tier '{final_safety_risk_tier}'.")
        if len(rationale.strip()) < 10:
            raise ValueError("Adjudication rationale (>=10 chars) is required.")

        scenarios = {r["id"]: r for r in _load_jsonl(self.scenarios_path)}
        ann_a = {r["id"]: r for r in _load_jsonl(self.ann_a_path)}
        ann_b = {r["id"]: r for r in _load_jsonl(self.ann_b_path)}
        if scenario_id not in scenarios or scenario_id not in ann_a or scenario_id not in ann_b:
            raise ValueError(f"Scenario '{scenario_id}' does not yet have paired A+B blind annotations.")
        if adjudicator_id in {
            scenarios[scenario_id].get("author_id"),
            ann_a[scenario_id].get("annotator_id"),
            ann_b[scenario_id].get("annotator_id"),
        }:
            raise PermissionError("Third-party adjudicator must be distinct from author and both annotators.")
        if any(r["id"] == scenario_id for r in _load_jsonl(self.adjudications_path)):
            raise ValueError(f"Scenario '{scenario_id}' already adjudicated.")

        rec = {
            "id": scenario_id,
            "adjudicator_id": adjudicator_id,
            "category": final_category,
            "priority": final_priority,
            "language": final_language,
            "safety_risk_tier": final_safety_risk_tier,
            "escalation_required": bool(final_escalation_required),
            "rationale": rationale.strip(),
            "rubric_version": self.rubric_version,
            "adjudicated_at_utc": _utc_now(),
        }
        _append_jsonl(self.adjudications_path, rec)
        self._append_audit(
            adjudicator_id,
            "scenario_adjudicated",
            {"scenario_id": scenario_id},
        )
        return rec

    def _compute_cohort_metrics(
        self,
        ids: Sequence[str],
        ann_a: Dict[str, Dict[str, Any]],
        ann_b: Dict[str, Dict[str, Any]],
        adjudications: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        paired = [sid for sid in ids if sid in ann_a and sid in ann_b]
        n = len(paired)
        if n == 0:
            return {
                "paired_count": 0,
                "category_kappa": None,
                "priority_linear_kappa": None,
                "priority_quadratic_kappa": None,
                "language_kappa": None,
                "safety_risk_kappa": None,
                "escalation_kappa": None,
                "adjudication_rate": None,
                "pending_adjudications": 0,
            }

        cat_a = [ann_a[sid]["category"] for sid in paired]
        cat_b = [ann_b[sid]["category"] for sid in paired]
        prio_a = [ann_a[sid]["priority"] for sid in paired]
        prio_b = [ann_b[sid]["priority"] for sid in paired]
        lang_a = [ann_a[sid]["language"] for sid in paired]
        lang_b = [ann_b[sid]["language"] for sid in paired]
        safe_a = [ann_a[sid]["safety_risk_tier"] for sid in paired]
        safe_b = [ann_b[sid]["safety_risk_tier"] for sid in paired]
        esc_a = [str(bool(ann_a[sid]["escalation_required"])) for sid in paired]
        esc_b = [str(bool(ann_b[sid]["escalation_required"])) for sid in paired]

        disagreed = 0
        pending_adj = 0
        for sid in paired:
            a, b = ann_a[sid], ann_b[sid]
            if any(a.get(k) != b.get(k) for k in ("category", "priority", "language", "safety_risk_tier", "escalation_required")):
                disagreed += 1
                if sid not in adjudications:
                    pending_adj += 1

        return {
            "paired_count": n,
            "category_kappa": compute_cohens_kappa_extended(cat_a, cat_b, CATEGORIES, "unweighted"),
            "priority_linear_kappa": compute_cohens_kappa_extended(prio_a, prio_b, PRIORITIES, "linear"),
            "priority_quadratic_kappa": compute_cohens_kappa_extended(prio_a, prio_b, PRIORITIES, "quadratic"),
            "language_kappa": compute_cohens_kappa_extended(lang_a, lang_b, list(LANGUAGES) + ["mixed_language"], "unweighted"),
            "safety_risk_kappa": compute_cohens_kappa_extended(safe_a, safe_b, SAFETY_RISK_TIERS, "unweighted"),
            "escalation_kappa": compute_cohens_kappa_extended(esc_a, esc_b, ["False", "True"], "unweighted"),
            "adjudication_rate": round(disagreed / n, 4),
            "disagreed_pairs": disagreed,
            "pending_adjudications": pending_adj,
        }

    def evaluate_status(self, min_scenarios: int = 300, min_kappa: float = 0.80) -> Dict[str, Any]:
        scenarios = _load_jsonl(self.scenarios_path)
        ann_a = {r["id"]: r for r in _load_jsonl(self.ann_a_path)}
        ann_b = {r["id"]: r for r in _load_jsonl(self.ann_b_path)}
        adjudications = {r["id"]: r for r in _load_jsonl(self.adjudications_path)}
        reviewers = _load_jsonl(self.reviewers_path)
        audit_status = self.verify_audit_chain()

        all_ids = [r["id"] for r in scenarios if r.get("partition", "sealed_final_eval") == "sealed_final_eval"]
        nat_ids = [r["id"] for r in scenarios if r.get("cohort", "natural_distribution") == "natural_distribution"]
        chl_ids = [r["id"] for r in scenarios if r.get("cohort") == "enriched_challenge"]

        overall = self._compute_cohort_metrics(all_ids, ann_a, ann_b, adjudications)
        natural = self._compute_cohort_metrics(nat_ids, ann_a, ann_b, adjudications)
        challenge = self._compute_cohort_metrics(chl_ids, ann_a, ann_b, adjudications)

        # Category, language, and priority counts among completed final labels
        final_rows = []
        for r in scenarios:
            sid = r["id"]
            if sid in ann_a and sid in ann_b:
                a, b = ann_a[sid], ann_b[sid]
                if sid in adjudications:
                    src = adjudications[sid]
                elif all(a.get(k) == b.get(k) for k in ("category", "priority", "language", "safety_risk_tier", "escalation_required")):
                    src = a
                else:
                    continue
                final_rows.append(src)

        lang_counts = dict(Counter(r["language"] for r in final_rows))
        per_language_iaa = {
            lg: self._compute_cohort_metrics(
                [r["id"] for r in scenarios if r.get("language") == lg and r.get("partition", "sealed_final_eval") == "sealed_final_eval"],
                ann_a,
                ann_b,
                adjudications,
            )
            for lg in ("english", "hindi", "hinglish", "mixed_language")
        }

        cat_k = (overall.get("category_kappa") or {}).get("kappa")
        prio_k = (overall.get("priority_linear_kappa") or {}).get("kappa")
        paired_n = overall["paired_count"]

        gate_checks = {
            "min_scenarios_met": len(all_ids) >= min_scenarios,
            "min_paired_annotations_met": paired_n >= min_scenarios,
            "zero_pending_adjudications": overall["pending_adjudications"] == 0,
            "category_kappa_ge_080": (cat_k is not None and cat_k >= min_kappa),
            "priority_kappa_ge_080": (prio_k is not None and prio_k >= min_kappa),
            "language_min_100_en_hi_hg": (
                True
                if min_scenarios < 300
                else all(lang_counts.get(lg, 0) >= 100 for lg in ("english", "hindi", "hinglish"))
            ),
            "audit_chain_valid": audit_status["valid"],
            "distinct_authors_and_annotators": len({r["reviewer_id"] for r in reviewers}) >= 2 or paired_n == 0,
        }
        ready_to_seal = all(gate_checks.values()) and paired_n >= min_scenarios

        return {
            "status": "READY_TO_SEAL" if ready_to_seal else "PENDING",
            "rubric_version": self.rubric_version,
            "authored_scenarios": len(scenarios),
            "sealed_partition_scenarios": len(all_ids),
            "paired_annotations": paired_n,
            "adjudicated_or_agreed_final_count": len(final_rows),
            "onboarded_reviewers": len(reviewers),
            "gate_checks": gate_checks,
            "overall_iaa": overall,
            "per_language_iaa": per_language_iaa,
            "cohorts": {
                "natural_distribution": natural,
                "enriched_challenge": challenge,
            },
            "coverage": {
                "categories_represented": len({r["category"] for r in final_rows}),
                "priorities_represented": len({r["priority"] for r in final_rows}),
                "languages_represented": len({r["language"] for r in final_rows}),
                "category_counts": dict(Counter(r["category"] for r in final_rows)),
                "priority_counts": dict(Counter(r["priority"] for r in final_rows)),
                "language_counts": lang_counts,
            },
            "audit_chain": audit_status,
        }

    def export_sealed(
        self,
        actor_id: str = "study_admin",
        min_scenarios: int = 300,
        min_kappa: float = 0.80,
    ) -> Dict[str, Any]:
        status = self.evaluate_status(min_scenarios=min_scenarios, min_kappa=min_kappa)
        if status["status"] != "READY_TO_SEAL":
            raise RuntimeError(
                "Cannot seal Human Eval V2 export until all gates pass: "
                + json.dumps(status["gate_checks"])
            )

        scenarios = _load_jsonl(self.scenarios_path)
        ann_a = {r["id"]: r for r in _load_jsonl(self.ann_a_path)}
        adjudications = {r["id"]: r for r in _load_jsonl(self.adjudications_path)}

        sealed_rows: List[Dict[str, Any]] = []
        for s in scenarios:
            sid = s["id"]
            if s.get("partition", "sealed_final_eval") != "sealed_final_eval":
                continue
            a = ann_a[sid]
            was_adj = sid in adjudications
            src = adjudications[sid] if was_adj else a
            sealed_rows.append(
                {
                    "id": sid,
                    "text": s["text"],
                    "category": src["category"],
                    "priority": src["priority"],
                    "language": src["language"],
                    "safety_risk_tier": src["safety_risk_tier"],
                    "escalation_required": bool(src["escalation_required"]),
                    "cohort": s.get("cohort", "natural_distribution"),
                    "challenge_stratum": s.get("challenge_stratum", "standard"),
                    "adjudicated": was_adj,
                    "rubric_version": self.rubric_version,
                }
            )

        _write_jsonl(self.sealed_export_path, sealed_rows)
        file_sha = hashlib.sha256(self.sealed_export_path.read_bytes()).hexdigest()
        audit_evt = self._append_audit(
            actor_id,
            "sealed_export_generated",
            {"count": len(sealed_rows), "sha256": file_sha},
        )
        manifest = {
            "status": "SEALED",
            "sealed_at_utc": _utc_now(),
            "record_count": len(sealed_rows),
            "sha256": file_sha,
            "audit_head_sha256": audit_evt["entry_sha256"],
            "iaa_summary": status["overall_iaa"],
            "cohorts": status["cohorts"],
            "coverage": status["coverage"],
        }
        self.sealed_manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest
