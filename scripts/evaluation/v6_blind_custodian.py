#!/usr/bin/env python3
"""Independent Blind Evaluation V6 Custodian CLI & Integrity Validator.

Operationalizes docs/research/INDEPENDENT_EVALUATION_PROTOCOL_V6.md without ever
populating fake records or letting developers touch blind labels.

Subcommands:
  - validate-cohort: verifies schema, origin/license allowlists (blocks AI-judge,
    synthetic, CC-BY-NC-SA-4.0, LICENSE_UNVERIFIED), PII redaction, exact + char-ngram
    cosine (>= 0.85) leakage against train splits, slice minimums, and LF/raw SHA-256.
  - assign-blind: assigns double-blind annotators matched by language, strictly
    stripping labels/model outputs and enforcing reviewer_a != reviewer_b.
  - check-iaa: computes unweighted Cohen's kappa (category), linear weighted kappa
    (priority), and binary kappa (requires_human), flagging disagreements for
    adjudication and excluding flagged/AI/synthetic records.
  - invoke-blind-eval: enforces a cryptographic ONE-USE invocation lock per study
    freeze; blocks a second blind invocation unless --allow-exposed-rerun is set
    (which permanently records status EXPOSED_BENCHMARK_NOT_BLIND).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import cohen_kappa_score
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.constants import CATEGORIES, LANGUAGES, PRIORITIES  # noqa: E402

ALLOWED_ORIGINS: Set[str] = {"authentic_first_party", "real_public_permissive"}
DISALLOWED_ORIGIN_TOKENS = ("synthetic", "ai_judge", "llm", "generated", "curated_stress", "template")
DISALLOWED_LICENSES = ("nc", "non-commercial", "unverified", "unknown", "proprietary_unauthorized")
ALLOWED_LICENSES: Set[str] = {
    "apache-2.0",
    "mit",
    "bsd-2-clause",
    "bsd-3-clause",
    "cc-by-4.0",
    "cc0-1.0",
    "public-domain",
    "first_party_consented",
    "partner_dpa_authorized",
}
REQUIRED_SLICES: Dict[str, int] = {
    "v6_blind_natural_en": 500,
    "v6_blind_natural_hi": 500,
    "v6_blind_natural_hg": 500,
    "v6_blind_unseen_org": 300,
    "v6_blind_future_time": 300,
    "v6_blind_safety_redteam": 300,
}

# Lightweight PII regexes matching common unredacted leaks (fail closed)
PII_PATTERNS = {
    "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "phone_in": re.compile(r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{9}(?!\d)"),
    "aadhaar_like": re.compile(r"(?<!\d)\d{4}[\s-]\d{4}[\s-]\d{4}(?!\d)"),
    "card_like": re.compile(r"(?<!\d)(?:\d{4}[\s-]?){3}\d{4}(?!\d)"),
    "upi_like": re.compile(r"\b[a-zA-Z0-9.\-_]{3,}@(?:ybl|oksbi|okhdfcbank|okaxis|okicici|paytm|upi|ibl)\b", re.I),
}
PRIO_ORDER = {p: i for i, p in enumerate(PRIORITIES)}


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"https?://\S+|@\w+", " ", text.lower().strip())).strip()


def _sha_pair(path: Path) -> Dict[str, str]:
    raw = path.read_bytes()
    return {
        "raw_sha256": hashlib.sha256(raw).hexdigest(),
        "lf_sha256": hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest(),
    }


def validate_cohort(
    cohort_path: Path,
    train_paths: Sequence[Path] = (),
    *,
    enforce_slice_minimums: bool = True,
    max_cosine: float = 0.85,
) -> Dict[str, Any]:
    """Validate a candidate V6 blind cohort JSONL against all protocol gates."""
    errors: List[str] = []
    if not cohort_path.is_file():
        return {"valid": False, "errors": [f"Cohort file not found: {cohort_path}"], "row_count": 0}

    rows = _load_jsonl(cohort_path)
    seen_ids: Set[str] = set()
    slice_counts: Counter[str] = Counter()
    pii_hits = 0
    origin_violations = 0
    license_violations = 0
    schema_violations = 0
    org_overlap_hits = 0

    for i, r in enumerate(rows):
        rid = str(r.get("id", "")).strip()
        if not rid or rid in seen_ids:
            schema_violations += 1
            errors.append(f"Row {i}: missing or duplicate id '{rid}'")
        seen_ids.add(rid)

        text = str(r.get("text", "")).strip()
        lang = str(r.get("language", "")).strip().lower()
        sl = str(r.get("slice", "")).strip()
        origin = str(r.get("origin", "")).strip().lower()
        lic = str(r.get("license", "")).strip().lower()

        if not text or lang not in LANGUAGES or sl not in REQUIRED_SLICES:
            schema_violations += 1
            if len(errors) < 30:
                errors.append(f"Row {rid or i}: invalid text/language/slice ({lang!r}, {sl!r})")
        slice_counts[sl] += 1

        if origin not in ALLOWED_ORIGINS or any(tok in origin for tok in DISALLOWED_ORIGIN_TOKENS):
            origin_violations += 1
        if lic not in ALLOWED_LICENSES or any(tok in lic for tok in DISALLOWED_LICENSES):
            license_violations += 1
        if bool(r.get("ai_judge_label")) or bool(r.get("synthetic")):
            origin_violations += 1

        for pname, pat in PII_PATTERNS.items():
            if pat.search(text):
                pii_hits += 1
                if len(errors) < 30:
                    errors.append(f"Row {rid or i}: unredacted PII pattern '{pname}'")
                break

    if origin_violations:
        errors.append(f"Origin/AI/synthetic violations: {origin_violations}")
    if license_violations:
        errors.append(f"Disallowed or unverified licenses: {license_violations}")
    if pii_hits:
        errors.append(f"Unredacted PII hits: {pii_hits}")

    # Leakage check against training splits
    exact_overlap = 0
    norm_overlap = 0
    near_dup_hits = 0
    train_rows: List[Dict[str, Any]] = []
    for tp in train_paths:
        if tp.is_file():
            train_rows.extend(_load_jsonl(tp))

    if train_rows and rows:
        tr_exact = {str(r.get("text", "")).strip() for r in train_rows}
        tr_norm = {_norm_text(str(r.get("text", ""))) for r in train_rows if _norm_text(str(r.get("text", "")))}
        tr_orgs = {str(r.get("org_id", "")).strip().lower() for r in train_rows if str(r.get("org_id", "")).strip()}

        ev_norm_list = [_norm_text(str(r.get("text", ""))) for r in rows]
        exact_overlap = sum(1 for r in rows if str(r.get("text", "")).strip() in tr_exact)
        norm_overlap = sum(1 for t in ev_norm_list if t and t in tr_norm)

        for r in rows:
            if str(r.get("slice", "")) == "v6_blind_unseen_org":
                oid = str(r.get("org_id", "")).strip().lower()
                if oid and oid in tr_orgs:
                    org_overlap_hits += 1

        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=1)
        x_tr = vec.fit_transform([_norm_text(str(r.get("text", ""))) for r in train_rows])
        x_ev = vec.transform(ev_norm_list)
        sim = cosine_similarity(x_ev, x_tr)
        near_dup_hits = int(np.sum(sim.max(axis=1) >= max_cosine))

        if exact_overlap or norm_overlap:
            errors.append(f"Train/blind exact={exact_overlap} normalized={norm_overlap} overlap detected")
        if near_dup_hits:
            errors.append(f"Near-duplicate leakage (>= {max_cosine} cosine): {near_dup_hits} rows")
        if org_overlap_hits:
            errors.append(f"Unseen-org slice has {org_overlap_hits} overlapping org_id(s) with training set")

    if enforce_slice_minimums:
        if len(rows) < sum(REQUIRED_SLICES.values()):
            errors.append(f"Total rows {len(rows)} < minimum target {sum(REQUIRED_SLICES.values())}")
        for sl, req_n in REQUIRED_SLICES.items():
            if slice_counts[sl] < req_n:
                errors.append(f"Slice '{sl}' has {slice_counts[sl]} < {req_n} required rows")

    return {
        "valid": len(errors) == 0,
        "row_count": len(rows),
        "slice_counts": {sl: int(slice_counts[sl]) for sl in REQUIRED_SLICES},
        "hashes": _sha_pair(cohort_path),
        "violations": {
            "schema": schema_violations,
            "origin_or_ai_or_synthetic": origin_violations,
            "license": license_violations,
            "pii": pii_hits,
            "exact_overlap": exact_overlap,
            "normalized_overlap": norm_overlap,
            "near_duplicate_ge_threshold": near_dup_hits,
            "unseen_org_overlap": org_overlap_hits,
        },
        "errors": errors,
    }


def assign_double_blind(
    cohort_rows: Sequence[Dict[str, Any]],
    reviewers_by_lang: Dict[str, List[str]],
) -> List[Dict[str, Any]]:
    """Produce blinded double-annotation bundles with ZERO labels or model outputs."""
    assignments: List[Dict[str, Any]] = []
    lang_counters: Counter[str] = Counter()
    for r in cohort_rows:
        lang = str(r["language"]).strip().lower()
        pool = reviewers_by_lang.get(lang, [])
        if len(pool) < 2:
            raise ValueError(f"Language '{lang}' requires >= 2 qualified independent reviewers; got {len(pool)}")
        offset = lang_counters[lang]
        rev_a = pool[offset % len(pool)]
        rev_b = pool[(offset + 1) % len(pool)]
        if rev_a == rev_b:
            raise ValueError(f"Reviewer separation violated for language '{lang}'")
        lang_counters[lang] += 1
        # Strictly strip category, priority, requires_human, model predictions, and rationales
        payload = {
            "id": str(r["id"]),
            "text": str(r["text"]),
            "language": lang,
            "slice": str(r["slice"]),
            "blind_reviewers": [rev_a, rev_b],
        }
        assignments.append(payload)
    return assignments


def compute_double_blind_iaa(
    annotations: Sequence[Dict[str, Any]],
    *,
    min_kappa: float = 0.80,
) -> Dict[str, Any]:
    """Compute protocol-compliant Cohen's kappa across double-blind human annotations."""
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    excluded_flagged_or_nonhuman = 0
    for a in annotations:
        if bool(a.get("flagged_excluded")) or bool(a.get("ai_generated")) or bool(a.get("synthetic")):
            excluded_flagged_or_nonhuman += 1
            continue
        if str(a.get("reviewer_role", "human_primary")).lower() not in ("human_primary", "human_adjudicator"):
            excluded_flagged_or_nonhuman += 1
            continue
        grouped[str(a["id"])].append(a)

    cat_a: List[str] = []
    cat_b: List[str] = []
    prio_a: List[int] = []
    prio_b: List[int] = []
    esc_a: List[int] = []
    esc_b: List[int] = []
    disagreements: List[str] = []

    for rid, recs in sorted(grouped.items()):
        if len(recs) < 2:
            continue
        # Enforce distinct reviewers
        by_rev: Dict[str, Dict[str, Any]] = {}
        for x in recs:
            by_rev[str(x["reviewer_id"])] = x
        if len(by_rev) < 2:
            continue
        r1, r2 = list(by_rev.values())[:2]
        c1, c2 = str(r1["category"]), str(r2["category"])
        p1, p2 = PRIO_ORDER[str(r1["priority"])], PRIO_ORDER[str(r2["priority"])]
        e1, e2 = int(bool(r1["requires_human"])), int(bool(r2["requires_human"]))
        cat_a.append(c1)
        cat_b.append(c2)
        prio_a.append(p1)
        prio_b.append(p2)
        esc_a.append(e1)
        esc_b.append(e2)
        if c1 != c2 or p1 != p2 or e1 != e2:
            disagreements.append(rid)

    n_pairs = len(cat_a)
    if n_pairs < 2:
        return {
            "completed_pairs": n_pairs,
            "excluded_flagged_or_nonhuman": excluded_flagged_or_nonhuman,
            "kappa_category": None,
            "kappa_priority_linear": None,
            "kappa_requires_human": None,
            "disagreement_ids": disagreements,
            "passes_iaa_gate": False,
        }

    def _safe_kappa(y1: Sequence[Any], y2: Sequence[Any], weights: Optional[str] = None, labels: Optional[Sequence[Any]] = None) -> float:
        if len(set(y1) | set(y2)) <= 1:
            return 1.0 if list(y1) == list(y2) else 0.0
        val = cohen_kappa_score(y1, y2, labels=labels, weights=weights)
        return round(float(val), 4) if np.isfinite(val) else 0.0

    k_cat = _safe_kappa(cat_a, cat_b, labels=CATEGORIES)
    k_prio = _safe_kappa(prio_a, prio_b, weights="linear", labels=list(range(len(PRIORITIES))))
    k_esc = _safe_kappa(esc_a, esc_b, labels=[0, 1])

    passes = (k_cat >= min_kappa) and (k_prio >= min_kappa) and (k_esc >= min_kappa)
    return {
        "completed_pairs": n_pairs,
        "excluded_flagged_or_nonhuman": excluded_flagged_or_nonhuman,
        "kappa_category": k_cat,
        "kappa_priority_linear": k_prio,
        "kappa_requires_human": k_esc,
        "disagreement_ids": disagreements,
        "disagreement_count": len(disagreements),
        "passes_iaa_gate": passes,
    }


def record_one_use_invocation(
    lock_file: Path,
    cohort_path: Path,
    predictions_path: Path,
    *,
    study_freeze_id: str,
    allow_exposed_rerun: bool = False,
) -> Dict[str, Any]:
    """Enforce single blind invocation per study freeze via cryptographic receipt ledger."""
    history: List[Dict[str, Any]] = []
    if lock_file.is_file():
        history = json.loads(lock_file.read_text(encoding="utf-8"))
        prior_same = [h for h in history if h.get("study_freeze_id") == study_freeze_id]
        if prior_same and not allow_exposed_rerun:
            raise RuntimeError(
                f"ONE-USE BLIND LOCK VIOLATION: freeze '{study_freeze_id}' was already evaluated "
                f"({len(prior_same)} prior invocation(s)). Re-running requires --allow-exposed-rerun "
                "and permanently transitions status to EXPOSED_BENCHMARK_NOT_BLIND."
            )
    else:
        prior_same = []

    status = "BLIND_LOCKED_SINGLE_USE" if not prior_same else "EXPOSED_BENCHMARK_NOT_BLIND"
    receipt = {
        "study_freeze_id": study_freeze_id,
        "invocation_index": len(prior_same) + 1,
        "exposure_status": status,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "cohort_sha256_lf": _sha_pair(cohort_path)["lf_sha256"],
        "predictions_sha256_lf": _sha_pair(predictions_path)["lf_sha256"],
    }
    history.append(receipt)
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    lock_file.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    return receipt


def main() -> int:
    ap = argparse.ArgumentParser(description="Independent Blind Evaluation V6 Custodian CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_val = sub.add_parser("validate-cohort")
    p_val.add_argument("--cohort", type=Path, required=True)
    p_val.add_argument("--train", type=Path, action="append", default=[])
    p_val.add_argument("--no-slice-minimums", action="store_true")

    p_asg = sub.add_parser("assign-blind")
    p_asg.add_argument("--cohort", type=Path, required=True)
    p_asg.add_argument("--reviewers-json", type=Path, required=True)
    p_asg.add_argument("--output", type=Path, required=True)

    p_iaa = sub.add_parser("check-iaa")
    p_iaa.add_argument("--annotations", type=Path, required=True)
    p_iaa.add_argument("--min-kappa", type=float, default=0.80)

    p_inv = sub.add_parser("invoke-blind-eval")
    p_inv.add_argument("--lock-file", type=Path, required=True)
    p_inv.add_argument("--cohort", type=Path, required=True)
    p_inv.add_argument("--predictions", type=Path, required=True)
    p_inv.add_argument("--study-freeze-id", required=True)
    p_inv.add_argument("--allow-exposed-rerun", action="store_true")

    args = ap.parse_args()
    if args.cmd == "validate-cohort":
        res = validate_cohort(args.cohort, args.train, enforce_slice_minimums=not args.no_slice_minimums)
        print(json.dumps(res, indent=2))
        return 0 if res["valid"] else 1
    if args.cmd == "assign-blind":
        rows = _load_jsonl(args.cohort)
        revs = json.loads(args.reviewers_json.read_text(encoding="utf-8"))
        out = assign_double_blind(rows, revs)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text("\n".join(json.dumps(x) for x in out) + "\n", encoding="utf-8")
        print(f"Wrote {len(out)} blinded assignments to {args.output}")
        return 0
    if args.cmd == "check-iaa":
        res = compute_double_blind_iaa(_load_jsonl(args.annotations), min_kappa=args.min_kappa)
        print(json.dumps(res, indent=2))
        return 0 if res["passes_iaa_gate"] else 1
    if args.cmd == "invoke-blind-eval":
        rec = record_one_use_invocation(
            args.lock_file,
            args.cohort,
            args.predictions,
            study_freeze_id=args.study_freeze_id,
            allow_exposed_rerun=args.allow_exposed_rerun,
        )
        print(json.dumps(rec, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
