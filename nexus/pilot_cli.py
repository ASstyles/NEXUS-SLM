"""Real-world pilot CLI tooling: ingestion, PII anonymization, shadow-mode execution,
human-assisted triage override logging, and operational evaluation.

Strictly honors privacy & non-fabrication rules:
- Redacts core + Indian financial/identity PII (email, phone, card, CVV, Aadhaar, PAN,
  UPI VPA, OTP, Bearer/API tokens, URLs) and irreversibly pseudonymizes ticket_id via HMAC-SHA256.
- Runs read-only shadow inference using existing production components (`ShadowPipeline`,
  `ProductionBaselineModels`, or `NexusRuleEngine`).
- Never fabricates production tickets or external pilot participants.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import hmac
import json
import os
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from sklearn.metrics import accuracy_score, f1_score

from src.inference.rules import detect_language, get_fallback_prediction
from src.pilot.evaluation_protocol import PilotEvaluationProtocol, compute_wilson_ci
from src.pilot.privacy_redactor import PrivacyRedactor
from src.pilot.shadow_pipeline import ShadowPipeline
from src.utils.constants import CATEGORIES, PRIORITIES

PRIORITY_TO_INDEX = {p: i for i, p in enumerate(PRIORITIES)}

ROOT = Path(__file__).resolve().parents[1]


def pseudonymize_ticket_id(raw_id: str, salt: Optional[str] = None) -> str:
    """Create a deterministic pseudonymous identifier from a raw partner ticket ID."""
    env = (os.getenv("NEXUS_ENV") or os.getenv("ENVIRONMENT") or "").strip().lower()
    resolved_salt = salt or os.environ.get("NEXUS_PSEUDONYM_SALT")
    if env == "production" and (not resolved_salt or resolved_salt == "nexus_local_dev_salt_do_not_reuse"):
        raise ValueError("NEXUS_PSEUDONYM_SALT must be explicitly configured in production.")
    secret = (resolved_salt or "nexus_local_dev_salt_do_not_reuse").encode("utf-8")
    digest = hmac.new(secret, str(raw_id).encode("utf-8"), hashlib.sha256).hexdigest()[:16]
    return f"anon_{digest}"


def redact_pilot_text(text: str) -> Tuple[str, Dict[str, int]]:
    """Apply unified PrivacyRedactor covering core and Indian financial/identity PII."""
    return PrivacyRedactor.redact_sensitive_data(text)


def _load_records(input_path: Path) -> List[Dict[str, Any]]:
    if input_path.suffix.lower() == ".csv":
        with open(input_path, encoding="utf-8", errors="replace") as f:
            return list(csv.DictReader(f))
    rows: List[Dict[str, Any]] = []
    with open(input_path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def ingest_and_anonymize(
    input_path: Path,
    out_path: Path,
    salt: Optional[str] = None,
) -> Dict[str, Any]:
    """Ingest raw CSV/JSONL partner tickets, scrub PII, and emit anonymized JSONL."""
    raw_rows = _load_records(input_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    redaction_totals: Counter[str] = Counter()
    written = 0
    skipped = 0
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        for idx, row in enumerate(raw_rows):
            text = str(row.get("text") or row.get("message") or row.get("body") or "").strip()
            if len(text) < 5:
                skipped += 1
                continue
            raw_tid = str(row.get("ticket_id") or row.get("id") or f"row_{idx + 1}")
            anon_tid = pseudonymize_ticket_id(raw_tid, salt=salt)
            clean_text, r_counts = redact_pilot_text(text)
            for k, v in r_counts.items():
                redaction_totals[k] += int(v)

            rec: Dict[str, Any] = {
                "ticket_id": anon_tid,
                "redacted_text": clean_text,
                "timestamp_utc": row.get("timestamp_utc") or row.get("created_at") or datetime.now(timezone.utc).isoformat(),
                "source_queue": row.get("source_queue") or row.get("org_queue") or "partner_default",
                "pii_redaction_counts": r_counts,
            }
            for optional_gt in ("true_category", "true_priority", "true_requires_human", "language"):
                if row.get(optional_gt) is not None and str(row.get(optional_gt)).strip() != "":
                    rec[optional_gt] = row[optional_gt]
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            written += 1

    return {
        "input_records": len(raw_rows),
        "anonymized_written": written,
        "skipped_empty": skipped,
        "redaction_totals": dict(redaction_totals),
        "out_path": str(out_path),
    }


@dataclass
class _RulePredAdapter:
    category: str
    priority: str
    language: str
    confidence: float
    latency_ms: float


def _build_predictor(model_mode: str):
    if model_mode == "heuristic_v3":

        def _predict_rule(text: str) -> _RulePredAdapter:
            import time

            t0 = time.perf_counter()
            r = get_fallback_prediction(text)
            dt = (time.perf_counter() - t0) * 1000.0
            conf = r.get("category_confidence")
            if conf is None:
                conf = r.get("confidence")
            return _RulePredAdapter(
                category=str(r["category"]),
                priority=str(r["priority"]),
                language=str(r.get("language", "english")),
                confidence=float(conf if conf is not None else 0.70),
                latency_ms=round(dt, 3),
            )

        return _predict_rule

    if model_mode == "svm":
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.pipeline import FeatureUnion, Pipeline
        from sklearn.svm import LinearSVC

        train_rows = _load_records(ROOT / "data/v4/train.jsonl")
        texts = [r["text"] for r in train_rows]
        cats = [r["category"] for r in train_rows]
        prios = [r["priority"] for r in train_rows]

        def _make_pipe() -> Pipeline:
            return Pipeline(
                [
                    (
                        "feats",
                        FeatureUnion(
                            [
                                ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
                                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)),
                            ]
                        ),
                    ),
                    ("clf", CalibratedClassifierCV(LinearSVC(class_weight="balanced", random_state=42), cv=3)),
                ]
            )

        cat_pipe = _make_pipe().fit(texts, cats)
        prio_pipe = _make_pipe().fit(texts, prios)

        def _predict_svm(text: str) -> _RulePredAdapter:
            import time

            t0 = time.perf_counter()
            cat = cat_pipe.predict([text])[0]
            cat_probs = cat_pipe.predict_proba([text])[0]
            prio = prio_pipe.predict([text])[0]
            dt = (time.perf_counter() - t0) * 1000.0
            return _RulePredAdapter(
                category=str(cat),
                priority=str(prio),
                language=detect_language(text),
                confidence=float(max(cat_probs)),
                latency_ms=round(dt, 3),
            )

        return _predict_svm

    raise ValueError(f"Unsupported shadow model_mode '{model_mode}'. Use 'heuristic_v3' or 'svm'.")


async def _run_shadow_async(
    input_path: Path,
    shadow_log_path: Path,
    audit_log_path: Path,
    model_mode: str = "heuristic_v3",
) -> Dict[str, Any]:
    rows = _load_records(input_path)
    predictor = _build_predictor(model_mode)
    pipeline = ShadowPipeline(
        predictor_fn=predictor,
        audit_log_path=str(audit_log_path),
        predictions_log_path=str(shadow_log_path),
    )
    processed = 0
    escalated = 0
    for row in rows:
        txt = str(row.get("redacted_text") or row.get("text") or "").strip()
        if not txt:
            continue
        res = await pipeline.process_item({"ticket_id": row["ticket_id"], "redacted_text": txt})
        processed += 1
        if res.get("requires_human"):
            escalated += 1
    return {
        "model_mode": model_mode,
        "processed_tickets": processed,
        "escalated_count": escalated,
        "escalation_rate": round(escalated / max(1, processed), 4),
        "shadow_log_path": str(shadow_log_path),
        "audit_log_path": str(audit_log_path),
    }


def record_triage_override(
    overrides_path: Path,
    *,
    ticket_id: str,
    final_category: str,
    final_priority: str,
    final_escalation: bool,
    reviewer_id: str = "pilot_agent",
    override_reason: str = "",
) -> Dict[str, Any]:
    if final_category not in CATEGORIES:
        raise ValueError(f"Invalid category '{final_category}'.")
    if final_priority not in PRIORITIES:
        raise ValueError(f"Invalid priority '{final_priority}'.")
    rec = {
        "ticket_id": ticket_id,
        "human_category": final_category,
        "human_priority": final_priority,
        "human_requires_human": bool(final_escalation),
        "reviewer_id": reviewer_id,
        "override_reason": override_reason.strip(),
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    overrides_path.parent.mkdir(parents=True, exist_ok=True)
    with open(overrides_path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def _compute_binary_ece(correct_flags: List[int], confs: List[float], n_bins: int = 10) -> float:
    if not confs:
        return 0.0
    ece = 0.0
    n = len(confs)
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        idx = [i for i, c in enumerate(confs) if (lo <= c <= hi if b == n_bins - 1 else lo <= c < hi)]
        if idx:
            acc = sum(correct_flags[i] for i in idx) / len(idx)
            conf = sum(confs[i] for i in idx) / len(idx)
            ece += (len(idx) / n) * abs(acc - conf)
    return ece


def evaluate_pilot_run(
    shadow_log_path: Path,
    overrides_path: Path,
    out_report_path: Optional[Path] = None,
) -> Dict[str, Any]:
    preds = {r["ticket_id"]: r for r in _load_records(shadow_log_path)}
    gt_rows = _load_records(overrides_path)
    matched = [r for r in gt_rows if r["ticket_id"] in preds]
    if not matched:
        return {"status": "PENDING_GROUND_TRUTH", "matched_tickets": 0}

    proto = PilotEvaluationProtocol(
        blinded_labels_path=str(overrides_path),
        frozen_labels_path=str(overrides_path.with_suffix(".frozen.jsonl")),
    )
    concordance = proto.evaluate_shadow_concordance(matched, preds)

    y_cat_true = [r["human_category"] for r in matched]
    y_cat_pred = [preds[r["ticket_id"]].get("predicted_category") or preds[r["ticket_id"]].get("category") for r in matched]
    y_prio_true = [r["human_priority"] for r in matched]
    y_prio_pred = [preds[r["ticket_id"]].get("predicted_priority") or preds[r["ticket_id"]].get("priority", "medium") for r in matched]
    confs = [float(preds[r["ticket_id"]].get("confidence", 0.5)) for r in matched]
    latencies = sorted(float(preds[r["ticket_id"]].get("latency_ms", 0.0)) for r in matched)

    correct_flags = [int(t == p) for t, p in zip(y_cat_true, y_cat_pred)]
    ece_val = _compute_binary_ece(correct_flags, confs, n_bins=10)
    brier = sum((c - ok) ** 2 for c, ok in zip(confs, correct_flags)) / len(matched)
    mae_prio = sum(
        abs(PRIORITY_TO_INDEX.get(t, 1) - PRIORITY_TO_INDEX.get(p, 1))
        for t, p in zip(y_prio_true, y_prio_pred)
    ) / len(matched)

    p95_idx = min(len(latencies) - 1, int(0.95 * (len(latencies) - 1)))
    cat_acc = float(accuracy_score(y_cat_true, y_cat_pred))
    cat_f1 = float(f1_score(y_cat_true, y_cat_pred, average="macro", zero_division=0))
    prio_f1 = float(f1_score(y_prio_true, y_prio_pred, average="macro", zero_division=0))
    ci_low, ci_high = compute_wilson_ci(sum(correct_flags), len(matched))

    esc_overrides = sum(
        1 for r in matched if bool(preds[r["ticket_id"]].get("requires_human")) != bool(r.get("human_requires_human"))
    )
    sev1_escapes = concordance["escalation_safety_concordance"]["sev1_safety_escapes_count"]
    go_decision = cat_f1 >= 0.80 and sev1_escapes == 0 and len(matched) >= 100

    report = {
        "status": "EVALUATED",
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "matched_tickets": len(matched),
        "classification": {
            "category_accuracy": round(cat_acc, 4),
            "category_accuracy_wilson_95ci": [round(ci_low, 4), round(ci_high, 4)],
            "category_macro_f1": round(cat_f1, 4),
            "priority_macro_f1": round(prio_f1, 4),
            "priority_ordinal_mae": round(mae_prio, 4),
        },
        "calibration_and_latency": {
            "ece": round(float(ece_val), 4),
            "brier_score": round(float(brier), 4),
            "p95_latency_ms": round(latencies[p95_idx], 3),
        },
        "operations_and_safety": {
            "escalation_override_rate": round(esc_overrides / len(matched), 4),
            "sev1_safety_escapes_count": sev1_escapes,
            "concordance": concordance,
        },
        "deployment_recommendation": "GO_ASSISTED" if go_decision else "HOLD_OR_MORE_DATA_NEEDED",
    }
    if out_report_path:
        out_report_path.parent.mkdir(parents=True, exist_ok=True)
        out_report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="NEXUS-SLM Real-World Pilot Operations CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ing = sub.add_parser("ingest-anonymize", help="Ingest partner tickets & scrub PII cleanly")
    p_ing.add_argument("--input", type=Path, required=True)
    p_ing.add_argument("--out", type=Path, required=True)

    p_sh = sub.add_parser("shadow-run", help="Run read-only shadow inference on anonymized tickets")
    p_sh.add_argument("--input", type=Path, required=True)
    p_sh.add_argument("--out", type=Path, required=True)
    p_sh.add_argument("--audit-log", type=Path, default=None)
    p_sh.add_argument("--model-mode", default="heuristic_v3", choices=["heuristic_v3", "svm"])

    p_ov = sub.add_parser("log-override", help="Record human agent final disposition / override")
    p_ov.add_argument("--overrides", type=Path, required=True)
    p_ov.add_argument("--ticket-id", required=True)
    p_ov.add_argument("--category", required=True, choices=CATEGORIES)
    p_ov.add_argument("--priority", required=True, choices=PRIORITIES)
    p_ov.add_argument("--escalation", required=True, choices=["true", "false"])
    p_ov.add_argument("--reviewer-id", default="pilot_agent")
    p_ov.add_argument("--reason", default="")

    p_ev = sub.add_parser("evaluate-pilot", help="Evaluate shadow predictions against blinded human ground truth")
    p_ev.add_argument("--shadow-log", type=Path, required=True)
    p_ev.add_argument("--overrides", type=Path, required=True)
    p_ev.add_argument("--out-report", type=Path, default=None)

    args = parser.parse_args()
    if args.command == "ingest-anonymize":
        print(json.dumps(ingest_and_anonymize(args.input, args.out), indent=2))
    elif args.command == "shadow-run":
        audit_p = args.audit_log or args.out.with_suffix(".audit.jsonl")
        res = asyncio.run(_run_shadow_async(args.input, args.out, audit_p, args.model_mode))
        print(json.dumps(res, indent=2))
    elif args.command == "log-override":
        res = record_triage_override(
            args.overrides,
            ticket_id=args.ticket_id,
            final_category=args.category,
            final_priority=args.priority,
            final_escalation=(args.escalation == "true"),
            reviewer_id=args.reviewer_id,
            override_reason=args.reason,
        )
        print(json.dumps(res, indent=2))
    elif args.command == "evaluate-pilot":
        res = evaluate_pilot_run(args.shadow_log, args.overrides, args.out_report)
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
