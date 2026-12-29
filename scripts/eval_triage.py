"""Evaluate NEXUS-SLM triage using the exact /predict decision path.

Supports JSONL (`data/v5/...`) and CSV (`labels/dev.csv`, `labels/test.csv`) inputs.
Reports escalation rate, needs-human recall/precision, and category macro-F1 by language.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sklearn.metrics import f1_score  # noqa: E402

from src.inference.policy import HumanEscalationPolicy  # noqa: E402
from src.inference.rules import detect_language, get_fallback_prediction  # noqa: E402
from src.utils.constants import CATEGORIES, LANGUAGES, PRIORITIES  # noqa: E402


def _parse_bool(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    s = str(value).strip().lower()
    if s in ("true", "1", "yes", "y"):
        return True
    if s in ("false", "0", "no", "n"):
        return False
    return None


def _load_rows(path: Path) -> List[Dict[str, Any]]:
    suffix = path.suffix.lower()
    rows: List[Dict[str, Any]] = []
    if suffix == ".jsonl":
        with path.open(encoding="utf-8") as f:
            for idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                nh = _parse_bool(obj.get("needs_human", obj.get("requires_human")))
                rows.append(
                    {
                        "id": str(obj.get("id", f"row_{idx}")),
                        "text": str(obj.get("text", "")),
                        "category": str(obj.get("category", "")).strip(),
                        "language": str(obj.get("language", "")).strip().lower(),
                        "needs_human": nh,
                    }
                )
    elif suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for idx, obj in enumerate(reader):
                nh_raw = obj.get("needs_human")
                if nh_raw is None:
                    nh_raw = obj.get("requires_human")
                rows.append(
                    {
                        "id": str(obj.get("id", f"row_{idx}")),
                        "text": str(obj.get("text", "")),
                        "category": str(obj.get("category", "")).strip(),
                        "language": str(obj.get("language", "")).strip().lower(),
                        "needs_human": _parse_bool(nh_raw),
                    }
                )
    else:
        raise ValueError(f"Unsupported file type: {path} (expected .jsonl or .csv)")
    return rows


def predict_like_api(text: str, engine: Optional[Any] = None) -> Dict[str, Any]:
    """Run the same triage + Layer C escalation logic as POST /predict."""
    if engine is not None:
        inf_mode = str(getattr(engine, "inference_mode", "neural"))
        if inf_mode not in ("classical_baseline", "neural"):
            inf_mode = "neural"
        pred = engine.predict(text)
        cat_str = getattr(pred, "category", "general_query")
        prio_str = getattr(pred, "priority", "medium")
        lang_str = getattr(pred, "language", "english")
        raw_conf = getattr(pred, "confidence", None)
        is_parse_err = (not getattr(pred, "is_valid", True)) or (
            raw_conf == 0.0 and getattr(pred, "requires_human", None) is True
        )
        model_req_human = getattr(pred, "requires_human", None)
    else:
        inf_mode = "heuristic_fallback"
        fb = get_fallback_prediction(text)
        cat_str = fb["category"]
        prio_str = fb["priority"]
        lang_str = fb["language"]
        raw_conf = fb["confidence"]
        is_parse_err = False
        model_req_human = fb.get("requires_human")

    if cat_str not in CATEGORIES:
        cat_str = "general_query"
        is_parse_err = True
    if prio_str not in PRIORITIES:
        prio_str = "medium"
        is_parse_err = True
    if lang_str not in LANGUAGES:
        lang_str = "english"
        is_parse_err = True

    conf_ok = (
        isinstance(raw_conf, (int, float))
        and not isinstance(raw_conf, bool)
        and math.isfinite(float(raw_conf))
        and 0.0 <= float(raw_conf) <= 1.0
    )
    if not conf_ok and raw_conf is not None:
        raw_conf = None

    layered = HumanEscalationPolicy.evaluate_layered_escalation(
        text=text,
        category=cat_str,
        priority=prio_str,
        language=lang_str,
        raw_confidence=None if is_parse_err else raw_conf,
        is_parse_error=is_parse_err,
        inference_mode=inf_mode,
        model_requires_human=model_req_human,
    )
    return {
        "category": str(layered["category"]),
        "priority": str(layered["priority"]),
        "language": lang_str,
        "requires_human": bool(layered["requires_human"]),
        "escalation_reason": str(layered["escalation_reason"]),
        "deterministic_escalation": bool(layered["deterministic_escalation"]),
        "deterministic_reason": str(layered["deterministic_reason"]),
        "semantic_risk_flag": bool(layered["semantic_risk_flag"]),
        "semantic_risk_reason": layered.get("semantic_risk_reason"),
        "confidence": raw_conf,
    }


def _compute_metrics(records: List[Tuple[Dict[str, Any], Dict[str, Any]]]) -> Dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"n": 0}
    pred_esc = [p["requires_human"] for _, p in records]
    esc_rate = sum(pred_esc) / n

    nh_pairs = [(r["needs_human"], p["requires_human"]) for r, p in records if r["needs_human"] is not None]
    tp = sum(1 for y, yhat in nh_pairs if y and yhat)
    fp = sum(1 for y, yhat in nh_pairs if (not y) and yhat)
    fn = sum(1 for y, yhat in nh_pairs if y and (not yhat))
    pos = tp + fn
    recall = (tp / pos) if pos > 0 else None
    precision = (tp / (tp + fp)) if (tp + fp) > 0 else None

    cat_pairs = [(r["category"], p["category"]) for r, p in records if r["category"]]
    if cat_pairs:
        y_cat = [y for y, _ in cat_pairs]
        p_cat = [yhat for _, yhat in cat_pairs]
        labels = sorted(set(y_cat))
        macro_f1 = float(f1_score(y_cat, p_cat, labels=labels, average="macro", zero_division=0))
    else:
        macro_f1 = None

    return {
        "n": n,
        "esc_n": sum(pred_esc),
        "esc_rate": esc_rate,
        "nh_pos": pos,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "nh_recall": recall,
        "nh_precision": precision,
        "cat_macro_f1": macro_f1,
    }


def _fmt_pct(val: Optional[float]) -> str:
    return "n/a" if val is None else f"{val * 100:5.1f}%"


def _fmt_f1(val: Optional[float]) -> str:
    return "n/a" if val is None else f"{val:.4f}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate NEXUS-SLM triage on a labelled JSONL or CSV file.")
    parser.add_argument("input", type=Path, help="Labelled .jsonl or .csv file.")
    parser.add_argument(
        "--classical-dir",
        type=Path,
        default=None,
        help="Optional classical baseline artifact dir to load instead of default heuristic fallback.",
    )
    parser.add_argument(
        "--dump-jsonl",
        type=Path,
        default=None,
        help="Optional path to write per-ticket predictions as JSONL.",
    )
    args = parser.parse_args()

    engine: Optional[Any] = None
    if args.classical_dir is not None:
        from src.inference.classical import ClassicalBaselineInferenceEngine

        engine = ClassicalBaselineInferenceEngine.from_artifact_dir(args.classical_dir)

    rows = _load_rows(args.input)
    records: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    by_lang: Dict[str, List[Tuple[Dict[str, Any], Dict[str, Any]]]] = defaultdict(list)

    for row in rows:
        pred = predict_like_api(row["text"], engine=engine)
        lang_key = row["language"] or detect_language(row["text"])
        records.append((row, pred))
        by_lang[lang_key].append((row, pred))

    if args.dump_jsonl is not None:
        args.dump_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.dump_jsonl.open("w", encoding="utf-8", newline="\n") as f:
            for row, pred in records:
                f.write(
                    json.dumps(
                        {
                            "id": row["id"],
                            "language": row["language"] or pred["language"],
                            "gold_category": row["category"],
                            "gold_needs_human": row["needs_human"],
                            **pred,
                            "text": row["text"],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    mode = "heuristic_fallback" if engine is None else f"classical:{args.classical_dir}"
    print(f"File: {args.input}  |  Mode: {mode}  |  Rows: {len(rows)}")
    print(f"{'language':<12} {'n':>5} {'esc%':>7} {'pos':>5} {'tp':>4} {'fp':>4} {'fn':>4} {'nh_rec':>7} {'nh_prec':>8} {'cat_F1':>8}")
    print("-" * 78)

    for lang in sorted(by_lang):
        m = _compute_metrics(by_lang[lang])
        print(
            f"{lang:<12} {m['n']:>5} {_fmt_pct(m['esc_rate']):>7} {m['nh_pos']:>5} "
            f"{m['tp']:>4} {m['fp']:>4} {m['fn']:>4} {_fmt_pct(m['nh_recall']):>7} "
            f"{_fmt_pct(m['nh_precision']):>8} {_fmt_f1(m['cat_macro_f1']):>8}"
        )

    m_all = _compute_metrics(records)
    print("-" * 78)
    print(
        f"{'OVERALL':<12} {m_all['n']:>5} {_fmt_pct(m_all['esc_rate']):>7} {m_all['nh_pos']:>5} "
        f"{m_all['tp']:>4} {m_all['fp']:>4} {m_all['fn']:>4} {_fmt_pct(m_all['nh_recall']):>7} "
        f"{_fmt_pct(m_all['nh_precision']):>8} {_fmt_f1(m_all['cat_macro_f1']):>8}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
