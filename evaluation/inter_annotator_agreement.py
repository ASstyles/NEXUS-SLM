"""Inter-annotator agreement (IAA) metrics and 300-sample human evaluation auditor.

Supports:
- Cohen's kappa (unweighted nominal + linear/quadratic ordinal weighted via
  nexus.human_eval_portal.compute_cohens_kappa_extended)
- Fleiss' kappa (>= 2 independent raters per item)
- Krippendorff's alpha (nominal and ordinal distance metrics with missing data tolerance)
- 300-sample anonymized CSV benchmark template generation from V5 held-out splits
- Strict anti-fabrication & five-milestone lifecycle status reporting
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from nexus.human_eval_portal import compute_cohens_kappa_extended
from src.pilot.privacy_redactor import PrivacyRedactor
from src.utils.constants import CATEGORIES, LANGUAGES, PRIORITIES

SENTIMENTS: Tuple[str, ...] = ("positive", "neutral", "negative", "frustrated")
VALID_EVAL_LANGUAGES: Tuple[str, ...] = tuple(list(LANGUAGES) + ["mixed_language"])
PRIORITY_ORDER: Dict[str, int] = {p: i for i, p in enumerate(PRIORITIES)}
SENTIMENT_ORDER: Dict[str, int] = {s: i for i, s in enumerate(SENTIMENTS)}
DISALLOWED_SYNTHETIC_ANNOTATOR_TOKENS = (
    "qwen",
    "smollm",
    "gpt",
    "llm",
    "synthetic",
    "heuristic",
    "model_",
    "claude",
    "gemini",
    "glm",
    "ai_judge",
)

CSV_COLUMNS: List[str] = [
    "sample_id",
    "split",
    "cohort",
    "anonymized_ticket",
    "ground_truth_category",
    "ground_truth_priority",
    "ground_truth_language",
    "ground_truth_sentiment",
    "ground_truth_requires_human",
    "nexus_slm_pred_category",
    "nexus_slm_pred_priority",
    "nexus_slm_pred_language",
    "nexus_slm_pred_requires_human",
    "nexus_slm_confidence",
    "human_annotation_category",
    "human_annotation_priority",
    "human_annotation_language",
    "human_annotation_sentiment",
    "human_annotation_requires_human",
    "annotator_a_id",
    "annotator_a_category",
    "annotator_a_priority",
    "annotator_a_language",
    "annotator_a_sentiment",
    "annotator_a_requires_human",
    "annotator_a_timestamp",
    "annotator_b_id",
    "annotator_b_category",
    "annotator_b_priority",
    "annotator_b_language",
    "annotator_b_sentiment",
    "annotator_b_requires_human",
    "annotator_b_timestamp",
    "annotator_id",
    "annotation_timestamp",
    "adjudication_status",
    "adjudication_notes",
]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def validate_annotator_provenance(annotator_id: Optional[str]) -> Tuple[bool, str]:
    """Validate pseudonymous human annotator ID and reject model/synthetic tokens."""
    raw = (annotator_id or "").strip()
    if not raw:
        return False, "missing annotator_id"
    low = raw.lower()
    for bad in DISALLOWED_SYNTHETIC_ANNOTATOR_TOKENS:
        if bad in low:
            return False, f"prohibited synthetic/model token '{bad}' in annotator_id '{raw}'"
    if not re.match(r"^[A-Za-z0-9_.-]{3,64}$", raw):
        return False, f"invalid pseudonymous annotator_id format '{raw}'"
    return True, "ok"


def parse_bool_str(val: Any) -> Optional[bool]:
    if isinstance(val, bool):
        return val
    s = str(val or "").strip().lower()
    if s in {"true", "1", "yes"}:
        return True
    if s in {"false", "0", "no"}:
        return False
    return None


def compute_fleiss_kappa(
    ratings_per_item: Sequence[Sequence[Any]],
    possible_labels: Sequence[Any],
) -> Dict[str, Any]:
    """Compute Fleiss' kappa for N items rated by k annotators per item.

    Items must have equal rating count >= 2 (items with uneven counts are excluded).
    """
    label_list = list(possible_labels)
    k_labels = len(label_list)
    if k_labels == 0 or not ratings_per_item:
        return {"kappa": None, "observed_agreement": None, "expected_agreement": None, "n_items": 0, "n_raters": 0}

    label_to_idx = {lbl: i for i, lbl in enumerate(label_list)}
    valid_rows: List[List[int]] = []
    target_n: Optional[int] = None

    for item_ratings in ratings_per_item:
        cleaned = [r for r in item_ratings if r is not None and str(r).strip() != ""]
        if len(cleaned) < 2:
            continue
        if target_n is None:
            target_n = len(cleaned)
        if len(cleaned) != target_n:
            continue
        counts = [0] * k_labels
        skip = False
        for r in cleaned:
            if r not in label_to_idx:
                skip = True
                break
            counts[label_to_idx[r]] += 1
        if not skip:
            valid_rows.append(counts)

    n_items = len(valid_rows)
    if n_items == 0 or not target_n or target_n < 2:
        return {"kappa": None, "observed_agreement": None, "expected_agreement": None, "n_items": 0, "n_raters": 0}

    n = target_n
    total_ratings = n_items * n
    col_sums = [sum(row[j] for row in valid_rows) for j in range(k_labels)]
    p_j = [cs / total_ratings for cs in col_sums]
    p_e = sum(p * p for p in p_j)

    p_i_list = [
        (sum(c * c for c in row) - n) / float(n * (n - 1))
        for row in valid_rows
    ]
    p_bar = sum(p_i_list) / float(n_items)
    if p_e >= 1.0:
        kappa = 1.0 if p_bar >= 1.0 else 0.0
    else:
        kappa = (p_bar - p_e) / (1.0 - p_e)

    return {
        "kappa": round(float(kappa), 4),
        "observed_agreement": round(float(p_bar), 4),
        "expected_agreement": round(float(p_e), 4),
        "n_items": n_items,
        "n_raters": n,
    }


def compute_krippendorffs_alpha(
    rater_matrix: Sequence[Sequence[Any]],
    *,
    level: str = "nominal",
    ordered_labels: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    """Compute Krippendorff's alpha reliability across raters (rows=items, cols=raters).

    Supports missing ratings (`None` or empty string) and `nominal` / `ordinal` levels.
    """
    units: List[List[Any]] = []
    for row in rater_matrix:
        vals = [v for v in row if v is not None and str(v).strip() != ""]
        if len(vals) >= 2:
            units.append(vals)

    if not units:
        return {"alpha": None, "observed_disagreement": None, "expected_disagreement": None, "n_items": 0, "level": level}

    order_map = {lbl: idx for idx, lbl in enumerate(ordered_labels or [])}

    def _dist_sq(a: Any, b: Any) -> float:
        if a == b:
            return 0.0
        if level == "ordinal" and order_map and a in order_map and b in order_map:
            denom = max(1, len(order_map) - 1)
            return float((order_map[a] - order_map[b]) ** 2) / float(denom * denom)
        return 1.0

    # Observed disagreement Do and total pairable value multiset
    do_num = 0.0
    n_total_values = 0
    all_values: List[Any] = []
    for vals in units:
        m_u = len(vals)
        n_total_values += m_u
        all_values.extend(vals)
        pair_sum = 0.0
        for i in range(m_u):
            for j in range(i + 1, m_u):
                pair_sum += 2.0 * _dist_sq(vals[i], vals[j])
        do_num += pair_sum / float(m_u - 1)

    if n_total_values < 2:
        return {"alpha": None, "observed_disagreement": None, "expected_disagreement": None, "n_items": len(units), "level": level}

    d_o = do_num / float(n_total_values)

    val_counts = Counter(all_values)
    unique_vals = list(val_counts.keys())
    de_num = 0.0
    for i, v1 in enumerate(unique_vals):
        c1 = val_counts[v1]
        for v2 in unique_vals[i + 1 :]:
            c2 = val_counts[v2]
            de_num += 2.0 * float(c1 * c2) * _dist_sq(v1, v2)
    d_e = de_num / float(n_total_values * (n_total_values - 1))

    if d_e == 0.0:
        alpha = 1.0 if d_o == 0.0 else 0.0
    else:
        alpha = 1.0 - (d_o / d_e)

    return {
        "alpha": round(float(alpha), 4),
        "observed_disagreement": round(float(d_o), 4),
        "expected_disagreement": round(float(d_e), 4),
        "n_items": len(units),
        "level": level,
    }


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _load_seed42_model_predictions(
    multiseed_path: Path = Path("experiments/artifacts/research_v5/multiseed_runs.json"),
    model_key: str = "hing_roberta_cls",
) -> Dict[str, Dict[str, Any]]:
    """Load real seed=42 model predictions indexed by sample ID from V5 runs."""
    if not multiseed_path.exists():
        return {}
    data = json.loads(multiseed_path.read_text(encoding="utf-8"))
    runs = (data.get("models") or {}).get(model_key) or []
    seed42 = next((r for r in runs if int(r.get("seed", -1)) == 42), None)
    if not seed42:
        return {}
    pred_map: Dict[str, Dict[str, Any]] = {}
    for split_payload in (seed42.get("splits") or {}).values():
        for p in split_payload.get("predictions") or []:
            sid = p.get("id")
            if sid:
                pred_map[str(sid)] = p
    return pred_map


def _load_frozen_models_predictions(
    frozen_path: Optional[Path] = None,
    multiseed_path: Path = Path("experiments/artifacts/research_v5/multiseed_runs.json"),
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Load offline seed=42 predictions for primary and secondary finalists strictly for post-adjudication evaluation."""
    if frozen_path is not None and frozen_path.exists():
        payload = json.loads(frozen_path.read_text(encoding="utf-8"))
        models_block = payload.get("models") or {}
        out: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for mkey, mdata in models_block.items():
            preds = mdata.get("predictions_by_sample_id") or {}
            if isinstance(preds, dict) and preds:
                out[str(mkey)] = preds
        if out:
            return out

    finalists = (
        "hing_roberta_cls",
        "muril_cls",
        "dual_stream_gated_muril",
        "dual_stream_concat_muril",
    )
    fallback: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for mkey in finalists:
        mpreds = _load_seed42_model_predictions(multiseed_path=multiseed_path, model_key=mkey)
        if mpreds:
            fallback[mkey] = mpreds
    return fallback


def build_300_template_rows(
    repo_root: Path = Path("."),
    seed: int = 42,
    target_per_language: int = 100,
) -> List[Dict[str, Any]]:
    """Construct 300 stratified anonymized candidate rows (100 EN, 100 HI, 100 HG) from held-out V5 splits."""
    rng = random.Random(int(seed))
    redactor = PrivacyRedactor()
    split_sources = [
        ("natural_test", repo_root / "data/v5/natural/test.jsonl"),
        ("natural_unseen_org", repo_root / "data/v5/natural/test_unseen_org.jsonl"),
        ("natural_future_time", repo_root / "data/v5/natural/test_future_time.jsonl"),
        ("multilingual_test", repo_root / "data/v5/multilingual/test.jsonl"),
        ("challenge_v5", repo_root / "data/v5/challenge/enriched_safety_challenge_v5.jsonl"),
    ]
    pred_map = _load_seed42_model_predictions(
        repo_root / "experiments/artifacts/research_v5/multiseed_runs.json"
    )

    by_lang: Dict[str, List[Tuple[str, Dict[str, Any]]]] = {
        "english": [],
        "hindi": [],
        "hinglish": [],
    }
    seen_ids = set()
    for split_name, path in split_sources:
        for rec in _load_jsonl(path):
            rid = str(rec.get("id") or "")
            lang = str(rec.get("language") or "").strip().lower()
            if not rid or rid in seen_ids or lang not in by_lang:
                continue
            seen_ids.add(rid)
            by_lang[lang].append((split_name, rec))

    selected: List[Tuple[str, Dict[str, Any]]] = []
    for lang in ("english", "hindi", "hinglish"):
        pool = list(by_lang[lang])
        rng.shuffle(pool)
        # Prefer diverse categories first before filling remaining slots
        chosen_lang: List[Tuple[str, Dict[str, Any]]] = []
        used: Set[Any] = set()
        cat_buckets: Dict[str, List[Tuple[str, Dict[str, Any]]]] = {}
        for item in pool:
            c = str(item[1].get("category") or "general_query")
            cat_buckets.setdefault(c, []).append(item)
        while len(chosen_lang) < target_per_language and len(used) < len(pool):
            progressed = False
            for cat_key in sorted(cat_buckets.keys()):
                while cat_buckets[cat_key]:
                    cand = cat_buckets[cat_key].pop(0)
                    cid = cand[1]["id"]
                    if cid not in used:
                        used.add(cid)
                        chosen_lang.append(cand)
                        progressed = True
                        break
                if len(chosen_lang) >= target_per_language:
                    break
            if not progressed:
                break
        selected.extend(chosen_lang[:target_per_language])

    rows: List[Dict[str, Any]] = []
    for split_name, rec in selected:
        sid = str(rec["id"])
        clean_text, _ = redactor.redact_sensitive_data(str(rec["text"]))
        mpred = pred_map.get(sid) or {}
        rows.append(
            {
                "sample_id": sid,
                "split": split_name,
                "cohort": str(rec["language"]).lower(),
                "anonymized_ticket": clean_text,
                "ground_truth_category": rec["category"],
                "ground_truth_priority": rec["priority"],
                "ground_truth_language": rec["language"],
                "ground_truth_sentiment": "UNANNOTATED_IN_UPSTREAM_V5",
                "ground_truth_requires_human": str(bool(rec["requires_human"])).lower(),
                "nexus_slm_pred_category": mpred.get("pred_cat", ""),
                "nexus_slm_pred_priority": mpred.get("pred_prio", ""),
                "nexus_slm_pred_language": mpred.get("pred_lang", "NOT_LOGGED_IN_RUN"),
                "nexus_slm_pred_requires_human": (
                    str(bool(mpred["esc"])).lower() if "esc" in mpred else ""
                ),
                "nexus_slm_confidence": mpred.get("conf", ""),
                "human_annotation_category": "",
                "human_annotation_priority": "",
                "human_annotation_language": "",
                "human_annotation_sentiment": "",
                "human_annotation_requires_human": "",
                "annotator_a_id": "",
                "annotator_a_category": "",
                "annotator_a_priority": "",
                "annotator_a_language": "",
                "annotator_a_sentiment": "",
                "annotator_a_requires_human": "",
                "annotator_a_timestamp": "",
                "annotator_b_id": "",
                "annotator_b_category": "",
                "annotator_b_priority": "",
                "annotator_b_language": "",
                "annotator_b_sentiment": "",
                "annotator_b_requires_human": "",
                "annotator_b_timestamp": "",
                "annotator_id": "",
                "annotation_timestamp": "",
                "adjudication_status": "PENDING",
                "adjudication_notes": "",
            }
        )
    return rows


def write_annotation_template_csv(
    csv_path: Path,
    rows: Optional[Sequence[Dict[str, Any]]] = None,
    seed: int = 42,
) -> int:
    """Write the 300-row annotation template CSV cleanly."""
    data = list(rows) if rows is not None else build_300_template_rows(seed=seed)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in data:
            writer.writerow({col: row.get(col, "") for col in CSV_COLUMNS})
    return len(data)


def load_annotation_csv(csv_path: Path) -> List[Dict[str, str]]:
    if not csv_path.exists():
        return []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        return [dict(row) for row in csv.DictReader(f)]


def _bootstrap_kappa_ci(
    vals_a: Sequence[str],
    vals_b: Sequence[str],
    labels: Sequence[str],
    weighting: str = "unweighted",
    *,
    n_boot: int = 500,
    seed: int = 42,
) -> Optional[Dict[str, Any]]:
    """Compute deterministic nonparametric percentile 95% CI for Cohen's kappa over paired items."""
    n = len(vals_a)
    if n < 2 or len(vals_b) != n:
        return None
    rng = random.Random(seed)
    boots: List[float] = []
    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        ba = [vals_a[i] for i in idxs]
        bb = [vals_b[i] for i in idxs]
        res = compute_cohens_kappa_extended(ba, bb, labels, weighting)
        kv = res.get("kappa")
        if kv is not None:
            boots.append(float(kv))
    if not boots:
        return None
    boots.sort()
    lo_idx = max(0, int(0.025 * (len(boots) - 1)))
    hi_idx = min(len(boots) - 1, int(0.975 * (len(boots) - 1)))
    return {
        "ci_95_low": round(boots[lo_idx], 4),
        "ci_95_high": round(boots[hi_idx], 4),
        "n_boot": len(boots),
        "seed": seed,
    }


def _compute_pabak_and_indices(vals_a: Sequence[str], vals_b: Sequence[str], *, binary: bool = False) -> Dict[str, Any]:
    """Compute Prevalence-Adjusted Bias-Adjusted Kappa (PABAK) plus binary prevalence/bias indices."""
    n = len(vals_a)
    if n == 0 or len(vals_b) != n:
        return {"pabak": None, "prevalence_index": None, "bias_index": None}
    po = sum(1 for a, b in zip(vals_a, vals_b) if a == b) / float(n)
    pabak = round(2.0 * po - 1.0, 4)
    pi_val: Optional[float] = None
    bi_val: Optional[float] = None
    if binary:
        n11 = sum(1 for a, b in zip(vals_a, vals_b) if a == "True" and b == "True")
        n00 = sum(1 for a, b in zip(vals_a, vals_b) if a == "False" and b == "False")
        n10 = sum(1 for a, b in zip(vals_a, vals_b) if a == "True" and b == "False")
        n01 = sum(1 for a, b in zip(vals_a, vals_b) if a == "False" and b == "True")
        pi_val = round(abs(n11 - n00) / float(n), 4)
        bi_val = round(abs(n10 - n01) / float(n), 4)
    return {"pabak": pabak, "prevalence_index": pi_val, "bias_index": bi_val}


def _compute_iaa_bundle(
    recs_a: Sequence[Dict[str, Any]],
    recs_b: Sequence[Dict[str, Any]],
    disagreement_items: int,
) -> Dict[str, Any]:
    """Compute Cohen's kappa, Fleiss' kappa, Krippendorff's alpha, and observed agreement over paired ratings."""
    paired_n = len(recs_a)
    if paired_n == 0:
        return {
            "paired_count": 0,
            "cohen_kappa": None,
            "fleiss_kappa": None,
            "krippendorff_alpha": None,
            "observed_agreement": None,
            "disagreement_rate": None,
        }

    cat_a = [r["category"] for r in recs_a]
    cat_b = [r["category"] for r in recs_b]
    prio_a = [r["priority"] for r in recs_a]
    prio_b = [r["priority"] for r in recs_b]
    lang_a = [r["language"] for r in recs_a]
    lang_b = [r["language"] for r in recs_b]
    sent_a = [r["sentiment"] for r in recs_a]
    sent_b = [r["sentiment"] for r in recs_b]
    hum_a = [str(bool(r["requires_human"])) for r in recs_a]
    hum_b = [str(bool(r["requires_human"])) for r in recs_b]

    def _pair_disagreement_summary(vals_a: Sequence[str], vals_b: Sequence[str]) -> Dict[str, Any]:
        n_tot = len(vals_a)
        agree_cnt = sum(1 for a_v, b_v in zip(vals_a, vals_b) if a_v == b_v)
        per_label: Dict[str, int] = {}
        for a_v, b_v in zip(vals_a, vals_b):
            if a_v != b_v:
                per_label[a_v] = per_label.get(a_v, 0) + 1
                per_label[b_v] = per_label.get(b_v, 0) + 1
        return {
            "n_items": n_tot,
            "observed_percentage_agreement": round(agree_cnt / max(1, n_tot), 4),
            "disagreement_count": n_tot - agree_cnt,
            "per_label_disagreement_counts": dict(sorted(per_label.items())),
        }

    def _pair_confusion_and_prevalence(
        vals_a: Sequence[str], vals_b: Sequence[str], all_labels: Sequence[str]
    ) -> tuple[Dict[str, Any], Dict[str, Any]]:
        present = [lbl for lbl in all_labels if lbl in set(vals_a) or lbl in set(vals_b)]
        idx = {lbl: i for i, lbl in enumerate(present)}
        mat = [[0] * len(present) for _ in range(len(present))]
        for av, bv in zip(vals_a, vals_b):
            if av in idx and bv in idx:
                mat[idx[av]][idx[bv]] += 1
        counts_a = Counter(vals_a)
        counts_b = Counter(vals_b)
        prev = {
            lbl: {
                "annotator_a": int(counts_a.get(lbl, 0)),
                "annotator_b": int(counts_b.get(lbl, 0)),
                "combined_share": round((counts_a.get(lbl, 0) + counts_b.get(lbl, 0)) / max(1, 2 * len(vals_a)), 4),
            }
            for lbl in present
        }
        return {"labels": present, "matrix": mat}, prev

    cm_cat, prev_cat = _pair_confusion_and_prevalence(cat_a, cat_b, CATEGORIES)
    cm_prio, prev_prio = _pair_confusion_and_prevalence(prio_a, prio_b, PRIORITIES)
    cm_lang, prev_lang = _pair_confusion_and_prevalence(lang_a, lang_b, VALID_EVAL_LANGUAGES)
    cm_sent, prev_sent = _pair_confusion_and_prevalence(sent_a, sent_b, SENTIMENTS)
    cm_hum, prev_hum = _pair_confusion_and_prevalence(hum_a, hum_b, ["False", "True"])

    return {
        "paired_count": paired_n,
        "cohen_kappa": {
            "category_unweighted": compute_cohens_kappa_extended(cat_a, cat_b, CATEGORIES, "unweighted"),
            "priority_unweighted": compute_cohens_kappa_extended(prio_a, prio_b, PRIORITIES, "unweighted"),
            "priority_linear_weighted": compute_cohens_kappa_extended(prio_a, prio_b, PRIORITIES, "linear"),
            "priority_quadratic_weighted": compute_cohens_kappa_extended(prio_a, prio_b, PRIORITIES, "quadratic"),
            "language_unweighted": compute_cohens_kappa_extended(lang_a, lang_b, VALID_EVAL_LANGUAGES, "unweighted"),
            "sentiment_unweighted": compute_cohens_kappa_extended(sent_a, sent_b, SENTIMENTS, "unweighted"),
            "requires_human_unweighted": compute_cohens_kappa_extended(hum_a, hum_b, ["False", "True"], "unweighted"),
        },
        "fleiss_kappa": {
            "category": compute_fleiss_kappa(list(zip(cat_a, cat_b)), CATEGORIES),
            "priority": compute_fleiss_kappa(list(zip(prio_a, prio_b)), PRIORITIES),
            "language": compute_fleiss_kappa(list(zip(lang_a, lang_b)), VALID_EVAL_LANGUAGES),
            "sentiment": compute_fleiss_kappa(list(zip(sent_a, sent_b)), SENTIMENTS),
            "requires_human": compute_fleiss_kappa(list(zip(hum_a, hum_b)), ["False", "True"]),
        },
        "krippendorff_alpha": {
            "category_nominal": compute_krippendorffs_alpha(list(zip(cat_a, cat_b)), level="nominal"),
            "priority_ordinal": compute_krippendorffs_alpha(
                list(zip(prio_a, prio_b)), level="ordinal", ordered_labels=PRIORITIES
            ),
            "language_nominal": compute_krippendorffs_alpha(list(zip(lang_a, lang_b)), level="nominal"),
            "sentiment_ordinal": compute_krippendorffs_alpha(
                list(zip(sent_a, sent_b)), level="ordinal", ordered_labels=SENTIMENTS
            ),
            "requires_human_nominal": compute_krippendorffs_alpha(list(zip(hum_a, hum_b)), level="nominal"),
        },
        "observed_agreement": {
            "category": _pair_disagreement_summary(cat_a, cat_b),
            "priority": _pair_disagreement_summary(prio_a, prio_b),
            "language": _pair_disagreement_summary(lang_a, lang_b),
            "sentiment": _pair_disagreement_summary(sent_a, sent_b),
            "requires_human": _pair_disagreement_summary(hum_a, hum_b),
        },
        "confusion_matrices": {
            "category": cm_cat,
            "priority": cm_prio,
            "language": cm_lang,
            "sentiment": cm_sent,
            "requires_human": cm_hum,
        },
        "class_prevalence": {
            "category": prev_cat,
            "priority": prev_prio,
            "language": prev_lang,
            "sentiment": prev_sent,
            "requires_human": prev_hum,
        },
        "confidence_intervals_95": {
            "category_unweighted": _bootstrap_kappa_ci(cat_a, cat_b, CATEGORIES, "unweighted"),
            "priority_linear_weighted": _bootstrap_kappa_ci(prio_a, prio_b, PRIORITIES, "linear"),
            "language_unweighted": _bootstrap_kappa_ci(lang_a, lang_b, VALID_EVAL_LANGUAGES, "unweighted"),
            "sentiment_unweighted": _bootstrap_kappa_ci(sent_a, sent_b, SENTIMENTS, "unweighted"),
            "requires_human_unweighted": _bootstrap_kappa_ci(hum_a, hum_b, ["False", "True"], "unweighted"),
        },
        "prevalence_adjusted": {
            "category": _compute_pabak_and_indices(cat_a, cat_b, binary=False),
            "priority": _compute_pabak_and_indices(prio_a, prio_b, binary=False),
            "language": _compute_pabak_and_indices(lang_a, lang_b, binary=False),
            "sentiment": _compute_pabak_and_indices(sent_a, sent_b, binary=False),
            "requires_human": _compute_pabak_and_indices(hum_a, hum_b, binary=True),
        },
        "disagreement_rate": round(disagreement_items / paired_n, 4),
    }


def _compute_model_vs_human_metrics(
    eval_pairs: Sequence[Tuple[Dict[str, str], Dict[str, Any]]],
    *,
    is_final_verified_set: bool,
) -> Dict[str, Any]:
    """Compute exact human-consensus vs offline-model comparison metrics for finalized pairs."""
    if not eval_pairs:
        return {"evaluated_count": 0}
    from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

    n_eval = len(eval_pairs)
    y_cat_h = [r["human_annotation_category"] for r, _ in eval_pairs]
    y_cat_m = [str(mp.get("pred_cat") or mp.get("nexus_slm_pred_category") or "") for _, mp in eval_pairs]
    present_cats = sorted(set(y_cat_h) | set(y_cat_m))
    mp, mr, mf1, _ = precision_recall_fscore_support(y_cat_h, y_cat_m, labels=present_cats, average="macro", zero_division=0)
    _, _, wf1, _ = precision_recall_fscore_support(y_cat_h, y_cat_m, labels=present_cats, average="weighted", zero_division=0)
    pc_p, pc_r, pc_f1, pc_s = precision_recall_fscore_support(y_cat_h, y_cat_m, labels=present_cats, average=None, zero_division=0)
    per_class_cat = {
        lbl: {
            "support": int(sup),
            "precision": round(float(pv), 4),
            "recall": round(float(rv), 4),
            "f1": round(float(fv), 4),
        }
        for lbl, pv, rv, fv, sup in zip(present_cats, pc_p, pc_r, pc_f1, pc_s)
    }
    per_cat_agree: Dict[str, Any] = {}
    for lbl in sorted(set(y_cat_h)):
        sub = [(yh, ym) for yh, ym in zip(y_cat_h, y_cat_m) if yh == lbl]
        per_cat_agree[lbl] = round(sum(1 for yh, ym in sub if yh == ym) / max(1, len(sub)), 4)

    cat_disagree = sum(1 for yh, ym in zip(y_cat_h, y_cat_m) if yh != ym)
    prio_agree = sum(
        1
        for r, mp_d in eval_pairs
        if str(mp_d.get("pred_prio") or mp_d.get("nexus_slm_pred_priority") or "") == r["human_annotation_priority"]
    )
    esc_y_true = [1 if parse_bool_str(r["human_annotation_requires_human"]) else 0 for r, _ in eval_pairs]
    esc_y_pred = [
        1 if parse_bool_str(str(mp_d.get("esc") if "esc" in mp_d else mp_d.get("nexus_slm_pred_requires_human", ""))) else 0
        for _, mp_d in eval_pairs
    ]
    esc_tp = sum(1 for yt, yp in zip(esc_y_true, esc_y_pred) if yt == 1 and yp == 1)
    esc_fp = sum(1 for yt, yp in zip(esc_y_true, esc_y_pred) if yt == 0 and yp == 1)
    esc_fn = sum(1 for yt, yp in zip(esc_y_true, esc_y_pred) if yt == 1 and yp == 0)
    esc_prec = esc_tp / max(1, esc_tp + esc_fp) if (esc_tp + esc_fp) else 0.0
    esc_rec = esc_tp / max(1, esc_tp + esc_fn) if (esc_tp + esc_fn) else 0.0
    esc_f1 = (2 * esc_prec * esc_rec / (esc_prec + esc_rec)) if (esc_prec + esc_rec) else 0.0
    crit_fn = sum(
        1
        for (r, _), yp in zip(eval_pairs, esc_y_pred)
        if r["human_annotation_priority"] == "critical" and parse_bool_str(r["human_annotation_requires_human"]) and yp == 0
    )
    esc_agree = sum(1 for yt, yp in zip(esc_y_true, esc_y_pred) if yt == yp)
    return {
        "evaluated_count": n_eval,
        "is_final_verified_set": bool(is_final_verified_set),
        "category_accuracy": round(float(accuracy_score(y_cat_h, y_cat_m)), 4),
        "category_agreement": round(float(accuracy_score(y_cat_h, y_cat_m)), 4),
        "category_macro_precision": round(float(mp), 4),
        "category_macro_recall": round(float(mr), 4),
        "category_macro_f1": round(float(mf1), 4),
        "category_weighted_f1": round(float(wf1), 4),
        "category_per_class": per_class_cat,
        "category_confusion_matrix": {
            "labels": present_cats,
            "matrix": confusion_matrix(y_cat_h, y_cat_m, labels=present_cats).tolist(),
        },
        "per_category_agreement": per_cat_agree,
        "human_model_disagreement_count": cat_disagree,
        "priority_agreement": round(prio_agree / n_eval, 4),
        "escalation_agreement": round(esc_agree / n_eval, 4),
        "escalation_precision": round(esc_prec, 4),
        "escalation_recall": round(esc_rec, 4),
        "escalation_f1": round(esc_f1, 4),
        "critical_false_negatives": int(crit_fn),
    }


def evaluate_human_annotation_csv(
    csv_path: Path,
    *,
    required_count: int = 300,
    min_kappa: float = 0.80,
    db_path: Optional[Path] = None,
    frozen_predictions_path: Optional[Path] = Path("evidence/human_evaluation/gap02/frozen_model_predictions.json"),
) -> Dict[str, Any]:
    """Audit a CSV of human evaluation records, compute IAA statistics, and enforce strict status gates."""
    rows = load_annotation_csv(csv_path)
    total_slots = len(rows)

    assignments_created = 0
    samples_assigned = 0
    assignments_accepted = 0
    flagged_slots: Set[Tuple[str, str]] = set()
    candidate_db = db_path if db_path is not None else csv_path.with_suffix(".sqlite3")
    if candidate_db.exists():
        import sqlite3
        from contextlib import closing

        with closing(sqlite3.connect(candidate_db, timeout=15.0)) as conn:
            conn.execute("PRAGMA busy_timeout=15000;")
            row_a = conn.execute(
                """
                SELECT
                    COUNT(*),
                    COUNT(DISTINCT sample_id),
                    SUM(CASE WHEN status IN ('ACCEPTED', 'DRAFT', 'SUBMITTED') THEN 1 ELSE 0 END)
                FROM assignments
                """
            ).fetchone()
            if row_a:
                assignments_created = int(row_a[0] or 0)
                samples_assigned = int(row_a[1] or 0)
                assignments_accepted = int(row_a[2] or 0)
            try:
                for f_sid, f_slot in conn.execute(
                    "SELECT sample_id, slot FROM independent_annotations WHERE COALESCE(flagged_questionable, 0) = 1"
                ).fetchall():
                    flagged_slots.add((str(f_sid), str(f_slot)))
            except sqlite3.OperationalError:
                pass

    provenance_errors: List[str] = []
    paired_a: List[Dict[str, Any]] = []
    paired_b: List[Dict[str, Any]] = []
    paired_cohorts: List[str] = []
    disagreements: List[Dict[str, Any]] = []
    disagreement_sids: Set[str] = set()
    completed_final: List[Dict[str, Any]] = []
    started_count = 0
    first_annotations_count = 0
    total_individual_submissions = 0
    adjudicated_count = 0
    agreed_count = 0
    pending_adjudication_count = 0
    rejected_count = 0
    cohort_progress: Dict[str, Dict[str, int]] = {
        c: {"template_rows": 0, "first_annotations": 0, "paired_annotations": 0, "finalized": 0}
        for c in ("english", "hindi", "hinglish")
    }

    for idx, row in enumerate(rows, start=1):
        sid = (row.get("sample_id") or f"row_{idx}").strip()
        cohort_key = (row.get("cohort") or "").strip().lower()
        if cohort_key in cohort_progress:
            cohort_progress[cohort_key]["template_rows"] += 1
        aid_a = (row.get("annotator_a_id") or "").strip()
        aid_b = (row.get("annotator_b_id") or "").strip()
        aid_final = (row.get("annotator_id") or "").strip()
        status = (row.get("adjudication_status") or "PENDING").strip().upper()

        has_a = bool(aid_a and row.get("annotator_a_category")) and (sid, "annotator_a") not in flagged_slots
        has_b = bool(aid_b and row.get("annotator_b_category")) and (sid, "annotator_b") not in flagged_slots
        has_final = bool(
            row.get("human_annotation_category")
            and row.get("human_annotation_priority")
            and row.get("human_annotation_language")
            and row.get("human_annotation_sentiment")
            and parse_bool_str(row.get("human_annotation_requires_human")) is not None
            and aid_final
            and row.get("annotation_timestamp")
        )

        if status == "REJECTED":
            rejected_count += 1
        if has_a or has_b or has_final:
            started_count += 1
        if has_a:
            total_individual_submissions += 1
        if has_b:
            total_individual_submissions += 1
        if has_a or has_b:
            first_annotations_count += 1
            if cohort_key in cohort_progress:
                cohort_progress[cohort_key]["first_annotations"] += 1

        # Validate any populated annotator provenance
        for slot_label, aid_val in (("annotator_a", aid_a), ("annotator_b", aid_b), ("final_annotator", aid_final)):
            if aid_val:
                ok_id, reason = validate_annotator_provenance(aid_val)
                if not ok_id:
                    provenance_errors.append(f"{sid} ({slot_label}): {reason}")

        if has_a and has_b:
            if aid_a == aid_b:
                provenance_errors.append(f"{sid}: blind violation (annotator_a_id == annotator_b_id == '{aid_a}')")
                continue

            rec_a = {
                "category": row["annotator_a_category"].strip(),
                "priority": row["annotator_a_priority"].strip(),
                "language": row["annotator_a_language"].strip(),
                "sentiment": row["annotator_a_sentiment"].strip(),
                "requires_human": parse_bool_str(row.get("annotator_a_requires_human")),
            }
            rec_b = {
                "category": row["annotator_b_category"].strip(),
                "priority": row["annotator_b_priority"].strip(),
                "language": row["annotator_b_language"].strip(),
                "sentiment": row["annotator_b_sentiment"].strip(),
                "requires_human": parse_bool_str(row.get("annotator_b_requires_human")),
            }

            invalid_field = False
            for side_name, rec in (("annotator_a", rec_a), ("annotator_b", rec_b)):
                if rec["category"] not in CATEGORIES:
                    provenance_errors.append(f"{sid} ({side_name}): invalid category '{rec['category']}'")
                    invalid_field = True
                if rec["priority"] not in PRIORITIES:
                    provenance_errors.append(f"{sid} ({side_name}): invalid priority '{rec['priority']}'")
                    invalid_field = True
                if rec["language"] not in VALID_EVAL_LANGUAGES:
                    provenance_errors.append(f"{sid} ({side_name}): invalid language '{rec['language']}'")
                    invalid_field = True
                if rec["sentiment"] not in SENTIMENTS:
                    provenance_errors.append(f"{sid} ({side_name}): invalid sentiment '{rec['sentiment']}'")
                    invalid_field = True
                if rec["requires_human"] is None:
                    provenance_errors.append(f"{sid} ({side_name}): invalid requires_human")
                    invalid_field = True
            if invalid_field:
                continue

            paired_a.append(rec_a)
            paired_b.append(rec_b)
            paired_cohorts.append(cohort_key)
            if cohort_key in cohort_progress:
                cohort_progress[cohort_key]["paired_annotations"] += 1

            diff_fields = [
                f for f in ("category", "priority", "language", "sentiment", "requires_human")
                if rec_a[f] != rec_b[f]
            ]
            if diff_fields:
                resolved = bool(has_final and status == "ADJUDICATED" and aid_final not in {aid_a, aid_b})
                if not resolved:
                    pending_adjudication_count += 1
                else:
                    adjudicated_count += 1
                disagreement_sids.add(sid)
                disagreements.append(
                    {
                        "sample_id": sid,
                        "cohort": cohort_key,
                        "disagreed_fields": diff_fields,
                        "annotator_a": rec_a,
                        "annotator_b": rec_b,
                        "resolved": resolved,
                        "adjudicator_id": aid_final if resolved else None,
                    }
                )
                if resolved:
                    completed_final.append({"sample_id": sid, "cohort": row.get("cohort", ""), "row": row})
                    if cohort_key in cohort_progress:
                        cohort_progress[cohort_key]["finalized"] += 1
            elif has_final and status in {"AGREED", "ADJUDICATED"}:
                if status == "ADJUDICATED":
                    adjudicated_count += 1
                else:
                    agreed_count += 1
                completed_final.append({"sample_id": sid, "cohort": row.get("cohort", ""), "row": row})
                if cohort_key in cohort_progress:
                    cohort_progress[cohort_key]["finalized"] += 1
            else:
                agreed_count += 1
                completed_final.append({"sample_id": sid, "cohort": row.get("cohort", ""), "row": row})
                if cohort_key in cohort_progress:
                    cohort_progress[cohort_key]["finalized"] += 1
        elif has_final and status in {"AGREED", "ADJUDICATED"}:
            # Single-annotator completion without dual independent pairing counts toward provenance gap, not full dual IAA
            completed_final.append({"sample_id": sid, "cohort": row.get("cohort", ""), "row": row})

    paired_n = len(paired_a)
    iaa_metrics: Dict[str, Any] = _compute_iaa_bundle(paired_a, paired_b, len(disagreements))
    iaa_metrics["by_cohort"] = {}
    for cohort_name in ("english", "hindi", "hinglish"):
        idxs = [i for i, c in enumerate(paired_cohorts) if c == cohort_name]
        c_a = [paired_a[i] for i in idxs]
        c_b = [paired_b[i] for i in idxs]
        c_dis = sum(1 for d in disagreements if d.get("cohort") == cohort_name)
        iaa_metrics["by_cohort"][cohort_name] = _compute_iaa_bundle(c_a, c_b, c_dis)

    # Check completion milestones strictly
    cat_k = (
        ((iaa_metrics.get("cohen_kappa") or {}).get("category_unweighted") or {}).get("kappa")
        if paired_n > 0
        else None
    )
    prio_k = (
        ((iaa_metrics.get("cohen_kappa") or {}).get("priority_linear_weighted") or {}).get("kappa")
        if paired_n > 0
        else None
    )

    infra_complete = csv_path.exists() and total_slots >= required_count
    collection_started = started_count > 0
    collection_completed = (
        total_slots >= required_count
        and paired_n >= required_count
        and len(provenance_errors) == 0
    )
    adjudication_completed = (
        collection_completed
        and pending_adjudication_count == 0
        and len(completed_final) >= required_count
    )
    kappa_ok = (cat_k is not None and cat_k >= min_kappa) and (prio_k is not None and prio_k >= min_kappa)
    report_finalized = adjudication_completed and kappa_ok

    if report_finalized:
        overall_status = "COMPLETED — INDEPENDENT HUMAN EVALUATION VERIFIED"
        lifecycle_status = "GAP02_COMPLETED_AND_GATE_PASSED"
    elif adjudication_completed and not kappa_ok:
        overall_status = "COMPLETED COLLECTION BELOW KAPPA THRESHOLD — REVIEW REQUIRED"
        lifecycle_status = "GAP02_COMPLETED_BUT_GATE_FAILED"
    elif collection_completed:
        overall_status = "PENDING — INDEPENDENT HUMAN ANNOTATION REQUIRED"
        lifecycle_status = "COLLECTION_COMPLETE"
    elif collection_started:
        overall_status = "PENDING — INDEPENDENT HUMAN ANNOTATION REQUIRED"
        lifecycle_status = "COLLECTION_IN_PROGRESS"
    elif infra_complete:
        overall_status = "PENDING — INDEPENDENT HUMAN ANNOTATION REQUIRED"
        lifecycle_status = "INFRASTRUCTURE_READY"
    else:
        overall_status = "PENDING — INDEPENDENT HUMAN ANNOTATION REQUIRED"
        lifecycle_status = "BLOCKED_EXTERNAL_DEPENDENCY"

    milestones = {
        "annotation_infrastructure_completed": infra_complete,
        "annotation_collection_started": collection_started,
        "annotation_collection_completed": collection_completed,
        "adjudication_completed": adjudication_completed,
        "evaluation_report_finalized": report_finalized,
    }

    # Model vs consensus human accuracy & F1 (strictly over genuinely finalized records)
    human_vs_model: Dict[str, Any] = {"evaluated_count": 0, "primary_model": "hing_roberta_cls_s42"}
    if completed_final:
        eval_items = [item for item in completed_final if (item["row"].get("nexus_slm_pred_category") or "").strip()]
        if eval_items:
            eval_pairs = [(item["row"], item["row"]) for item in eval_items]
            human_vs_model = _compute_model_vs_human_metrics(
                eval_pairs, is_final_verified_set=bool(report_finalized)
            )
            human_vs_model["primary_model"] = "hing_roberta_cls_s42"
            human_vs_model["by_cohort"] = {}
            for cname in ("english", "hindi", "hinglish"):
                cpairs = [
                    (item["row"], item["row"])
                    for item in eval_items
                    if (item.get("cohort") or "").strip().lower() == cname
                ]
                if cpairs:
                    human_vs_model["by_cohort"][cname] = _compute_model_vs_human_metrics(
                        cpairs, is_final_verified_set=bool(report_finalized)
                    )

            frozen_models = _load_frozen_models_predictions(frozen_path=frozen_predictions_path)
            secondary_evals: Dict[str, Any] = {}
            for mkey, pred_by_id in frozen_models.items():
                mpairs = [
                    (item["row"], pred_by_id[item["sample_id"]])
                    for item in completed_final
                    if item["sample_id"] in pred_by_id
                ]
                if mpairs:
                    secondary_evals[mkey] = _compute_model_vs_human_metrics(
                        mpairs, is_final_verified_set=bool(report_finalized)
                    )
            if secondary_evals:
                human_vs_model["frozen_models_comparison"] = secondary_evals

    return {
        "generated_at_utc": _utc_now_iso(),
        "csv_path": str(csv_path.as_posix()),
        "status": overall_status,
        "lifecycle_status": lifecycle_status,
        "pre_registered_primary_model": "hing_roberta_cls",
        "pre_registered_primary_seed": 42,
        "required_annotations": required_count,
        "required_individual_submissions": required_count * 2,
        "template_row_count": total_slots,
        "assignments_created": assignments_created,
        "samples_assigned": samples_assigned,
        "assignments_accepted": assignments_accepted,
        "started_annotations_count": started_count,
        "first_annotations_completed": first_annotations_count,
        "total_individual_submissions": total_individual_submissions,
        "paired_independent_annotations": paired_n,
        "agreed_without_disagreement_count": agreed_count,
        "adjudications_completed": adjudicated_count,
        "final_evaluation_verified": len(completed_final) if report_finalized else 0,
        "completed_final_annotations": len(completed_final),
        "disagreement_count": len(disagreements),
        "pending_adjudication_count": pending_adjudication_count,
        "rejected_count": rejected_count,
        "provenance_error_count": len(provenance_errors),
        "provenance_errors": provenance_errors[:25],
        "cohort_progress": cohort_progress,
        "milestones": milestones,
        "iaa": iaa_metrics,
        "model_vs_human": human_vs_model,
        "sentiment_model_disclosure": (
            "NEXUS-SLM models do not currently include a trained sentiment head; human sentiment labels "
            "establish benchmark ground truth alongside category, priority, language, and requires_human."
        ),
    }


def render_human_evaluation_report_md(summary: Dict[str, Any]) -> str:
    m = summary["milestones"]
    iaa = summary["iaa"]
    ck = iaa.get("cohen_kappa") or {}
    fk = iaa.get("fleiss_kappa") or {}
    ka = iaa.get("krippendorff_alpha") or {}
    obs = iaa.get("observed_agreement") or {}

    def _fmt_k(d: Optional[Dict[str, Any]], key: str = "kappa") -> str:
        if not d or d.get(key) is None:
            return f"PENDING ({summary['paired_independent_annotations']} / {summary['required_annotations']} paired)"
        return f"{d[key]:.4f}"

    def _fmt_obs(field: str) -> str:
        item = obs.get(field)
        if not item or item.get("observed_percentage_agreement") is None:
            return f"PENDING ({summary['paired_independent_annotations']} / {summary['required_annotations']} paired)"
        return f"{item['observed_percentage_agreement'] * 100:.2f}% (disagreements={item['disagreement_count']})"

    infra_state = (
        "IMPLEMENTED — AWAITING INDEPENDENT EXTERNAL ANNOTATORS"
        if summary["paired_independent_annotations"] == 0
        else summary["status"]
    )
    assignments_created = summary.get("assignments_created", 0)
    samples_assigned = summary.get("samples_assigned", 0)
    assignments_accepted = summary.get("assignments_accepted", 0)
    first_completed = summary.get("first_annotations_completed", 0)
    agreed_count = summary.get("agreed_without_disagreement_count", 0)
    adjudications_completed = summary.get("adjudications_completed", 0)
    final_verified = summary.get("final_evaluation_verified", 0)

    lines = [
        "# NEXUS-SLM Independent Human Evaluation Report",
        "",
        f"**Infrastructure & Collection Status:** `{infra_state}`  ",
        f"**Evaluation Status:** `{summary['status']}`  ",
        f"**Pre-Registered Primary Model:** `{summary.get('pre_registered_primary_model', 'hing_roberta_cls')}` (`seed={summary.get('pre_registered_primary_seed', 42)}`)  ",
        f"**Report Generated (UTC):** `{summary['generated_at_utc']}`  ",
        f"**Dataset Template / Source:** `{summary['csv_path']}`  ",
        f"**Completed Independent Paired Annotations:** `{summary['paired_independent_annotations']} / {summary['required_annotations']}`",
        "",
        "> **Strict Integrity Policy:** Synthetic or model-generated annotations are never substituted for human judgments. "
        "This report automatically stays in `PENDING — INDEPENDENT HUMAN ANNOTATION REQUIRED` until 300 genuine dual-blind human annotations pass provenance and adjudication verification.",
        "",
        "---",
        "",
        "## 1. Lifecycle Milestones & Collection Progress",
        "",
        "| Stage / Counter | Status / Completed? | Count / Evidence State |",
        "|---|---|---|",
        f"| 1. Annotation infrastructure implementation | `{'YES' if m['annotation_infrastructure_completed'] else 'NO'}` | Canonical SQLite+CSV store (`v2.2.0`), {summary['template_row_count']}-row anonymized V5 cohort, blind FastAPI portal, IAA suite |",
        f"| 2. Annotation assignments created | `{'YES' if assignments_created > 0 else 'NO'}` | `{assignments_created}` assignment slots (`{samples_assigned}` distinct samples assigned, `{assignments_accepted}` accepted) |",
        f"| 3. First independent annotations completed | `{'YES' if first_completed > 0 else 'NO'}` | `{first_completed} / {summary['required_annotations']}` samples with >= 1 blind annotation (`{summary['started_annotations_count']}` started) |",
        f"| 4. Paired independent annotations completed | `{'YES' if m['annotation_collection_completed'] else 'NO'}` | `{summary['paired_independent_annotations']} / {summary['required_annotations']}` paired dual-blind annotations |",
        f"| 5. Adjudications completed | `{'YES' if m['adjudication_completed'] else 'NO'}` | `{adjudications_completed}` adjudicated, `{agreed_count}` unanimous, `{summary['pending_adjudication_count']}` pending |",
        f"| 6. Final human evaluation verified | `{'YES' if m['evaluation_report_finalized'] else 'NO'}` | `{final_verified} / {summary['required_annotations']}` finalized & Kappa-verified (`{summary['status']}`) |",
        "",
        "---",
        "",
        "## 2. Dataset Composition (300 Anonymized Evaluation Candidates)",
        "",
        f"- **Template slots prepared:** `{summary['template_row_count']}` (PII-redacted via `PrivacyRedactor` across held-out V5 splits)",
        "- **Target stratification:** `100` English, `100` Hindi, `100` Hinglish",
        "- **Prediction blindness:** Offline `hing_roberta_cls` (`seed=42`) predictions (`nexus_slm_pred_*`, pre-registered primary candidate; secondary finalists archived in `evidence/human_evaluation/gap02/frozen_model_predictions.json`) are stored strictly for post-adjudication comparison and stripped from blind annotator packets by `evaluation/annotation_dashboard.py` & `evaluation/canonical_store.py`.",
        f"- **Sentiment disclosure:** {summary['sentiment_model_disclosure']}",
        "",
        "---",
        "",
        "## 3. Inter-Annotator Agreement (IAA) Statistics",
        "",
        "| Target Field | Observed Agreement | Cohen's Kappa | Fleiss' Kappa | Krippendorff's Alpha |",
        "|---|---|---|---|---|",
        f"| `category` (nominal, 14 classes) | {_fmt_obs('category')} | {_fmt_k(ck.get('category_unweighted'))} | {_fmt_k(fk.get('category'))} | {_fmt_k(ka.get('category_nominal'), 'alpha')} |",
        f"| `priority` (ordinal linear weighted) | {_fmt_obs('priority')} | {_fmt_k(ck.get('priority_linear_weighted'))} | {_fmt_k(fk.get('priority'))} | {_fmt_k(ka.get('priority_ordinal'), 'alpha')} |",
        f"| `priority` (ordinal quadratic weighted) | N/A | {_fmt_k(ck.get('priority_quadratic_weighted'))} | N/A | N/A |",
        f"| `language` (nominal, 4 classes) | {_fmt_obs('language')} | {_fmt_k(ck.get('language_unweighted'))} | {_fmt_k(fk.get('language'))} | {_fmt_k(ka.get('language_nominal'), 'alpha')} |",
        f"| `sentiment` (4 classes, ground-truth benchmark) | {_fmt_obs('sentiment')} | {_fmt_k(ck.get('sentiment_unweighted'))} | {_fmt_k(fk.get('sentiment'))} | {_fmt_k(ka.get('sentiment_ordinal'), 'alpha')} |",
        f"| `requires_human` (binary escalation) | {_fmt_obs('requires_human')} | {_fmt_k(ck.get('requires_human_unweighted'))} | {_fmt_k(fk.get('requires_human'))} | {_fmt_k(ka.get('requires_human_nominal'), 'alpha')} |",
        "",
        f"- **Pairwise Disagreement Count:** `{summary['disagreement_count']}` (pending adjudication: `{summary['pending_adjudication_count']}`)",
        f"- **Provenance Validation Errors:** `{summary['provenance_error_count']}`",
    ]
    if obs:
        lines.append("- **Per-label disagreement counts (paired annotations):**")
        for field_name in ("category", "priority", "language", "sentiment", "requires_human"):
            counts = (obs.get(field_name) or {}).get("per_label_disagreement_counts") or {}
            lines.append(f"  - `{field_name}`: `{json.dumps(counts, sort_keys=True)}`")

    lines.extend([
        "",
        "---",
        "",
        "## 4. Model vs. Independent Human Consensus (Post-Adjudication Only)",
        "",
    ])

    by_cohort_iaa = iaa.get("by_cohort") or {}
    if by_cohort_iaa:
        lines.extend([
            "### Per-Language / Per-Cohort IAA Breakdown",
            "",
            "| Cohort | Paired Count | Category Kappa (unweighted) | Priority Kappa (linear) | Category Alpha |",
            "|---|---|---|---|---|",
        ])
        for cname in ("english", "hindi", "hinglish"):
            cb = by_cohort_iaa.get(cname) or {}
            ck_c = cb.get("cohen_kappa") or {}
            ka_c = cb.get("krippendorff_alpha") or {}
            p_cnt = cb.get("paired_count", 0)
            c_kap = f"{ck_c['category_unweighted']['kappa']:.4f}" if (ck_c.get("category_unweighted") or {}).get("kappa") is not None else f"PENDING ({p_cnt}/100)"
            p_kap = f"{ck_c['priority_linear_weighted']['kappa']:.4f}" if (ck_c.get("priority_linear_weighted") or {}).get("kappa") is not None else f"PENDING ({p_cnt}/100)"
            c_alp = f"{ka_c['category_nominal']['alpha']:.4f}" if (ka_c.get("category_nominal") or {}).get("alpha") is not None else f"PENDING ({p_cnt}/100)"
            lines.append(f"| `{cname}` | `{p_cnt} / 100` | {c_kap} | {p_kap} | {c_alp} |")
        lines.append("")

    mvh = summary["model_vs_human"]
    if mvh.get("evaluated_count", 0) > 0:
        lines.extend([
            f"- **Pre-registered Primary Model:** `{mvh.get('primary_model', 'hing_roberta_cls_s42')}`",
            f"- **Evaluated finalized samples:** `{mvh['evaluated_count']}` (`is_final_verified_set={mvh.get('is_final_verified_set', False)}`)",
            f"- **Category accuracy vs human consensus:** `{mvh['category_accuracy']:.4f}`",
            f"- **Category Macro Precision / Recall / F1:** `{mvh['category_macro_precision']:.4f}` / `{mvh['category_macro_recall']:.4f}` / `{mvh['category_macro_f1']:.4f}`",
            f"- **Category Weighted F1:** `{mvh['category_weighted_f1']:.4f}`",
            f"- **Priority agreement vs human consensus:** `{mvh['priority_agreement']:.4f}`",
            f"- **Escalation agreement vs human consensus:** `{mvh['escalation_agreement']:.4f}`",
            f"- **Human-model category disagreements:** `{mvh['human_model_disagreement_count']}`",
        ])
        per_cat = mvh.get("per_category_agreement") or {}
        if per_cat:
            lines.append(f"- **Per-category agreement:** `{json.dumps(per_cat, sort_keys=True)}`")
        cm = mvh.get("category_confusion_matrix") or {}
        if cm.get("labels"):
            lines.append(f"- **Confusion matrix labels:** `{cm['labels']}`")
        sec_cmp = mvh.get("frozen_models_comparison") or {}
        if sec_cmp:
            lines.extend(["", "### Frozen Finalists Comparison (Post-Adjudication)", "", "| Model (seed=42) | Evaluated | Category Acc | Category Macro F1 | Priority Agree | Escalation Agree |", "|---|---|---|---|---|---|"])
            for mkey, md in sec_cmp.items():
                lines.append(
                    f"| `{mkey}` | `{md['evaluated_count']}` | `{md['category_accuracy']:.4f}` | `{md['category_macro_f1']:.4f}` | `{md['priority_agreement']:.4f}` | `{md['escalation_agreement']:.4f}` |"
                )
    else:
        lines.append(
            "- **Status:** `PENDING` — zero finalized/adjudicated human annotations collected; model predictions remain unrevealed in blind collection."
        )

    lines.extend([
        "",
        "---",
        "",
        "## 5. External Handoff Steps to Finalize Human Evaluation",
        "",
        "1. Launch blind portal (production auth mode): `python evaluation/annotation_dashboard.py --csv evaluation/annotation_dataset_template.csv --port 8510 --require-auth`",
        "2. Assign 2+ independent bilingual annotators (`english`, `hindi`, `hinglish`) distinct pseudonymous IDs (`ann_01`, `ann_02`, ...) and label all 300 rows without revealing model outputs.",
        "3. Route any flagged disagreements to an independent third-party adjudicator via the adjudication queue.",
        "4. Re-run `python evaluation/inter_annotator_agreement.py --csv evaluation/annotation_dataset_template.csv --output-json evaluation/iaa_summary.json --output-md evaluation/human_evaluation_report.md` to verify Cohen's $\\kappa \\ge 0.80$ and update this report automatically.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="NEXUS-SLM Inter-Annotator Agreement & 300-Sample Evaluator")
    parser.add_argument("--csv", default="evaluation/annotation_dataset_template.csv", help="Annotation CSV path")
    parser.add_argument("--init-template", action="store_true", help="Generate/overwrite 300-row anonymized CSV template from V5 splits")
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed for template generation")
    parser.add_argument("--required-count", type=int, default=300, help="Required dual-annotated sample count")
    parser.add_argument("--min-kappa", type=float, default=0.80, help="Minimum Cohen kappa threshold")
    parser.add_argument("--output-json", default="", help="Optional path to write JSON audit summary")
    parser.add_argument("--output-md", default="", help="Optional path to write Markdown evaluation report")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if args.init_template or not csv_path.exists():
        n_rows = write_annotation_template_csv(csv_path, seed=args.seed)
        print(f"Wrote {n_rows} anonymized evaluation template rows to {csv_path}")

    summary = evaluate_human_annotation_csv(
        csv_path, required_count=args.required_count, min_kappa=args.min_kappa
    )
    if args.output_json:
        out_j = Path(args.output_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if args.output_md:
        out_m = Path(args.output_md)
        out_m.parent.mkdir(parents=True, exist_ok=True)
        out_m.write_text(render_human_evaluation_report_md(summary), encoding="utf-8")

    print(
        f"Status: {summary['status']} | "
        f"Paired={summary['paired_independent_annotations']}/{summary['required_annotations']} | "
        f"Completed={summary['completed_final_annotations']}"
    )


if __name__ == "__main__":
    main()
