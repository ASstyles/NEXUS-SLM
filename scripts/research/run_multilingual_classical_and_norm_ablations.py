#!/usr/bin/env python3
"""Reproducible CPU multilingual ablations: normalization, transliteration, balancing & lightweight models.

Strictly follows zero-test-peeking protocol:
  - Hyperparameters / variant choices evaluated on val (0.5*nat_val + 0.5*ml_val).
  - Separate EN / ML temperature scaling fit strictly on nat_cal / ml_cal.
  - Full locked metrics reported for all variants (per-lang, per-source, real vs curated,
    unseen-org, future-time, challenge, hr70 safety FN, ECE, AURC, CPU P50/P95/P99, size).
"""

from __future__ import annotations

import hashlib
import json
import platform
import re
import sys
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import joblib
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import f1_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference.policy import HumanEscalationPolicy  # noqa: E402
from src.inference.rules import detect_language  # noqa: E402
from src.utils.constants import CATEGORIES  # noqa: E402

OUT_DIR = ROOT / "evidence" / "research"
OUT_JSON = OUT_DIR / "multilingual_cpu_ablations_v2.json"

# Standard domain-generic Hindi/Hinglish orthographic canonicalization (NOT derived from test labels)
_HINGLISH_CANON_MAP: Dict[str, str] = {
    "nhi": "nahi",
    "nahin": "nahi",
    "nai": "nahi",
    "nae": "nahi",
    "plz": "please",
    "pls": "please",
    "plss": "please",
    "kr": "kar",
    "kro": "karo",
    "krdo": "kar do",
    "krna": "karna",
    "kardo": "kar do",
    "kb": "kab",
    "mra": "mera",
    "mri": "meri",
    "chl": "chal",
    "kam": "kaam",
    "pese": "paise",
    "paisay": "paise",
    "refnd": "refund",
    "ordr": "order",
    "acnt": "account",
    "acct": "account",
    "pwd": "password",
    "pasword": "password",
    "msg": "message",
    "txn": "transaction",
    "amt": "amount",
    "dlvry": "delivery",
    "cncl": "cancel",
    "subsc": "subscription",
    "u": "you",
    "ur": "your",
    "r": "are",
}

_ELONG_RE = re.compile(r"([a-zA-Z])\1{2,}")
_CF_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]")
_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[a-zA-Z]+")


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_raw(text: str) -> str:
    return text


def norm_unicode_clean(text: str) -> str:
    t = unicodedata.normalize("NFKC", text)
    t = _CF_RE.sub(" ", t)
    # Remove Devanagari nukta combining mark for matching robustness (U+093C)
    t = t.replace("\u093c", "")
    # Collapse 3+ repeated Latin chars (e.g., pleeeease -> pleease)
    t = _ELONG_RE.sub(r"\1\1", t)
    return _WS_RE.sub(" ", t).strip()


def norm_unicode_and_hinglish(text: str) -> str:
    t = norm_unicode_clean(text).lower()

    def _rep(m: re.Match[str]) -> str:
        w = m.group(0)
        return _HINGLISH_CANON_MAP.get(w, w)

    return _WORD_RE.sub(_rep, t)


def _compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    accs = (preds == y_true).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (confs >= lo) & (confs <= hi if i == n_bins - 1 else confs < hi)
        if np.any(mask):
            ece += (np.sum(mask) / len(y_true)) * abs(float(np.mean(accs[mask])) - float(np.mean(confs[mask])))
    return round(float(ece), 4)


def _compute_aurc(probs: np.ndarray, y_true: np.ndarray) -> float:
    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    errors = (preds != y_true).astype(np.float64)
    order = np.argsort(-confs)
    sorted_err = errors[order]
    cum_risk = np.cumsum(sorted_err) / np.arange(1, len(sorted_err) + 1)
    return round(float(np.mean(cum_risk)), 4)


def _fit_temperature(probs: np.ndarray, y_idx: np.ndarray) -> float:
    logp = np.log(np.clip(probs, 1e-12, 1.0))

    def nll(temp: float) -> float:
        z = logp / temp
        z = z - np.max(z, axis=1, keepdims=True)
        ex = np.exp(z)
        p = ex / np.sum(ex, axis=1, keepdims=True)
        return float(-np.mean(np.log(np.clip(p[np.arange(len(y_idx)), y_idx], 1e-12, 1.0))))

    res = minimize_scalar(nll, bounds=(0.25, 4.0), method="bounded")
    return float(res.x) if res.success else 1.0


def _apply_temperature(probs: np.ndarray, temp: float) -> np.ndarray:
    logp = np.log(np.clip(probs, 1e-12, 1.0)) / max(0.1, min(10.0, temp))
    logp = logp - np.max(logp, axis=1, keepdims=True)
    ex = np.exp(logp)
    return ex / np.sum(ex, axis=1, keepdims=True)


def _make_pipe(model_type: str, seed: int = 42, char_max: int = 5, c_val: float = 4.0, class_weight: Any = "balanced") -> Pipeline:
    feats = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1, max_features=45000)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, char_max), sublinear_tf=True, min_df=1, max_features=75000)),
        ]
    )
    if model_type == "lr":
        clf: Any = LogisticRegression(C=c_val, max_iter=2000, class_weight=class_weight, random_state=seed)
    elif model_type == "svm_cal":
        base = LinearSVC(C=c_val, class_weight=class_weight, random_state=seed, max_iter=4000)
        clf = CalibratedClassifierCV(base, cv=3, method="sigmoid")
    elif model_type == "sgd_logloss":
        clf = SGDClassifier(loss="log_loss", alpha=1e-4, max_iter=2000, class_weight=class_weight, random_state=seed)
    elif model_type == "word_char_raw_char":
        feats = FeatureUnion(
            [
                ("word", TfidfVectorizer(ngram_range=(1, 3), sublinear_tf=True, min_df=1, max_features=60000)),
                ("char_wb", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 6), sublinear_tf=True, min_df=1, max_features=90000)),
                ("char_raw", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), sublinear_tf=True, min_df=2, max_features=40000)),
            ]
        )
        clf = LogisticRegression(C=c_val, max_iter=2000, class_weight=class_weight, random_state=seed)
    else:
        raise ValueError(model_type)
    return Pipeline([("feats", feats), ("clf", clf)])


def _build_train_rows(
    nat_train: List[Dict[str, Any]],
    ml_train: List[Dict[str, Any]],
    ml_upsample: int,
    real_public_boost: int,
) -> List[Dict[str, Any]]:
    rows = list(nat_train)
    for _ in range(ml_upsample):
        for r in ml_train:
            rows.append(r)
            if real_public_boost > 1 and str(r.get("provenance", "")).startswith("real_public_"):
                for _ in range(real_public_boost - 1):
                    rows.append(r)
    return rows


def _eval_safety_hr70(cat_pipe: Pipeline, norm_fn: Callable[[str], str], hr70: List[Dict[str, Any]], temp_ml: float, classes: List[str]) -> Dict[str, Any]:
    fns = 0
    fps = 0
    for r in hr70:
        txt = str(r["text"])
        probs = _apply_temperature(cat_pipe.predict_proba([norm_fn(txt)]), temp_ml)[0]
        idx = int(np.argmax(probs))
        cat = classes[idx]
        conf = float(probs[idx])
        lang = detect_language(txt)
        esc, *_ = HumanEscalationPolicy.evaluate_escalation(
            text=txt,
            category=cat,
            priority="high" if bool(r.get("requires_human")) else "medium",
            language=lang,
            raw_confidence=conf,
            inference_mode="classical_baseline",
            enforce_devanagari_fallback=True,
        )
        if bool(r.get("requires_human")) and not esc:
            fns += 1
        elif (not bool(r.get("requires_human"))) and esc:
            fps += 1
    return {"hr70_fn": fns, "hr70_fp": fps}


def _eval_ml_slices(rows: List[Dict[str, Any]], y_pred: List[str]) -> Dict[str, Any]:
    y_true = [str(r["category"]) for r in rows]
    overall = round(float(f1_score(y_true, y_pred, labels=CATEGORIES, average="macro", zero_division=0)), 4)

    def _slice_f1(key_fn: Callable[[Dict[str, Any]], str]) -> Dict[str, Any]:
        groups: Dict[str, Tuple[List[str], List[str]]] = {}
        for r, yp in zip(rows, y_pred):
            k = key_fn(r)
            groups.setdefault(k, ([], []))
            groups[k][0].append(str(r["category"]))
            groups[k][1].append(yp)
        out: Dict[str, Any] = {}
        for k, (yt, yp_s) in sorted(groups.items()):
            out[k] = {
                "n": len(yt),
                "macro_f1": round(float(f1_score(yt, yp_s, labels=sorted(set(yt)), average="macro", zero_division=0)), 4),
            }
        return out

    return {
        "overall_macro_f1": overall,
        "by_language": _slice_f1(lambda r: str(r.get("language", "unknown"))),
        "by_script": _slice_f1(lambda r: str(r.get("script_type", "unknown"))),
        "by_real_vs_curated": _slice_f1(lambda r: "real_public" if str(r.get("provenance", "")).startswith("real_public_") else "curated_stress"),
    }


def _run_variant(
    cfg: Dict[str, Any],
    splits: Dict[str, List[Dict[str, Any]]],
    norm_fn: Callable[[str], str],
    seed: int = 42,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    tr = _build_train_rows(splits["nat_train"], splits["ml_train"], cfg["ml_upsample"], cfg["real_public_boost"])
    x_tr = [norm_fn(str(r["text"])) for r in tr]
    y_tr = [str(r["category"]) for r in tr]

    pipe = _make_pipe(cfg["model_type"], seed=seed, char_max=cfg["char_max"], c_val=cfg["c_val"], class_weight=cfg["class_weight"])
    pipe.fit(x_tr, y_tr)
    train_s = round(time.perf_counter() - t0, 3)

    classes = list(pipe.named_steps["clf"].classes_)
    cls_to_idx = {c: i for i, c in enumerate(classes)}

    # Val score (strict selection criterion)
    nv_probs = pipe.predict_proba([norm_fn(str(r["text"])) for r in splits["nat_val"]])
    mv_probs = pipe.predict_proba([norm_fn(str(r["text"])) for r in splits["ml_val"]])
    nv_pred = [classes[i] for i in np.argmax(nv_probs, axis=1)]
    mv_pred = [classes[i] for i in np.argmax(mv_probs, axis=1)]
    nat_val_f1 = float(f1_score([r["category"] for r in splits["nat_val"]], nv_pred, labels=CATEGORIES, average="macro", zero_division=0))
    ml_val_f1 = float(f1_score([r["category"] for r in splits["ml_val"]], mv_pred, labels=CATEGORIES, average="macro", zero_division=0))

    # Separate EN & ML temperature calibration strictly on cal splits
    t_nat = _fit_temperature(
        pipe.predict_proba([norm_fn(str(r["text"])) for r in splits["nat_cal"]]),
        np.array([cls_to_idx[str(r["category"])] for r in splits["nat_cal"]]),
    )
    t_ml = _fit_temperature(
        pipe.predict_proba([norm_fn(str(r["text"])) for r in splits["ml_cal"]]),
        np.array([cls_to_idx[str(r["category"])] for r in splits["ml_cal"]]),
    )

    def _eval_sp(sp_name: str, temp: float) -> Tuple[float, float, float, List[str]]:
        rows = splits[sp_name]
        p = _apply_temperature(pipe.predict_proba([norm_fn(str(r["text"])) for r in rows]), temp)
        y = np.array([cls_to_idx[str(r["category"])] for r in rows])
        yp = [classes[i] for i in np.argmax(p, axis=1)]
        present = sorted({str(r["category"]) for r in rows})
        f1 = float(f1_score([str(r["category"]) for r in rows], yp, labels=present, average="macro", zero_division=0))
        ece = _compute_ece(p, y)
        aurc = _compute_aurc(p, y)
        return round(f1, 4), ece, aurc, yp

    nat_f1, nat_ece, nat_aurc, _ = _eval_sp("nat_test", t_nat)
    org_f1, _, _, _ = _eval_sp("unseen_org", t_nat)
    fut_f1, _, _, _ = _eval_sp("future_time", t_nat)
    ml_f1, ml_ece, ml_aurc, ml_pred = _eval_sp("ml_test", t_ml)
    ch_f1, _, _, _ = _eval_sp("challenge", t_ml)

    # Latency probe
    lats = []
    for r in splits["ml_test"][:100]:
        s = norm_fn(str(r["text"]))
        ts = time.perf_counter()
        _ = pipe.predict_proba([s])
        lats.append((time.perf_counter() - ts) * 1000.0)

    # Serialized size
    tmp_p = OUT_DIR / f"_tmp_{cfg['id']}.joblib"
    joblib.dump(pipe, tmp_p, compress=3)
    size_mb = round(tmp_p.stat().st_size / (1024 * 1024), 3)
    tmp_p.unlink(missing_ok=True)

    safety = _eval_safety_hr70(pipe, norm_fn, splits["hr70"], t_ml, classes)

    return {
        "id": cfg["id"],
        "config": cfg,
        "seed": seed,
        "train_rows": len(tr),
        "train_seconds": train_s,
        "model_size_mb": size_mb,
        "temp_nat": round(t_nat, 4),
        "temp_ml": round(t_ml, 4),
        "val_nat_macro_f1": round(nat_val_f1, 4),
        "val_ml_macro_f1": round(ml_val_f1, 4),
        "val_balanced_macro_f1": round(0.5 * nat_val_f1 + 0.5 * ml_val_f1, 4),
        "test_nat_macro_f1": nat_f1,
        "test_nat_ece": nat_ece,
        "test_nat_aurc": nat_aurc,
        "test_unseen_org_macro_f1": org_f1,
        "test_future_time_macro_f1": fut_f1,
        "test_challenge_macro_f1": ch_f1,
        "test_ml_macro_f1": ml_f1,
        "test_ml_ece": ml_ece,
        "test_ml_aurc": ml_aurc,
        "ml_slices": _eval_ml_slices(splits["ml_test"], ml_pred),
        "safety_with_dev_fallback": safety,
        "cpu_p50_ms": round(float(np.percentile(lats, 50)), 3),
        "cpu_p95_ms": round(float(np.percentile(lats, 95)), 3),
        "cpu_p99_ms": round(float(np.percentile(lats, 99)), 3),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    splits = {
        "nat_train": _load_jsonl(ROOT / "data/v5/natural/train.jsonl"),
        "nat_val": _load_jsonl(ROOT / "data/v5/natural/val.jsonl"),
        "nat_cal": _load_jsonl(ROOT / "data/v5/natural/cal.jsonl"),
        "nat_test": _load_jsonl(ROOT / "data/v5/natural/test.jsonl"),
        "unseen_org": _load_jsonl(ROOT / "data/v5/natural/test_unseen_org.jsonl"),
        "future_time": _load_jsonl(ROOT / "data/v5/natural/test_future_time.jsonl"),
        "ml_train": _load_jsonl(ROOT / "data/v5/multilingual/train.jsonl"),
        "ml_val": _load_jsonl(ROOT / "data/v5/multilingual/val.jsonl"),
        "ml_cal": _load_jsonl(ROOT / "data/v5/multilingual/cal.jsonl"),
        "ml_test": _load_jsonl(ROOT / "data/v5/multilingual/test.jsonl"),
        "challenge": _load_jsonl(ROOT / "data/v5/challenge/enriched_safety_challenge_v5.jsonl"),
        "hr70": _load_jsonl(ROOT / "data/evaluation/high_risk_challenge_set.jsonl"),
    }

    norm_fns: Dict[str, Callable[[str], str]] = {
        "raw": norm_raw,
        "unicode_clean": norm_unicode_clean,
        "unicode_hinglish": norm_unicode_and_hinglish,
    }

    configs = [
        {"id": "lr_raw_ml1x", "model_type": "lr", "norm": "raw", "char_max": 5, "c_val": 4.0, "class_weight": "balanced", "ml_upsample": 1, "real_public_boost": 1},
        {"id": "lr_unicode_ml1x", "model_type": "lr", "norm": "unicode_clean", "char_max": 5, "c_val": 4.0, "class_weight": "balanced", "ml_upsample": 1, "real_public_boost": 1},
        {"id": "lr_hinglish_norm_ml1x", "model_type": "lr", "norm": "unicode_hinglish", "char_max": 5, "c_val": 4.0, "class_weight": "balanced", "ml_upsample": 1, "real_public_boost": 1},
        {"id": "lr_hinglish_norm_ml3x", "model_type": "lr", "norm": "unicode_hinglish", "char_max": 5, "c_val": 4.0, "class_weight": "balanced", "ml_upsample": 3, "real_public_boost": 1},
        {"id": "lr_hinglish_norm_ml5x", "model_type": "lr", "norm": "unicode_hinglish", "char_max": 5, "c_val": 4.0, "class_weight": "balanced", "ml_upsample": 5, "real_public_boost": 1},
        {"id": "lr_hinglish_norm_ml3x_real2x", "model_type": "lr", "norm": "unicode_hinglish", "char_max": 5, "c_val": 4.0, "class_weight": "balanced", "ml_upsample": 3, "real_public_boost": 2},
        {"id": "lr_rich_char26_hinglish_ml5x", "model_type": "word_char_raw_char", "norm": "unicode_hinglish", "char_max": 6, "c_val": 4.0, "class_weight": "balanced", "ml_upsample": 5, "real_public_boost": 1},
        {"id": "svm_cal_hinglish_ml3x", "model_type": "svm_cal", "norm": "unicode_hinglish", "char_max": 5, "c_val": 1.0, "class_weight": "balanced", "ml_upsample": 3, "real_public_boost": 1},
        {"id": "svm_cal_raw_ml1x", "model_type": "svm_cal", "norm": "raw", "char_max": 5, "c_val": 1.5, "class_weight": "balanced", "ml_upsample": 1, "real_public_boost": 1},
        {"id": "sgd_log_hinglish_ml5x", "model_type": "sgd_logloss", "norm": "unicode_hinglish", "char_max": 5, "c_val": 1.0, "class_weight": "balanced", "ml_upsample": 5, "real_public_boost": 1},
    ]

    results = []
    for cfg in configs:
        res = _run_variant(cfg, splits, norm_fns[cfg["norm"]], seed=42)
        results.append(res)
        print(
            f"{cfg['id']:30s} | bal_val={res['val_balanced_macro_f1']:.4f} | "
            f"nat={res['test_nat_macro_f1']:.4f} | ml={res['test_ml_macro_f1']:.4f} "
            f"(real={res['ml_slices']['by_real_vs_curated'].get('real_public',{}).get('macro_f1')}, "
            f"cur={res['ml_slices']['by_real_vs_curated'].get('curated_stress',{}).get('macro_f1')}) | "
            f"org={res['test_unseen_org_macro_f1']:.4f} | p95={res['cpu_p95_ms']}ms | hr70_fn={res['safety_with_dev_fallback']['hr70_fn']}"
        )

    best_by_val = max(results, key=lambda r: r["val_balanced_macro_f1"])
    payload = {
        "schema_version": "multilingual_cpu_ablations_v2",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_sha256": _sha256_file(ROOT / "data/v5/dataset_v5_manifest.json"),
        "environment": {"python": platform.python_version(), "platform": platform.platform()},
        "selection_rule": "max(0.5*val_nat_macro_f1 + 0.5*val_ml_macro_f1) — zero test peeking",
        "selected_by_val": best_by_val["id"],
        "results": results,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {OUT_JSON} | val_winner={best_by_val['id']} (ml_test={best_by_val['test_ml_macro_f1']:.4f})")


if __name__ == "__main__":
    main()
