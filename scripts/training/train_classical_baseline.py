"""Reproducibly train & package an opt-in checksummed classical TF-IDF baseline.

Licensing safety:
- Default `--corpus commercial_subset` reads strictly from `data/v5_commercial_subset/`
  (excludes CC-BY-NC-SA-4.0 and LICENSE_UNVERIFIED records).
  Even so, `legal_counsel_signoff` remains PENDING_EXTERNAL_LEGAL_REVIEW, so artifacts
  are written to gitignored `models/classical_baseline/` and NOT published automatically.
- Optional `--corpus v5_research_only` reproduces full V5 research runs but stamps
  `distribution_status=BLOCKED_NON_COMMERCIAL_AND_UNVERIFIED_DATA` and
  `commercial_use_permitted=false` in the manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.commercial_guard import validate_commercial_corpus  # noqa: E402


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _make_feature_union() -> FeatureUnion:
    return FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    lowercase=True,
                    min_df=2,
                    max_features=40000,
                ),
            ),
            (
                "char_wb",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    sublinear_tf=True,
                    lowercase=True,
                    min_df=2,
                    max_features=60000,
                ),
            ),
        ]
    )


def _fit_temperature_on_probs(probs: np.ndarray, y_idx: np.ndarray) -> float:
    logp = np.log(np.clip(probs, 1e-12, 1.0))

    def nll(temp: float) -> float:
        scaled = logp / temp
        scaled = scaled - np.max(scaled, axis=1, keepdims=True)
        exps = np.exp(scaled)
        norm = exps / np.sum(exps, axis=1, keepdims=True)
        p_true = np.clip(norm[np.arange(len(y_idx)), y_idx], 1e-12, 1.0)
        return float(-np.mean(np.log(p_true)))

    res = minimize_scalar(nll, bounds=(0.25, 3.0), method="bounded")
    return round(float(res.x), 4) if res.success else 1.0


def _build_classifier(algorithm: str, c_val: float) -> Pipeline:
    if algorithm == "tfidf_word_char_lr":
        clf: Any = LogisticRegression(
            C=c_val,
            max_iter=2000,
            class_weight="balanced",
            random_state=42,
        )
    elif algorithm == "calibrated_linear_svm":
        base = LinearSVC(C=c_val, class_weight="balanced", random_state=42, max_iter=4000)
        clf = CalibratedClassifierCV(base, cv=3, method="sigmoid")
    else:
        raise ValueError(f"Unsupported algorithm: {algorithm}")
    return Pipeline([("features", _make_feature_union()), ("clf", clf)])


def _eval_split(
    cat_pipe: Pipeline,
    prio_pipe: Pipeline,
    rows: List[Dict[str, Any]],
) -> Dict[str, Any]:
    if not rows:
        return {"n": 0}
    texts = [str(r["text"]) for r in rows]
    y_cat = [str(r["category"]) for r in rows]
    y_prio = [str(r["priority"]) for r in rows]
    p_cat = list(cat_pipe.predict(texts))
    p_prio = list(prio_pipe.predict(texts))
    return {
        "n": len(rows),
        "category_accuracy": round(float(accuracy_score(y_cat, p_cat)), 4),
        "category_macro_f1": round(float(f1_score(y_cat, p_cat, average="macro", zero_division=0)), 4),
        "priority_macro_f1": round(float(f1_score(y_prio, p_prio, average="macro", zero_division=0)), 4),
    }


def _collect_splits(corpus: str, include_curated_ml: bool) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, str]]:
    base = ROOT / ("data/v5_commercial_subset" if corpus == "commercial_subset" else "data/v5")
    paths = {
        "train_nat": base / "natural/train.jsonl",
        "val_nat": base / "natural/val.jsonl",
        "cal_nat": base / "natural/cal.jsonl",
        "test_nat": base / "natural/test.jsonl",
        "test_unseen_org": base / "natural/test_unseen_org.jsonl",
        "test_future_time": base / "natural/test_future_time.jsonl",
        "train_ml": base / "multilingual/train.jsonl",
        "val_ml": base / "multilingual/val.jsonl",
        "cal_ml": base / "multilingual/cal.jsonl",
        "test_ml": base / "multilingual/test.jsonl",
    }
    splits = {k: _load_jsonl(p) for k, p in paths.items()}
    shas = {k: _sha256_file(p) for k, p in paths.items() if p.exists()}
    if not include_curated_ml and corpus == "commercial_subset":
        # Default commercial natural baseline excludes curated stress rows from train
        splits["train_ml"] = [
            r for r in splits["train_ml"] if r.get("provenance") != "curated_multilingual_stress_v5"
        ]
    return splits, shas


def main() -> int:
    parser = argparse.ArgumentParser(description="Train checksummed classical TF-IDF baseline for NEXUS-SLM.")
    parser.add_argument(
        "--corpus",
        choices=["commercial_subset", "v5_research_only"],
        default="commercial_subset",
        help="Training corpus (default: commercial_subset; excludes NC-SA & LICENSE_UNVERIFIED).",
    )
    parser.add_argument(
        "--algorithm",
        choices=["tfidf_word_char_lr", "calibrated_linear_svm"],
        default="tfidf_word_char_lr",
    )
    parser.add_argument("--include-curated-ml", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "models/classical_baseline")
    args = parser.parse_args()

    is_commercial_subset = args.corpus == "commercial_subset"
    license_audit: Dict[str, Any] = {"license_guard_verified": False}
    ledger_path = ROOT / "evidence" / "data_quality" / "commercial_rights_ledger.json"
    if is_commercial_subset:
        # Fail closed if any NC-SA, unverified, or provenance-free record enters the commercial corpus.
        corpus_check = validate_commercial_corpus(
            subset_dir=ROOT / "data" / "v5_commercial_subset",
            ledger_path=ledger_path,
            require_legal_signoff=False,
        )
        license_audit = {
            "license_guard_verified": bool(corpus_check["valid"]),
            "ledger_path": "evidence/data_quality/commercial_rights_ledger.json",
            "ledger_sha256": _sha256_file(ledger_path) if ledger_path.exists() else None,
            "verified_subset_rows": corpus_check["total_rows_verified"],
            "verified_provenance_counts": corpus_check["provenance_counts"],
            "legal_review_completed": bool(corpus_check["legal_review_completed"]),
        }

    splits, source_shas = _collect_splits(args.corpus, args.include_curated_ml)
    train_rows = splits["train_nat"] + (splits["train_ml"] if args.include_curated_ml or args.corpus == "v5_research_only" else [])
    val_rows = splits["val_nat"]
    cal_rows = splits["cal_nat"]

    train_texts = [str(r["text"]) for r in train_rows]
    train_cats = [str(r["category"]) for r in train_rows]
    train_prios = [str(r["priority"]) for r in train_rows]
    val_texts = [str(r["text"]) for r in val_rows]
    val_cats = [str(r["category"]) for r in val_rows]

    c_grid = [1.0, 2.0, 4.0, 5.0] if args.algorithm == "tfidf_word_char_lr" else [0.5, 1.0, 1.5, 2.0]
    best_c = c_grid[0]
    best_val_f1 = -1.0
    best_cat_pipe = None
    for c_val in c_grid:
        pipe = _build_classifier(args.algorithm, c_val)
        pipe.fit(train_texts, train_cats)
        preds = pipe.predict(val_texts)
        f1 = float(f1_score(val_cats, preds, average="macro", zero_division=0))
        if f1 > best_val_f1:
            best_val_f1 = f1
            best_c = c_val
            best_cat_pipe = pipe

    assert best_cat_pipe is not None
    prio_pipe = _build_classifier(args.algorithm, best_c)
    prio_pipe.fit(train_texts, train_prios)

    cat_classes = [str(c) for c in best_cat_pipe.named_steps["clf"].classes_]
    prio_classes = [str(c) for c in prio_pipe.named_steps["clf"].classes_]
    cat_to_idx = {c: i for i, c in enumerate(cat_classes)}
    prio_to_idx = {c: i for i, c in enumerate(prio_classes)}

    cal_texts = [str(r["text"]) for r in cal_rows]
    cal_cat_probs = best_cat_pipe.predict_proba(cal_texts)
    cal_cat_y = np.array([cat_to_idx[str(r["category"])] for r in cal_rows])
    temp_cat = _fit_temperature_on_probs(cal_cat_probs, cal_cat_y)

    cal_prio_probs = prio_pipe.predict_proba(cal_texts)
    cal_prio_y = np.array([prio_to_idx[str(r["priority"])] for r in cal_rows])
    temp_prio = _fit_temperature_on_probs(cal_prio_probs, cal_prio_y)

    # Single-sample latency probe (CPU)
    lat_samples: List[float] = []
    probe_texts = [str(r["text"]) for r in splits["test_nat"][:100]]
    for txt in probe_texts:
        t0 = time.perf_counter()
        _ = best_cat_pipe.predict_proba([txt])
        _ = prio_pipe.predict_proba([txt])
        lat_samples.append((time.perf_counter() - t0) * 1000.0)
    p50_ms = round(float(np.percentile(lat_samples, 50)), 3) if lat_samples else None
    p95_ms = round(float(np.percentile(lat_samples, 95)), 3) if lat_samples else None

    args.output_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = args.output_dir / "model.joblib"
    bundle = {
        "category_pipeline": best_cat_pipe,
        "priority_pipeline": prio_pipe,
        "category_classes": cat_classes,
        "priority_classes": prio_classes,
    }
    joblib.dump(bundle, artifact_path, compress=3)
    artifact_sha = _sha256_file(artifact_path)

    manifest = {
        "schema_version": "nexus_classical_baseline_manifest_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_version": f"nexus-{args.algorithm}-{args.corpus}",
        "algorithm": args.algorithm,
        "best_c": best_c,
        "training_corpus": args.corpus,
        "include_curated_ml_in_train": bool(args.include_curated_ml),
        "train_row_count": len(train_rows),
        "artifact_filename": "model.joblib",
        "artifact_size_bytes": artifact_path.stat().st_size,
        "artifact_sha256": artifact_sha,
        "temperature_category": temp_cat,
        "temperature_priority": temp_prio,
        "commercial_use_permitted": False,
        "distribution_status": (
            "PENDING_EXTERNAL_LEGAL_REVIEW"
            if is_commercial_subset
            else "BLOCKED_NON_COMMERCIAL_AND_UNVERIFIED_DATA"
        ),
        "legal_counsel_signoff": "PENDING_EXTERNAL_LEGAL_REVIEW",
        "license_audit": license_audit,
        "source_sha256": source_shas,
        "metrics": {
            "val_nat_macro_f1": round(best_val_f1, 4),
            "test_nat": _eval_split(best_cat_pipe, prio_pipe, splits["test_nat"]),
            "test_unseen_org": _eval_split(best_cat_pipe, prio_pipe, splits["test_unseen_org"]),
            "test_future_time": _eval_split(best_cat_pipe, prio_pipe, splits["test_future_time"]),
            "test_ml": _eval_split(best_cat_pipe, prio_pipe, splits["test_ml"]),
            "cpu_latency_p50_ms_n100": p50_ms,
            "cpu_latency_p95_ms_n100": p95_ms,
        },
    }
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
