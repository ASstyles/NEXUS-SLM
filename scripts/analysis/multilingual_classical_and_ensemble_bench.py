#!/usr/bin/env python3
"""Multilingual Classical/Ensemble CPU Benchmark, HF Tokenizer Audit & Live API Perf Closure.

Read-only with respect to frozen data/v5/* and experiments/five_seed_results.json.
Produces:
  1. evidence/multilingual_closure/model_and_perf_closure.json
  2. evidence/performance/live_closure_benchmark.json

Designed for laptop safety (CPU-only, low RAM, deterministic seeds, zero network access).
"""

from __future__ import annotations

import asyncio
import gc
import hashlib
import json
import math
import os
import platform
import re
import secrets
import statistics
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import psutil
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import Normalizer
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT_MODEL_JSON = ROOT / "evidence" / "multilingual_closure" / "model_and_perf_closure.json"
OUT_PERF_JSON = ROOT / "evidence" / "performance" / "live_closure_benchmark.json"

SEEDS: Tuple[int, ...] = (7, 42, 99, 1337, 2026)
WARMUP_PRED_CALLS = 20
TIMED_PRED_CALLS = 100
LATENCY_SAMPLE_SIZE = 30

_HINGLISH_MARKERS = frozenset(
    {
        "nahi",
        "nhi",
        "nai",
        "hai",
        "hain",
        "hua",
        "hui",
        "gaya",
        "gayi",
        "gya",
        "gyi",
        "karo",
        "kardo",
        "krdo",
        "kar",
        "mera",
        "meri",
        "mere",
        "paisa",
        "paise",
        "kat",
        "abhi",
        "tak",
        "bhi",
        "kya",
        "kaise",
        "mujhe",
        "mera",
        "aur",
        "par",
        "ko",
        "se",
        "ke",
        "ki",
        "ka",
        "mein",
        "hum",
        "aap",
        "kripya",
        "mila",
        "nahin",
        "bahut",
        "zyada",
        "jaldi",
        "baad",
        "pehle",
        "lekin",
        "agar",
        "wapas",
    }
)
_WORD_RE = re.compile(r"[a-z]+")
_NORM_RE = re.compile(r"[^\w\u0900-\u097F]+")
_WS_RE = re.compile(r"\s+")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _norm_text(text: str) -> str:
    return _WS_RE.sub(" ", _NORM_RE.sub(" ", text.lower())).strip()


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return round(float(sorted_vals[0]), 4)
    idx = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return round(float(sorted_vals[lo]), 4)
    frac = idx - lo
    return round(float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac), 4)


def _rss_mb() -> float:
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0), 2)


def _collect_env_info() -> Dict[str, Any]:
    import fastapi
    import httpx
    import scipy
    import sklearn
    import tokenizers
    import torch
    import transformers

    vm = psutil.virtual_memory()
    return {
        "python_version": sys.version.split()[0],
        "python_full": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count_logical": psutil.cpu_count(logical=True),
        "cpu_count_physical": psutil.cpu_count(logical=False),
        "ram_total_gb": round(vm.total / (1024.0**3), 2),
        "ram_available_gb": round(vm.available / (1024.0**3), 2),
        "cuda_available_in_venv": bool(torch.cuda.is_available()),
        "versions": {
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "tokenizers": tokenizers.__version__,
            "fastapi": fastapi.__version__,
            "httpx": httpx.__version__,
            "psutil": psutil.__version__,
        },
    }


# ---------------------------------------------------------------------------
# 1. HuggingFace Cache Snapshot Investigation & Exact Subword Tokenization
# ---------------------------------------------------------------------------
def _snapshot_inventory(model_cache_dir: Path) -> Dict[str, Any]:
    refs: Dict[str, str] = {}
    refs_dir = model_cache_dir / "refs"
    if refs_dir.exists():
        for p in sorted(refs_dir.rglob("*")):
            if p.is_file():
                rel = str(p.relative_to(refs_dir)).replace("\\", "/")
                refs[rel] = p.read_text(encoding="utf-8").strip()

    snapshots: Dict[str, Dict[str, int]] = {}
    snaps_dir = model_cache_dir / "snapshots"
    if snaps_dir.exists():
        for snap in sorted([d for d in snaps_dir.iterdir() if d.is_dir()]):
            files: Dict[str, int] = {}
            for fp in sorted(snap.iterdir()):
                if fp.is_file() or fp.is_symlink():
                    files[fp.name] = fp.stat().st_size
            snapshots[snap.name] = files

    no_exist: Dict[str, List[str]] = {}
    ne_dir = model_cache_dir / ".no_exist"
    if ne_dir.exists():
        for snap in sorted([d for d in ne_dir.iterdir() if d.is_dir()]):
            no_exist[snap.name] = sorted([fp.name for fp in snap.iterdir()])

    return {"refs": refs, "snapshots": snapshots, "no_exist_markers": no_exist}


def _select_main_snapshot_with_tokenizer(model_cache_dir: Path) -> Tuple[Optional[Path], str]:
    refs_main = model_cache_dir / "refs" / "main"
    snaps_dir = model_cache_dir / "snapshots"
    if refs_main.exists():
        rev = refs_main.read_text(encoding="utf-8").strip()
        cand = snaps_dir / rev
        if cand.is_dir() and ((cand / "tokenizer.json").exists() or (cand / "vocab.txt").exists()):
            return cand, "refs/main"
    if snaps_dir.exists():
        for cand in sorted([d for d in snaps_dir.iterdir() if d.is_dir()]):
            if (cand / "tokenizer.json").exists() or (cand / "vocab.txt").exists():
                return cand, "scan_with_tokenizer_files"
    return None, "not_found"


def _token_stats_for_text(tok: Any, text: str, *, is_raw_tokenizers: bool = False) -> Dict[str, Any]:
    if is_raw_tokenizers:
        enc = tok.encode(text)
        ids = enc.ids
        tokens = enc.tokens
        unk_id = tok.token_to_id("<unk>")
    else:
        enc = tok(text, add_special_tokens=True)
        ids = enc["input_ids"]
        tokens = tok.convert_ids_to_tokens(ids)
        unk_id = tok.unk_token_id
    unk_count = sum(1 for i in ids if unk_id is not None and i == unk_id)
    n_tok = len(ids)
    n_char = len(text)
    return {
        "char_count": n_char,
        "token_count": n_tok,
        "unk_count": unk_count,
        "unk_rate": round(unk_count / max(1, n_tok), 4),
        "chars_per_token": round(n_char / max(1, n_tok), 3),
        "tokens_preview": tokens[:40],
    }


def _run_hf_tokenizer_audit(
    hr70_rows: List[Dict[str, Any]],
    ml_test_rows: List[Dict[str, Any]],
) -> Dict[str, Any]:
    from tokenizers import Tokenizer as FastRawTokenizer
    from transformers import AutoTokenizer

    hub = Path.home() / ".cache" / "huggingface" / "hub"
    targets = {
        "l3cube-pune/hing-roberta": hub / "models--l3cube-pune--hing-roberta",
        "google/muril-base-cased": hub / "models--google--muril-base-cased",
    }

    native_hi = [r for r in hr70_rows if r.get("risk_type") == "native_hindi"]
    sample_texts: Dict[str, Dict[str, Any]] = {}
    for r in native_hi:
        sample_texts[r["id"]] = {
            "source": "hr70_challenge/native_hindi",
            "language": r["language"],
            "category": r["category"],
            "priority": r["priority"],
            "requires_human": bool(r["requires_human"]),
            "text": r["text"],
        }
    sample_texts["en_equiv_hrc056"] = {
        "source": "synthetic_english_gloss_of_hrc056",
        "language": "english",
        "category": "order_tracking",
        "priority": "medium",
        "requires_human": False,
        "text": "My parcel has been stuck at the same hub for the last five days.",
    }

    # Deterministic stratified sample from v5_multilingual_test (4 per script_type = 16 rows)
    for sc in ("latin", "devanagari", "romanized_hinglish", "mixed_script"):
        rows_sc = sorted(
            [r for r in ml_test_rows if r.get("script_type") == sc],
            key=lambda r: r["id"],
        )
        for r in rows_sc[:4]:
            sample_texts[r["id"]] = {
                "source": "v5_multilingual_test",
                "language": r["language"],
                "script_type": r.get("script_type"),
                "provenance": r.get("provenance"),
                "category": r["category"],
                "text": r["text"],
            }

    audit: Dict[str, Any] = {
        "root_cause_of_prior_failure": (
            "scripts/analysis/investigate_hrc056_and_preprocessing.py sorted HF snapshot directories "
            "by mtime descending and selected the auto-converted safetensors PR snapshots "
            "(refs/pr/2 cb17591d992503f44c432ca6e18fe58aa58458b4 for l3cube-pune/hing-roberta; "
            "refs/pr/3 f7203dddc4ea4df9606c03fa6e44c6534689f133 for google/muril-base-cased), "
            "which contain ONLY model.safetensors and NO config.json or tokenizer files. "
            "Both refs/main snapshots contain complete tokenizer assets (tokenizer.json for hing-roberta; "
            "vocab.txt + tokenizer_config.json for muril-base-cased) and load cleanly offline."
        ),
        "models": {},
        "sample_catalog_count": len(sample_texts),
        "hr70_native_hindi_count": len(native_hi),
    }

    for repo, cache_dir in targets.items():
        if not cache_dir.exists():
            audit["models"][repo] = {"available": False, "error": "cache_dir_missing"}
            continue
        inv = _snapshot_inventory(cache_dir)
        snap_path, sel_method = _select_main_snapshot_with_tokenizer(cache_dir)
        entry: Dict[str, Any] = {
            "cache_inventory": inv,
            "selected_snapshot": snap_path.name if snap_path else None,
            "selection_method": sel_method,
        }
        if snap_path is None:
            entry["available"] = False
            audit["models"][repo] = entry
            continue

        # Attempt AutoTokenizer.from_pretrained(..., local_files_only=True) first, plus direct fallback verification
        tok = None
        is_raw = False
        load_mode = ""
        auto_err: Optional[str] = None
        try:
            tok = AutoTokenizer.from_pretrained(
                str(snap_path),
                local_files_only=True,
                trust_remote_code=False,
                use_fast=True,
            )
            load_mode = "AutoTokenizer(use_fast=True, local_files_only=True)"
        except Exception as exc:
            auto_err = str(exc)
            tok_json = snap_path / "tokenizer.json"
            if tok_json.exists():
                tok = FastRawTokenizer.from_file(str(tok_json))
                is_raw = True
                load_mode = "tokenizers.Tokenizer.from_file(tokenizer.json)"

        if tok is None:
            entry["available"] = False
            entry["auto_tokenizer_error"] = auto_err
            audit["models"][repo] = entry
            continue

        entry["available"] = True
        entry["load_mode"] = load_mode
        entry["auto_tokenizer_error_if_any"] = auto_err
        entry["vocab_size"] = int(tok.get_vocab_size() if is_raw else len(tok))
        entry["unk_token_id"] = tok.token_to_id("<unk>") if is_raw else tok.unk_token_id

        # Exact per-sample metrics
        sample_results: Dict[str, Any] = {}
        for sid, meta in sample_texts.items():
            stats = _token_stats_for_text(tok, meta["text"], is_raw_tokenizers=is_raw)
            sample_results[sid] = {
                "source": meta["source"],
                "language": meta["language"],
                "script_type": meta.get("script_type"),
                "category": meta["category"],
                **stats,
            }
        entry["samples"] = sample_results

        # Aggregate exact stats over ALL 190 v5_multilingual_test rows by language and script_type
        all_stats = [
            (r, _token_stats_for_text(tok, r["text"], is_raw_tokenizers=is_raw))
            for r in ml_test_rows
        ]
        by_lang: Dict[str, Any] = {}
        for lang in ("english", "hindi", "hinglish"):
            sub = [s for r, s in all_stats if r["language"] == lang]
            total_tok = sum(s["token_count"] for s in sub)
            total_unk = sum(s["unk_count"] for s in sub)
            by_lang[lang] = {
                "n": len(sub),
                "mean_token_count": round(statistics.mean(s["token_count"] for s in sub), 2),
                "mean_chars_per_token": round(statistics.mean(s["chars_per_token"] for s in sub), 3),
                "total_tokens": total_tok,
                "total_unk": total_unk,
                "overall_unk_rate": round(total_unk / max(1, total_tok), 6),
            }
        by_script: Dict[str, Any] = {}
        for sc in ("latin", "devanagari", "romanized_hinglish", "mixed_script"):
            sub = [s for r, s in all_stats if r.get("script_type") == sc]
            if not sub:
                continue
            total_tok = sum(s["token_count"] for s in sub)
            total_unk = sum(s["unk_count"] for s in sub)
            by_script[sc] = {
                "n": len(sub),
                "mean_token_count": round(statistics.mean(s["token_count"] for s in sub), 2),
                "mean_chars_per_token": round(statistics.mean(s["chars_per_token"] for s in sub), 3),
                "total_tokens": total_tok,
                "total_unk": total_unk,
                "overall_unk_rate": round(total_unk / max(1, total_tok), 6),
            }
        entry["v5_multilingual_test_all190_summary"] = {
            "by_language": by_lang,
            "by_script_type": by_script,
        }
        audit["models"][repo] = entry

    return audit


# ---------------------------------------------------------------------------
# 2. Classical & Ensemble Benchmark on Frozen data/v5/
# ---------------------------------------------------------------------------
class ScriptProportionExtractor(BaseEstimator, TransformerMixin):
    """Deterministic, label-free Unicode script-proportion and lexical cue extractor."""

    def fit(self, X: Sequence[str], y: Any = None) -> "ScriptProportionExtractor":
        return self

    def transform(self, X: Sequence[str]) -> sparse.csr_matrix:
        rows: List[List[float]] = []
        for text in X:
            n_chars = len(text)
            deva = 0
            deva_marks = 0
            latin = 0
            digits = 0
            upper = 0
            excl = 0
            quest = 0
            for ch in text:
                cp = ord(ch)
                if 0x0900 <= cp <= 0x097F:
                    deva += 1
                    if 0x093C <= cp <= 0x094D or cp in (0x0901, 0x0902, 0x0903):
                        deva_marks += 1
                elif ("a" <= ch <= "z") or ("A" <= ch <= "Z"):
                    latin += 1
                    if "A" <= ch <= "Z":
                        upper += 1
                elif "0" <= ch <= "9":
                    digits += 1
                elif ch == "!":
                    excl += 1
                elif ch == "?":
                    quest += 1
            denom = float(max(1, deva + latin + digits))
            words = _WORD_RE.findall(text.lower())
            hg_hits = sum(1 for w in words if w in _HINGLISH_MARKERS)
            hg_ratio = float(hg_hits) / float(max(1, len(words)))
            rows.append(
                [
                    deva / denom,
                    latin / denom,
                    digits / denom,
                    deva_marks / float(max(1, deva)),
                    1.0 if (deva > 0 and latin > 0) else 0.0,
                    1.0 if (deva > 0 and latin == 0) else 0.0,
                    1.0 if (deva == 0 and latin > 0 and hg_hits > 0) else 0.0,
                    min(1.0, hg_ratio * 2.5),
                    upper / float(max(1, latin)),
                    min(1.0, excl / float(max(1, n_chars)) * 10.0),
                    min(1.0, quest / float(max(1, n_chars)) * 10.0),
                    min(1.0, math.log1p(n_chars) / math.log1p(1000.0)),
                ]
            )
        mat = sparse.csr_matrix(np.asarray(rows, dtype=np.float64))
        return Normalizer(norm="l2").fit_transform(mat)


class SoftVoteCalibratedEnsemble:
    """Shared-TF-IDF soft-voting ensemble averaging calibrated LR and calibrated LinearSVC."""

    def __init__(self, vectorizer: Any, seed: int = 42, c_lr: float = 3.0, c_svm: float = 1.0):
        self.vectorizer = vectorizer
        self.seed = seed
        self.c_lr = c_lr
        self.c_svm = c_svm
        self.classes_: np.ndarray = np.array([])
        self.lr_cal: Optional[CalibratedClassifierCV] = None
        self.svm_cal: Optional[CalibratedClassifierCV] = None

    def fit(self, X_text: Sequence[str], y: Sequence[str], sample_weight: Optional[np.ndarray] = None) -> "SoftVoteCalibratedEnsemble":
        X_mat = self.vectorizer.fit_transform(X_text)
        y_arr = np.asarray(y)
        skf_lr = StratifiedKFold(n_splits=3, shuffle=True, random_state=self.seed)
        skf_svm = StratifiedKFold(n_splits=3, shuffle=True, random_state=self.seed)
        base_lr = LogisticRegression(C=self.c_lr, max_iter=1000, class_weight="balanced", random_state=self.seed)
        base_svm = LinearSVC(C=self.c_svm, class_weight="balanced", random_state=self.seed, max_iter=3000)
        self.lr_cal = CalibratedClassifierCV(base_lr, cv=skf_lr, method="sigmoid")
        self.svm_cal = CalibratedClassifierCV(base_svm, cv=skf_svm, method="sigmoid")
        if sample_weight is not None:
            self.lr_cal.fit(X_mat, y_arr, sample_weight=sample_weight)
            self.svm_cal.fit(X_mat, y_arr, sample_weight=sample_weight)
        else:
            self.lr_cal.fit(X_mat, y_arr)
            self.svm_cal.fit(X_mat, y_arr)
        self.classes_ = self.lr_cal.classes_
        return self

    def predict_proba(self, X_text: Sequence[str]) -> np.ndarray:
        assert self.lr_cal is not None and self.svm_cal is not None
        X_mat = self.vectorizer.transform(X_text)
        p_lr = self.lr_cal.predict_proba(X_mat)
        p_svm = self.svm_cal.predict_proba(X_mat)
        if not np.array_equal(self.lr_cal.classes_, self.svm_cal.classes_):
            svm_idx = {c: i for i, c in enumerate(self.svm_cal.classes_)}
            p_svm = p_svm[:, [svm_idx[c] for c in self.lr_cal.classes_]]
        return 0.5 * (p_lr + p_svm)

    def predict(self, X_text: Sequence[str]) -> np.ndarray:
        probs = self.predict_proba(X_text)
        return self.classes_[np.argmax(probs, axis=1)]


def _make_word_vec() -> TfidfVectorizer:
    return TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=30000, sublinear_tf=True)


def _make_char_vec() -> TfidfVectorizer:
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, max_features=45000, sublinear_tf=True)


def _make_word_char_vec() -> FeatureUnion:
    return FeatureUnion([("word", _make_word_vec()), ("char", _make_char_vec())])


def _make_script_word_char_vec() -> FeatureUnion:
    return FeatureUnion(
        [
            ("word", _make_word_vec()),
            ("char", _make_char_vec()),
            ("script", ScriptProportionExtractor()),
        ]
    )


def _compute_ece_15(probs: np.ndarray, y_true: Sequence[str], classes: np.ndarray, n_bins: int = 15) -> Dict[str, float]:
    cls_to_idx = {str(c): i for i, c in enumerate(classes)}
    y_idx = np.asarray([cls_to_idx[str(lbl)] for lbl in y_true], dtype=np.int64)
    conf = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    correct = (preds == y_idx).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_idx)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf >= lo) & (conf <= hi) if i == 0 else (conf > lo) & (conf <= hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(correct[mask].mean()) - float(conf[mask].mean()))
    # Multi-class Brier score
    one_hot = np.zeros_like(probs, dtype=np.float64)
    one_hot[np.arange(n), y_idx] = 1.0
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))
    mean_conf = float(np.mean(conf))
    acc = float(np.mean(correct))
    return {
        "ece_15_bin": round(float(ece), 6),
        "brier_multiclass": round(brier, 6),
        "mean_confidence": round(mean_conf, 6),
        "confidence_minus_accuracy": round(mean_conf - acc, 6),
    }


def _eval_split(
    model: Any,
    rows: List[Dict[str, Any]],
    *,
    detailed_slices: bool = False,
) -> Dict[str, Any]:
    x_te = [r["text"] for r in rows]
    y_te = [r["category"] for r in rows]
    classes = np.asarray(model.classes_)
    probs = model.predict_proba(x_te)
    y_pred = [str(classes[i]) for i in np.argmax(probs, axis=1)]
    present_labels = sorted(set(y_te))

    out: Dict[str, Any] = {
        "n_samples": len(rows),
        "n_present_classes": len(present_labels),
        "overall_accuracy": round(float(accuracy_score(y_te, y_pred)), 4),
        "overall_macro_f1": round(float(f1_score(y_te, y_pred, labels=present_labels, average="macro", zero_division=0)), 4),
        "overall_weighted_f1": round(float(f1_score(y_te, y_pred, labels=present_labels, average="weighted", zero_division=0)), 4),
        **_compute_ece_15(probs, y_te, classes, n_bins=15),
    }

    if detailed_slices:
        by_lang: Dict[str, Any] = {}
        for lang in ("english", "hindi", "hinglish"):
            idx = [i for i, r in enumerate(rows) if r.get("language") == lang]
            if not idx:
                continue
            st = [y_te[i] for i in idx]
            sp = [y_pred[i] for i in idx]
            sl = sorted(set(st))
            by_lang[lang] = {
                "n": len(idx),
                "n_classes": len(sl),
                "accuracy": round(float(accuracy_score(st, sp)), 4),
                "macro_f1": round(float(f1_score(st, sp, labels=sl, average="macro", zero_division=0)), 4),
            }
        by_script: Dict[str, Any] = {}
        for sc in ("latin", "devanagari", "romanized_hinglish", "mixed_script"):
            idx = [i for i, r in enumerate(rows) if r.get("script_type") == sc]
            if not idx:
                continue
            st = [y_te[i] for i in idx]
            sp = [y_pred[i] for i in idx]
            sl = sorted(set(st))
            by_script[sc] = {
                "n": len(idx),
                "n_classes": len(sl),
                "accuracy": round(float(accuracy_score(st, sp)), 4),
                "macro_f1": round(float(f1_score(st, sp, labels=sl, average="macro", zero_division=0)), 4),
            }
        by_prov: Dict[str, Any] = {}
        for pkey, cond in (
            ("real_public_only", lambda r: str(r.get("provenance", "")).startswith("real_public")),
            ("curated_stress", lambda r: not str(r.get("provenance", "")).startswith("real_public")),
        ):
            idx = [i for i, r in enumerate(rows) if cond(r)]
            if not idx:
                continue
            st = [y_te[i] for i in idx]
            sp = [y_pred[i] for i in idx]
            sl = sorted(set(st))
            by_prov[pkey] = {
                "n": len(idx),
                "n_classes": len(sl),
                "accuracy": round(float(accuracy_score(st, sp)), 4),
                "macro_f1": round(float(f1_score(st, sp, labels=sl, average="macro", zero_division=0)), 4),
            }
        out["by_language"] = by_lang
        out["by_script_type"] = by_script
        out["by_provenance"] = by_prov

    return out


def _measure_single_ticket_latency(model: Any, sample_texts: List[str]) -> Dict[str, Any]:
    n_samples = len(sample_texts)
    for i in range(WARMUP_PRED_CALLS):
        _ = model.predict_proba([sample_texts[i % n_samples]])
    lat_ms: List[float] = []
    t_wall0 = time.perf_counter()
    for i in range(TIMED_PRED_CALLS):
        t0 = time.perf_counter()
        _ = model.predict_proba([sample_texts[i % n_samples]])
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
    wall_s = time.perf_counter() - t_wall0
    lat_sorted = sorted(lat_ms)
    return {
        "warmup_calls_excluded": WARMUP_PRED_CALLS,
        "timed_calls": TIMED_PRED_CALLS,
        "p50_ms": _percentile(lat_sorted, 50),
        "p95_ms": _percentile(lat_sorted, 95),
        "p99_ms": _percentile(lat_sorted, 99),
        "mean_ms": round(float(statistics.mean(lat_ms)), 4),
        "throughput_samples_per_sec": round(TIMED_PRED_CALLS / max(1e-9, wall_s), 2),
    }


def _verify_v5_manifest_and_zero_leakage(
    splits: Dict[str, List[Dict[str, Any]]],
    manifest_path: Path,
) -> Dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    key_map = {
        "nat_train": "natural_train",
        "ml_train": "ml_train",
        "v5_multilingual_test": "ml_test",
        "v5_natural_test": "natural_test",
        "v5_unseen_org": "natural_test_unseen_org",
        "v5_future_time": "natural_test_future_time",
    }
    sha_checks: Dict[str, Any] = {}
    all_sha_ok = True
    for k, mk in key_map.items():
        info = manifest["splits"][mk]
        fpath = ROOT / info["path"]
        actual = _sha256_file(fpath)
        ok = actual == info["sha256"]
        if not ok:
            all_sha_ok = False
        sha_checks[k] = {"path": info["path"], "count": len(splits[k]), "sha256_match": ok, "sha256": actual}

    train_rows = splits["nat_train"] + splits["ml_train"]
    train_ids = {r["id"] for r in train_rows}
    train_exact = {r["text"] for r in train_rows}
    train_norm = {_norm_text(r["text"]) for r in train_rows}

    collisions: Dict[str, Dict[str, int]] = {}
    total_collisions = 0
    for ek in ("v5_multilingual_test", "v5_natural_test", "v5_unseen_org", "v5_future_time"):
        er = splits[ek]
        c_id = sum(1 for r in er if r["id"] in train_ids)
        c_ex = sum(1 for r in er if r["text"] in train_exact)
        c_nm = sum(1 for r in er if _norm_text(r["text"]) in train_norm)
        total_collisions += c_id + c_ex + c_nm
        collisions[ek] = {"id_overlap": c_id, "exact_text_overlap": c_ex, "normalized_text_overlap": c_nm}

    return {
        "manifest_schema_version": manifest.get("schema_version"),
        "all_sha256_match": all_sha_ok,
        "sha256_checks": sha_checks,
        "zero_leakage_verified": total_collisions == 0,
        "train_eval_collisions": collisions,
    }


def _fit_and_eval_model(
    name: str,
    build_fn: Callable[[], Any],
    x_tr: List[str],
    y_tr: List[str],
    sample_weight: Optional[np.ndarray],
    eval_splits: Dict[str, List[Dict[str, Any]]],
    latency_samples: List[str],
    *,
    ml_weighting_mode: str,
    seed: int = 42,
    use_sample_weight_arg: bool = True,
) -> Dict[str, Any]:
    gc.collect()
    rss_before = _rss_mb()
    t0 = time.perf_counter()
    model = build_fn()
    if sample_weight is not None and use_sample_weight_arg:
        if isinstance(model, Pipeline):
            model.fit(x_tr, y_tr, clf__sample_weight=sample_weight)
        else:
            model.fit(x_tr, y_tr, sample_weight=sample_weight)
    else:
        model.fit(x_tr, y_tr)
    fit_sec = round(time.perf_counter() - t0, 4)

    eval_out: Dict[str, Any] = {}
    for sname, srows in eval_splits.items():
        eval_out[sname] = _eval_split(
            model,
            srows,
            detailed_slices=(sname == "v5_multilingual_test"),
        )
    latency = _measure_single_ticket_latency(model, latency_samples)
    rss_after = _rss_mb()

    del model
    gc.collect()
    return {
        "model_name": name,
        "seed": seed,
        "ml_weighting_mode": ml_weighting_mode,
        "train_row_count": len(x_tr),
        "fit_time_sec": fit_sec,
        "rss_before_mb": rss_before,
        "rss_after_mb": rss_after,
        "rss_delta_mb": round(rss_after - rss_before, 2),
        "latency_cpu_single_ticket": latency,
        "evaluations": eval_out,
    }


def _aggregate_5seed_sgd(seed_runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    def _ms(vals: List[float]) -> Dict[str, float]:
        return {
            "mean": round(float(statistics.mean(vals)), 4),
            "std": round(float(statistics.stdev(vals)) if len(vals) > 1 else 0.0, 4),
            "min": round(float(min(vals)), 4),
            "max": round(float(max(vals)), 4),
        }

    eval_summary: Dict[str, Any] = {}
    for sname in ("v5_multilingual_test", "v5_natural_test", "v5_unseen_org", "v5_future_time"):
        block: Dict[str, Any] = {
            "overall_accuracy": _ms([r["evaluations"][sname]["overall_accuracy"] for r in seed_runs]),
            "overall_macro_f1": _ms([r["evaluations"][sname]["overall_macro_f1"] for r in seed_runs]),
            "overall_weighted_f1": _ms([r["evaluations"][sname]["overall_weighted_f1"] for r in seed_runs]),
            "ece_15_bin": _ms([r["evaluations"][sname]["ece_15_bin"] for r in seed_runs]),
            "brier_multiclass": _ms([r["evaluations"][sname]["brier_multiclass"] for r in seed_runs]),
        }
        if sname == "v5_multilingual_test":
            block["by_language_macro_f1"] = {
                lang: _ms([r["evaluations"][sname]["by_language"][lang]["macro_f1"] for r in seed_runs])
                for lang in ("english", "hindi", "hinglish")
            }
            block["by_script_macro_f1"] = {
                sc: _ms([r["evaluations"][sname]["by_script_type"][sc]["macro_f1"] for r in seed_runs])
                for sc in ("latin", "devanagari", "romanized_hinglish", "mixed_script")
            }
            block["by_provenance_macro_f1"] = {
                pv: _ms([r["evaluations"][sname]["by_provenance"][pv]["macro_f1"] for r in seed_runs])
                for pv in ("real_public_only", "curated_stress")
            }
        eval_summary[sname] = block

    return {
        "model_name": "sgd_log_loss_5seed",
        "seeds": list(SEEDS),
        "ml_weighting_mode": "sample_weight_5x_ml_unique_rows",
        "fit_time_sec": _ms([r["fit_time_sec"] for r in seed_runs]),
        "rss_delta_mb": _ms([r["rss_delta_mb"] for r in seed_runs]),
        "latency_cpu_single_ticket": {
            "warmup_calls_excluded": WARMUP_PRED_CALLS,
            "timed_calls_per_seed": TIMED_PRED_CALLS,
            "p50_ms": _ms([r["latency_cpu_single_ticket"]["p50_ms"] for r in seed_runs]),
            "p95_ms": _ms([r["latency_cpu_single_ticket"]["p95_ms"] for r in seed_runs]),
            "p99_ms": _ms([r["latency_cpu_single_ticket"]["p99_ms"] for r in seed_runs]),
        },
        "evaluations_summary": eval_summary,
        "per_seed_runs": seed_runs,
    }


def _run_classical_benchmark(splits: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    nat_train = splits["nat_train"]
    ml_train = splits["ml_train"]
    eval_splits = {
        "v5_multilingual_test": splits["v5_multilingual_test"],
        "v5_natural_test": splits["v5_natural_test"],
        "v5_unseen_org": splits["v5_unseen_org"],
        "v5_future_time": splits["v5_future_time"],
    }

    # Build deterministic stratified EN/HI/HG latency sample (30 tickets from v5_multilingual_test)
    latency_samples: List[str] = []
    for lang in ("english", "hindi", "hinglish"):
        rows_l = sorted([r for r in splits["v5_multilingual_test"] if r["language"] == lang], key=lambda r: r["id"])
        latency_samples.extend([r["text"] for r in rows_l[:10]])

    # Unique training rows (prevents duplicate rows ever crossing internal StratifiedKFold calibration folds)
    unique_rows = nat_train + ml_train
    x_uniq = [r["text"] for r in unique_rows]
    y_uniq = [r["category"] for r in unique_rows]
    sw_1x = np.ones(len(unique_rows), dtype=np.float64)
    sw_5x = np.asarray(([1.0] * len(nat_train)) + ([5.0] * len(ml_train)), dtype=np.float64)

    # Also build 5x duplicated rows strictly as a diagnostic parity check vs sample_weight=5.0 for LR
    dup_rows = nat_train + (ml_train * 5)
    x_dup = [r["text"] for r in dup_rows]
    y_dup = [r["category"] for r in dup_rows]

    specs: List[Tuple[str, Callable[[], Any], List[str], List[str], Optional[np.ndarray], str, bool]] = [
        (
            "tfidf_word_lr_1x",
            lambda: Pipeline(
                [
                    ("tfidf", _make_word_vec()),
                    ("clf", LogisticRegression(C=3.0, max_iter=1000, class_weight="balanced", random_state=42)),
                ]
            ),
            x_uniq,
            y_uniq,
            sw_1x,
            "1x_ml_unique",
            True,
        ),
        (
            "tfidf_char_wb_lr_1x",
            lambda: Pipeline(
                [
                    ("tfidf", _make_char_vec()),
                    ("clf", LogisticRegression(C=3.0, max_iter=1000, class_weight="balanced", random_state=42)),
                ]
            ),
            x_uniq,
            y_uniq,
            sw_1x,
            "1x_ml_unique",
            True,
        ),
        (
            "tfidf_char_wb_lr_5x",
            lambda: Pipeline(
                [
                    ("tfidf", _make_char_vec()),
                    ("clf", LogisticRegression(C=3.0, max_iter=1000, class_weight="balanced", random_state=42)),
                ]
            ),
            x_uniq,
            y_uniq,
            sw_5x,
            "sample_weight_5x_ml_unique_rows",
            True,
        ),
        (
            "tfidf_word_char_lr_1x",
            lambda: Pipeline(
                [
                    ("tfidf", _make_word_char_vec()),
                    ("clf", LogisticRegression(C=3.0, max_iter=1000, class_weight="balanced", random_state=42)),
                ]
            ),
            x_uniq,
            y_uniq,
            sw_1x,
            "1x_ml_unique",
            True,
        ),
        (
            "tfidf_word_char_lr_5x",
            lambda: Pipeline(
                [
                    ("tfidf", _make_word_char_vec()),
                    ("clf", LogisticRegression(C=3.0, max_iter=1000, class_weight="balanced", random_state=42)),
                ]
            ),
            x_uniq,
            y_uniq,
            sw_5x,
            "sample_weight_5x_ml_unique_rows",
            True,
        ),
        (
            "tfidf_word_char_lr_5x_rowdup_parity",
            lambda: Pipeline(
                [
                    ("tfidf", _make_word_char_vec()),
                    ("clf", LogisticRegression(C=3.0, max_iter=1000, class_weight="balanced", random_state=42)),
                ]
            ),
            x_dup,
            y_dup,
            None,
            "5x_ml_row_duplication_parity_check",
            False,
        ),
        (
            "calibrated_linear_svm_1x",
            lambda: Pipeline(
                [
                    ("tfidf", _make_word_char_vec()),
                    (
                        "clf",
                        CalibratedClassifierCV(
                            LinearSVC(C=1.0, class_weight="balanced", random_state=42, max_iter=3000),
                            cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
                            method="sigmoid",
                        ),
                    ),
                ]
            ),
            x_uniq,
            y_uniq,
            sw_1x,
            "1x_ml_unique",
            True,
        ),
        (
            "calibrated_linear_svm_5x",
            lambda: Pipeline(
                [
                    ("tfidf", _make_word_char_vec()),
                    (
                        "clf",
                        CalibratedClassifierCV(
                            LinearSVC(C=1.0, class_weight="balanced", random_state=42, max_iter=3000),
                            cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
                            method="sigmoid",
                        ),
                    ),
                ]
            ),
            x_uniq,
            y_uniq,
            sw_5x,
            "sample_weight_5x_ml_unique_rows",
            True,
        ),
        (
            "soft_vote_lr_svm_ensemble_5x",
            lambda: SoftVoteCalibratedEnsemble(vectorizer=_make_word_char_vec(), seed=42, c_lr=3.0, c_svm=1.0),
            x_uniq,
            y_uniq,
            sw_5x,
            "sample_weight_5x_ml_unique_rows",
            True,
        ),
        (
            "script_aware_char_word_lr_5x",
            lambda: Pipeline(
                [
                    ("tfidf", _make_script_word_char_vec()),
                    ("clf", LogisticRegression(C=3.0, max_iter=1000, class_weight="balanced", random_state=42)),
                ]
            ),
            x_uniq,
            y_uniq,
            sw_5x,
            "sample_weight_5x_ml_unique_rows",
            True,
        ),
    ]

    single_models: List[Dict[str, Any]] = []
    for name, fn, x_tr, y_tr, sw, mode, use_sw in specs:
        print(f"  [bench] Running {name} ({mode})...")
        res = _fit_and_eval_model(
            name,
            fn,
            x_tr,
            y_tr,
            sw,
            eval_splits,
            latency_samples,
            ml_weighting_mode=mode,
            seed=42,
            use_sample_weight_arg=use_sw,
        )
        ml_m = res["evaluations"]["v5_multilingual_test"]
        print(
            f"    -> ml_test F1={ml_m['overall_macro_f1']:.4f} ECE={ml_m['ece_15_bin']:.4f} "
            f"nat_test F1={res['evaluations']['v5_natural_test']['overall_macro_f1']:.4f} "
            f"P50={res['latency_cpu_single_ticket']['p50_ms']:.3f}ms"
        )
        single_models.append(res)

    # 5-seed SGD log_loss benchmark
    sgd_runs: List[Dict[str, Any]] = []
    for seed in SEEDS:
        print(f"  [bench] Running sgd_log_loss_5seed seed={seed}...")
        res = _fit_and_eval_model(
            f"sgd_log_loss_seed_{seed}",
            lambda s=seed: Pipeline(
                [
                    ("tfidf", _make_word_char_vec()),
                    (
                        "clf",
                        SGDClassifier(
                            loss="log_loss",
                            alpha=1e-4,
                            max_iter=1000,
                            tol=1e-4,
                            class_weight="balanced",
                            random_state=s,
                        ),
                    ),
                ]
            ),
            x_uniq,
            y_uniq,
            sw_5x,
            eval_splits,
            latency_samples,
            ml_weighting_mode="sample_weight_5x_ml_unique_rows",
            seed=seed,
            use_sample_weight_arg=True,
        )
        ml_m = res["evaluations"]["v5_multilingual_test"]
        print(
            f"    -> ml_test F1={ml_m['overall_macro_f1']:.4f} ECE={ml_m['ece_15_bin']:.4f} "
            f"P50={res['latency_cpu_single_ticket']['p50_ms']:.3f}ms"
        )
        sgd_runs.append(res)

    sgd_agg = _aggregate_5seed_sgd(sgd_runs)
    print(
        f"  [sgd 5-seed] ml_test F1={sgd_agg['evaluations_summary']['v5_multilingual_test']['overall_macro_f1']['mean']:.4f}"
        f"±{sgd_agg['evaluations_summary']['v5_multilingual_test']['overall_macro_f1']['std']:.4f}"
    )

    return {
        "train_composition": {
            "nat_train": len(nat_train),
            "ml_train": len(ml_train),
            "unique_total": len(unique_rows),
            "dup_5x_total": len(dup_rows),
            "ml_5x_note": (
                "5x weighting uses sample_weight=5.0 on unique ml_train rows (1.0 on nat_train) "
                "so CalibratedClassifierCV internal 3-fold StratifiedKFold never leaks duplicated "
                "ml_train rows across train/calibration folds. tfidf_word_char_lr_5x_rowdup_parity "
                "is included as an explicit parity check against row duplication."
            ),
        },
        "eval_splits": {k: len(v) for k, v in eval_splits.items()},
        "metric_conventions": {
            "macro_f1": "unweighted macro F1 over classes present in each split's ground-truth labels (zero_division=0)",
            "provenance_real_public_only": "rows whose provenance starts with 'real_public'",
            "provenance_curated_stress": "rows whose provenance does NOT start with 'real_public'",
            "calibration": "15-bin Expected Calibration Error (ECE) on top-1 predicted class confidence + multiclass Brier score",
            "latency": f"single-ticket predict_proba CPU timing, {WARMUP_PRED_CALLS} warm-up excluded, n={TIMED_PRED_CALLS} timed calls cycling through {LATENCY_SAMPLE_SIZE} stratified EN/HI/HG tickets",
        },
        "models": single_models,
        "sgd_log_loss_5seed": sgd_agg,
    }


# ---------------------------------------------------------------------------
# 3. Live In-Process ASGI + SQLite WAL + PrivacyRedactor Performance Benchmark
# ---------------------------------------------------------------------------
async def _run_asgi_scenario(
    client: Any,
    name: str,
    concurrency: int,
    warmup_n: int,
    total_n: int,
    request_factory: Callable[[int], Tuple[str, str, Optional[Dict[str, Any]], Optional[Dict[str, str]]]],
) -> Dict[str, Any]:
    # Warm-up (excluded from metrics)
    for i in range(warmup_n):
        method, url, body, headers = request_factory(-(i + 1))
        await client.request(method, url, json=body, headers=headers)

    gc.collect()
    rss_before = _rss_mb()
    cpu_before = time.process_time()
    sem = asyncio.Semaphore(concurrency)
    lat_ms: List[float] = []
    errors = 0
    status_counts: Counter = Counter()

    async def _one(idx: int) -> None:
        nonlocal errors
        method, url, body, headers = request_factory(idx)
        async with sem:
            t0 = time.perf_counter()
            try:
                resp = await client.request(method, url, json=body, headers=headers)
                dt = (time.perf_counter() - t0) * 1000.0
                lat_ms.append(dt)
                status_counts[str(resp.status_code)] += 1
                if resp.status_code >= 400:
                    errors += 1
            except Exception:
                dt = (time.perf_counter() - t0) * 1000.0
                lat_ms.append(dt)
                status_counts["exception"] += 1
                errors += 1

    wall0 = time.perf_counter()
    await asyncio.gather(*[_one(i) for i in range(total_n)])
    wall_s = time.perf_counter() - wall0
    cpu_s = time.process_time() - cpu_before
    rss_after = _rss_mb()

    lat_sorted = sorted(lat_ms)
    return {
        "scenario": name,
        "concurrency": concurrency,
        "warmup_excluded": warmup_n,
        "requests": total_n,
        "wall_seconds": round(wall_s, 4),
        "cpu_seconds": round(cpu_s, 4),
        "throughput_req_per_sec": round(total_n / max(1e-9, wall_s), 2),
        "p50_ms": _percentile(lat_sorted, 50),
        "p95_ms": _percentile(lat_sorted, 95),
        "p99_ms": _percentile(lat_sorted, 99),
        "mean_ms": round(float(statistics.mean(lat_ms)), 4),
        "max_ms": round(float(max(lat_ms)), 4),
        "error_count": errors,
        "error_rate": round(errors / max(1, total_n), 6),
        "status_counts": dict(status_counts),
        "rss_before_mb": rss_before,
        "rss_after_mb": rss_after,
        "rss_delta_mb": round(rss_after - rss_before, 2),
    }


def _bench_privacy_redactor() -> Dict[str, Any]:
    from src.pilot.privacy_redactor import MAX_REDACTION_INPUT_CHARS, PrivacyRedactor

    normal_ticket = (
        "Name: Ravi Sharma. My UPI ravi.sharma@okaxis and card 4111-1111-1111-1234 cvv 456 failed. "
        "Email ravi@example.com phone +91 9876543210 PAN ABCDE1234F IFSC HDFC0001234 "
        "Aadhaar 2345 6789 0123 OTP is 482910 password=SecretPass! "
        "Mera payment kat gaya par order confirm nahi hua. https://example.com/inv?id=1"
    )
    cases: Dict[str, Tuple[str, int, int]] = {
        "normal_multi_pii_en_hinglish": (normal_ticket, 10, 100),
        "adversarial_99k_repeated_otp_no_digits": (("otp " * 24950)[:99900], 2, 15),
        "adversarial_99k_repeated_account_labels": (("account_id " * 9080)[:99900], 2, 15),
        "adversarial_99k_repeated_digits_spaces": (("1234 " * 19980)[:99900], 2, 15),
        "adversarial_99k_repeated_emails_and_urls": (
            ("user@example.com https://a.b/c " * 3440)[:99900],
            2,
            15,
        ),
        "adversarial_99k_mixed_pii_boundaries": (
            (normal_ticket + " " + ("ordinary ticket body text " * 3830))[:99900],
            2,
            15,
        ),
    }

    results: List[Dict[str, Any]] = []
    for cname, (payload, warmup_n, timed_n) in cases.items():
        for _ in range(warmup_n):
            PrivacyRedactor.redact_sensitive_data(payload)
        gc.collect()
        rss_before = _rss_mb()
        lat_ms: List[float] = []
        red_total = 0
        wall0 = time.perf_counter()
        for _ in range(timed_n):
            t0 = time.perf_counter()
            _, counts = PrivacyRedactor.redact_sensitive_data(payload)
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            red_total = sum(counts.values())
        wall_s = time.perf_counter() - wall0
        rss_after = _rss_mb()
        lat_sorted = sorted(lat_ms)
        results.append(
            {
                "case": cname,
                "input_chars": len(payload),
                "warmup_excluded": warmup_n,
                "iterations": timed_n,
                "redactions_per_call": red_total,
                "p50_ms": _percentile(lat_sorted, 50),
                "p95_ms": _percentile(lat_sorted, 95),
                "p99_ms": _percentile(lat_sorted, 99),
                "mean_ms": round(float(statistics.mean(lat_ms)), 4),
                "max_ms": round(float(max(lat_ms)), 4),
                "throughput_calls_per_sec": round(timed_n / max(1e-9, wall_s), 2),
                "rss_before_mb": rss_before,
                "rss_after_mb": rss_after,
                "rss_delta_mb": round(rss_after - rss_before, 2),
            }
        )

    # Verify fail-closed bound above MAX_REDACTION_INPUT_CHARS
    oversize_payload = "a" * (MAX_REDACTION_INPUT_CHARS + 1)
    t0 = time.perf_counter()
    fail_closed_raised = False
    try:
        PrivacyRedactor.redact_sensitive_data(oversize_payload)
    except ValueError:
        fail_closed_raised = True
    fail_closed_ms = round((time.perf_counter() - t0) * 1000.0, 4)

    return {
        "max_redaction_input_chars": MAX_REDACTION_INPUT_CHARS,
        "fail_closed_over_limit_check": {
            "input_chars": len(oversize_payload),
            "raised_value_error": fail_closed_raised,
            "latency_ms": fail_closed_ms,
        },
        "cases": results,
    }


def _run_live_perf_benchmark(env_info: Dict[str, Any]) -> Dict[str, Any]:
    import httpx

    admin_key = secrets.token_urlsafe(32)
    hmac_salt = secrets.token_urlsafe(32)

    with tempfile.TemporaryDirectory(prefix="nexus_perf_closure_") as tmpdir:
        tmp = Path(tmpdir)
        shadow_dir = tmp / "shadow"
        shadow_dir.mkdir(parents=True, exist_ok=True)
        telemetry_file = tmp / "telemetry.jsonl"

        os.environ["NEXUS_FALLBACK_ONLY"] = "true"
        os.environ["NEXUS_STRICT_NEURAL_MODE"] = "false"
        os.environ["NEXUS_ENFORCE_ADMIN_AUTH"] = "true"
        os.environ["NEXUS_ADMIN_KEY"] = admin_key
        os.environ["NEXUS_RATE_LIMIT_PER_MINUTE"] = "10000"
        os.environ["NEXUS_PILOT_ENVIRONMENT_MODE"] = "LOCAL_SIMULATION"
        os.environ["NEXUS_PILOT_HMAC_SALT"] = hmac_salt
        os.environ["NEXUS_SHADOW_LOG_DIR"] = str(shadow_dir)
        os.environ["NEXUS_TELEMETRY_LOG_FILE"] = str(telemetry_file)

        # Reset cached singletons cleanly before importing app
        from src.utils import config as cfg_mod

        if hasattr(cfg_mod, "_config_instance"):
            cfg_mod._config_instance = None

        import api.main as api_main
        import api.shadow as api_shadow
        from monitoring.telemetry import TelemetryLogger
        from src.pilot.shadow_pipeline import ShadowPipeline

        # Ensure app runtime state is isolated to temp files and fallback mode
        api_main._commit_model_state("heuristic-fallback-closure-bench", None)
        api_main.telemetry = TelemetryLogger(log_file=str(telemetry_file))
        pipe = ShadowPipeline(
            predictor_fn=None,
            audit_log_path=str(shadow_dir / "shadow_escalations.jsonl"),
            predictions_log_path=str(shadow_dir / "shadow_predictions.jsonl"),
            reviews_log_path=str(shadow_dir / "shadow_reviews.jsonl"),
            db_path=str(shadow_dir / "shadow_store.sqlite3"),
            pseudonymize=True,
            hmac_salt=hmac_salt,
            environment_mode="LOCAL_SIMULATION",
            authorization_granted=False,
        )
        api_shadow.set_shadow_pipeline(pipe)
        api_shadow.set_shadow_predictor_resolver(lambda: None)

        # Ensure clean ASGI middleware build by running one dummy health call inside async runner
        tickets = [
            "I was charged twice for my monthly subscription and need a refund urgently.",
            "मेरा पार्सल पिछले पांच दिनों से एक ही हब पर अटका हुआ है।",
            "Mera payment kat gaya account se but order confirm nahi hua please help.",
        ]
        auth_headers = {"Authorization": f"Bearer {admin_key}"}

        async def _execute_all() -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
            transport = httpx.ASGITransport(app=api_main.app)
            scenarios: List[Dict[str, Any]] = []
            async with httpx.AsyncClient(transport=transport, base_url="http://nexus-bench.local") as client:
                # Prime middleware stack, then raise SlidingWindowRateLimiter cap if attached
                await client.get("/health")
                cur = api_main.app.middleware_stack
                while cur is not None:
                    rl = getattr(cur, "rate_limiter", None)
                    if rl is not None and hasattr(rl, "reset_state"):
                        rl.reset_state(limit_per_minute=10000)
                        break
                    cur = getattr(cur, "app", None)

                for conc in (1, 4):
                    print(f"  [asgi] GET /health c={conc}...")
                    scenarios.append(
                        await _run_asgi_scenario(
                            client,
                            f"get_health_c{conc}",
                            concurrency=conc,
                            warmup_n=10,
                            total_n=60,
                            request_factory=lambda _i: ("GET", "/health", None, None),
                        )
                    )
                    print(f"  [asgi] POST /predict fallback (EN/HI/HG) c={conc}...")
                    scenarios.append(
                        await _run_asgi_scenario(
                            client,
                            f"post_predict_fallback_en_hi_hg_c{conc}",
                            concurrency=conc,
                            warmup_n=9,
                            total_n=60,
                            request_factory=lambda i: (
                                "POST",
                                "/predict",
                                {"ticket": tickets[abs(i) % len(tickets)]},
                                None,
                            ),
                        )
                    )
                    print(f"  [asgi] POST /shadow/ingest local SQLite WAL c={conc}...")
                    tag = f"c{conc}"
                    scenarios.append(
                        await _run_asgi_scenario(
                            client,
                            f"post_shadow_ingest_local_sqlite_wal_c{conc}",
                            concurrency=conc,
                            warmup_n=6,
                            total_n=40,
                            request_factory=lambda i, t=tag: (
                                "POST",
                                "/shadow/ingest",
                                {
                                    "ticket_id": f"bench_{t}_{i}_{secrets.token_hex(3)}",
                                    "text": tickets[abs(i) % len(tickets)],
                                    "idempotency_key": f"idem_{t}_{i}_{secrets.token_hex(6)}",
                                    "process_immediately": True,
                                },
                                auth_headers,
                            ),
                        )
                    )

                chain_ok = pipe.verify_audit_chain()
            return scenarios, chain_ok

        scenarios, audit_chain = asyncio.run(_execute_all())
        sqlite_wal_check = {}
        try:
            with pipe._connect() as conn:
                jm = conn.execute("PRAGMA journal_mode;").fetchone()[0]
                cnt = conn.execute("SELECT COUNT(*) FROM shadow_predictions;").fetchone()[0]
                sqlite_wal_check = {
                    "journal_mode": str(jm),
                    "persisted_prediction_rows": int(cnt),
                    "audit_chain_verification": audit_chain,
                }
        finally:
            api_shadow.reset_shadow_pipeline()
            api_shadow.set_shadow_predictor_resolver(None)

    print("  [redactor] Benchmarking PrivacyRedactor worst-case inputs...")
    redactor_bench = _bench_privacy_redactor()

    return {
        "schema_version": "nexus_live_closure_benchmark_v1",
        "generated_at_utc": _utc_now(),
        "measurement_scope": "local_in_process_asgi_sqlite_wal_and_privacy_redactor_cpu_benchmark",
        "disclaimer": (
            "Measured locally via httpx.AsyncClient(ASGITransport) on CPU with isolated temp SQLite WAL "
            "and heuristic fallback mode (NEXUS_FALLBACK_ONLY=true). Not a networked multi-node production SLA."
        ),
        "environment": env_info,
        "warmup_and_concurrency_policy": {
            "get_health": {"warmup_excluded": 10, "timed_requests": 60, "concurrencies": [1, 4]},
            "post_predict_fallback": {"warmup_excluded": 9, "timed_requests": 60, "concurrencies": [1, 4], "languages": ["english", "hindi", "hinglish"]},
            "post_shadow_ingest": {"warmup_excluded": 6, "timed_requests": 40, "concurrencies": [1, 4], "mode": "LOCAL_SIMULATION", "process_immediately": True, "sqlite_wal": True},
            "rate_limiter_limit_per_minute_for_bench": 10000,
            "admin_auth_enforced": True,
        },
        "asgi_scenarios": scenarios,
        "sqlite_wal_integrity": sqlite_wal_check,
        "privacy_redactor_benchmark": redactor_bench,
    }


def main() -> None:
    t_start = time.perf_counter()
    env_info = _collect_env_info()
    print("Environment:", json.dumps(env_info["versions"]))

    splits = {
        "nat_train": _load_jsonl(ROOT / "data/v5/natural/train.jsonl"),
        "ml_train": _load_jsonl(ROOT / "data/v5/multilingual/train.jsonl"),
        "v5_multilingual_test": _load_jsonl(ROOT / "data/v5/multilingual/test.jsonl"),
        "v5_natural_test": _load_jsonl(ROOT / "data/v5/natural/test.jsonl"),
        "v5_unseen_org": _load_jsonl(ROOT / "data/v5/natural/test_unseen_org.jsonl"),
        "v5_future_time": _load_jsonl(ROOT / "data/v5/natural/test_future_time.jsonl"),
    }
    hr70 = _load_jsonl(ROOT / "data/evaluation/high_risk_challenge_set.jsonl")

    print("\n[1/4] Verifying frozen data/v5/ SHA-256 & zero leakage...")
    integrity = _verify_v5_manifest_and_zero_leakage(splits, ROOT / "data/v5/dataset_v5_manifest.json")
    print("  SHA-256 OK:", integrity["all_sha256_match"], "| Zero leakage:", integrity["zero_leakage_verified"])
    if not integrity["all_sha256_match"] or not integrity["zero_leakage_verified"]:
        raise RuntimeError(f"Frozen data integrity/leakage check failed: {integrity}")

    print("\n[2/4] Auditing cached HF tokenizers (hing-roberta, muril-base-cased)...")
    hf_audit = _run_hf_tokenizer_audit(hr70, splits["v5_multilingual_test"])
    for repo, info in hf_audit["models"].items():
        if info.get("available"):
            h = info["samples"]["hrc_056"]
            print(f"  {repo} [{info['selected_snapshot']}]: hrc_056 tok={h['token_count']} unk={h['unk_count']} ({h['unk_rate']})")
        else:
            print(f"  {repo}: UNAVAILABLE ({info.get('auto_tokenizer_error')})")

    print("\n[3/4] Running classical & ensemble CPU benchmark...")
    classical_bench = _run_classical_benchmark(splits)

    OUT_MODEL_JSON.parent.mkdir(parents=True, exist_ok=True)
    model_report = {
        "schema_version": "nexus_model_and_perf_closure_v1",
        "generated_at_utc": _utc_now(),
        "environment": env_info,
        "data_integrity_and_leakage_audit": integrity,
        "hf_tokenizer_audit": hf_audit,
        "classical_and_ensemble_benchmark": classical_bench,
    }
    OUT_MODEL_JSON.write_text(json.dumps(model_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"  Wrote {OUT_MODEL_JSON}")

    print("\n[4/4] Running FastAPI ASGI + SQLite WAL + PrivacyRedactor benchmark...")
    perf_report = _run_live_perf_benchmark(env_info)
    OUT_PERF_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_PERF_JSON.write_text(json.dumps(perf_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"  Wrote {OUT_PERF_JSON}")

    for sc in perf_report["asgi_scenarios"]:
        print(
            f"  {sc['scenario']:42s} rps={sc['throughput_req_per_sec']:7.2f} "
            f"P50={sc['p50_ms']:6.2f}ms P95={sc['p95_ms']:6.2f}ms P99={sc['p99_ms']:6.2f}ms err={sc['error_count']}"
        )

    print(f"\nCompleted in {time.perf_counter() - t_start:.2f}s")


if __name__ == "__main__":
    main()
