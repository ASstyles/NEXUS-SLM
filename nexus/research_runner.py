"""Controlled Multilingual Neural Research & Benchmarking Runner for NEXUS-SLM.

Executes reproducible, zero-leakage GPU/CPU experiments under strict pre-registered
splits (`train`, `val` tuning/early-stop, `cal` temperature scaling, locked `test`):
  1. Tokenizer fertility, truncation & max sequence length (64/128/256/512) study
  2. Classical + Single-Stream Multilingual Encoders + Proposed Dual-Stream Model Ladder
  3. Controlled Ablations (Fusion: concat/gated/attention/residual; Components: full/
     encoder_only/+char/+script/char_script; Regimes: frozen/LoRA/full-FT/class-balanced/
     hard-negative/DAPT MLM; Learning curves 10%/25%/50%/75%/100%)
  4. Multi-seed runs ([42, 1337, 2026, 7, 99]) + true end-to-end CPU latency & RSS profiling
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import psutil
import torch
import torch.nn.functional as F
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC
from torch.utils.data import DataLoader, Dataset

from nexus.statistical_validation import evaluate_full_prediction_bundle
from src.inference.parser import OutputParser
from src.inference.policy import HumanEscalationPolicy
from src.inference.rules import detect_language, get_fallback_prediction
from src.utils.seeding import (
    configure_deterministic_seeds,
    make_dataloader_worker_init_fn,
    make_python_rng,
    make_torch_generator,
)
from src.models.multilingual_dual_stream import (
    ScriptAwareDualStreamClassifier,
    encode_unicode_chars_batch,
    encode_utf8_bytes_batch,
    extract_script_linguistic_features,
    fit_temperature_scaler,
)
from src.utils.constants import CATEGORIES, PRIORITIES
from src.utils.hashing import sha256_canonical_lf, sha256_raw

ROOT = Path(__file__).resolve().parents[1]

CAT_TO_IDX = {c: i for i, c in enumerate(CATEGORIES)}
PRIO_TO_IDX = {p: i for i, p in enumerate(PRIORITIES)}

ENCODER_REGISTRY: Dict[str, Dict[str, str]] = {
    "distil_mbert": {"repo": "distilbert/distilbert-base-multilingual-cased", "label": "Distil-mBERT (135M, Apache-2.0)"},
    "mbert": {"repo": "google-bert/bert-base-multilingual-cased", "label": "mBERT (178M, Apache-2.0)"},
    "hing_roberta": {"repo": "l3cube-pune/hing-roberta", "label": "HingRoBERTa (278M, CC-BY-4.0)"},
    "muril": {"repo": "google/muril-base-cased", "label": "MuRIL (238M, Apache-2.0, preprint)"},
    "indicbert_v2": {"repo": "ai4bharat/IndicBERTv2-MLM-only", "label": "IndicBERTv2 (278M, MIT)"},
    "xlmr": {"repo": "FacebookAI/xlm-roberta-base", "label": "XLM-RoBERTa (278M, MIT)"},
}

FIVE_SEEDS = [42, 1337, 2026, 7, 99]


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.exists():
        return rows
    with open(path, encoding="utf-8") as f:
        for ln in f:
            s = ln.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def resolve_cached_hf_snapshot(repo_id: str) -> Optional[str]:
    """Return local cached snapshot path if fully cached with config + weights, else None."""
    hub_dir = Path.home() / ".cache/huggingface/hub" / f"models--{repo_id.replace('/', '--')}" / "snapshots"
    if not hub_dir.exists():
        return None
    for snap in sorted(hub_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if (snap / "config.json").exists() and (
            (snap / "model.safetensors").exists()
            or (snap / "pytorch_model.bin").exists()
            or (snap / "model.safetensors.index.json").exists()
        ):
            return str(snap)
    return None


def _resolve_hf_source(repo_id: str, allow_download: bool = False) -> Tuple[Optional[str], bool, Optional[str]]:
    """Return (source_path_or_repo, local_files_only, revision_hint) for HF loading."""
    from src.models.loader import resolve_hf_revision

    snap = resolve_cached_hf_snapshot(repo_id)
    if snap:
        return snap, True, Path(snap).name
    if allow_download:
        pinned_rev = resolve_hf_revision(repo_id)
        if not pinned_rev:
            raise ValueError(
                f"Refusing unpinned remote HF download for '{repo_id}'. "
                "Add a verified 40-char commit SHA to src.models.loader.KNOWN_PINNED_HF_REVISIONS."
            )
        return repo_id, False, pinned_rev
    return None, True, None


def _from_pretrained_safe(
    factory: Any,
    source: str,
    *,
    local_files_only: bool,
    revision: Optional[str] = None,
    torch_dtype: Any = None,
    **extra: Any,
) -> Any:
    """Load HF config/tokenizer/model cleanly across transformers 4.x/5.x with trust_remote_code=False."""
    kwargs: Dict[str, Any] = {
        "local_files_only": local_files_only,
        "trust_remote_code": False,
        **extra,
    }
    if not local_files_only:
        from src.models.loader import resolve_hf_revision

        eff_rev = revision or resolve_hf_revision(source)
        if not eff_rev:
            raise ValueError(f"Refusing unpinned remote HF load for '{source}' (no pinned revision).")
        kwargs["revision"] = eff_rev
    elif revision:
        kwargs["revision"] = revision
    if torch_dtype is not None:
        try:
            return factory.from_pretrained(source, dtype=torch_dtype, **kwargs)
        except TypeError:
            return factory.from_pretrained(source, torch_dtype=torch_dtype, **kwargs)
    return factory.from_pretrained(source, **kwargs)


def _load_validated_tokenizer(
    factory: Any,
    source: str,
    *,
    local_files_only: bool,
    revision: Optional[str] = None,
) -> Any:
    """Load tokenizer safely and guard against transformers 5.x degenerate vocab_size=5 bugs."""
    tok = _from_pretrained_safe(factory, source, local_files_only=local_files_only, revision=revision)
    if len(tok) < 1000:
        tok_slow = _from_pretrained_safe(
            factory, source, local_files_only=local_files_only, revision=revision, use_fast=False
        )
        if len(tok_slow) >= 1000:
            return tok_slow
        raise RuntimeError(
            f"Degenerate tokenizer vocab_size={len(tok)} loaded for '{source}'; "
            "expected >=1000 tokens (pin transformers==4.57.6 if using transformers 5.x)."
        )
    return tok


def _compute_binary_risk_metrics(y_risk: np.ndarray, risk_probs: np.ndarray) -> Dict[str, Any]:
    """Compute risk-head separation & threshold@0.5 calibration metrics cleanly."""
    y_bin = (np.asarray(y_risk) >= 0.5).astype(int)
    probs = np.clip(np.asarray(risk_probs, dtype=np.float64), 0.0, 1.0)
    n_pos = int(y_bin.sum())
    n_neg = int(len(y_bin) - n_pos)
    preds = (probs >= 0.5).astype(int)
    tp = int(((preds == 1) & (y_bin == 1)).sum())
    fp = int(((preds == 1) & (y_bin == 0)).sum())
    fn = int(((preds == 0) & (y_bin == 1)).sum())
    roc_auc: Optional[float] = None
    if n_pos > 0 and n_neg > 0:
        from sklearn.metrics import roc_auc_score
        roc_auc = round(float(roc_auc_score(y_bin, probs)), 4)
    return {
        "risk_support_pos": n_pos,
        "risk_support_neg": n_neg,
        "risk_recall_at_05": round(tp / max(1, tp + fn), 4) if (tp + fn) else None,
        "risk_fpr_at_05": round(fp / max(1, n_neg), 4) if n_neg else None,
        "risk_roc_auc": roc_auc,
        "risk_brier": round(float(np.mean((probs - y_bin) ** 2)), 4) if len(y_bin) else None,
    }


_STRUCTURED_PARSER = OutputParser()


def _validate_structured_outputs(
    pred_cats: Sequence[str],
    pred_prios: Sequence[str],
    pred_langs: Sequence[str],
    pred_escs: Sequence[bool],
) -> List[bool]:
    flags: List[bool] = []
    for c, p, lg, e in zip(pred_cats, pred_prios, pred_langs, pred_escs):
        payload = json.dumps({
            "category": c,
            "priority": p,
            "language": lg,
            "requires_human": bool(e),
        })
        is_valid, _, _ = _STRUCTURED_PARSER.parse_and_validate(payload)
        flags.append(bool(is_valid))
    return flags


def seed_everything(seed: int, *, deterministic: bool = True) -> Dict[str, Any]:
    return configure_deterministic_seeds(seed, deterministic=deterministic, warn_only=True).to_dict()


def _safe_git_state() -> Dict[str, Any]:
    sha = None
    dirty = None
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(ROOT), stderr=subprocess.DEVNULL, text=True
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=str(ROOT), stderr=subprocess.DEVNULL, text=True
            ).strip()
        )
    except Exception:
        pass
    return {"git_commit_sha": sha, "git_dirty": dirty}


def inspect_gpu_environment() -> Dict[str, Any]:
    """Detect CUDA availability, per-device GPU specs, compute capability, VRAM, and safe default device."""
    cuda_avail = bool(torch.cuda.is_available())
    gpus: List[Dict[str, Any]] = []
    if cuda_avail:
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            cap = torch.cuda.get_device_capability(idx)
            free_gb: Optional[float] = None
            try:
                free_b, _ = torch.cuda.mem_get_info(idx)
                free_gb = round(free_b / (1024 ** 3), 2)
            except Exception:
                pass
            gpus.append({
                "device_index": idx,
                "name": torch.cuda.get_device_name(idx),
                "compute_capability": f"{cap[0]}.{cap[1]}",
                "compute_major": int(cap[0]),
                "compute_minor": int(cap[1]),
                "total_vram_gb": round(props.total_memory / (1024 ** 3), 2),
                "free_vram_gb": free_gb,
                "native_bf16_supported": bool(cap[0] >= 8),
            })
    primary = gpus[0] if gpus else {}
    return {
        "cuda_available": cuda_avail,
        "cuda_version": getattr(torch.version, "cuda", None),
        "torch_version": torch.__version__,
        "gpu_count": len(gpus),
        "gpus": gpus,
        "default_device": "cuda:0" if cuda_avail else "cpu",
        "primary_device_name": primary.get("name", "CPU"),
        "primary_compute_capability": primary.get("compute_capability"),
        "primary_native_bf16_supported": bool(primary.get("native_bf16_supported", False)),
    }


def collect_run_metadata(
    config_path: Optional[Path] = None,
    seeds: Sequence[int] = FIVE_SEEDS,
) -> Dict[str, Any]:
    """Capture full reproducible run provenance across git, dataset, config, software, and hardware."""
    cfg_p = config_path or (ROOT / "configs/training/research_v5_remote_gpu.yaml")
    manifest_p = ROOT / "data/v5/dataset_v5_manifest.json"

    try:
        import transformers
        transformers_ver = getattr(transformers, "__version__", "unknown")
    except Exception:
        transformers_ver = "unavailable"
    try:
        import sklearn
        sklearn_ver = getattr(sklearn, "__version__", "unknown")
    except Exception:
        sklearn_ver = "unavailable"

    gpu_env = inspect_gpu_environment()

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        **_safe_git_state(),
        "dataset_manifest_path": manifest_p.relative_to(ROOT).as_posix() if manifest_p.exists() else None,
        "dataset_manifest_sha256": sha256_canonical_lf(manifest_p) if manifest_p.exists() else None,
        "config_path": cfg_p.relative_to(ROOT).as_posix() if cfg_p.exists() and cfg_p.is_relative_to(ROOT) else str(cfg_p),
        "config_sha256": sha256_canonical_lf(cfg_p) if cfg_p.exists() else None,
        "seeds": list(seeds),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_version": gpu_env["cuda_version"],
        "transformers_version": transformers_ver,
        "sklearn_version": sklearn_ver,
        "cuda_available": gpu_env["cuda_available"],
        "device_name": gpu_env["primary_device_name"],
        "default_device": gpu_env["default_device"],
        "gpu_count": gpu_env["gpu_count"],
        "gpus": gpu_env["gpus"],
        "cpu_count": os.cpu_count(),
    }


def resolve_cv_folds_for_subset(
    labels: Sequence[str],
    max_folds: int = 3,
) -> Tuple[Optional[int], Dict[str, int], Optional[str]]:
    """Return valid stratified CV fold count (3, 2, or None if a class has <2 samples)."""
    counts = dict(Counter(labels))
    if not counts:
        return None, counts, "empty_subset"
    min_cnt = min(counts.values())
    if min_cnt < 2:
        rare = sorted((k, v) for k, v in counts.items() if v < 2)
        return None, counts, f"insufficient_class_support_lt2:{rare}"
    return min(max_folds, min_cnt), counts, None


def _hash_state_dict_streaming(state_dict: Dict[str, torch.Tensor]) -> Tuple[str, float]:
    """Compute exact SHA-256 over serialized state_dict tensors without 1GB temp disk writes."""
    h = hashlib.sha256()
    total_bytes = 0
    for name in sorted(state_dict.keys()):
        tensor = state_dict[name]
        h.update(name.encode("utf-8"))
        arr = tensor.detach().cpu().contiguous().numpy()
        raw = arr.tobytes()
        h.update(raw)
        total_bytes += len(raw)
    return h.hexdigest(), round(total_bytes / (1024 ** 2), 2)


# ==============================================================================
# 1. Classical & Heuristic Baselines
# ==============================================================================
def run_classical_and_heuristic_eval(
    train_rows: Sequence[Dict[str, Any]],
    val_rows: Sequence[Dict[str, Any]],
    cal_rows: Sequence[Dict[str, Any]],
    eval_splits: Dict[str, List[Dict[str, Any]]],
    seed: int = 42,
    only_models: Optional[Sequence[str]] = None,
    allow_lt2_fallback: bool = True,
) -> Dict[str, Any]:
    results: Dict[str, Any] = {}
    selected = set(only_models) if only_models is not None else None

    # 1. Heuristic V3.1
    if selected is None or "production_heuristic_v3_1" in selected:
        heur_preds: Dict[str, Any] = {}
        t_lat = []
        for sp_name, rows in eval_splits.items():
            pc, pp, confs, escs = [], [], [], []
            for r in rows:
                t0 = time.perf_counter()
                out = get_fallback_prediction(r["text"])
                esc, _, _, f_cat, f_prio = HumanEscalationPolicy.evaluate_escalation(
                    r["text"], out["category"], out["priority"], out.get("language", detect_language(r["text"])),
                    raw_confidence=out.get("confidence"), inference_mode="heuristic"
                )
                t_lat.append((time.perf_counter() - t0) * 1000.0)
                pc.append(f_cat)
                pp.append(f_prio)
                confs.append(0.65)
                escs.append(bool(esc))
            heur_preds[sp_name] = {
                "metrics": evaluate_full_prediction_bundle(rows, pc, pp, confs, escs, seed=seed),
                "predictions": [{"id": r["id"], "pred_cat": c, "pred_prio": p, "conf": cf, "esc": e}
                                for r, c, p, cf, e in zip(rows, pc, pp, confs, escs)],
            }
        results["production_heuristic_v3_1"] = {
            "stochastic_seed_invariant": True,
            "seed_note": "Deterministic Python regex/keyword heuristic rule engine; 0 seed variance.",
            "splits": heur_preds,
            "cpu_latency_p50_ms": round(float(np.percentile(t_lat, 50)), 3) if t_lat else 0.0,
            "cpu_latency_p95_ms": round(float(np.percentile(t_lat, 95)), 3) if t_lat else 0.0,
        }

    # 2. Classical TF-IDF models
    x_tr = [r["text"] for r in train_rows]
    y_cat_tr = [r["category"] for r in train_rows]
    y_prio_tr = [r["priority"] for r in train_rows]
    x_val = [r["text"] for r in val_rows]
    y_cat_val = [r["category"] for r in val_rows]

    def _make_vec(kind: str):
        if kind == "word":
            return TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=35000)
        if kind == "char":
            return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True, max_features=50000)
        return FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=30000)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True, max_features=45000)),
        ])

    classical_specs = [
        ("tfidf_word_lr", "word", "lr", [1.0, 2.0, 4.0]),
        ("tfidf_char_lr", "char", "lr", [1.0, 2.0, 4.0]),
        ("tfidf_word_char_lr", "both", "lr", [1.0, 2.5, 5.0]),
        ("calibrated_linear_svm", "both", "svm", [0.3, 0.7, 1.0, 1.5, 2.5]),
    ]

    for name, vec_kind, clf_kind, c_grid in classical_specs:
        if selected is not None and name not in selected:
            continue
        best_c = c_grid[0]
        best_f1 = -1.0
        for c_val in c_grid:
            vec = _make_vec(vec_kind)
            base_clf = (
                LogisticRegression(C=c_val, class_weight="balanced", max_iter=1200, random_state=seed)
                if clf_kind == "lr"
                else LinearSVC(C=c_val, class_weight="balanced", random_state=seed, max_iter=3000)
            )
            pipe = Pipeline([("vec", vec), ("clf", base_clf)])
            pipe.fit(x_tr, y_cat_tr)
            val_pred = pipe.predict(x_val)
            f1 = float(f1_score(y_cat_val, val_pred, average="macro", zero_division=0))
            if f1 > best_f1:
                best_f1 = f1
                best_c = c_val

        # Refit final model strictly on train and calibrate on held-out `cal_rows` when available
        cat_vec = _make_vec(vec_kind)
        prio_vec = _make_vec(vec_kind)
        svm_cv_cat: Optional[int] = None
        svm_cv_prio: Optional[int] = None
        if clf_kind == "lr":
            cat_clf = LogisticRegression(C=best_c, class_weight="balanced", max_iter=1500, random_state=seed)
            prio_clf = LogisticRegression(C=best_c, class_weight="balanced", max_iter=1500, random_state=seed)
        else:
            svm_cv_cat, _, cat_skip_reason = resolve_cv_folds_for_subset(y_cat_tr, max_folds=3)
            svm_cv_prio, _, prio_skip_reason = resolve_cv_folds_for_subset(y_prio_tr, max_folds=3)
            if (svm_cv_cat is None or svm_cv_prio is None) and not allow_lt2_fallback:
                results[name] = {
                    "status": "SKIPPED_INSUFFICIENT_CLASS_SUPPORT",
                    "skip_reason": cat_skip_reason or prio_skip_reason,
                    "cv_folds_cat": svm_cv_cat,
                    "cv_folds_prio": svm_cv_prio,
                    "splits": {},
                }
                continue
            cat_clf = (
                CalibratedClassifierCV(
                    LinearSVC(C=best_c, class_weight="balanced", random_state=seed, max_iter=3000),
                    cv=svm_cv_cat,
                )
                if svm_cv_cat is not None
                else LogisticRegression(C=best_c, class_weight="balanced", max_iter=1500, random_state=seed)
            )
            prio_clf = (
                CalibratedClassifierCV(
                    LinearSVC(C=best_c, class_weight="balanced", random_state=seed, max_iter=3000),
                    cv=svm_cv_prio,
                )
                if svm_cv_prio is not None
                else LogisticRegression(C=best_c, class_weight="balanced", max_iter=1500, random_state=seed)
            )
        cat_pipe = Pipeline([("vec", cat_vec), ("clf", cat_clf)]).fit(x_tr, y_cat_tr)
        prio_pipe = Pipeline([("vec", prio_vec), ("clf", prio_clf)]).fit(x_tr, y_prio_tr)

        cal_temp_cat = 1.0
        if cal_rows and hasattr(cat_pipe, "classes_"):
            cls_to_i = {c: idx for idx, c in enumerate(cat_pipe.classes_)}
            cal_texts = [r["text"] for r in cal_rows if r["category"] in cls_to_i]
            if len(cal_texts) >= 10:
                cal_probs_raw = cat_pipe.predict_proba(cal_texts)
                cal_log = np.log(np.clip(cal_probs_raw, 1e-8, 1.0))
                cal_y_idx = np.array([cls_to_i[r["category"]] for r in cal_rows if r["category"] in cls_to_i], dtype=np.int64)
                cal_temp_cat = fit_temperature_scaler(cal_log, cal_y_idx)

        def _calibrated_probs(pipe_obj, texts_in: Sequence[str], temp_v: float) -> np.ndarray:
            probs_raw = np.clip(pipe_obj.predict_proba(texts_in), 1e-8, 1.0)
            if abs(temp_v - 1.0) < 1e-4:
                return probs_raw
            scaled_log = np.log(probs_raw) / temp_v
            scaled_log -= scaled_log.max(axis=1, keepdims=True)
            ex = np.exp(scaled_log)
            return ex / ex.sum(axis=1, keepdims=True)

        sp_out: Dict[str, Any] = {}
        lats: List[float] = []
        for sp_name, rows in eval_splits.items():
            texts = [r["text"] for r in rows]
            if not texts:
                continue
            probs = _calibrated_probs(cat_pipe, texts, cal_temp_cat)
            classes_arr = list(cat_pipe.classes_)
            pc = [classes_arr[int(i)] for i in np.argmax(probs, axis=1)]
            confs = [float(np.max(p)) for p in probs]
            pp = list(prio_pipe.predict(texts))
            pl = [detect_language(r["text"]) for r in rows]
            escs = [
                bool(HumanEscalationPolicy.evaluate_escalation(
                    r["text"], c, pr, lg,
                    raw_confidence=cf, inference_mode="neural", enforce_devanagari_fallback=False,
                )[0])
                for r, c, pr, lg, cf in zip(rows, pc, pp, pl, confs)
            ]
            jflags = _validate_structured_outputs(pc, pp, pl, escs)
            sp_out[sp_name] = {
                "metrics": evaluate_full_prediction_bundle(
                    rows, pc, pp, confs, escs, seed=seed, pred_langs=pl, json_valid_flags=jflags
                ),
                "predictions": [{"id": r["id"], "pred_cat": c, "pred_prio": p, "pred_lang": lg, "conf": round(cf, 4), "esc": e}
                                for r, c, p, lg, cf, e in zip(rows, pc, pp, pl, confs, escs)],
            }
        # Warmup 5 samples + measure single-request CPU latency on up to 100 val samples
        for w_t in x_val[:5]:
            _ = cat_pipe.predict([w_t])
            _ = prio_pipe.predict([w_t])
        for sample_t in x_val[:100]:
            t0 = time.perf_counter()
            c_p = cat_pipe.predict([sample_t])[0]
            _ = cat_pipe.predict_proba([sample_t])
            p_p = prio_pipe.predict([sample_t])[0]
            _ = HumanEscalationPolicy.evaluate_escalation(sample_t, c_p, p_p, "english", raw_confidence=0.8, inference_mode="neural")
            lats.append((time.perf_counter() - t0) * 1000.0)

        cal_uncal_ece = None
        cal_cal_ece = None
        if cal_rows and hasattr(cat_pipe, "classes_"):
            cls_to_i = {c: idx for idx, c in enumerate(cat_pipe.classes_)}
            cal_texts_e = [r["text"] for r in cal_rows if r["category"] in cls_to_i]
            if cal_texts_e:
                from nexus.statistical_validation import compute_calibration_and_abstention

                raw_cp = cat_pipe.predict_proba(cal_texts_e)
                cal_cp = _calibrated_probs(cat_pipe, cal_texts_e, cal_temp_cat)
                classes_arr_e = list(cat_pipe.classes_)
                preds_e = [classes_arr_e[int(i)] for i in np.argmax(cal_cp, axis=1)]
                corr_e = [1 if p == r["category"] else 0 for p, r in zip(preds_e, [rr for rr in cal_rows if rr["category"] in cls_to_i])]
                cal_uncal_ece = compute_calibration_and_abstention(corr_e, raw_cp.max(axis=1))["ece"]
                cal_cal_ece = compute_calibration_and_abstention(corr_e, cal_cp.max(axis=1))["ece"]

        results[name] = {
            "status": "COMPLETED",
            "best_c": best_c,
            "val_macro_f1": round(best_f1, 4),
            "cv_folds_cat": svm_cv_cat,
            "cv_folds_prio": svm_cv_prio,
            "stochastic_seed_invariant": (clf_kind == "lr"),
            "seed_note": (
                "Convex deterministic LogisticRegression solver; zero random seed variance."
                if clf_kind == "lr"
                else "LinearSVC convex solver with seed-dependent 3-fold CalibratedClassifierCV split only."
            ),
            "calibration_fit": {
                "temperature_cat": round(float(cal_temp_cat), 4),
                "cal_uncalibrated_ece": cal_uncal_ece,
                "cal_calibrated_ece": cal_cal_ece,
            },
            "cpu_latency_p50_ms": round(float(np.percentile(lats, 50)), 3) if lats else 0.0,
            "cpu_latency_p95_ms": round(float(np.percentile(lats, 95)), 3) if lats else 0.0,
            "cpu_latency_p99_ms": round(float(np.percentile(lats, 99)), 3) if lats else 0.0,
            "splits": sp_out,
        }
    return results


# ==============================================================================
# 2. PyTorch Dataset & Training Engine for Encoders & Dual-Stream Model
# ==============================================================================
def _get_lora_targets(repo_id: str, all_proj: bool = True, module: Optional[torch.nn.Module] = None) -> List[str]:
    if module is not None:
        linear_leaves = {
            name.split(".")[-1]
            for name, m in module.named_modules()
            if isinstance(m, torch.nn.Linear)
        }
        if {"q_lin", "v_lin"}.issubset(linear_leaves):
            cand = ["q_lin", "k_lin", "v_lin", "out_lin"] if all_proj else ["q_lin", "v_lin"]
            return [c for c in cand if c in linear_leaves]
        if {"query", "value"}.issubset(linear_leaves):
            cand = ["query", "key", "value", "dense"] if all_proj else ["query", "value"]
            return [c for c in cand if c in linear_leaves]
        if {"q_proj", "v_proj"}.issubset(linear_leaves):
            cand = ["q_proj", "k_proj", "v_proj", "o_proj"] if all_proj else ["q_proj", "v_proj"]
            return [c for c in cand if c in linear_leaves]
    if "distilbert" in repo_id.lower():
        return ["q_lin", "k_lin", "v_lin", "out_lin"] if all_proj else ["q_lin", "v_lin"]
    return ["query", "key", "value", "dense"] if all_proj else ["query", "value"]


def _attach_fp32_lora(encoder: torch.nn.Module, repo_id: str, r: int = 16, all_proj: bool = True):
    from peft import LoraConfig, TaskType, get_peft_model

    lcfg = LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION,
        r=r,
        lora_alpha=r * 2,
        lora_dropout=0.05,
        target_modules=_get_lora_targets(repo_id, all_proj=all_proj, module=encoder),
    )
    peft_enc = get_peft_model(encoder, lcfg)
    for p in peft_enc.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    return peft_enc


_TEXT_STREAM_CACHE: Dict[Tuple[Tuple[str, ...], int, int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_TOKEN_ID_CACHE: Dict[Tuple[Tuple[str, str, int, int], Tuple[str, ...]], Tuple[List[torch.Tensor], List[int], int]] = {}


class MultilingualTicketDataset(Dataset):
    def __init__(self, rows: Sequence[Dict[str, Any]], tokenizer, max_len: int = 128, max_bytes: int = 512, max_chars: int = 256):
        self.rows = list(rows)
        self.texts = [r["text"] for r in self.rows]
        self.max_len = max_len
        if tokenizer is not None:
            tok_name = str(getattr(tokenizer, "name_or_path", "") or id(tokenizer))
            tok_sig = (type(tokenizer).__name__, tok_name, int(getattr(tokenizer, "vocab_size", 0) or 0), int(max_len))
            tok_key = (tok_sig, tuple(self.texts))
            cached_tok = _TOKEN_ID_CACHE.get(tok_key)
            if cached_tok is None:
                if len(_TOKEN_ID_CACHE) >= 48:
                    _TOKEN_ID_CACHE.pop(next(iter(_TOKEN_ID_CACHE)))
                enc = tokenizer(
                    self.texts,
                    padding=False,
                    truncation=True,
                    max_length=max_len,
                )
                token_ids = [torch.tensor(ids, dtype=torch.long) for ids in enc["input_ids"]]
                token_lens = [len(ids) for ids in enc["input_ids"]]
                pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
                cached_tok = (token_ids, token_lens, pad_id)
                _TOKEN_ID_CACHE[tok_key] = cached_tok
            self.token_ids, self.token_lens, self.pad_id = list(cached_tok[0]), list(cached_tok[1]), cached_tok[2]
        else:
            self.token_ids = [torch.zeros(8, dtype=torch.long) for _ in self.rows]
            self.token_lens = [8 for _ in self.rows]
            self.pad_id = 0
        cache_key = (tuple(self.texts), int(max_bytes), int(max_chars))
        cached = _TEXT_STREAM_CACHE.get(cache_key)
        if cached is None:
            if len(_TEXT_STREAM_CACHE) >= 24:
                _TEXT_STREAM_CACHE.pop(next(iter(_TEXT_STREAM_CACHE)))
            byte_ids, byte_mask = encode_utf8_bytes_batch(self.texts, max_bytes=max_bytes)
            char_ids, char_mask = encode_unicode_chars_batch(self.texts, max_chars=max_chars)
            script_feats = torch.tensor(extract_script_linguistic_features(self.texts), dtype=torch.float32)
            cached = (byte_ids, byte_mask, char_ids, char_mask, script_feats)
            _TEXT_STREAM_CACHE[cache_key] = cached
        self.byte_ids, self.byte_mask, self.char_ids, self.char_mask, self.script_feats = cached
        self.cat_y = torch.tensor([CAT_TO_IDX.get(r["category"], 13) for r in self.rows], dtype=torch.long)
        self.prio_y = torch.tensor([PRIO_TO_IDX.get(r["priority"], 1) for r in self.rows], dtype=torch.long)
        self.risk_y = torch.tensor(
            [1.0 if (bool(r.get("requires_human")) or r.get("safety_risk_tier", "none") != "none") else 0.0 for r in self.rows],
            dtype=torch.float32,
        )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return {
            "idx": idx,
            "input_ids": self.token_ids[idx],
            "byte_ids": self.byte_ids[idx],
            "byte_mask": self.byte_mask[idx],
            "char_ids": self.char_ids[idx],
            "char_mask": self.char_mask[idx],
            "script_feats": self.script_feats[idx],
            "cat_y": self.cat_y[idx],
            "prio_y": self.prio_y[idx],
            "risk_y": self.risk_y[idx],
        }


def _collate_bucket(ds: MultilingualTicketDataset, indices: Sequence[int]) -> Dict[str, torch.Tensor]:
    max_t = max(len(ds.token_ids[i]) for i in indices) if indices else 1
    bs = len(indices)
    in_ids = torch.full((bs, max_t), ds.pad_id, dtype=torch.long)
    att = torch.zeros((bs, max_t), dtype=torch.long)
    for row_i, idx in enumerate(indices):
        seq = ds.token_ids[idx]
        ln = len(seq)
        in_ids[row_i, :ln] = seq
        att[row_i, :ln] = 1
    idx_t = torch.tensor(indices, dtype=torch.long)
    return {
        "idx": idx_t,
        "input_ids": in_ids,
        "attention_mask": att,
        "byte_ids": ds.byte_ids[idx_t],
        "byte_mask": ds.byte_mask[idx_t],
        "char_ids": ds.char_ids[idx_t],
        "char_mask": ds.char_mask[idx_t],
        "script_feats": ds.script_feats[idx_t],
        "cat_y": ds.cat_y[idx_t],
        "prio_y": ds.prio_y[idx_t],
        "risk_y": ds.risk_y[idx_t],
    }


def _build_bucketed_batches(
    ds: MultilingualTicketDataset,
    batch_size: int,
    *,
    shuffle: bool = True,
    sample_weights: Optional[Sequence[float]] = None,
    rng: Optional[random.Random] = None,
    torch_generator: Optional[torch.Generator] = None,
) -> List[Dict[str, torch.Tensor]]:
    n = len(ds)
    if n == 0:
        return []
    shuffle_rng = rng if rng is not None else random
    if sample_weights is not None:
        w = torch.tensor(sample_weights, dtype=torch.float64)
        sampled = torch.multinomial(w, num_samples=n, replacement=True, generator=torch_generator).tolist()
        sampled.sort(key=lambda i: ds.token_lens[i])
        order = sampled
    else:
        order = sorted(range(n), key=lambda i: ds.token_lens[i])
        if shuffle:
            # Shuffle within length-sorted megabatches to balance speed & batch diversity
            mega = max(batch_size * 4, batch_size)
            new_order: List[int] = []
            for start in range(0, n, mega):
                blk = order[start : start + mega]
                shuffle_rng.shuffle(blk)
                new_order.extend(blk)
            order = new_order
    chunks = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    if shuffle:
        shuffle_rng.shuffle(chunks)
    return [_collate_bucket(ds, ch) for ch in chunks]


def _run_dapt_mlm(
    repo_id: str,
    train_texts: Sequence[str],
    max_len: int = 128,
    epochs: int = 2,
    seed: int = 42,
    allow_hf_download: bool = False,
):
    """Unsupervised Masked LM Domain-Adaptive Pretraining strictly on unlabelled train texts."""
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForMaskedLM, AutoTokenizer, DataCollatorForLanguageModeling

    source, local_only, _ = _resolve_hf_source(repo_id, allow_download=allow_hf_download)
    if not source:
        return None
    seed_everything(seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
    has_tensor_cores = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 7
    use_amp = use_bf16 or has_tensor_cores
    amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if has_tensor_cores else torch.float32)
    scaler = torch.amp.GradScaler("cuda", init_scale=2**13, enabled=(has_tensor_cores and not use_bf16))

    tok = _load_validated_tokenizer(AutoTokenizer, source, local_files_only=local_only)
    mlm_model = _from_pretrained_safe(
        AutoModelForMaskedLM,
        source,
        local_files_only=local_only,
        torch_dtype=(amp_dtype if use_amp else None),
    )
    lcfg = LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=_get_lora_targets(repo_id, all_proj=True, module=mlm_model),
    )
    mlm_model = get_peft_model(mlm_model, lcfg)
    for p in mlm_model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    mlm_model = mlm_model.to(device)

    enc = tok(list(train_texts), truncation=True, padding=True, max_length=max_len, return_tensors="pt")

    class _TxtDS(Dataset):
        def __len__(self):
            return len(train_texts)
        def __getitem__(self, i):
            return {"input_ids": enc["input_ids"][i], "attention_mask": enc["attention_mask"][i]}

    collator = DataCollatorForLanguageModeling(tokenizer=tok, mlm=True, mlm_probability=0.15)
    dl = DataLoader(
        _TxtDS(),
        batch_size=16,
        shuffle=True,
        collate_fn=collator,
        worker_init_fn=make_dataloader_worker_init_fn(seed),
        generator=make_torch_generator(seed),
    )
    opt = torch.optim.AdamW([p for p in mlm_model.parameters() if p.requires_grad], lr=3e-4, weight_decay=0.01)

    mlm_model.train()
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        for batch in dl:
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            lbls = batch["labels"].to(device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                loss = mlm_model(input_ids=ids, attention_mask=mask, labels=lbls).loss.float()
            if not torch.isfinite(loss) and not scaler.is_enabled():
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for p in mlm_model.parameters() if p.requires_grad], 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)

    merged_mlm = mlm_model.merge_and_unload()
    base_prefix = next((attr for attr in ("roberta", "bert", "distilbert", "albert", "xlm_roberta") if hasattr(merged_mlm, attr)), None)
    base_mod = getattr(merged_mlm, base_prefix) if base_prefix else merged_mlm.base_model
    assert isinstance(base_mod, torch.nn.Module)
    raw_state = base_mod.state_dict()
    state = {k: v.detach().cpu().float().clone() for k, v in raw_state.items()}
    del mlm_model, merged_mlm, opt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return state


def train_and_evaluate_neural(
    model_key: str,
    encoder_repo: Optional[str],
    train_rows: Sequence[Dict[str, Any]],
    val_rows: Sequence[Dict[str, Any]],
    cal_rows: Sequence[Dict[str, Any]],
    eval_splits: Dict[str, List[Dict[str, Any]]],
    *,
    fusion_type: str = "gated",
    ablation_mode: str = "full",
    adaptation_mode: str = "lora_r16",  # lora_r16 | lora | lora_r8 | full_ft | frozen | class_balanced | hard_neg | dapt_lora | dapt_full_ft
    max_len: int = 128,
    epochs: int = 6,
    batch_size: int = 16,
    seed: int = 42,
    risk_loss_weight: float = 0.20,
    measure_cpu_bench: bool = False,
    allow_hf_download: bool = False,
    checkpoint_dir: Optional[Path] = None,
    log_dir: Optional[Path] = None,
    precision_mode: str = "auto",
    _force_fp32: bool = False,
) -> Dict[str, Any]:
    seed_config = seed_everything(seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cap_major = torch.cuda.get_device_capability(device)[0] if device.type == "cuda" else 0
    if _force_fp32 or precision_mode == "fp32" or device.type != "cuda":
        use_bf16 = False
        has_tensor_cores = False
    elif precision_mode == "fp16_gradscaler":
        use_bf16 = False
        has_tensor_cores = cap_major >= 7
    else:
        use_bf16 = cap_major >= 8 and torch.cuda.is_bf16_supported()
        has_tensor_cores = cap_major >= 7
    use_amp = use_bf16 or has_tensor_cores
    amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if has_tensor_cores else torch.float32)
    scaler = torch.amp.GradScaler("cuda", init_scale=2**13, enabled=(has_tensor_cores and not use_bf16))

    tok = None
    encoder = None
    hidden_size = 256
    resolved_hf_rev: Optional[str] = None
    used_local_cache = True
    is_lora_mode = adaptation_mode in ("lora_r16", "lora", "lora_r8", "class_balanced", "hard_neg", "dapt_lora", "dapt_full_ft")

    if encoder_repo and ablation_mode not in ("char_script_only", "char_only", "script_only"):
        source, used_local_cache, rev_hint = _resolve_hf_source(encoder_repo, allow_download=allow_hf_download)
        if not source:
            return {"status": "SKIPPED_MISSING_MODEL_CACHE", "repo": encoder_repo}
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        tok = _load_validated_tokenizer(AutoTokenizer, source, local_files_only=used_local_cache)
        cfg = _from_pretrained_safe(AutoConfig, source, local_files_only=used_local_cache)
        resolved_hf_rev = rev_hint or getattr(cfg, "_commit_hash", None)
        hidden_size = int(getattr(cfg, "hidden_size", 768))

        dapt_state = None
        if adaptation_mode in ("dapt_lora", "dapt_full_ft"):
            dapt_state = _run_dapt_mlm(
                encoder_repo,
                [r["text"] for r in train_rows],
                max_len=max_len,
                epochs=2,
                seed=seed,
                allow_hf_download=allow_hf_download,
            )

        # Keep base frozen/LoRA weights AMP-native on GPU (BF16 on Ampere+, FP16 on T4) while LoRA & heads stay FP32
        base_dtype = amp_dtype if (use_amp and (is_lora_mode or adaptation_mode == "frozen")) else None
        encoder = _from_pretrained_safe(AutoModel, source, local_files_only=used_local_cache, torch_dtype=base_dtype)
        if resolved_hf_rev is None:
            resolved_hf_rev = getattr(getattr(encoder, "config", None), "_commit_hash", None) or Path(resolve_cached_hf_snapshot(encoder_repo) or "").name or None
        if dapt_state is not None:
            cast_state = {k: (v.to(base_dtype) if base_dtype is not None else v) for k, v in dapt_state.items()}
            encoder.load_state_dict(cast_state, strict=False)

        if adaptation_mode == "frozen":
            for p in encoder.parameters():
                p.requires_grad = False
        elif is_lora_mode:
            r_val = 8 if adaptation_mode in ("lora", "lora_r8") else 16
            all_proj = adaptation_mode not in ("lora", "lora_r8")
            encoder = _attach_fp32_lora(encoder, encoder_repo, r=r_val, all_proj=all_proj)
        elif max_len >= 256 and hasattr(encoder, "gradient_checkpointing_enable"):
            encoder.gradient_checkpointing_enable()

    # Keep all classification, char-CNN, unicode char-CNN, script, risk, and fusion modules in FP32
    model = ScriptAwareDualStreamClassifier(
        encoder=encoder,
        hidden_size=hidden_size,
        num_categories=len(CATEGORIES),
        num_priorities=len(PRIORITIES),
        fusion_type=fusion_type,
        ablation_mode=ablation_mode,
        proj_dim=256,
        dropout=0.2,
    )
    for mod_name, child in model.named_children():
        if mod_name == "encoder":
            if child is not None:
                child.to(device)
        elif child is not None:
            child.to(device=device, dtype=torch.float32)
    for buf_name, buf in model.named_buffers():
        if not buf_name.startswith("encoder."):
            buf.data = buf.data.to(device=device)

    ds_tr = MultilingualTicketDataset(train_rows, tok, max_len=max_len)
    ds_val = MultilingualTicketDataset(val_rows, tok, max_len=max_len)
    ds_cal = MultilingualTicketDataset(cal_rows, tok, max_len=max_len)

    cat_counts = Counter(r["category"] for r in train_rows)
    if adaptation_mode in ("class_balanced", "hard_neg"):
        cat_weights = torch.tensor(
            [1.0 / math.sqrt(max(1, cat_counts.get(c, 1))) for c in CATEGORIES],
            dtype=torch.float32,
            device=device,
        )
        cat_weights = cat_weights / cat_weights.mean()
    else:
        cat_weights = torch.ones(len(CATEGORIES), dtype=torch.float32, device=device)

    hard_sample_weights = None
    if adaptation_mode == "hard_neg":
        hard_sample_weights = [
            1.8 if (r.get("multi_intent") or r.get("script_type") in ("romanized_hinglish", "mixed_script") or cat_counts[r["category"]] < 80) else 1.0
            for r in train_rows
        ]

    # Pre-build fixed bucketed eval batches for val & cal
    val_batches = _build_bucketed_batches(ds_val, batch_size=128, shuffle=False)
    cal_batches = _build_bucketed_batches(ds_cal, batch_size=128, shuffle=False)

    enc_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("encoder.")]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("encoder.")]
    param_groups = []
    if enc_params:
        enc_lr = 3.5e-4 if is_lora_mode else 4e-5
        param_groups.append({"params": enc_params, "lr": enc_lr})
    if head_params:
        param_groups.append({"params": head_params, "lr": 6e-4 if encoder is None else 5e-4})

    opt = torch.optim.AdamW(param_groups, weight_decay=0.01)
    est_batches_per_ep = max(1, math.ceil(len(ds_tr) / batch_size))
    total_steps = max(1, est_batches_per_ep * epochs)
    num_warmup_steps = max(1, int(0.10 * total_steps))

    def _cosine_with_warmup_lr(current_step: int) -> float:
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(max(1, total_steps - num_warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _cosine_with_warmup_lr)

    def _infer_logits(mdl: torch.nn.Module, batches: Sequence[Dict[str, torch.Tensor]], total_n: int, infer_dev: torch.device):
        mdl.eval()
        cat_lgs = np.zeros((total_n, len(CATEGORIES)), dtype=np.float32)
        prio_lgs = np.zeros((total_n, len(PRIORITIES)), dtype=np.float32)
        risk_lgs = np.zeros(total_n, dtype=np.float32)
        cat_ys = np.zeros(total_n, dtype=np.int64)
        prio_ys = np.zeros(total_n, dtype=np.int64)
        risk_ys = np.zeros(total_n, dtype=np.float32)
        with torch.no_grad():
            for b in batches:
                idxs = b["idx"].numpy()
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    out = mdl(
                        b["input_ids"].to(infer_dev),
                        b["attention_mask"].to(infer_dev),
                        b["byte_ids"].to(infer_dev),
                        b["byte_mask"].to(infer_dev),
                        b["script_feats"].to(infer_dev),
                        char_ids=b["char_ids"].to(infer_dev),
                        char_mask=b["char_mask"].to(infer_dev),
                    )
                cat_lgs[idxs] = out["cat_logits"].float().cpu().numpy()
                prio_lgs[idxs] = out["prio_logits"].float().cpu().numpy()
                risk_lgs[idxs] = out["risk_logit"].float().cpu().numpy()
                cat_ys[idxs] = b["cat_y"].numpy()
                prio_ys[idxs] = b["prio_y"].numpy()
                risk_ys[idxs] = b["risk_y"].numpy()
        return cat_lgs, prio_lgs, risk_lgs, cat_ys, prio_ys, risk_ys

    best_val_f1 = -1.0
    best_trainable_state: Optional[Dict[str, torch.Tensor]] = None
    best_epoch = 0
    training_history: List[Dict[str, Any]] = []
    log_lines: List[str] = [
        f"experiment_id={model_key}_{fusion_type}_{ablation_mode}_{adaptation_mode}_len{max_len}_rw{int(round(risk_loss_weight * 100))}_s{seed}",
        f"seed_config={json.dumps(seed_config)}",
        f"device={device} amp_dtype={amp_dtype} precision_mode={precision_mode}",
    ]
    shuffle_rng = make_python_rng(seed)
    sample_gen = make_torch_generator(seed)
    t_train_start = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    for ep in range(1, epochs + 1):
        model.train()
        tr_batches = _build_bucketed_batches(
            ds_tr,
            batch_size=batch_size,
            shuffle=True,
            sample_weights=hard_sample_weights,
            rng=shuffle_rng,
            torch_generator=sample_gen,
        )
        ep_loss_sum = 0.0
        skipped_steps = 0
        nonfinite_losses = 0
        for b in tr_batches:
            opt.zero_grad(set_to_none=True)
            ids = b["input_ids"].to(device)
            amask = b["attention_mask"].to(device)
            bids = b["byte_ids"].to(device)
            bmask = b["byte_mask"].to(device)
            sf = b["script_feats"].to(device)
            cy = b["cat_y"].to(device)
            py = b["prio_y"].to(device)
            ry = b["risk_y"].to(device)
            cids = b["char_ids"].to(device)
            cmask = b["char_mask"].to(device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                out = model(ids, amask, bids, bmask, sf, char_ids=cids, char_mask=cmask)
                cat_logits_fp = out["cat_logits"].float()
                prio_logits_fp = out["prio_logits"].float()
                risk_logit_fp = out["risk_logit"].float()
                loss_c = F.cross_entropy(cat_logits_fp, cy, weight=cat_weights, label_smoothing=0.03)
                loss_p = F.cross_entropy(prio_logits_fp, py)
                loss_r = F.binary_cross_entropy_with_logits(risk_logit_fp, ry)
                p_probs = F.softmax(prio_logits_fp, dim=-1)
                ord_idx = torch.arange(4, device=device, dtype=torch.float32)
                exp_ord = (p_probs * ord_idx).sum(dim=-1)
                loss_ord = F.mse_loss(exp_ord, py.to(torch.float32))
                loss = loss_c + 0.65 * loss_p + 0.15 * loss_ord + float(risk_loss_weight) * loss_r
            if not torch.isfinite(loss):
                nonfinite_losses += 1
                if not scaler.is_enabled():
                    continue
            else:
                ep_loss_sum += float(loss.detach().item())
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            old_scale = scaler.get_scale() if scaler.is_enabled() else 1.0
            scaler.step(opt)
            scaler.update()
            if scaler.is_enabled() and scaler.get_scale() < old_scale:
                skipped_steps += 1
            else:
                sched.step()

        avg_ep_loss = ep_loss_sum / max(1, len(tr_batches) - nonfinite_losses)
        vc_lg, vp_lg, _, vc_y, vp_y, _ = _infer_logits(model, val_batches, len(ds_val), device)
        v_cat_f1 = float(f1_score(vc_y, vc_lg.argmax(axis=1), average="macro", zero_division=0))
        v_prio_f1 = float(f1_score(vp_y, vp_lg.argmax(axis=1), average="macro", zero_division=0))
        comb = 0.65 * v_cat_f1 + 0.35 * v_prio_f1
        training_history.append({
            "epoch": ep,
            "train_loss": round(avg_ep_loss, 4),
            "val_cat_f1": round(v_cat_f1, 4),
            "val_prio_f1": round(v_prio_f1, 4),
            "val_combined_score": round(comb, 4),
            "skipped_steps": skipped_steps,
            "nonfinite_losses": nonfinite_losses,
        })
        ep_msg = (
            f"      [{model_key} s={seed}] ep={ep}/{epochs} loss={avg_ep_loss:.4f} val_cat={v_cat_f1:.4f} val_prio={v_prio_f1:.4f} skips={skipped_steps}"
        )
        log_lines.append(ep_msg.strip())
        print(ep_msg, flush=True)
        if (not _force_fp32) and use_amp and (nonfinite_losses > 0 or (ep == 1 and skipped_steps > max(4, len(tr_batches) // 3))):
            print(f"    ! Precision instability detected for {model_key} ({amp_dtype}); retrying in FP32.", flush=True)
            del model, encoder, opt, ds_tr, ds_val, ds_cal
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return train_and_evaluate_neural(
                model_key, encoder_repo, train_rows, val_rows, cal_rows, eval_splits,
                fusion_type=fusion_type, ablation_mode=ablation_mode, adaptation_mode=adaptation_mode,
                max_len=max_len, epochs=epochs, batch_size=batch_size, seed=seed,
                risk_loss_weight=risk_loss_weight,
                measure_cpu_bench=measure_cpu_bench, allow_hf_download=allow_hf_download,
                checkpoint_dir=checkpoint_dir, log_dir=log_dir, precision_mode="fp32",
                _force_fp32=True,
            )
        if comb > best_val_f1:
            best_val_f1 = comb
            best_epoch = ep
            best_trainable_state = {
                n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad
            }

    train_secs = round(time.perf_counter() - t_train_start, 2)
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0

    if best_trainable_state is not None:
        param_map = dict(model.named_parameters())
        for n, tensor in best_trainable_state.items():
            param_map[n].data.copy_(tensor.to(param_map[n].device))

    temp_cat = 1.0
    temp_prio = 1.0
    uncal_cal_ece = None
    cal_cal_ece = None
    uncal_prio_ece = None
    cal_prio_ece = None
    if len(ds_cal) > 0:
        cc_lg, cp_lg, _, cc_y, cp_y, _ = _infer_logits(model, cal_batches, len(ds_cal), device)
        temp_cat = fit_temperature_scaler(cc_lg, cc_y)
        temp_prio = fit_temperature_scaler(cp_lg, cp_y)
        model.get_buffer("temperature_cat").fill_(temp_cat)
        model.get_buffer("temperature_prio").fill_(temp_prio)

        uncal_p = torch.softmax(torch.tensor(cc_lg), dim=-1).numpy().max(axis=1)
        cal_p = torch.softmax(torch.tensor(cc_lg) / temp_cat, dim=-1).numpy().max(axis=1)
        corr = (cc_lg.argmax(axis=1) == cc_y).astype(int)
        uncal_pr_p = torch.softmax(torch.tensor(cp_lg), dim=-1).numpy().max(axis=1)
        cal_pr_p = torch.softmax(torch.tensor(cp_lg) / temp_prio, dim=-1).numpy().max(axis=1)
        corr_pr = (cp_lg.argmax(axis=1) == cp_y).astype(int)
        from nexus.statistical_validation import compute_calibration_and_abstention

        uncal_cal_ece = compute_calibration_and_abstention(corr, uncal_p)["ece"]
        cal_cal_ece = compute_calibration_and_abstention(corr, cal_p)["ece"]
        uncal_prio_ece = compute_calibration_and_abstention(corr_pr, uncal_pr_p)["ece"]
        cal_prio_ece = compute_calibration_and_abstention(corr_pr, cal_pr_p)["ece"]

    eval_out: Dict[str, Any] = {}
    for sp_name, rows in eval_splits.items():
        if not rows:
            continue
        ds_sp = MultilingualTicketDataset(rows, tok, max_len=max_len)
        sp_batches = _build_bucketed_batches(ds_sp, batch_size=128, shuffle=False)
        sc_lg, sp_lg, sr_lg, _, _, sr_y = _infer_logits(model, sp_batches, len(ds_sp), device)
        sc_probs = torch.softmax(torch.tensor(sc_lg) / temp_cat, dim=-1).numpy()
        sp_probs = torch.softmax(torch.tensor(sp_lg) / temp_prio, dim=-1).numpy()
        risk_probs = (1.0 / (1.0 + np.exp(-np.clip(sr_lg, -30.0, 30.0)))).tolist()
        pc = [CATEGORIES[i] for i in sc_probs.argmax(axis=1)]
        pp = [PRIORITIES[i] for i in sp_probs.argmax(axis=1)]
        pl = [detect_language(r["text"]) for r in rows]
        confs = [float(np.max(p)) for p in sc_probs]
        escs = [
            bool(HumanEscalationPolicy.evaluate_escalation(
                r["text"], c, pr, lg,
                raw_confidence=cf, inference_mode="neural", enforce_devanagari_fallback=False,
            )[0])
            for r, c, pr, lg, cf in zip(rows, pc, pp, pl, confs)
        ]
        escs_risk_coupled = [
            bool(HumanEscalationPolicy.evaluate_escalation(
                r["text"], c, pr, lg,
                raw_confidence=cf, inference_mode="neural",
                model_requires_human=(rp >= 0.5),
                enforce_devanagari_fallback=False,
            )[0])
            for r, c, pr, lg, cf, rp in zip(rows, pc, pp, pl, confs, risk_probs)
        ]
        jflags = _validate_structured_outputs(pc, pp, pl, escs)
        bundle = evaluate_full_prediction_bundle(
            rows, pc, pp, confs, escs, seed=seed, pred_langs=pl, json_valid_flags=jflags
        )
        bundle["risk_head_metrics"] = _compute_binary_risk_metrics(sr_y, np.array(risk_probs))
        rc_bundle = evaluate_full_prediction_bundle(
            rows, pc, pp, confs, escs_risk_coupled, n_boot=0, seed=seed, pred_langs=pl, json_valid_flags=jflags
        )
        bundle["risk_coupled_escalation"] = rc_bundle["escalation"]
        bundle["risk_coupled_high_risk_recall"] = rc_bundle["high_risk_recall"]
        eval_out[sp_name] = {
            "metrics": bundle,
            "predictions": [
                {
                    "id": r["id"],
                    "pred_cat": c,
                    "pred_prio": p,
                    "pred_lang": lg,
                    "conf": round(cf, 4),
                    "esc": e,
                    "risk_prob": round(float(rp), 4),
                }
                for r, c, p, lg, cf, e, rp in zip(rows, pc, pp, pl, confs, escs, risk_probs)
            ],
        }

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    experiment_id = f"{model_key}_{fusion_type}_{ablation_mode}_{adaptation_mode}_len{max_len}_rw{int(round(risk_loss_weight * 100))}_s{seed}"
    checkpoint_rel_path: Optional[str] = None
    checkpoint_sha256: Optional[str] = None
    checkpoint_disk_mb: Optional[float] = None
    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        ckpt_file = checkpoint_dir / f"{experiment_id}.pt"
        compact_trainable = (
            best_trainable_state
            if best_trainable_state is not None
            else {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
        )
        torch.save(
            {
                "experiment_id": experiment_id,
                "model_key": model_key,
                "encoder_repo": encoder_repo,
                "hf_resolved_revision": resolved_hf_rev,
                "fusion_type": fusion_type,
                "ablation_mode": ablation_mode,
                "adaptation_mode": adaptation_mode,
                "max_len": max_len,
                "max_bytes": 512,
                "max_chars": 256,
                "num_categories": len(CATEGORIES),
                "num_priorities": len(PRIORITIES),
                "dropout": 0.2,
                "risk_loss_weight": risk_loss_weight,
                "seed": seed,
                "best_epoch": best_epoch,
                "val_combined_score": round(best_val_f1, 4),
                "temperature_cat": float(temp_cat),
                "temperature_prio": float(temp_prio),
                "trainable_state_dict": compact_trainable,
            },
            ckpt_file,
        )
        checkpoint_rel_path = f"checkpoints/{ckpt_file.name}"
        checkpoint_sha256 = sha256_raw(ckpt_file)
        checkpoint_disk_mb = round(ckpt_file.stat().st_size / (1024 ** 2), 3)

    model_cpu = model.to(torch.device("cpu")).float()
    if model_cpu.encoder is not None and hasattr(model_cpu.encoder, "merge_and_unload"):
        merge_fn = getattr(model_cpu.encoder, "merge_and_unload")
        model_cpu.encoder = merge_fn()
    model_cpu.eval()
    merged_fp32_mb = round(sum(p.numel() * 4 for p in model_cpu.parameters()) / (1024 ** 2), 1)
    model_state_sha256, model_disk_mb = _hash_state_dict_streaming(model_cpu.state_dict())

    cpu_bench = {}
    if measure_cpu_bench:
        gc.collect()
        proc = psutil.Process()
        rss_before = proc.memory_info().rss / (1024 ** 2)
        warmup_texts = [r["text"] for r in train_rows[:3]]
        n_bench = 31
        sample_texts = [r["text"] for r in val_rows[:n_bench]] or [r["text"] for r in train_rows[:30]]
        cold_ms = 0.0
        warm_lats: List[float] = []
        with torch.no_grad():
            for w_txt in warmup_texts:
                sf = torch.tensor(extract_script_linguistic_features([w_txt]), dtype=torch.float32)
                bids, bmask = encode_utf8_bytes_batch([w_txt], max_bytes=512)
                cids, cmask = encode_unicode_chars_batch([w_txt], max_chars=256)
                if tok is not None:
                    enc = tok([w_txt], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
                    ids, amask = enc["input_ids"], enc["attention_mask"]
                else:
                    ids = torch.zeros((1, 8), dtype=torch.long)
                    amask = torch.ones((1, 8), dtype=torch.long)
                _ = model_cpu(ids, amask, bids, bmask, sf, char_ids=cids, char_mask=cmask)
            for idx_s, txt in enumerate(sample_texts):
                t0 = time.perf_counter()
                sf = torch.tensor(extract_script_linguistic_features([txt]), dtype=torch.float32)
                bids, bmask = encode_utf8_bytes_batch([txt], max_bytes=512)
                cids, cmask = encode_unicode_chars_batch([txt], max_chars=256)
                if tok is not None:
                    enc = tok([txt], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
                    ids, amask = enc["input_ids"], enc["attention_mask"]
                else:
                    ids = torch.zeros((1, 8), dtype=torch.long)
                    amask = torch.ones((1, 8), dtype=torch.long)
                out = model_cpu(ids, amask, bids, bmask, sf, char_ids=cids, char_mask=cmask)
                probs = torch.softmax(out["cat_logits"] / temp_cat, dim=-1)
                c_idx = int(probs.argmax(dim=-1).item())
                p_idx = int(out["prio_logits"].argmax(dim=-1).item())
                cf = float(probs.max().item())
                _ = HumanEscalationPolicy.evaluate_escalation(txt, CATEGORIES[c_idx], PRIORITIES[p_idx], detect_language(txt), raw_confidence=cf, inference_mode="neural")
                dt_ms = (time.perf_counter() - t0) * 1000.0
                if idx_s == 0:
                    cold_ms = dt_ms
                else:
                    warm_lats.append(dt_ms)
        rss_after = proc.memory_info().rss / (1024 ** 2)
        cpu_bench = {
            "cold_ms": round(cold_ms, 2),
            "warm_n": len(warm_lats),
            "warm_mean_ms": round(float(np.mean(warm_lats)), 2) if warm_lats else 0.0,
            "warm_p50_ms": round(float(np.percentile(warm_lats, 50)), 2) if warm_lats else 0.0,
            "warm_p95_ms": round(float(np.percentile(warm_lats, 95)), 2) if warm_lats else 0.0,
            "warm_p99_ms": round(float(np.percentile(warm_lats, 99)), 2) if warm_lats else 0.0,
            "peak_process_rss_mb": round(rss_after, 1),
            "model_fp32_weights_mb": merged_fp32_mb,
            "model_disk_mb": model_disk_mb,
            "model_delta_rss_mb": round(max(0.0, rss_after - rss_before), 1),
        }

    summary_msg = f"[{model_key} seed={seed}] done in {train_secs}s | best_ep={best_epoch}/{epochs} | val_f1={best_val_f1:.4f} | vram={peak_vram_mb}MB | disk={model_disk_mb}MB"
    log_lines.append(summary_msg)
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / f"{experiment_id}.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    print(f"    {summary_msg}", flush=True)

    del model, model_cpu, encoder, opt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "status": "COMPLETED",
        "experiment_id": experiment_id,
        "model_key": model_key,
        "encoder_repo": encoder_repo,
        "hf_resolved_revision": resolved_hf_rev,
        "hf_local_cache_used": used_local_cache,
        "fusion_type": fusion_type,
        "ablation_mode": ablation_mode,
        "adaptation_mode": adaptation_mode,
        "max_len": max_len,
        "epochs": epochs,
        "risk_loss_weight": risk_loss_weight,
        "seed": seed,
        "seed_config": seed_config,
        "config_sha256": sha256_canonical_lf(ROOT / "configs/training/research_v5_remote_gpu.yaml") if (ROOT / "configs/training/research_v5_remote_gpu.yaml").exists() else None,
        "dataset_manifest_sha256": sha256_canonical_lf(ROOT / "data/v5/dataset_v5_manifest.json") if (ROOT / "data/v5/dataset_v5_manifest.json").exists() else None,
        "device_used": str(device),
        "gpu_name": (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"),
        "mixed_precision": ("bf16" if (use_amp and use_bf16) else ("fp16_gradscaler" if use_amp else ("fp32_overflow_fallback" if _force_fp32 else "fp32"))),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "model_fp32_weights_mb": merged_fp32_mb,
        "model_disk_mb": model_disk_mb,
        "model_state_sha256": model_state_sha256,
        "checkpoint_path": checkpoint_rel_path,
        "checkpoint_sha256": checkpoint_sha256,
        "checkpoint_disk_mb": checkpoint_disk_mb,
        "best_epoch": best_epoch,
        "val_combined_score": round(best_val_f1, 4),
        "train_seconds": train_secs,
        "peak_vram_mb": peak_vram_mb,
        "training_history": training_history,
        "calibration_fit": {
            "temperature_cat": round(temp_cat, 4),
            "temperature_prio": round(temp_prio, 4),
            "cal_uncalibrated_ece": uncal_cal_ece,
            "cal_calibrated_ece": cal_cal_ece,
            "cal_prio_uncalibrated_ece": uncal_prio_ece,
            "cal_prio_calibrated_ece": cal_prio_ece,
        },
        "cpu_benchmark": cpu_bench,
        "splits": eval_out,
    }


# ==============================================================================
# 3. Tokenizer Fragmentation & Sequence Length Study
# ==============================================================================
def run_tokenizer_fertility_study(
    rows: Sequence[Dict[str, Any]],
    *,
    allow_hf_download: bool = False,
) -> Dict[str, Any]:
    tokenizers_to_check = {k: v["repo"] for k, v in ENCODER_REGISTRY.items()}
    tokenizers_to_check["qwen25_05b"] = "Qwen/Qwen2.5-0.5B-Instruct"

    try:
        from transformers import AutoTokenizer
    except ImportError:
        return {k: {"status": "SKIPPED_MISSING_TRANSFORMERS"} for k in tokenizers_to_check}

    report: Dict[str, Any] = {}

    by_script: Dict[str, List[str]] = {}
    for r in rows:
        sc = r.get("script_type", r.get("language", "english"))
        by_script.setdefault(sc, []).append(r["text"])

    for tkey, repo in tokenizers_to_check.items():
        source, local_only, _ = _resolve_hf_source(repo, allow_download=allow_hf_download)
        if not source:
            report[tkey] = {"status": "SKIPPED_NOT_CACHED"}
            continue
        tok = _load_validated_tokenizer(AutoTokenizer, source, local_files_only=local_only)
        sc_stats: Dict[str, Any] = {}
        for sc, texts in sorted(by_script.items()):
            fertilities, tok_lens = [], []
            for t in texts:
                words = max(1, len(t.split()))
                ids = tok.encode(t, add_special_tokens=False)
                fertilities.append(len(ids) / words)
                tok_lens.append(len(ids))
            sc_stats[sc] = {
                "n": len(texts),
                "mean_fertility_subwords_per_word": round(float(np.mean(fertilities)), 3),
                "p95_token_length": int(np.percentile(tok_lens, 95)),
                "truncation_rate_len64": round(sum(1 for tlen in tok_lens if tlen > 62) / max(1, len(tok_lens)), 4),
                "truncation_rate_len128": round(sum(1 for tlen in tok_lens if tlen > 126) / max(1, len(tok_lens)), 4),
            }
        report[tkey] = {"status": "COMPLETED", "vocab_size": len(tok), "by_script": sc_stats}
    return report


def _write_json(path: Path, data: Any) -> None:
    """Atomically write JSON via temp file + os.replace to prevent partial-write corruption."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(f"{path.suffix}.tmp")
    tmp_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


def _load_existing_json(path: Path) -> Dict[str, Any]:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def run_learning_curve_point(
    sub_tr: Sequence[Dict[str, Any]],
    val_rows: Sequence[Dict[str, Any]],
    cal_rows: Sequence[Dict[str, Any]],
    eval_splits: Dict[str, List[Dict[str, Any]]],
    *,
    frac: float,
    best_repo: Optional[str],
    seed: int = 42,
    allow_hf_download: bool = False,
    full_gated_entry: Optional[Dict[str, Any]] = None,
    checkpoint_dir: Optional[Path] = None,
    run_neural: bool = True,
) -> Dict[str, Any]:
    """Execute one diagnostic learning-curve point with dynamic 3->2->skip CV validation."""
    cv_cat, cat_counts, cat_reason = resolve_cv_folds_for_subset([r["category"] for r in sub_tr], max_folds=3)
    cv_prio, prio_counts, prio_reason = resolve_cv_folds_for_subset([r["priority"] for r in sub_tr], max_folds=3)
    if cv_cat is None or cv_prio is None:
        return {
            "status": "SKIPPED_INSUFFICIENT_CLASS_SUPPORT",
            "skip_reason": cat_reason or prio_reason,
            "fraction": frac,
            "n_train": len(sub_tr),
            "cv_folds_cat": cv_cat,
            "cv_folds_prio": cv_prio,
            "cat_class_counts": cat_counts,
            "prio_class_counts": prio_counts,
            "calibrated_linear_svm": None,
            "dual_stream_gated": None,
        }

    try:
        cl_lc = run_classical_and_heuristic_eval(
            sub_tr,
            val_rows,
            cal_rows,
            eval_splits,
            seed=seed,
            only_models=("calibrated_linear_svm",),
            allow_lt2_fallback=False,
        )
        svm_res = cl_lc["calibrated_linear_svm"]
        if svm_res.get("status") != "COMPLETED":
            return {
                "status": svm_res.get("status", "SKIPPED_INSUFFICIENT_CLASS_SUPPORT"),
                "skip_reason": svm_res.get("skip_reason"),
                "fraction": frac,
                "n_train": len(sub_tr),
                "cv_folds_cat": cv_cat,
                "cv_folds_prio": cv_prio,
                "cat_class_counts": cat_counts,
                "prio_class_counts": prio_counts,
                "calibrated_linear_svm": None,
                "dual_stream_gated": None,
            }

        ds_splits = None
        if run_neural:
            if abs(frac - 1.0) < 1e-6 and full_gated_entry and full_gated_entry.get("status") == "COMPLETED":
                ds_lc = full_gated_entry
            else:
                ds_lc = train_and_evaluate_neural(
                    f"lc_dual_{int(round(frac * 100))}",
                    best_repo,
                    sub_tr,
                    val_rows,
                    cal_rows,
                    eval_splits,
                    fusion_type="gated",
                    ablation_mode="full",
                    adaptation_mode="lora_r16",
                    epochs=5,
                    batch_size=16,
                    seed=seed,
                    allow_hf_download=allow_hf_download,
                    checkpoint_dir=checkpoint_dir,
                )
            ds_splits = ds_lc.get("splits")

        return {
            "status": "COMPLETED",
            "fraction": frac,
            "n_train": len(sub_tr),
            "cv_folds_cat": cv_cat,
            "cv_folds_prio": cv_prio,
            "cat_class_counts": cat_counts,
            "prio_class_counts": prio_counts,
            "calibrated_linear_svm": svm_res["splits"],
            "dual_stream_gated": ds_splits,
        }
    except Exception as exc:
        return {
            "status": "ERROR",
            "error": f"{type(exc).__name__}: {exc}",
            "fraction": frac,
            "n_train": len(sub_tr),
            "cv_folds_cat": cv_cat,
            "cv_folds_prio": cv_prio,
            "calibrated_linear_svm": None,
            "dual_stream_gated": None,
        }


def run_all_research_experiments(
    out_dir: Path = ROOT / "experiments/artifacts/research_v5",
    resume: bool = True,
    stage: str = "all",
    allow_hf_download: bool = False,
    max_dual_backbones: int = 4,
    best_backbone_override: Optional[str] = None,
    seed_subset: Optional[Sequence[int]] = None,
    model_subset: Optional[Sequence[str]] = None,
    precision_mode: str = "auto",
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = out_dir / "checkpoints"
    log_dir = out_dir / "logs"
    valid_stages = {"all", "tokenizer", "classical", "neural", "classical_neural", "ablations", "multiseed", "multiseed_full"}
    if stage not in valid_stages:
        raise ValueError(f"Unsupported stage '{stage}'. Choose from {sorted(valid_stages)}")
    target_seeds = [int(s) for s in seed_subset] if seed_subset else list(FIVE_SEEDS)
    if not target_seeds or any(s not in FIVE_SEEDS for s in target_seeds):
        raise ValueError(f"Invalid seed_subset {target_seeds}; allowed seeds are {FIVE_SEEDS}")
    v5_nat = ROOT / "data/v5/natural"
    v5_ml = ROOT / "data/v5/multilingual"
    v5_chl = ROOT / "data/v5/challenge/enriched_safety_challenge_v5.jsonl"

    nat_train = load_jsonl(v5_nat / "train.jsonl")
    nat_val = load_jsonl(v5_nat / "val.jsonl")
    nat_cal = load_jsonl(v5_nat / "cal.jsonl")
    nat_test = load_jsonl(v5_nat / "test.jsonl")
    nat_unseen_org = load_jsonl(v5_nat / "test_unseen_org.jsonl")
    nat_future = load_jsonl(v5_nat / "test_future_time.jsonl")

    ml_train = load_jsonl(v5_ml / "train.jsonl")
    ml_val = load_jsonl(v5_ml / "val.jsonl")
    ml_cal = load_jsonl(v5_ml / "cal.jsonl")
    ml_test = load_jsonl(v5_ml / "test.jsonl")

    v4_test = load_jsonl(ROOT / "data/v4/test.jsonl")
    hr70 = load_jsonl(ROOT / "data/evaluation/high_risk_challenge_set.jsonl")
    v5_challenge = load_jsonl(v5_chl)

    comb_train = nat_train + ml_train
    comb_val = nat_val + ml_val
    comb_cal = nat_cal + ml_cal

    eval_splits = {
        "v5_natural_test": nat_test,
        "v5_unseen_org": nat_unseen_org,
        "v5_future_time": nat_future,
        "v5_multilingual_test": ml_test,
        "v4_test": v4_test,
        "v5_challenge": v5_challenge,
        "hr70_challenge": hr70,
    }

    tok_p = out_dir / "tokenizer_study.json"
    if stage in ("all", "tokenizer"):
        if resume and tok_p.exists():
            print("[Research] 1/5 Reusing existing tokenizer_study.json", flush=True)
        else:
            print("[Research] 1/5 Running Tokenizer Fertility & Truncation Study...", flush=True)
            _write_json(tok_p, run_tokenizer_fertility_study(ml_val + nat_val[:200], allow_hf_download=allow_hf_download))

    cl_p = out_dir / "classical_baselines.json"
    if stage in ("all", "classical", "classical_neural"):
        if resume and cl_p.exists():
            print("[Research] 2/5 Reusing existing classical_baselines.json", flush=True)
        else:
            print("[Research] 2/5 Running Classical & Heuristic Baselines...", flush=True)
            _write_json(cl_p, run_classical_and_heuristic_eval(comb_train, comb_val, comb_cal, eval_splits, seed=42))

    # 3. Single-Stream Multilingual Backbones + Proposed Dual-Stream
    nl_p = out_dir / "model_ladder_neural.json"
    neural_models_res: Dict[str, Any] = _load_existing_json(nl_p) if nl_p.exists() else {}
    best_enc_key = None
    best_enc_val = -1.0
    if stage in ("all", "neural", "classical_neural"):
        print("[Research] 3/5 Training & Evaluating Multilingual Backbones + Dual-Stream...", flush=True)
        if not resume:
            neural_models_res = {}

        if neural_models_res.get("char_cnn_script_only", {}).get("status") != "COMPLETED":
            neural_models_res["char_cnn_script_only"] = train_and_evaluate_neural(
                "char_cnn_script_only", None, comb_train, comb_val, comb_cal, eval_splits,
                fusion_type="concat", ablation_mode="char_script_only", adaptation_mode="full_ft",
                epochs=12, batch_size=32, seed=42, measure_cpu_bench=True,
                allow_hf_download=allow_hf_download, checkpoint_dir=checkpoint_dir,
            )
            _write_json(nl_p, neural_models_res)

        for mkey, meta in ENCODER_REGISTRY.items():
            k_cls = f"{mkey}_cls"
            if neural_models_res.get(k_cls, {}).get("status") != "COMPLETED":
                print(f"  -> Training single-stream backbone {mkey} ({meta['repo']})...", flush=True)
                neural_models_res[k_cls] = train_and_evaluate_neural(
                    k_cls, meta["repo"], comb_train, comb_val, comb_cal, eval_splits,
                    fusion_type="concat", ablation_mode="encoder_only", adaptation_mode="lora_r16",
                    epochs=6, batch_size=16, seed=42, measure_cpu_bench=True,
                    allow_hf_download=allow_hf_download, checkpoint_dir=checkpoint_dir,
                )
                _write_json(nl_p, neural_models_res)
            res = neural_models_res[k_cls]
            if res.get("status") == "COMPLETED" and res["val_combined_score"] > best_enc_val:
                best_enc_val = res["val_combined_score"]
                best_enc_key = mkey
    else:
        for mkey in ENCODER_REGISTRY:
            res = neural_models_res.get(f"{mkey}_cls", {})
            if res.get("status") == "COMPLETED" and res.get("val_combined_score", -1.0) > best_enc_val:
                best_enc_val = res["val_combined_score"]
                best_enc_key = mkey

    ds_candidates: List[str] = []
    for k in (best_enc_key, "xlmr", "muril", "indicbert_v2", "hing_roberta", "mbert", "distil_mbert"):
        if k and k in ENCODER_REGISTRY and k not in ds_candidates:
            src_k, _, _ = _resolve_hf_source(ENCODER_REGISTRY[k]["repo"], allow_download=allow_hf_download)
            if src_k:
                ds_candidates.append(k)
        if len(ds_candidates) >= max(1, max_dual_backbones):
            break

    best_ds_key = best_backbone_override or (ds_candidates[0] if ds_candidates else "xlmr")
    best_ds_val = -1.0
    if stage in ("all", "neural", "classical_neural"):
        for k in ds_candidates:
            dk = f"dual_stream_gated_{k}"
            if neural_models_res.get(dk, {}).get("status") != "COMPLETED":
                print(f"  -> Training Proposed Dual-Stream Gated on {k}...", flush=True)
                neural_models_res[dk] = train_and_evaluate_neural(
                    dk, ENCODER_REGISTRY[k]["repo"], comb_train, comb_val, comb_cal, eval_splits,
                    fusion_type="gated", ablation_mode="full", adaptation_mode="lora_r16",
                    epochs=6, batch_size=16, seed=42, measure_cpu_bench=True,
                    allow_hf_download=allow_hf_download, checkpoint_dir=checkpoint_dir,
                )
                _write_json(nl_p, neural_models_res)
            if (not best_backbone_override) and neural_models_res[dk].get("val_combined_score", -1.0) > best_ds_val:
                best_ds_val = neural_models_res[dk]["val_combined_score"]
                best_ds_key = k
    elif not best_backbone_override:
        for k in ENCODER_REGISTRY:
            res_ds = neural_models_res.get(f"dual_stream_gated_{k}", {})
            if res_ds.get("status") == "COMPLETED" and res_ds.get("val_combined_score", -1.0) > best_ds_val:
                best_ds_val = res_ds["val_combined_score"]
                best_ds_key = k

    best_repo = ENCODER_REGISTRY[best_ds_key]["repo"]
    if stage in ("all", "neural", "classical_neural"):
        concat_best_key = f"dual_stream_concat_{best_ds_key}"
        if neural_models_res.get(concat_best_key, {}).get("status") != "COMPLETED":
            print(f"  -> Training Proposed Dual-Stream Concat on {best_ds_key}...", flush=True)
            neural_models_res[concat_best_key] = train_and_evaluate_neural(
                concat_best_key, best_repo, comb_train, comb_val, comb_cal, eval_splits,
                fusion_type="concat", ablation_mode="full", adaptation_mode="lora_r16",
                epochs=6, batch_size=16, seed=42, measure_cpu_bench=True,
                allow_hf_download=allow_hf_download, checkpoint_dir=checkpoint_dir,
            )
            _write_json(nl_p, neural_models_res)

    if stage in ("all", "ablations"):
        # 4. Controlled Ablations on best_ds_key
        print(f"[Research] 4/5 Running Controlled Ablations & Learning Curves on {best_ds_key}...", flush=True)
        ab_p = out_dir / "ablations_and_curves.json"
        ablations: Dict[str, Any] = _load_existing_json(ab_p) if resume else {}
        for sec in ("fusion", "component", "adaptation", "risk_head", "seq_len", "learning_curve"):
            ablations.setdefault(sec, {})

        ablation_eval_splits = {
            "v5_natural_test": nat_test,
            "v5_multilingual_test": ml_test,
            "v5_unseen_org": nat_unseen_org,
            "v5_future_time": nat_future,
        }

        # Fusion ablations
        for ftype in ("concat", "gated", "attention", "residual"):
            if ablations["fusion"].get(ftype, {}).get("status") != "COMPLETED":
                ablations["fusion"][ftype] = train_and_evaluate_neural(
                    f"ablate_fusion_{ftype}", best_repo, comb_train, comb_val, comb_cal, ablation_eval_splits,
                    fusion_type=ftype, ablation_mode="full", adaptation_mode="lora_r16",
                    epochs=5, batch_size=16, seed=42, allow_hf_download=allow_hf_download,
                    checkpoint_dir=checkpoint_dir,
                )
                _write_json(ab_p, ablations)

        # Component ablations (reuse gated from fusion if cmode == 'full')
        for cmode in ("full", "encoder_only", "encoder_char", "encoder_script", "char_only", "script_only", "char_script_only"):
            if ablations["component"].get(cmode, {}).get("status") != "COMPLETED":
                if cmode == "full" and ablations["fusion"].get("gated", {}).get("status") == "COMPLETED":
                    ablations["component"][cmode] = ablations["fusion"]["gated"]
                else:
                    is_no_enc = cmode in ("char_only", "script_only", "char_script_only")
                    ablations["component"][cmode] = train_and_evaluate_neural(
                        f"ablate_comp_{cmode}",
                        (None if is_no_enc else best_repo),
                        comb_train,
                        comb_val,
                        comb_cal,
                        ablation_eval_splits,
                        fusion_type=("concat" if is_no_enc else "gated"),
                        ablation_mode=cmode,
                        adaptation_mode=("full_ft" if is_no_enc else "lora_r16"),
                        epochs=(12 if is_no_enc else 5),
                        batch_size=(32 if is_no_enc else 16),
                        seed=42,
                        allow_hf_download=allow_hf_download,
                        checkpoint_dir=checkpoint_dir,
                    )
                _write_json(ab_p, ablations)

        # Adaptation regime ablations
        for amode in ("frozen", "lora_r8", "lora_r16", "class_balanced", "hard_neg", "dapt_lora"):
            if ablations["adaptation"].get(amode, {}).get("status") != "COMPLETED":
                if amode == "lora_r16" and ablations["fusion"].get("gated", {}).get("status") == "COMPLETED":
                    ablations["adaptation"][amode] = ablations["fusion"]["gated"]
                else:
                    ablations["adaptation"][amode] = train_and_evaluate_neural(
                        f"ablate_adapt_{amode}", best_repo, comb_train, comb_val, comb_cal, ablation_eval_splits,
                        fusion_type="gated", ablation_mode="full", adaptation_mode=amode,
                        epochs=5, batch_size=16, seed=42, allow_hf_download=allow_hf_download,
                        checkpoint_dir=checkpoint_dir,
                    )
                _write_json(ab_p, ablations)

        if ablations["adaptation"].get("distil_full_ft_fp32", {}).get("status") != "COMPLETED":
            ablations["adaptation"]["distil_full_ft_fp32"] = train_and_evaluate_neural(
                "ablate_distil_full_ft_fp32", ENCODER_REGISTRY["distil_mbert"]["repo"],
                comb_train, comb_val, comb_cal, ablation_eval_splits,
                fusion_type="gated", ablation_mode="full", adaptation_mode="full_ft",
                epochs=5, batch_size=16, seed=42, allow_hf_download=allow_hf_download,
                checkpoint_dir=checkpoint_dir,
            )
            _write_json(ab_p, ablations)

        # Auxiliary risk-head contribution ablation
        if ablations["risk_head"].get("with_risk_head", {}).get("status") != "COMPLETED":
            if ablations["fusion"].get("gated", {}).get("status") == "COMPLETED":
                ablations["risk_head"]["with_risk_head"] = ablations["fusion"]["gated"]
                _write_json(ab_p, ablations)
        if ablations["risk_head"].get("without_risk_head", {}).get("status") != "COMPLETED":
            ablations["risk_head"]["without_risk_head"] = train_and_evaluate_neural(
                "ablate_risk_head_off", best_repo, comb_train, comb_val, comb_cal, ablation_eval_splits,
                fusion_type="gated", ablation_mode="full", adaptation_mode="lora_r16",
                epochs=5, batch_size=16, seed=42, risk_loss_weight=0.0,
                allow_hf_download=allow_hf_download, checkpoint_dir=checkpoint_dir,
            )
            _write_json(ab_p, ablations)

        for slen in (64, 128, 256, 512):
            s_key = str(slen)
            if ablations["seq_len"].get(s_key, {}).get("status") != "COMPLETED":
                bs = 8 if slen == 512 else 16
                ablations["seq_len"][s_key] = train_and_evaluate_neural(
                    f"ablate_len_{slen}", best_repo, comb_train, comb_val, comb_cal,
                    {"v5_natural_test": nat_test, "v5_multilingual_test": ml_test},
                    fusion_type="gated", ablation_mode="full", adaptation_mode="lora_r16",
                    max_len=slen, epochs=4, batch_size=bs, seed=42, measure_cpu_bench=True,
                    allow_hf_download=allow_hf_download, checkpoint_dir=checkpoint_dir,
                )
                _write_json(ab_p, ablations)

        rng_lc = random.Random(42)
        shuffled_tr = list(comb_train)
        rng_lc.shuffle(shuffled_tr)
        for frac in (0.10, 0.25, 0.50, 0.75, 1.00):
            lc_key = f"{int(frac * 100)}pct"
            existing_lc = ablations["learning_curve"].get(lc_key, {})
            if existing_lc.get("status") not in ("COMPLETED", "SKIPPED_INSUFFICIENT_CLASS_SUPPORT") and (
                "calibrated_linear_svm" not in existing_lc or existing_lc.get("status") == "ERROR"
            ):
                sub_n = max(40, int(round(len(shuffled_tr) * frac)))
                sub_tr = shuffled_tr[:sub_n]
                ablations["learning_curve"][lc_key] = run_learning_curve_point(
                    sub_tr,
                    comb_val,
                    comb_cal,
                    {"v5_natural_test": nat_test, "v5_multilingual_test": ml_test},
                    frac=frac,
                    best_repo=best_repo,
                    seed=42,
                    allow_hf_download=allow_hf_download,
                    full_gated_entry=ablations["fusion"].get("gated"),
                    checkpoint_dir=checkpoint_dir,
                    run_neural=True,
                )
                _write_json(ab_p, ablations)

    # 5. 5-Seed Statistical Evaluation on strongest candidates (and optional full ladder expansion)
    if stage in ("all", "multiseed", "multiseed_full"):
        print("[Research] 5/5 Running 5-Seed Multi-Seed Runs...", flush=True)
        ms_p = out_dir / "multiseed_runs.json"
        multiseed: Dict[str, Any] = _load_existing_json(ms_p) if resume else {}
        best_cls_key = f"{best_ds_key}_cls"
        best_dual_key = f"dual_stream_gated_{best_ds_key}"
        best_concat_key = f"dual_stream_concat_{best_ds_key}"
        runner_up_bb = "hing_roberta" if best_ds_key != "hing_roberta" else "indicbert_v2"
        runner_up_cls_key = f"{runner_up_bb}_cls"

        ms_specs: List[Tuple[str, str, Optional[str], str, str, str, int, int]] = [
            ("calibrated_linear_svm", "classical", None, "concat", "full", "classical", 0, 0),
            ("char_cnn_script_only", "neural", None, "concat", "char_script_only", "full_ft", 12, 32),
            (best_cls_key, "neural", best_repo, "concat", "encoder_only", "lora_r16", 6, 16),
            (runner_up_cls_key, "neural", ENCODER_REGISTRY[runner_up_bb]["repo"], "concat", "encoder_only", "lora_r16", 6, 16),
            (best_dual_key, "neural", best_repo, "gated", "full", "lora_r16", 6, 16),
            (best_concat_key, "neural", best_repo, "concat", "full", "lora_r16", 6, 16),
        ]
        if stage == "multiseed_full":
            seen_mk = {spec[0] for spec in ms_specs}
            for ek, emeta in ENCODER_REGISTRY.items():
                ek_cls = f"{ek}_cls"
                if ek_cls not in seen_mk:
                    ms_specs.append((ek_cls, "neural", emeta["repo"], "concat", "encoder_only", "lora_r16", 6, 16))
                    seen_mk.add(ek_cls)
            for f_extra in ("attention", "residual"):
                fk = f"dual_stream_{f_extra}_{best_ds_key}"
                if fk not in seen_mk:
                    ms_specs.append((fk, "neural", best_repo, f_extra, "full", "lora_r16", 6, 16))
                    seen_mk.add(fk)

        if model_subset:
            allowed_ms = {spec[0] for spec in ms_specs}
            unknown_ms = [m for m in model_subset if m not in allowed_ms]
            if unknown_ms:
                raise ValueError(f"Invalid model_subset {unknown_ms}; valid models for multiseed are {sorted(allowed_ms)}")
            selected_ms_set = set(model_subset)
            ms_specs = [spec for spec in ms_specs if spec[0] in selected_ms_set]

        if not multiseed or multiseed.get("best_backbone") != best_ds_key:
            multiseed = {
                "seeds": list(target_seeds),
                "best_backbone": best_ds_key,
                "classical_determinism_disclosure": (
                    "calibrated_linear_svm uses deterministic LinearSVC convex optimization; "
                    "seed varies only internal 3-fold CalibratedClassifierCV splitting and is flagged non-stochastic."
                ),
                "models": {spec[0]: [] for spec in ms_specs},
            }
        else:
            existing_seeds = set(multiseed.get("seeds", []))
            combined_seeds = existing_seeds | set(target_seeds)
            multiseed["seeds"] = [s for s in FIVE_SEEDS if s in combined_seeds]
            multiseed.setdefault("models", {})
            for spec in ms_specs:
                multiseed["models"].setdefault(spec[0], [])

        for sd in target_seeds:
            for mk, kind, repo_id, f_type, a_mode, ad_mode, ep_n, bs_n in ms_specs:
                done_seeds = {
                    r.get("seed")
                    for r in multiseed["models"][mk]
                    if r.get("status") == "COMPLETED" or r.get("is_stochastic_baseline") is False
                }
                if sd in done_seeds:
                    continue
                if kind == "classical":
                    cl_s = run_classical_and_heuristic_eval(
                        comb_train, comb_val, comb_cal, eval_splits, seed=sd,
                        only_models=("calibrated_linear_svm",),
                    )
                    cl_entry = cl_s["calibrated_linear_svm"]
                    multiseed["models"][mk].append({
                        "status": "COMPLETED",
                        "seed": sd,
                        "is_stochastic_baseline": False,
                        "cpu_benchmark": {
                            "warm_p50_ms": cl_entry.get("cpu_latency_p50_ms"),
                            "warm_p95_ms": cl_entry.get("cpu_latency_p95_ms"),
                            "warm_p99_ms": cl_entry.get("cpu_latency_p99_ms"),
                            "peak_process_rss_mb": round(psutil.Process().memory_info().rss / (1024 ** 2), 1),
                        },
                        "splits": cl_entry["splits"],
                    })
                else:
                    seed42_entry = neural_models_res.get(mk, {})
                    if (
                        sd == 42
                        and seed42_entry.get("status") == "COMPLETED"
                        and seed42_entry.get("seed") == 42
                        and "splits" in seed42_entry
                    ):
                        multiseed["models"][mk].append(seed42_entry)
                    else:
                        multiseed["models"][mk].append(
                            train_and_evaluate_neural(
                                mk, repo_id, comb_train, comb_val, comb_cal, eval_splits,
                                fusion_type=f_type, ablation_mode=a_mode, adaptation_mode=ad_mode,
                                epochs=ep_n, batch_size=bs_n, seed=sd, measure_cpu_bench=True,
                                allow_hf_download=allow_hf_download,
                                checkpoint_dir=checkpoint_dir, log_dir=log_dir,
                                precision_mode=precision_mode,
                            )
                        )
                _write_json(ms_p, multiseed)

    summary_index = {
        "best_backbone": best_ds_key,
        "dual_stream_candidates": ds_candidates,
        "stage_executed": stage,
        "allow_hf_download": allow_hf_download,
        "run_metadata": collect_run_metadata(),
        "checkpoints_saved": len(list(checkpoint_dir.glob("*.pt"))) if checkpoint_dir.exists() else 0,
        "artifacts": [
            "tokenizer_study.json",
            "classical_baselines.json",
            "model_ladder_neural.json",
            "ablations_and_curves.json",
            "multiseed_runs.json",
        ],
    }
    _write_json(out_dir / "research_index.json", summary_index)
    return summary_index


def main() -> None:
    ap = argparse.ArgumentParser(description="Run controlled multilingual neural research experiments on V5 & V4")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "experiments/artifacts/research_v5")
    ap.add_argument("--stage", default="all", choices=["all", "tokenizer", "classical", "neural", "classical_neural", "ablations", "multiseed", "multiseed_full"])
    ap.add_argument("--no-resume", action="store_true", help="Re-run all stages from scratch instead of resuming completed runs")
    ap.add_argument("--allow-hf-download", action="store_true", help="Allow downloading public HuggingFace checkpoints when not cached locally")
    ap.add_argument("--max-dual-backbones", type=int, default=4, help="Number of top multilingual backbones to pair with Dual-Stream")
    ap.add_argument("--best-backbone", default=None, help="Explicitly fix backbone key for ablations/multiseed if desired")
    ap.add_argument("--seed-subset", default=None, help="Comma-separated seed subset from [42,1337,2026,7,99] for resumable multiseed batches")
    ap.add_argument("--model-subset", default=None, help="Comma-separated model keys for single-model remote multiseed execution")
    ap.add_argument("--precision-mode", default="auto", choices=["auto", "fp16_gradscaler", "fp32"], help="Mixed precision policy")
    args = ap.parse_args()
    parsed_seeds = [int(x.strip()) for x in args.seed_subset.split(",") if x.strip()] if args.seed_subset else None
    parsed_models = [x.strip() for x in args.model_subset.split(",") if x.strip()] if args.model_subset else None
    res = run_all_research_experiments(
        out_dir=args.out_dir,
        resume=not args.no_resume,
        stage=args.stage,
        allow_hf_download=args.allow_hf_download,
        max_dual_backbones=args.max_dual_backbones,
        best_backbone_override=args.best_backbone,
        seed_subset=parsed_seeds,
        model_subset=parsed_models,
        precision_mode=args.precision_mode,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
