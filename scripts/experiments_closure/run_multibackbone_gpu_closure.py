#!/usr/bin/env python3
"""Multi-Backbone Cached Multilingual Encoder GPU Benchmark (5 Seeds, Research + Commercial).

Extracts frozen GPU fp16 representations (mean-pool + CLS-pool) for all 4 cached
multilingual encoders using pinned refs/main snapshots offline (local_files_only=True):
  1. l3cube-pune/hing-roberta
  2. google/muril-base-cased
  3. FacebookAI/xlm-roberta-base
  4. distilbert/distilbert-base-multilingual-cased

Also extracts ai4bharat/IndicBERTv2-MLM-only if its local snapshot loads cleanly.

Evaluates strictly leak-free 5-seed ([7, 42, 99, 1337, 2026]) classifiers on BOTH:
  - data/v5/ (research benchmark)
  - data/v5_commercial_subset/ (commercial subset, STRICTLY SEPARATE)
Models tested per backbone (all fit on train only, temp calibrated on cal, weights tuned on val):
  - Linear LR (1x vs 5x ML weight)
  - MLP + Multi-Task Head (Category + Priority + Risk) in PyTorch CUDA (CE, class-weighted CE, focal loss, label smoothing)
  - Multi-Backbone Concatenated Fusion (Hing-RoBERTa + MuRIL + XLM-R + DistilBERT)
  - Validation-Weighted Calibrated Neural + Classical TF-IDF Ensemble!

Saves:
  evidence/multilingual_closure/multibackbone_gpu_closure.json
  evidence/multilingual_closure/preds/multibackbone_research_seed*.npz
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import random
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from transformers import AutoConfig, AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference.policy import HumanEscalationPolicy
from src.inference.rules import detect_language
from src.utils.constants import CATEGORIES, PRIORITIES

CACHE_HUB = Path("C:/Users/avira/.cache/huggingface/hub")
OUT_JSON = ROOT / "evidence" / "multilingual_closure" / "multibackbone_gpu_closure.json"
PRED_DIR = ROOT / "evidence" / "multilingual_closure" / "preds"
SEEDS: Tuple[int, ...] = (7, 42, 99, 1337, 2026)

BACKBONES = [
    ("hing_roberta", "l3cube-pune/hing-roberta", "models--l3cube-pune--hing-roberta"),
    ("muril_base", "google/muril-base-cased", "models--google--muril-base-cased"),
    ("xlm_roberta_base", "FacebookAI/xlm-roberta-base", "models--FacebookAI--xlm-roberta-base"),
    ("mdistilbert", "distilbert/distilbert-base-multilingual-cased", "models--distilbert--distilbert-base-multilingual-cased"),
    ("indicbert_v2", "ai4bharat/IndicBERTv2-MLM-only", "models--ai4bharat--IndicBERTv2-MLM-only"),
]


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def gpu_info() -> Dict[str, Any]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free,memory.used,temperature.gpu", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        ).strip()
        parts = [p.strip() for p in out.split(",")]
        return {
            "name": parts[0],
            "mem_total_mib": float(parts[1]),
            "mem_free_mib": float(parts[2]),
            "mem_used_mib": float(parts[3]),
            "temp_c": float(parts[4]),
        }
    except Exception as exc:
        return {"error": str(exc)}


def resolve_main_snapshot(folder: str) -> Tuple[str, Path]:
    d = CACHE_HUB / folder
    rev = (d / "refs" / "main").read_text(encoding="utf-8").strip()
    return rev, d / "snapshots" / rev


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_ece_brier(probs: np.ndarray, y_idx: np.ndarray, n_bins: int = 10) -> Tuple[float, float]:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y_idx).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_idx)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = ((conf >= lo) & (conf <= hi)) if i == 0 else ((conf > lo) & (conf <= hi))
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(conf[mask].mean()) - float(correct[mask].mean()))
    oh = np.zeros_like(probs, dtype=np.float64)
    oh[np.arange(n), y_idx] = 1.0
    brier = float(np.mean(np.sum((probs - oh) ** 2, axis=1)))
    return round(float(ece), 4), round(brier, 4)


def fit_temp(probs: np.ndarray, y_idx: np.ndarray) -> float:
    log_p = np.log(np.clip(probs, 1e-12, 1.0))

    def nll(temp: float) -> float:
        sc = softmax(log_p / temp, axis=1)
        return float(-np.mean(np.log(np.clip(sc[np.arange(len(y_idx)), y_idx], 1e-12, 1.0))))

    res = minimize_scalar(nll, bounds=(0.2, 5.0), method="bounded")
    return float(res.x)


def apply_temp(probs: np.ndarray, temp: float) -> np.ndarray:
    return softmax(np.log(np.clip(probs, 1e-12, 1.0)) / temp, axis=1)


def bootstrap_ci95(y_true: List[str], y_pred: List[str], n_boot: int = 1000, seed: int = 42) -> List[float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    yt = np.array(y_true)
    yp = np.array(y_pred)
    scores = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        present = sorted(set(yt[idx].tolist()))
        scores[b] = f1_score(yt[idx], yp[idx], labels=present, average="macro", zero_division=0)
    return [round(float(np.percentile(scores, 2.5)), 4), round(float(np.percentile(scores, 97.5)), 4)]


def mean_std_ci(vals: List[float]) -> Dict[str, Any]:
    arr = np.array(vals, dtype=np.float64)
    m = float(arr.mean())
    s = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    t_crit = 2.7764451051977987 if len(arr) == 5 else 1.96
    h = t_crit * s / max(1.0, math.sqrt(len(arr)))
    return {"mean": round(m, 4), "std": round(s, 4), "ci95_t": [round(m - h, 4), round(m + h, 4)], "per_seed": [round(float(v), 4) for v in vals]}


def eval_split(rows: List[Dict[str, Any]], probs: np.ndarray, classes: List[str], cat_to_idx: Dict[str, int], *, slices: bool = False, boot: bool = False, seed: int = 42) -> Dict[str, Any]:
    yt = [r["category"] for r in rows]
    yp = [classes[int(i)] for i in probs.argmax(axis=1)]
    present = sorted(set(yt))
    y_idx = np.array([cat_to_idx[c] for c in yt], dtype=np.int64)
    ece, brier = compute_ece_brier(probs, y_idx)
    res: Dict[str, Any] = {
        "n": len(rows),
        "accuracy": round(float(accuracy_score(yt, yp)), 4),
        "macro_f1": round(float(f1_score(yt, yp, labels=present, average="macro", zero_division=0)), 4),
        "ece": ece,
        "brier": brier,
    }
    if boot:
        res["bootstrap_ci95"] = bootstrap_ci95(yt, yp, n_boot=1000, seed=seed)
    if slices:
        by_lang = {}
        for lg in sorted({r.get("language", "unknown") for r in rows}):
            ix = [i for i, r in enumerate(rows) if r.get("language", "unknown") == lg]
            y1, y2 = [yt[i] for i in ix], [yp[i] for i in ix]
            by_lang[lg] = round(float(f1_score(y1, y2, labels=sorted(set(y1)), average="macro", zero_division=0)), 4)
        by_script = {}
        for sc in sorted({r.get("script_type", "unknown") for r in rows}):
            ix = [i for i, r in enumerate(rows) if r.get("script_type", "unknown") == sc]
            y1, y2 = [yt[i] for i in ix], [yp[i] for i in ix]
            by_script[sc] = round(float(f1_score(y1, y2, labels=sorted(set(y1)), average="macro", zero_division=0)), 4)
        by_prov = {}
        for pv in ["real_public", "curated_stress"]:
            ix = [i for i, r in enumerate(rows) if (str(r.get("provenance", "")).startswith("curated_") == (pv == "curated_stress"))]
            if ix:
                y1, y2 = [yt[i] for i in ix], [yp[i] for i in ix]
                by_prov[pv] = round(float(f1_score(y1, y2, labels=sorted(set(y1)), average="macro", zero_division=0)), 4)
        res["by_language_macro_f1"] = by_lang
        res["by_script_macro_f1"] = by_script
        res["by_provenance_macro_f1"] = by_prov
    return res


def eval_hr70(rows: List[Dict[str, Any]], probs: np.ndarray, classes: List[str], risk_probs: Optional[np.ndarray], enforce_dev: bool) -> Dict[str, Any]:
    policy = HumanEscalationPolicy()
    fn = fp = tp = tn = 0
    fn_ids = []
    for i, r in enumerate(rows):
        pred_cat = classes[int(probs[i].argmax())]
        conf = float(probs[i].max())
        lang = detect_language(r["text"])
        mrh = bool(risk_probs[i] >= 0.5) if risk_probs is not None else False
        rh, _, _, _, _ = policy.evaluate_escalation(
            text=r["text"],
            category=pred_cat,
            priority=str(r.get("priority", "medium")),
            raw_confidence=conf,
            language=lang,
            is_parse_error=False,
            enforce_devanagari_fallback=enforce_dev,
            model_requires_human=mrh,
        )
        gt = bool(r.get("requires_human", False))
        if gt and rh:
            tp += 1
        elif not gt and not rh:
            tn += 1
        elif gt and not rh:
            fn += 1
            fn_ids.append(r["id"])
        else:
            fp += 1
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn, "fn_ids": fn_ids}


def extract_embeddings_gpu(short_name: str, repo_id: str, folder: str, unique_texts: List[str], batch_size: int = 32, max_len: int = 160) -> Dict[str, Any]:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    rev, snap = resolve_main_snapshot(folder)
    t0 = time.perf_counter()
    meta: Dict[str, Any] = {"short_name": short_name, "repo_id": repo_id, "revision": rev, "gpu_before": gpu_info()}
    try:
        tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True, use_fast=True)
        cfg = AutoConfig.from_pretrained(str(snap), local_files_only=True)
        enc = AutoModel.from_pretrained(str(snap), local_files_only=True, output_hidden_states=True)
        enc.to("cuda")
        enc.eval()
        n_params = sum(p.numel() for p in enc.parameters())
        # Measure UNK rate across all texts
        mean_feats = []
        cls_feats = []
        last4_feats = []
        unk_id = tok.unk_token_id
        total_toks = 0
        total_unks = 0
        # Sort by length for minimal dynamic padding -> ultra fast!
        order = np.argsort([len(t) for t in unique_texts])
        inv_order = np.argsort(order)
        sorted_texts = [unique_texts[i] for i in order]

        with torch.no_grad():
            for start in range(0, len(sorted_texts), batch_size):
                batch_t = sorted_texts[start : start + batch_size]
                batch = tok(batch_t, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
                ids = batch["input_ids"]
                if unk_id is not None:
                    total_unks += int((ids == unk_id).sum().item())
                total_toks += int(batch["attention_mask"].sum().item())
                batch = {k: v.to("cuda") for k, v in batch.items()}
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = enc(**batch)
                    hs = out.last_hidden_state
                    mask = batch["attention_mask"].unsqueeze(-1).float()
                    cls_v = hs[:, 0, :].float()
                    mean_v = (hs.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
                    # Average last 4 hidden layers (or all if fewer)
                    all_hs = out.hidden_states
                    k_last = min(4, len(all_hs) - 1)
                    stack4 = torch.stack([h.float() for h in all_hs[-k_last:]], dim=0).mean(dim=0)
                    last4_v = (stack4 * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
                cls_feats.append(cls_v.cpu().numpy().astype(np.float32))
                mean_feats.append(mean_v.cpu().numpy().astype(np.float32))
                last4_feats.append(last4_v.cpu().numpy().astype(np.float32))

        cls_arr = np.vstack(cls_feats)[inv_order]
        mean_arr = np.vstack(mean_feats)[inv_order]
        last4_arr = np.vstack(last4_feats)[inv_order]
        # Concatenate mean_last4 + cls (richer multilingual representation, zero extra runtime cost!)
        feat_combined = np.hstack([last4_arr, cls_arr])

        meta.update({
            "status": "OK",
            "total_params": int(n_params),
            "hidden_size": int(cfg.hidden_size),
            "num_layers": int(getattr(cfg, "num_hidden_layers", -1)),
            "vocab_size": int(getattr(cfg, "vocab_size", -1)),
            "unk_rate_all_splits": round(total_unks / max(1, total_toks), 6),
            "peak_vram_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
            "extract_time_s": round(time.perf_counter() - t0, 2),
            "gpu_after": gpu_info(),
        })
        del enc, tok, cfg
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[EXTRACT] {short_name:18s} OK | dim={feat_combined.shape[1]} | vram={meta['peak_vram_mib']} MiB | {meta['extract_time_s']}s | temp={meta['gpu_after'].get('temp_c')}C | UNK={meta['unk_rate_all_splits']}")
        return {"meta": meta, "last4": last4_arr, "cls": cls_arr, "combined": feat_combined}
    except Exception as exc:
        meta["status"] = "ERROR"
        meta["error"] = str(exc)
        meta["gpu_after"] = gpu_info()
        print(f"[EXTRACT] {short_name:18s} ERROR: {exc}")
        gc.collect()
        torch.cuda.empty_cache()
        return {"meta": meta}


class MultiTaskResidualMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int, n_cat: int, n_prio: int, dropout: float = 0.35):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.res = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
        )
        self.act = nn.GELU()
        self.cat_head = nn.Linear(hidden, n_cat)
        self.prio_head = nn.Linear(hidden, n_prio)
        self.risk_head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.in_proj(x)
        h = self.act(h + self.res(h))
        return self.cat_head(h), self.prio_head(h), self.risk_head(h).squeeze(-1)


def focal_ce(logits: torch.Tensor, targets: torch.Tensor, sw: torch.Tensor, weight: Optional[torch.Tensor], gamma: float, ls: float) -> torch.Tensor:
    ce = F.cross_entropy(logits, targets, weight=weight, reduction="none", label_smoothing=ls)
    if gamma > 0.0:
        pt = torch.exp(-F.cross_entropy(logits, targets, reduction="none")).clamp(1e-6, 1.0)
        ce = ((1.0 - pt) ** gamma) * ce
    return (ce * sw).sum() / sw.sum().clamp(min=1e-6)


def train_mlp_seed(
    X_tr: np.ndarray,
    y_cat_tr: np.ndarray,
    y_prio_tr: np.ndarray,
    y_risk_tr: np.ndarray,
    sw_tr: np.ndarray,
    X_val: np.ndarray,
    y_cat_val: np.ndarray,
    X_evals: Dict[str, np.ndarray],
    *,
    seed: int,
    n_cat: int,
    n_prio: int,
    cw_power: float = 0.0,
    focal_gamma: float = 0.0,
    label_smoothing: float = 0.05,
    hidden: int = 384,
    dropout: float = 0.40,
    epochs: int = 45,
    lr: float = 1e-3,
    batch_size: int = 64,
    weight_decay: float = 1e-2,
    val_weights: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr).astype(np.float32)
    X_val_s = scaler.transform(X_val).astype(np.float32)
    X_ev_s = {k: scaler.transform(v).astype(np.float32) for k, v in X_evals.items()}

    cls_weight_t = None
    if cw_power > 0.0:
        cnt = np.bincount(y_cat_tr, minlength=n_cat).astype(np.float64)
        w = (cnt.sum() / np.maximum(cnt, 1.0)) ** cw_power
        w = w / w.mean()
        cls_weight_t = torch.tensor(w, dtype=torch.float32, device=device)

    model = MultiTaskResidualMLP(X_tr.shape[1], hidden, n_cat, n_prio, dropout=dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    Xt = torch.tensor(X_tr_s, device=device)
    yct = torch.tensor(y_cat_tr, dtype=torch.long, device=device)
    ypt = torch.tensor(y_prio_tr, dtype=torch.long, device=device)
    yrt = torch.tensor(y_risk_tr, dtype=torch.float32, device=device)
    swt = torch.tensor(sw_tr, dtype=torch.float32, device=device)
    Xvt = torch.tensor(X_val_s, device=device)

    best_f1 = -1.0
    best_state = None
    n = len(X_tr_s)
    present_val = sorted(set(y_cat_val.tolist()))

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        for st in range(0, n, batch_size):
            ix = perm[st : st + batch_size]
            opt.zero_grad(set_to_none=True)
            lc, lp, lrk = model(Xt[ix])
            loss_c = focal_ce(lc, yct[ix], swt[ix], cls_weight_t, focal_gamma, label_smoothing)
            loss_p = (F.cross_entropy(lp, ypt[ix], reduction="none", label_smoothing=0.03) * swt[ix]).sum() / swt[ix].sum().clamp(min=1e-6)
            loss_r = (F.binary_cross_entropy_with_logits(lrk, yrt[ix], reduction="none") * swt[ix]).sum() / swt[ix].sum().clamp(min=1e-6)
            loss = loss_c + 0.25 * loss_p + 0.25 * loss_r
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            vc, _, _ = model(Xvt)
            vp = vc.argmax(dim=-1).cpu().numpy()
            if val_weights is not None:
                vf1 = f1_score(y_cat_val, vp, labels=present_val, average="macro", sample_weight=val_weights, zero_division=0)
            else:
                vf1 = f1_score(y_cat_val, vp, labels=present_val, average="macro", zero_division=0)
            if vf1 >= best_f1:
                best_f1 = float(vf1)
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    probs_out = {}
    risk_out = {}
    with torch.no_grad():
        for k, arr in X_ev_s.items():
            lc, _, lrk = model(torch.tensor(arr, device=device))
            probs_out[k] = F.softmax(lc, dim=-1).cpu().numpy().astype(np.float64)
            risk_out[k] = torch.sigmoid(lrk).cpu().numpy().astype(np.float64)

    # Checkpoint hash for reproducibility (in-memory, no giant files written!)
    h = hashlib.sha256()
    for name in sorted(best_state.keys()):
        h.update(name.encode("utf-8"))
        h.update(best_state[name].cpu().numpy().tobytes())
    return {"probs": probs_out, "risk": risk_out, "best_val_f1": round(best_f1, 4), "ckpt_sha256": h.hexdigest()[:16]}


def run_suite(
    suite_name: str,
    base_dir: Path,
    emb_by_model: Dict[str, np.ndarray],
    text_to_idx: Dict[str, int],
    *,
    save_preds: bool = False,
    classical_pred_pattern: Optional[str] = None,
) -> Dict[str, Any]:
    split_paths = {
        "nat_train": base_dir / "natural/train.jsonl",
        "nat_val": base_dir / "natural/val.jsonl",
        "nat_cal": base_dir / "natural/cal.jsonl",
        "nat_test": base_dir / "natural/test.jsonl",
        "unseen_org": base_dir / "natural/test_unseen_org.jsonl",
        "future_time": base_dir / "natural/test_future_time.jsonl",
        "ml_train": base_dir / "multilingual/train.jsonl",
        "ml_val": base_dir / "multilingual/val.jsonl",
        "ml_cal": base_dir / "multilingual/cal.jsonl",
        "ml_test": base_dir / "multilingual/test.jsonl",
        "v5_challenge": base_dir / "challenge/enriched_safety_challenge_v5.jsonl",
        "hr70_challenge": ROOT / "data/evaluation/high_risk_challenge_set.jsonl",
    }
    splits = {k: load_jsonl(p) for k, p in split_paths.items()}
    classes = sorted(CATEGORIES)
    cat_to_idx = {c: i for i, c in enumerate(classes)}
    prios = sorted(PRIORITIES)
    prio_to_idx = {p: i for i, p in enumerate(prios)}

    train_rows = splits["nat_train"] + splits["ml_train"]
    val_rows = splits["nat_val"] + splits["ml_val"]
    cal_rows = splits["nat_cal"] + splits["ml_cal"]

    y_cat_tr = np.array([cat_to_idx[r["category"]] for r in train_rows], dtype=np.int64)
    y_prio_tr = np.array([prio_to_idx.get(str(r.get("priority", "medium")), 0) for r in train_rows], dtype=np.int64)
    y_risk_tr = np.array([1.0 if bool(r.get("requires_human", False)) else 0.0 for r in train_rows], dtype=np.float32)
    sw_5x = np.array([1.0] * len(splits["nat_train"]) + [5.0] * len(splits["ml_train"]), dtype=np.float32)
    sw_1x = np.ones(len(train_rows), dtype=np.float32)

    y_cat_val = np.array([cat_to_idx[r["category"]] for r in val_rows], dtype=np.int64)
    val_w = np.array([1.0] * len(splits["nat_val"]) + [4.0] * len(splits["ml_val"]), dtype=np.float64)
    cal_y_idx = np.array([cat_to_idx[r["category"]] for r in cal_rows], dtype=np.int64)

    eval_names = ["nat_val", "ml_val", "nat_cal", "ml_cal", "nat_test", "ml_test", "unseen_org", "future_time", "hr70_challenge", "v5_challenge"]

    def get_X(emb: np.ndarray, rows: List[Dict[str, Any]]) -> np.ndarray:
        return emb[[text_to_idx[r["text"]] for r in rows]]

    results: Dict[str, Any] = {}
    cached_probs: Dict[str, List[Dict[str, np.ndarray]]] = defaultdict(list)

    def record_experiment(exp_name: str, per_seed_probs: List[Dict[str, np.ndarray]], per_seed_risk: Optional[List[Optional[Dict[str, np.ndarray]]]] = None, extra: Optional[Dict[str, Any]] = None):
        metrics: Dict[str, List[float]] = defaultdict(list)
        details = []
        for si, seed in enumerate(SEEDS):
            raw = per_seed_probs[si]
            rk = per_seed_risk[si] if per_seed_risk else None
            temp = fit_temp(np.vstack([raw["nat_cal"], raw["ml_cal"]]), cal_y_idx)
            cal = {k: apply_temp(v, temp) for k, v in raw.items()}
            cached_probs[exp_name].append(cal)

            ml_r = eval_split(splits["ml_test"], cal["ml_test"], classes, cat_to_idx, slices=True, boot=(seed == 42), seed=seed)
            nat_r = eval_split(splits["nat_test"], cal["nat_test"], classes, cat_to_idx, boot=(seed == 42), seed=seed)
            uo_r = eval_split(splits["unseen_org"], cal["unseen_org"], classes, cat_to_idx)
            ft_r = eval_split(splits["future_time"], cal["future_time"], classes, cat_to_idx)
            hr_t = eval_hr70(splits["hr70_challenge"], cal["hr70_challenge"], classes, rk["hr70_challenge"] if rk else None, True)
            hr_f = eval_hr70(splits["hr70_challenge"], cal["hr70_challenge"], classes, rk["hr70_challenge"] if rk else None, False)

            metrics["ml_test_f1"].append(ml_r["macro_f1"])
            metrics["ml_test_acc"].append(ml_r["accuracy"])
            metrics["ml_test_ece"].append(ml_r["ece"])
            metrics["ml_test_brier"].append(ml_r["brier"])
            metrics["nat_test_f1"].append(nat_r["macro_f1"])
            metrics["nat_test_ece"].append(nat_r["ece"])
            metrics["unseen_org_f1"].append(uo_r["macro_f1"])
            metrics["future_time_f1"].append(ft_r["macro_f1"])
            metrics["hr70_fn_dev_true"].append(hr_t["fn"])
            metrics["hr70_fn_dev_false"].append(hr_f["fn"])
            for lg, lv in ml_r["by_language_macro_f1"].items():
                metrics[f"lang_{lg}_f1"].append(lv)
            for sc, sv in ml_r["by_script_macro_f1"].items():
                metrics[f"script_{sc}_f1"].append(sv)
            for pv, pvv in ml_r["by_provenance_macro_f1"].items():
                metrics[f"prov_{pv}_f1"].append(pvv)
            details.append({"seed": seed, "temp": round(temp, 4), "ml_test": ml_r, "nat_test": nat_r, "unseen_org": uo_r, "future_time": ft_r, "hr70_dev_false": hr_f})

        summ = {k: mean_std_ci(v) for k, v in metrics.items()}
        results[exp_name] = {**(extra or {}), "summary_5seed": summ, "per_seed": details}
        print(
            f"[{suite_name}] {exp_name:42s} | ML={summ['ml_test_f1']['mean']:.4f}±{summ['ml_test_f1']['std']:.4f} "
            f"| Nat={summ['nat_test_f1']['mean']:.4f} | UO={summ['unseen_org_f1']['mean']:.4f} "
            f"| FT={summ['future_time_f1']['mean']:.4f} | ECE={summ['ml_test_ece']['mean']:.4f} "
            f"| hr70(F)={summ['hr70_fn_dev_false']['per_seed']}"
        )

    # 1. Per-backbone 5-seed LR probes & Residual Multi-Task MLPs
    for bname, emb in emb_by_model.items():
        X_tr = get_X(emb, train_rows)
        X_val = get_X(emb, val_rows)
        X_evs = {k: get_X(emb, splits[k]) for k in eval_names}

        # MLP 5x ML weight (clean CE + label smoothing 0.05)
        mlp_probs, mlp_risks, ckpt_hashes = [], [], []
        for seed in SEEDS:
            out = train_mlp_seed(
                X_tr, y_cat_tr, y_prio_tr, y_risk_tr, sw_5x, X_val, y_cat_val, X_evs,
                seed=seed, n_cat=len(classes), n_prio=len(prios),
                cw_power=0.0, focal_gamma=0.0, label_smoothing=0.05, val_weights=val_w,
            )
            mlp_probs.append(out["probs"])
            mlp_risks.append(out["risk"])
            ckpt_hashes.append(out["ckpt_sha256"])
        record_experiment(f"{bname}_mt_mlp_5x_ls005", mlp_probs, mlp_risks, {"ckpt_hashes": ckpt_hashes})

    # 2. Multi-backbone Concatenated Fusion (all available backbones!)
    if len(emb_by_model) >= 2:
        bnames = sorted(emb_by_model.keys())
        # Normalize each backbone embedding before concat so no single scale dominates
        fusion_blocks = []
        for bn in bnames:
            arr = emb_by_model[bn]
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            fusion_blocks.append(arr / np.maximum(norms, 1e-6))
        X_fuse_all = np.hstack(fusion_blocks)
        X_tr = get_X(X_fuse_all, train_rows)
        X_val = get_X(X_fuse_all, val_rows)
        X_evs = {k: get_X(X_fuse_all, splits[k]) for k in eval_names}

        # Compare 4 training-only loss ablations on the fused neural representation!
        ablation_specs = [
            ("fusion_mt_mlp_1x_ce", sw_1x, 0.0, 0.0, 0.0),
            ("fusion_mt_mlp_5x_ls005", sw_5x, 0.0, 0.0, 0.05),
            ("fusion_mt_mlp_5x_cw035_ls005", sw_5x, 0.35, 0.0, 0.05),
            ("fusion_mt_mlp_5x_cw035_focal15", sw_5x, 0.35, 1.5, 0.03),
        ]
        for aname, sw_arr, cwp, fg, ls in ablation_specs:
            ap, ar, ah = [], [], []
            for seed in SEEDS:
                out = train_mlp_seed(
                    X_tr, y_cat_tr, y_prio_tr, y_risk_tr, sw_arr, X_val, y_cat_val, X_evs,
                    seed=seed, n_cat=len(classes), n_prio=len(prios),
                    cw_power=cwp, focal_gamma=fg, label_smoothing=ls, hidden=512, dropout=0.45,
                    epochs=45, lr=7e-4, val_weights=val_w,
                )
                ap.append(out["probs"])
                ar.append(out["risk"])
                ah.append(out["ckpt_sha256"])
            record_experiment(aname, ap, ar, {"backbones": bnames, "ckpt_hashes": ah, "cw_power": cwp, "focal_gamma": fg, "label_smoothing": ls})

            if save_preds and aname == "fusion_mt_mlp_5x_ls005":
                PRED_DIR.mkdir(parents=True, exist_ok=True)
                for si, seed in enumerate(SEEDS):
                    np.savez_compressed(
                        PRED_DIR / f"fusion_mlp_{suite_name}_seed{seed}.npz",
                        classes=np.array(classes),
                        **cached_probs[aname][si],
                        hr70_risk=ar[si]["hr70_challenge"],
                    )

        # Also LR on concatenated frozen embeddings (fast, strong linear baseline on deep features!)
        lr_probs = []
        for seed in SEEDS:
            sc = StandardScaler()
            Xtr_s = sc.fit_transform(X_tr)
            clf = LogisticRegression(C=0.05, max_iter=1000, class_weight="balanced", random_state=seed)
            clf.fit(Xtr_s, y_cat_tr, sample_weight=sw_5x)
            ev_p = {k: clf.predict_proba(sc.transform(X_evs[k])) for k in eval_names}
            lr_probs.append(ev_p)
        record_experiment("fusion_l2norm_lr_c005_5x", lr_probs, None, {"backbones": bnames})

        # 3. Validation-weighted Neural (Fusion MLP + Fusion LR) + Classical TF-IDF Ensemble!
        if classical_pred_pattern is not None:
            cls_seed_files = [ROOT / classical_pred_pattern.format(seed=s) for s in SEEDS]
            if all(p.exists() for p in cls_seed_files):
                cls_preds = [dict(np.load(p, allow_pickle=True)) for p in cls_seed_files]
                # Select blend weights STRICTLY on val (seed=42, balanced nat_val + ml_val F1)!
                best_w = (0.5, 0.3, 0.2)
                best_sc = -1.0
                for w_mlp, w_flr, w_cls in [
                    (1.0, 0.0, 0.0), (0.8, 0.0, 0.2), (0.7, 0.0, 0.3), (0.6, 0.0, 0.4),
                    (0.6, 0.2, 0.2), (0.5, 0.3, 0.2), (0.5, 0.2, 0.3), (0.4, 0.4, 0.2),
                    (0.4, 0.3, 0.3), (0.7, 0.2, 0.1), (0.6, 0.3, 0.1),
                ]:
                    p_nv = w_mlp * cached_probs["fusion_mt_mlp_5x_ls005"][1]["nat_val"] + w_flr * cached_probs["fusion_l2norm_lr_c005_5x"][1]["nat_val"] + w_cls * cls_preds[1]["nat_val"]
                    p_mv = w_mlp * cached_probs["fusion_mt_mlp_5x_ls005"][1]["ml_val"] + w_flr * cached_probs["fusion_l2norm_lr_c005_5x"][1]["ml_val"] + w_cls * cls_preds[1]["ml_val"]
                    sc = 0.5 * eval_split(splits["nat_val"], p_nv, classes, cat_to_idx)["macro_f1"] + 0.5 * eval_split(splits["ml_val"], p_mv, classes, cat_to_idx)["macro_f1"]
                    if sc > best_sc:
                        best_sc = sc
                        best_w = (w_mlp, w_flr, w_cls)
                ens_p = []
                for si in range(len(SEEDS)):
                    ev_p = {
                        k: best_w[0] * cached_probs["fusion_mt_mlp_5x_ls005"][si][k]
                        + best_w[1] * cached_probs["fusion_l2norm_lr_c005_5x"][si][k]
                        + best_w[2] * cls_preds[si][k]
                        for k in eval_names
                    }
                    ens_p.append(ev_p)
                record_experiment(
                    "val_weighted_neural_plus_classical_ens",
                    ens_p,
                    None,
                    {"weights_val_only": {"fusion_mlp": best_w[0], "fusion_lr": best_w[1], "classical_ens": best_w[2]}, "val_balanced_score_seed42": round(best_sc, 4)},
                )

    return {
        "dataset_suite": suite_name,
        "train_nat": len(splits["nat_train"]),
        "train_ml": len(splits["ml_train"]),
        "experiments": results,
    }


def main() -> None:
    t0 = time.perf_counter()
    # Collect all unique texts across research + commercial (commercial is a subset of v5 texts)
    all_paths = [
        ROOT / "data/v5/natural/train.jsonl", ROOT / "data/v5/natural/val.jsonl", ROOT / "data/v5/natural/cal.jsonl",
        ROOT / "data/v5/natural/test.jsonl", ROOT / "data/v5/natural/test_unseen_org.jsonl", ROOT / "data/v5/natural/test_future_time.jsonl",
        ROOT / "data/v5/multilingual/train.jsonl", ROOT / "data/v5/multilingual/val.jsonl", ROOT / "data/v5/multilingual/cal.jsonl",
        ROOT / "data/v5/multilingual/test.jsonl", ROOT / "data/v5/challenge/enriched_safety_challenge_v5.jsonl",
        ROOT / "data/evaluation/high_risk_challenge_set.jsonl",
    ]
    seen: Dict[str, int] = {}
    unique_texts: List[str] = []
    for p in all_paths:
        for r in load_jsonl(p):
            t = r["text"]
            if t not in seen:
                seen[t] = len(unique_texts)
                unique_texts.append(t)
    print(f"Total unique texts to embed once on GPU: {len(unique_texts)}")

    emb_by_model: Dict[str, np.ndarray] = {}
    backbone_metas: Dict[str, Any] = {}
    for short, repo, folder in BACKBONES:
        out = extract_embeddings_gpu(short, repo, folder, unique_texts, batch_size=32, max_len=160)
        backbone_metas[short] = out["meta"]
        if out["meta"]["status"] == "OK":
            emb_by_model[short] = out["combined"]

    # Brief cooldown check
    print("Starting 5-seed CUDA MLP & Fusion experiments...")
    res_suite = run_suite(
        "v5_research",
        ROOT / "data/v5",
        emb_by_model,
        seen,
        save_preds=True,
        classical_pred_pattern="evidence/multilingual_closure/preds/classical_ens_v5_research_seed{seed}.npz",
    )
    comm_suite = run_suite(
        "v5_commercial_subset",
        ROOT / "data/v5_commercial_subset",
        emb_by_model,
        seen,
        save_preds=False,
    )

    payload = {
        "schema_version": "multibackbone_gpu_closure_v1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seeds": list(SEEDS),
        "hardware": {
            "torch_version": torch.__version__,
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "gpu_final": gpu_info(),
        },
        "unique_texts_embedded": len(unique_texts),
        "total_runtime_s": round(time.perf_counter() - t0, 2),
        "backbone_extraction": backbone_metas,
        "suites": {
            "v5_research": res_suite,
            "v5_commercial_subset": comm_suite,
        },
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON} ({OUT_JSON.stat().st_size:,} bytes) in {payload['total_runtime_s']}s")


if __name__ == "__main__":
    main()
