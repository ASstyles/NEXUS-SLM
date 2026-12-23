#!/usr/bin/env python3
"""Real 5-seed End-to-End Partial Fine-Tuning (last 2 transformer layers + multi-task head)
for distilbert/distilbert-base-multilingual-cased on RTX 2050 4GB VRAM.

Optimizations for 4GB VRAM & laptop thermals:
  - Freezes embedding table + lower 4 layers (trains ONLY transformer layers 4-5 + multi-task heads)
  - Dynamic padding per batch (sorted length bucketing -> ~3-5x faster than max_len=128 fixed!)
  - Mixed precision fp16 AMP
  - Unique training rows with exact sample_weight=5.0 on ml_train (no fold leakage!)
  - Canonical 5 seeds: [7, 42, 99, 1337, 2026]
  - Measures peak VRAM, GPU temperature, runtime, checkpoint SHA-256, and real CPU P50/P95 latency!

Saves:
  evidence/multilingual_closure/distilbert_partial_ft_5seed.json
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
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoConfig, AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference.policy import HumanEscalationPolicy
from src.inference.rules import detect_language
from src.utils.constants import CATEGORIES, PRIORITIES

CACHE_HUB = Path("C:/Users/avira/.cache/huggingface/hub")
MODEL_FOLDER = "models--distilbert--distilbert-base-multilingual-cased"
REPO_ID = "distilbert/distilbert-base-multilingual-cased"
OUT_JSON = ROOT / "evidence" / "multilingual_closure" / "distilbert_partial_ft_5seed.json"
SEEDS: Tuple[int, ...] = (7, 42, 99, 1337, 2026)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def gpu_info() -> Dict[str, Any]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free,memory.used,temperature.gpu", "--format=csv,noheader,nounits"],
            text=True, timeout=10,
        ).strip()
        p = [x.strip() for x in out.split(",")]
        return {"name": p[0], "mem_total_mib": float(p[1]), "mem_free_mib": float(p[2]), "mem_used_mib": float(p[3]), "temp_c": float(p[4])}
    except Exception as exc:
        return {"error": str(exc)}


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
    lp = np.log(np.clip(probs, 1e-12, 1.0))
    res = minimize_scalar(
        lambda t: float(-np.mean(np.log(np.clip(softmax(lp / t, axis=1)[np.arange(len(y_idx)), y_idx], 1e-12, 1.0)))),
        bounds=(0.2, 5.0), method="bounded",
    )
    return float(res.x)


def apply_temp(probs: np.ndarray, t: float) -> np.ndarray:
    return softmax(np.log(np.clip(probs, 1e-12, 1.0)) / t, axis=1)


def mean_std_ci(vals: List[float]) -> Dict[str, Any]:
    arr = np.array(vals, dtype=np.float64)
    m = float(arr.mean())
    s = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    t_crit = 2.7764451051977987 if len(arr) == 5 else 1.96
    h = t_crit * s / max(1.0, math.sqrt(len(arr)))
    return {"mean": round(m, 4), "std": round(s, 4), "ci95_t": [round(m - h, 4), round(m + h, 4)], "per_seed": [round(float(v), 4) for v in vals]}


class PartialFTMultiTaskClassifier(nn.Module):
    def __init__(self, enc: nn.Module, hidden: int, n_cat: int, n_prio: int, unfreeze_last_k: int = 2, dropout: float = 0.25):
        super().__init__()
        self.enc = enc
        for p in self.enc.parameters():
            p.requires_grad = False
        # DistilBERT layers: enc.transformer.layer
        layers = self.enc.transformer.layer
        for layer in layers[-unfreeze_last_k:]:
            for p in layer.parameters():
                p.requires_grad = True
        self.drop = nn.Dropout(dropout)
        self.cat_head = nn.Linear(hidden * 2, n_cat)
        self.prio_head = nn.Linear(hidden * 2, n_prio)
        self.risk_head = nn.Linear(hidden * 2, 1)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        cls_v = out[:, 0, :]
        mean_v = (out.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        feat = self.drop(torch.cat([mean_v.to(out.dtype), cls_v], dim=-1))
        return self.cat_head(feat), self.prio_head(feat), self.risk_head(feat).squeeze(-1)


def make_dynamic_batches(tok: Any, rows: List[Dict[str, Any]], max_len: int, batch_size: int, seed: int, cat_to_idx: Dict[str, int], prio_to_idx: Dict[str, int], sw: Optional[np.ndarray] = None, shuffle: bool = True):
    n = len(rows)
    idxs = list(range(n))
    if shuffle:
        rng = random.Random(seed)
        # Length-bucketed shuffle for minimal padding overhead
        idxs.sort(key=lambda i: len(rows[i]["text"]) + rng.randint(-15, 15))
        chunks = [idxs[s : s + batch_size] for s in range(0, n, batch_size)]
        rng.shuffle(chunks)
    else:
        chunks = [idxs[s : s + batch_size] for s in range(0, n, batch_size)]

    batches = []
    for ch in chunks:
        texts = [rows[i]["text"] for i in ch]
        enc = tok(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        yc = torch.tensor([cat_to_idx[rows[i]["category"]] for i in ch], dtype=torch.long)
        yp = torch.tensor([prio_to_idx.get(str(rows[i].get("priority", "medium")), 0) for i in ch], dtype=torch.long)
        yr = torch.tensor([1.0 if bool(rows[i].get("requires_human", False)) else 0.0 for i in ch], dtype=torch.float32)
        w = torch.tensor([float(sw[i]) if sw is not None else 1.0 for i in ch], dtype=torch.float32)
        batches.append((enc["input_ids"], enc["attention_mask"], yc, yp, yr, w))
    return batches


def predict_batches(model: nn.Module, tok: Any, rows: List[Dict[str, Any]], max_len: int, batch_size: int, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs_all = []
    risk_all = []
    with torch.no_grad():
        for s in range(0, len(rows), batch_size):
            batch_r = rows[s : s + batch_size]
            enc = tok([r["text"] for r in batch_r], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            ids = enc["input_ids"].to(device)
            am = enc["attention_mask"].to(device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                lc, _, lrk = model(ids, am)
            probs_all.append(F.softmax(lc.float(), dim=-1).cpu().numpy())
            risk_all.append(torch.sigmoid(lrk.float()).cpu().numpy())
    return np.vstack(probs_all).astype(np.float64), np.concatenate(risk_all).astype(np.float64)


def eval_split(rows: List[Dict[str, Any]], probs: np.ndarray, classes: List[str], cat_to_idx: Dict[str, int], slices: bool = False) -> Dict[str, Any]:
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
        res["by_language_macro_f1"] = by_lang
        res["by_script_macro_f1"] = by_script
    return res


def eval_hr70(rows: List[Dict[str, Any]], probs: np.ndarray, risk: np.ndarray, classes: List[str], enforce_dev: bool) -> Dict[str, Any]:
    policy = HumanEscalationPolicy()
    fn = fp = 0
    fn_ids = []
    for i, r in enumerate(rows):
        rh, _, _, _, _ = policy.evaluate_escalation(
            text=r["text"], category=classes[int(probs[i].argmax())], priority=str(r.get("priority", "medium")),
            raw_confidence=float(probs[i].max()), language=detect_language(r["text"]),
            is_parse_error=False, enforce_devanagari_fallback=enforce_dev, model_requires_human=bool(risk[i] >= 0.5),
        )
        gt = bool(r.get("requires_human", False))
        if gt and not rh:
            fn += 1
            fn_ids.append(r["id"])
        elif not gt and rh:
            fp += 1
    return {"fn": fn, "fp": fp, "fn_ids": fn_ids}


def main() -> None:
    t_all = time.perf_counter()
    rev = (CACHE_HUB / MODEL_FOLDER / "refs" / "main").read_text(encoding="utf-8").strip()
    snap = CACHE_HUB / MODEL_FOLDER / "snapshots" / rev
    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True, use_fast=True)

    classes = sorted(CATEGORIES)
    cat_to_idx = {c: i for i, c in enumerate(classes)}
    prios = sorted(PRIORITIES)
    prio_to_idx = {p: i for i, p in enumerate(prios)}

    base = ROOT / "data/v5"
    splits = {
        "nat_train": load_jsonl(base / "natural/train.jsonl"),
        "nat_val": load_jsonl(base / "natural/val.jsonl"),
        "nat_cal": load_jsonl(base / "natural/cal.jsonl"),
        "nat_test": load_jsonl(base / "natural/test.jsonl"),
        "unseen_org": load_jsonl(base / "natural/test_unseen_org.jsonl"),
        "future_time": load_jsonl(base / "natural/test_future_time.jsonl"),
        "ml_train": load_jsonl(base / "multilingual/train.jsonl"),
        "ml_val": load_jsonl(base / "multilingual/val.jsonl"),
        "ml_cal": load_jsonl(base / "multilingual/cal.jsonl"),
        "ml_test": load_jsonl(base / "multilingual/test.jsonl"),
        "hr70_challenge": load_jsonl(ROOT / "data/evaluation/high_risk_challenge_set.jsonl"),
    }
    train_rows = splits["nat_train"] + splits["ml_train"]
    sw_5x = np.array([1.0] * len(splits["nat_train"]) + [5.0] * len(splits["ml_train"]), dtype=np.float32)
    val_rows = splits["nat_val"] + splits["ml_val"]
    val_w = np.array([1.0] * len(splits["nat_val"]) + [4.0] * len(splits["ml_val"]), dtype=np.float64)
    val_y = np.array([cat_to_idx[r["category"]] for r in val_rows], dtype=np.int64)
    cal_rows = splits["nat_cal"] + splits["ml_cal"]
    cal_y = np.array([cat_to_idx[r["category"]] for r in cal_rows], dtype=np.int64)
    present_val = sorted(set(val_y.tolist()))

    eval_names = ["nat_val", "ml_val", "nat_cal", "ml_cal", "nat_test", "ml_test", "unseen_org", "future_time", "hr70_challenge"]

    # Hyperparameters tuned for RTX 2050 4GB + fast convergence
    epochs = 6
    batch_size = 16
    max_len = 128
    unfreeze_last_k = 2
    lr_enc = 6e-5
    lr_head = 1e-3

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | GPU start: {gpu_info()} | rev={rev}")

    metrics_agg: Dict[str, List[float]] = defaultdict(list)
    per_seed = []
    cpu_latency = None

    for seed in SEEDS:
        t_s0 = time.perf_counter()
        set_seed(seed)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        cfg = AutoConfig.from_pretrained(str(snap), local_files_only=True)
        enc = AutoModel.from_pretrained(str(snap), local_files_only=True)
        model = PartialFTMultiTaskClassifier(enc, cfg.hidden_size, len(classes), len(prios), unfreeze_last_k=unfreeze_last_k).to(device)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())

        enc_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("enc.")]
        head_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("enc.")]
        opt = torch.optim.AdamW([
            {"params": enc_params, "lr": lr_enc, "weight_decay": 0.01},
            {"params": head_params, "lr": lr_head, "weight_decay": 0.01},
        ])
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

        best_val = -1.0
        best_ep = -1
        best_state = None
        ep_times = []

        for ep in range(1, epochs + 1):
            t_ep = time.perf_counter()
            model.train()
            batches = make_dynamic_batches(tok, train_rows, max_len, batch_size, seed * 100 + ep, cat_to_idx, prio_to_idx, sw=sw_5x, shuffle=True)
            for ids, am, yc, yp, yr, w in batches:
                ids, am, yc, yp, yr, w = ids.to(device), am.to(device), yc.to(device), yp.to(device), yr.to(device), w.to(device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                    lc, lp, lrk = model(ids, am)
                    loss_c = (F.cross_entropy(lc, yc, reduction="none", label_smoothing=0.05) * w).sum() / w.sum().clamp(min=1e-6)
                    loss_p = (F.cross_entropy(lp, yp, reduction="none", label_smoothing=0.03) * w).sum() / w.sum().clamp(min=1e-6)
                    loss_r = (F.binary_cross_entropy_with_logits(lrk, yr, reduction="none") * w).sum() / w.sum().clamp(min=1e-6)
                    loss = loss_c + 0.25 * loss_p + 0.25 * loss_r
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()

            vp, _ = predict_batches(model, tok, val_rows, max_len, 32, device)
            vf1 = float(f1_score(val_y, vp.argmax(axis=1), labels=present_val, average="macro", sample_weight=val_w, zero_division=0))
            ep_times.append(round(time.perf_counter() - t_ep, 2))
            if vf1 >= best_val:
                best_val = vf1
                best_ep = ep
                best_state = {k: v.detach().clone().cpu() for k, v in model.state_dict().items() if k in {n for n, p in model.named_parameters() if p.requires_grad} or "LayerNorm" in k}

        # Load best trainable weights back
        cur = model.state_dict()
        for k, v in best_state.items():
            cur[k] = v.to(device)
        model.load_state_dict(cur)

        peak_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
        g_after = gpu_info()

        # Hash best trainable state
        h = hashlib.sha256()
        for k in sorted(best_state.keys()):
            h.update(k.encode("utf-8"))
            h.update(best_state[k].numpy().tobytes())
        ckpt_hash = h.hexdigest()[:16]

        raw_p, raw_r = {}, {}
        for en in eval_names:
            p, rk = predict_batches(model, tok, splits[en], max_len, 32, device)
            raw_p[en] = p
            raw_r[en] = rk

        temp = fit_temp(np.vstack([raw_p["nat_cal"], raw_p["ml_cal"]]), cal_y)
        cal_p = {k: apply_temp(v, temp) for k, v in raw_p.items()}

        ml_res = eval_split(splits["ml_test"], cal_p["ml_test"], classes, cat_to_idx, slices=True)
        nat_res = eval_split(splits["nat_test"], cal_p["nat_test"], classes, cat_to_idx)
        uo_res = eval_split(splits["unseen_org"], cal_p["unseen_org"], classes, cat_to_idx)
        ft_res = eval_split(splits["future_time"], cal_p["future_time"], classes, cat_to_idx)
        hr_t = eval_hr70(splits["hr70_challenge"], cal_p["hr70_challenge"], raw_r["hr70_challenge"], classes, True)
        hr_f = eval_hr70(splits["hr70_challenge"], cal_p["hr70_challenge"], raw_r["hr70_challenge"], classes, False)

        # Measure real CPU single-ticket inference latency on seed=42
        if seed == 42:
            model.to("cpu")
            model.eval()
            samples = [r["text"] for r in splits["ml_test"][:40]]
            with torch.no_grad():
                for i in range(10):
                    e = tok([samples[i % len(samples)]], truncation=True, max_length=max_len, return_tensors="pt")
                    model(e["input_ids"], e["attention_mask"])
                lats = []
                for i in range(40):
                    e = tok([samples[i % len(samples)]], truncation=True, max_length=max_len, return_tensors="pt")
                    t0 = time.perf_counter()
                    model(e["input_ids"], e["attention_mask"])
                    lats.append((time.perf_counter() - t0) * 1000.0)
                cpu_latency = {
                    "p50_ms": round(float(np.percentile(lats, 50)), 2),
                    "p95_ms": round(float(np.percentile(lats, 95)), 2),
                    "mean_ms": round(float(np.mean(lats)), 2),
                }

        s_time = round(time.perf_counter() - t_s0, 2)
        metrics_agg["ml_test_f1"].append(ml_res["macro_f1"])
        metrics_agg["ml_test_acc"].append(ml_res["accuracy"])
        metrics_agg["ml_test_ece"].append(ml_res["ece"])
        metrics_agg["ml_test_brier"].append(ml_res["brier"])
        metrics_agg["nat_test_f1"].append(nat_res["macro_f1"])
        metrics_agg["nat_test_ece"].append(nat_res["ece"])
        metrics_agg["unseen_org_f1"].append(uo_res["macro_f1"])
        metrics_agg["future_time_f1"].append(ft_res["macro_f1"])
        metrics_agg["hr70_fn_dev_true"].append(hr_t["fn"])
        metrics_agg["hr70_fn_dev_false"].append(hr_f["fn"])
        for lg, lv in ml_res["by_language_macro_f1"].items():
            metrics_agg[f"lang_{lg}_f1"].append(lv)
        for sc, sv in ml_res["by_script_macro_f1"].items():
            metrics_agg[f"script_{sc}_f1"].append(sv)

        per_seed.append({
            "seed": seed, "best_ep": best_ep, "best_val_f1": round(best_val, 4),
            "trainable_params": trainable, "total_params": total, "peak_vram_mib": peak_vram,
            "gpu_temp_after_c": g_after.get("temp_c"), "epoch_times_s": ep_times, "seed_runtime_s": s_time,
            "ckpt_sha256_prefix": ckpt_hash, "temperature": round(temp, 4),
            "ml_test": ml_res, "nat_test": nat_res, "unseen_org": uo_res, "future_time": ft_res,
            "hr70_dev_true": hr_t, "hr70_dev_false": hr_f,
        })
        print(
            f"[seed={seed}] best_ep={best_ep} | ML={ml_res['macro_f1']:.4f} | Nat={nat_res['macro_f1']:.4f} "
            f"| UO={uo_res['macro_f1']:.4f} | FT={ft_res['macro_f1']:.4f} | ECE={ml_res['ece']:.4f} "
            f"| hr70(F)={hr_f['fn']} | vram={peak_vram}MiB | temp={g_after.get('temp_c')}C | {s_time}s"
        )
        del model, enc, opt, scaler, best_state
        gc.collect()
        torch.cuda.empty_cache()

    summ = {k: mean_std_ci(v) for k, v in metrics_agg.items()}
    payload = {
        "schema_version": "distilbert_partial_ft_5seed_v1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "repo_id": REPO_ID,
        "revision": rev,
        "seeds": list(SEEDS),
        "config": {
            "unfreeze_last_k_layers": unfreeze_last_k, "epochs": epochs, "batch_size": batch_size,
            "max_len": max_len, "lr_enc": lr_enc, "lr_head": lr_head, "ml_sample_weight": 5.0,
            "label_smoothing": 0.05, "fp16_amp": True, "dynamic_padding": True,
        },
        "cpu_latency_seed42": cpu_latency,
        "total_runtime_s": round(time.perf_counter() - t_all, 2),
        "summary_5seed": summ,
        "per_seed": per_seed,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON} in {payload['total_runtime_s']}s | ML={summ['ml_test_f1']['mean']:.4f}±{summ['ml_test_f1']['std']:.4f}")


if __name__ == "__main__":
    main()
