#!/usr/bin/env python3
"""Controlled, VRAM-safe local RTX 2050 (4 GB) multi-backbone multilingual study.

Runs ONE (backbone, config, seed) job at a time with gradient checkpointing, FP16 AMP,
and micro-batch gradient accumulation. Strictly zero test peeking:
  - checkpoint selection & ensemble weights tuned strictly on nat_val + ml_val
  - EN/ML temperature scaling fit strictly on nat_cal / ml_cal
  - complete reproducibility metadata saved alongside compressed logits NPZ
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
import re
import subprocess
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from sklearn.metrics import f1_score, precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference.policy import HumanEscalationPolicy  # noqa: E402
from src.inference.rules import detect_language  # noqa: E402
from src.utils.constants import CATEGORIES, PRIORITIES  # noqa: E402

OUT_DIR = ROOT / "evidence" / "research" / "local_gpu_v2"
CAT_TO_IDX = {c: i for i, c in enumerate(CATEGORIES)}
PRIO_TO_IDX = {p: i for i, p in enumerate(PRIORITIES)}

BACKBONES = {
    "hing_roberta": "l3cube-pune/hing-roberta",
    "muril": "google/muril-base-cased",
    "indicbert_v2": "ai4bharat/IndicBERTv2-MLM-only",
    "xlmr": "FacebookAI/xlm-roberta-base",
}

_HINGLISH_CANON = {
    "nhi": "nahi",
    "nahin": "nahi",
    "nai": "nahi",
    "plz": "please",
    "pls": "please",
    "kr": "kar",
    "kro": "karo",
    "krdo": "kar do",
    "krna": "karna",
    "kardo": "kar do",
    "kb": "kab",
    "mra": "mera",
    "mri": "meri",
    "chl": "chal",
    "pese": "paise",
    "refnd": "refund",
    "ordr": "order",
    "acnt": "account",
    "pwd": "password",
}
_CF_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]")
_ELONG_RE = re.compile(r"([a-zA-Z])\1{2,}")
_WORD_RE = re.compile(r"[a-zA-Z]+")


def _normalize_text(text: str, mode: str) -> str:
    if mode == "raw":
        return text
    t = unicodedata.normalize("NFKC", text)
    t = _CF_RE.sub(" ", t).replace("\u093c", "")
    t = _ELONG_RE.sub(r"\1\1", t)
    t = re.sub(r"\s+", " ", t).strip()
    if mode == "unicode_hinglish":
        t = _WORD_RE.sub(lambda m: _HINGLISH_CANON.get(m.group(0).lower(), m.group(0)), t)
    return t


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _find_complete_snapshot(repo: str) -> Path:
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    slug = "models--" + repo.replace("/", "--")
    snaps = hub / slug / "snapshots"
    if not snaps.exists():
        raise FileNotFoundError(f"HF cache missing for {repo}: {snaps}")
    cands = sorted(
        p for p in snaps.iterdir()
        if p.is_dir()
        and (p / "config.json").is_file()
        and ((p / "model.safetensors").is_file() or (p / "pytorch_model.bin").is_file())
    )
    if not cands:
        raise FileNotFoundError(f"No complete snapshot found under {snaps}")
    return cands[-1]


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _load_splits() -> Dict[str, List[Dict[str, Any]]]:
    return {
        "nat_train": _load_jsonl(ROOT / "data/v5/natural/train.jsonl"),
        "nat_val": _load_jsonl(ROOT / "data/v5/natural/val.jsonl"),
        "nat_cal": _load_jsonl(ROOT / "data/v5/natural/cal.jsonl"),
        "ml_train": _load_jsonl(ROOT / "data/v5/multilingual/train.jsonl"),
        "ml_val": _load_jsonl(ROOT / "data/v5/multilingual/val.jsonl"),
        "ml_cal": _load_jsonl(ROOT / "data/v5/multilingual/cal.jsonl"),
        "nat_test": _load_jsonl(ROOT / "data/v5/natural/test.jsonl"),
        "unseen_org": _load_jsonl(ROOT / "data/v5/natural/test_unseen_org.jsonl"),
        "future_time": _load_jsonl(ROOT / "data/v5/natural/test_future_time.jsonl"),
        "ml_test": _load_jsonl(ROOT / "data/v5/multilingual/test.jsonl"),
        "challenge": _load_jsonl(ROOT / "data/v5/challenge/enriched_safety_challenge_v5.jsonl"),
        "hr70": _load_jsonl(ROOT / "data/evaluation/high_risk_challenge_set.jsonl"),
    }


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TicketDS(Dataset):
    def __init__(self, rows: List[Dict[str, Any]], tok: Any, max_len: int, norm_mode: str) -> None:
        self.texts = [_normalize_text(str(r["text"]), norm_mode) for r in rows]
        self.cat = [CAT_TO_IDX.get(str(r.get("category", "")), 0) for r in rows]
        self.prio = [PRIO_TO_IDX.get(str(r.get("priority", "")), 1) for r in rows]
        self.risk = [1.0 if bool(r.get("requires_human", False)) else 0.0 for r in rows]
        self.enc = tok(self.texts, truncation=True, max_length=max_len, padding=False)

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return {
            "idx": idx,
            "input_ids": self.enc["input_ids"][idx],
            "attention_mask": self.enc["attention_mask"][idx],
            "cat": self.cat[idx],
            "prio": self.prio[idx],
            "risk": self.risk[idx],
        }


def _make_collate(pad_id: int):
    def _col(batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        ml = max(len(x["input_ids"]) for x in batch)
        ids = torch.full((len(batch), ml), pad_id, dtype=torch.long)
        msk = torch.zeros((len(batch), ml), dtype=torch.long)
        for i, x in enumerate(batch):
            seq_len = len(x["input_ids"])
            ids[i, :seq_len] = torch.tensor(x["input_ids"], dtype=torch.long)
            msk[i, :seq_len] = torch.tensor(x["attention_mask"], dtype=torch.long)
        return {
            "idx": torch.tensor([x["idx"] for x in batch], dtype=torch.long),
            "input_ids": ids,
            "attention_mask": msk,
            "cat": torch.tensor([x["cat"] for x in batch], dtype=torch.long),
            "prio": torch.tensor([x["prio"] for x in batch], dtype=torch.long),
            "risk": torch.tensor([x["risk"] for x in batch], dtype=torch.float32),
        }

    return _col


class CompactEncoderClassifier(nn.Module):
    def __init__(self, encoder: nn.Module, hidden_size: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.encoder = encoder
        self.drop = nn.Dropout(dropout)
        self.head_cat = nn.Linear(hidden_size, len(CATEGORIES))
        self.head_prio = nn.Linear(hidden_size, len(PRIORITIES))
        self.head_risk = nn.Linear(hidden_size, 1)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        h = out.last_hidden_state
        mask_f = attention_mask.unsqueeze(-1).float()
        pooled = (h * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        z = self.drop(pooled)
        return self.head_cat(z), self.head_prio(z), self.head_risk(z).squeeze(-1)


def _apply_trainable_mode(model: CompactEncoderClassifier, mode: str) -> int:
    if mode == "full_ft_adafactor":
        for p in model.parameters():
            p.requires_grad = True
    elif mode.startswith("top"):
        k = int(mode.replace("top", ""))
        for p in model.encoder.parameters():
            p.requires_grad = False
        # Unfreeze top-k transformer encoder layers + norms
        layer_pat = re.compile(r"encoder\.layer\.(\d+)\.")
        max_l = max(
            (int(m.group(1)) for n, _ in model.encoder.named_parameters() if (m := layer_pat.search(n))),
            default=11,
        )
        for n, p in model.encoder.named_parameters():
            m = layer_pat.search(n)
            if m and int(m.group(1)) > max_l - k:
                p.requires_grad = True
            elif "pooler" in n or "LayerNorm" in n or "layer_norm" in n:
                p.requires_grad = True
    elif mode.startswith("lora_r"):
        from peft import LoraConfig, get_peft_model

        r = int(mode.replace("lora_r", ""))
        # Find attention + dense linear module names dynamically
        avail = set()
        for n, mod in model.encoder.named_modules():
            if isinstance(mod, nn.Linear):
                avail.add(n.split(".")[-1])
        targets = [t for t in ("query", "key", "value", "dense") if t in avail]
        if not targets:
            targets = sorted(avail)[:4]
        lcfg = LoraConfig(r=r, lora_alpha=r * 2, lora_dropout=0.1, target_modules=targets, bias="none")
        model.encoder = get_peft_model(model.encoder, lcfg)
    else:
        raise ValueError(f"Unknown trainable mode: {mode}")
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _fit_temperature(logits: np.ndarray, y_true: np.ndarray) -> float:
    lg = logits.astype(np.float64)

    def nll(t: float) -> float:
        z = lg / t
        z = z - np.max(z, axis=1, keepdims=True)
        ex = np.exp(z)
        p = ex / np.sum(ex, axis=1, keepdims=True)
        return float(-np.mean(np.log(np.clip(p[np.arange(len(y_true)), y_true], 1e-12, 1.0))))

    res = minimize_scalar(nll, bounds=(0.25, 4.0), method="bounded")
    return float(res.x) if res.success else 1.0


def _softmax_temp(logits: np.ndarray, temp: float) -> np.ndarray:
    z = logits.astype(np.float64) / max(0.1, min(10.0, temp))
    z = z - np.max(z, axis=1, keepdims=True)
    ex = np.exp(z)
    return ex / np.sum(ex, axis=1, keepdims=True)


def _ece_aurc(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> Tuple[float, float]:
    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    accs = (preds == y_true).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (confs >= lo) & (confs <= hi if i == n_bins - 1 else confs < hi)
        if np.any(m):
            ece += (np.sum(m) / len(y_true)) * abs(float(np.mean(accs[m])) - float(np.mean(confs[m])))
    errs = (preds != y_true).astype(np.float64)
    sorted_e = errs[np.argsort(-confs)]
    aurc = float(np.mean(np.cumsum(sorted_e) / np.arange(1, len(sorted_e) + 1)))
    return round(ece, 4), round(aurc, 4)


def _eval_bundle(
    rows: List[Dict[str, Any]],
    c_lg: np.ndarray,
    p_lg: np.ndarray,
    r_lg: np.ndarray,
    t_cat: float,
    *,
    is_ml: bool = False,
) -> Dict[str, Any]:
    probs = _softmax_temp(c_lg, t_cat)
    y_true = np.array([CAT_TO_IDX[str(r["category"])] for r in rows])
    y_pred_idx = np.argmax(probs, axis=1)
    y_true_s = [str(r["category"]) for r in rows]
    y_pred_s = [CATEGORIES[int(i)] for i in y_pred_idx]
    present = sorted(set(y_true_s))
    macro_f1 = float(f1_score(y_true_s, y_pred_s, labels=present, average="macro", zero_division=0))
    ece, aurc = _ece_aurc(probs, y_true)
    out: Dict[str, Any] = {
        "n": len(rows),
        "macro_f1": round(macro_f1, 4),
        "ece": ece,
        "aurc": aurc,
    }
    if is_ml:
        pc_p, pc_r, pc_f1, pc_sup = precision_recall_fscore_support(y_true_s, y_pred_s, labels=CATEGORIES, average=None, zero_division=0)
        out["per_class"] = {
            c: {"p": round(float(pv), 4), "r": round(float(rv), 4), "f1": round(float(fv), 4), "n": int(sv)}
            for c, pv, rv, fv, sv in zip(CATEGORIES, pc_p, pc_r, pc_f1, pc_sup)
        }
        for label, key_fn in (
            ("by_language", lambda r: str(r.get("language", "unknown"))),
            ("by_script", lambda r: str(r.get("script_type", "unknown"))),
            ("by_real_vs_curated", lambda r: "real_public" if str(r.get("provenance", "")).startswith("real_public_") else "curated_stress"),
        ):
            grp: Dict[str, Tuple[List[str], List[str]]] = defaultdict(lambda: ([], []))
            for r, yp in zip(rows, y_pred_s):
                k = key_fn(r)
                grp[k][0].append(str(r["category"]))
                grp[k][1].append(yp)
            out[label] = {
                k: {
                    "n": len(yt),
                    "macro_f1": round(float(f1_score(yt, yp, labels=sorted(set(yt)), average="macro", zero_division=0)), 4),
                }
                for k, (yt, yp) in sorted(grp.items())
            }
    return out


def _eval_hr70(rows: List[Dict[str, Any]], c_lg: np.ndarray, p_lg: np.ndarray, r_lg: np.ndarray, t_cat: float, enforce_dev_fb: bool) -> Dict[str, int]:
    probs = _softmax_temp(c_lg, t_cat)
    r_probs = 1.0 / (1.0 + np.exp(-np.clip(r_lg.astype(np.float64), -30, 30)))
    fns = 0
    fps = 0
    for i, r in enumerate(rows):
        ci = int(np.argmax(probs[i]))
        pi = int(np.argmax(p_lg[i]))
        txt = str(r["text"])
        lang = detect_language(txt)
        esc, *_ = HumanEscalationPolicy.evaluate_escalation(
            text=txt,
            category=CATEGORIES[ci],
            priority=PRIORITIES[pi],
            language=lang,
            raw_confidence=float(probs[i, ci]),
            inference_mode="neural",
            model_requires_human=(float(r_probs[i]) >= 0.5),
            enforce_devanagari_fallback=enforce_dev_fb,
        )
        if bool(r.get("requires_human")) and not esc:
            fns += 1
        elif (not bool(r.get("requires_human"))) and esc:
            fps += 1
    return {"fn": fns, "fp": fps}


def _infer_all(model: CompactEncoderClassifier, ds: TicketDS, collate: Any, device: torch.device, batch_size: int = 32):
    model.eval()
    n = len(ds)
    c_lg = np.zeros((n, len(CATEGORIES)), dtype=np.float32)
    p_lg = np.zeros((n, len(PRIORITIES)), dtype=np.float32)
    r_lg = np.zeros(n, dtype=np.float32)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate)
    use_amp = device.type == "cuda"
    with torch.no_grad():
        for b in dl:
            idxs = b["idx"].numpy()
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                c, p, r = model(b["input_ids"].to(device), b["attention_mask"].to(device))
            c_lg[idxs] = c.float().cpu().numpy()
            p_lg[idxs] = p.float().cpu().numpy()
            r_lg[idxs] = r.float().cpu().numpy()
    return c_lg, p_lg, r_lg


def run_single(
    *,
    run_id: str,
    backbone: str,
    mode: str,
    norm_mode: str,
    ml_upsample: int,
    cw_power: float,
    enc_lr: float,
    head_lr: float,
    epochs: int,
    micro_bs: int,
    grad_accum: int,
    max_len: int,
    seed: int,
    force: bool = False,
) -> Dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    run_key = f"{run_id}_{backbone}_{mode}_{norm_mode}_ml{ml_upsample}_s{seed}"
    meta_path = OUT_DIR / f"{run_key}.json"
    npz_path = OUT_DIR / f"{run_key}.npz"
    if meta_path.exists() and npz_path.exists() and not force:
        print(f"[SKIP-CACHED] {run_key}", flush=True)
        return json.loads(meta_path.read_text(encoding="utf-8"))

    os.environ["HF_HUB_OFFLINE"] = "1"
    _set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    repo = BACKBONES[backbone]
    snap = _find_complete_snapshot(repo)

    splits = _load_splits()
    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True, trust_remote_code=False)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    cfg = AutoConfig.from_pretrained(str(snap), local_files_only=True, trust_remote_code=False)
    encoder = AutoModel.from_pretrained(str(snap), local_files_only=True, trust_remote_code=False)
    if hasattr(encoder, "gradient_checkpointing_enable"):
        try:
            encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            encoder.gradient_checkpointing_enable()

    model = CompactEncoderClassifier(encoder, int(getattr(cfg, "hidden_size", 768)), dropout=0.15)
    n_trainable = _apply_trainable_mode(model, mode)
    n_total = sum(p.numel() for p in model.parameters())
    model.to(device)

    train_rows = list(splits["nat_train"])
    for _ in range(ml_upsample):
        train_rows.extend(splits["ml_train"])

    ds_tr = TicketDS(train_rows, tok, max_len, norm_mode)
    collate = _make_collate(pad_id)
    ds_eval = {k: TicketDS(splits[k], tok, max_len, norm_mode) for k in ("nat_val", "ml_val", "nat_cal", "ml_cal", "nat_test", "unseen_org", "future_time", "ml_test", "challenge", "hr70")}

    cat_counts = Counter(str(r["category"]) for r in train_rows)
    if cw_power > 0:
        cw = torch.tensor([1.0 / (max(1, cat_counts.get(c, 1)) ** cw_power) for c in CATEGORIES], device=device)
        cw = cw / cw.mean()
    else:
        cw = torch.ones(len(CATEGORIES), device=device)

    enc_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("encoder.")]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("encoder.")]
    param_groups = []
    if enc_params:
        param_groups.append({"params": enc_params, "lr": enc_lr, "weight_decay": 0.01})
    if head_params:
        param_groups.append({"params": head_params, "lr": head_lr, "weight_decay": 0.01})

    if mode == "full_ft_adafactor":
        from transformers.optimization import Adafactor

        opt: Any = Adafactor(
            param_groups,
            scale_parameter=False,
            relative_step=False,
            warmup_init=False,
        )
    else:
        opt = torch.optim.AdamW(param_groups)

    steps_per_ep = max(1, math.ceil(len(ds_tr) / (micro_bs * grad_accum)))
    total_steps = steps_per_ep * epochs
    warmup_steps = max(1, int(0.1 * total_steps))

    def _lr_fn(step: int) -> float:
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_fn)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", init_scale=4096.0, enabled=use_amp)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    best_bal_val = -1.0
    best_ep = 0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    nat_val_y = [str(r["category"]) for r in splits["nat_val"]]
    ml_val_y = [str(r["category"]) for r in splits["ml_val"]]

    for ep in range(1, epochs + 1):
        model.train()
        g = torch.Generator().manual_seed(seed * 100 + ep)
        dl = DataLoader(ds_tr, batch_size=micro_bs, shuffle=True, collate_fn=collate, generator=g)
        opt.zero_grad(set_to_none=True)
        ep_loss = 0.0
        for step_i, b in enumerate(dl, start=1):
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                c_lg, p_lg, r_lg = model(b["input_ids"].to(device), b["attention_mask"].to(device))
                lc = F.cross_entropy(c_lg.float(), b["cat"].to(device), weight=cw)
                lp = F.cross_entropy(p_lg.float(), b["prio"].to(device))
                lr_loss = F.binary_cross_entropy_with_logits(r_lg.float(), b["risk"].to(device))
                loss = (lc + 0.35 * lp + 0.25 * lr_loss) / grad_accum
            scaler.scale(loss).backward()
            ep_loss += float(loss.item()) * grad_accum
            if step_i % grad_accum == 0 or step_i == len(dl):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad(set_to_none=True)

        nv_c, _, _ = _infer_all(model, ds_eval["nat_val"], collate, device)
        mv_c, _, _ = _infer_all(model, ds_eval["ml_val"], collate, device)
        nv_f1 = float(f1_score(nat_val_y, [CATEGORIES[i] for i in np.argmax(nv_c, axis=1)], labels=sorted(set(nat_val_y)), average="macro", zero_division=0))
        mv_f1 = float(f1_score(ml_val_y, [CATEGORIES[i] for i in np.argmax(mv_c, axis=1)], labels=sorted(set(ml_val_y)), average="macro", zero_division=0))
        bal = 0.5 * nv_f1 + 0.5 * mv_f1
        if bal > best_bal_val:
            best_bal_val = bal
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"  [{run_key}] ep={ep}/{epochs} loss={ep_loss/max(1,len(dl)):.4f} nat_val={nv_f1:.4f} ml_val={mv_f1:.4f} bal={bal:.4f}", flush=True)

    train_s = round(time.perf_counter() - t0, 2)
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0
    assert best_state is not None
    model.load_state_dict(best_state)
    del opt, sched, best_state
    gc.collect()

    te0 = time.perf_counter()
    saved: Dict[str, np.ndarray] = {}
    for k, ds_k in ds_eval.items():
        c, p, r = _infer_all(model, ds_k, collate, device)
        saved[f"{k}_cat"] = c
        saved[f"{k}_prio"] = p
        saved[f"{k}_risk"] = r
    eval_s = round(time.perf_counter() - te0, 2)

    t_nat = _fit_temperature(saved["nat_cal_cat"], np.array([CAT_TO_IDX[str(r["category"])] for r in splits["nat_cal"]]))
    t_ml = _fit_temperature(saved["ml_cal_cat"], np.array([CAT_TO_IDX[str(r["category"])] for r in splits["ml_cal"]]))

    metrics = {
        "nat_val": _eval_bundle(splits["nat_val"], saved["nat_val_cat"], saved["nat_val_prio"], saved["nat_val_risk"], t_nat),
        "ml_val": _eval_bundle(splits["ml_val"], saved["ml_val_cat"], saved["ml_val_prio"], saved["ml_val_risk"], t_ml, is_ml=True),
        "nat_test": _eval_bundle(splits["nat_test"], saved["nat_test_cat"], saved["nat_test_prio"], saved["nat_test_risk"], t_nat),
        "unseen_org": _eval_bundle(splits["unseen_org"], saved["unseen_org_cat"], saved["unseen_org_prio"], saved["unseen_org_risk"], t_nat),
        "future_time": _eval_bundle(splits["future_time"], saved["future_time_cat"], saved["future_time_prio"], saved["future_time_risk"], t_nat),
        "ml_test": _eval_bundle(splits["ml_test"], saved["ml_test_cat"], saved["ml_test_prio"], saved["ml_test_risk"], t_ml, is_ml=True),
        "challenge": _eval_bundle(splits["challenge"], saved["challenge_cat"], saved["challenge_prio"], saved["challenge_risk"], t_ml),
        "hr70_dev_fb_off": _eval_hr70(splits["hr70"], saved["hr70_cat"], saved["hr70_prio"], saved["hr70_risk"], t_ml, False),
        "hr70_dev_fb_on": _eval_hr70(splits["hr70"], saved["hr70_cat"], saved["hr70_prio"], saved["hr70_risk"], t_ml, True),
    }

    np.savez_compressed(npz_path, **saved)
    record = {
        "run_key": run_key,
        "run_id": run_id,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": _git_sha(),
        "dataset_manifest_sha256": _sha256_file(ROOT / "data/v5/dataset_v5_manifest.json"),
        "backbone": backbone,
        "hf_repo": repo,
        "hf_snapshot_sha": snap.name,
        "config": {
            "mode": mode,
            "norm_mode": norm_mode,
            "ml_upsample": ml_upsample,
            "cw_power": cw_power,
            "enc_lr": enc_lr,
            "head_lr": head_lr,
            "epochs": epochs,
            "micro_bs": micro_bs,
            "grad_accum": grad_accum,
            "max_len": max_len,
            "seed": seed,
        },
        "hardware": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "peak_vram_mb": peak_vram_mb,
            "params_total": n_total,
            "params_trainable": n_trainable,
        },
        "best_epoch": best_ep,
        "best_val_balanced_f1": round(best_bal_val, 4),
        "train_seconds": train_s,
        "eval_seconds": eval_s,
        "temperature_nat": round(t_nat, 4),
        "temperature_ml": round(t_ml, 4),
        "logits_npz": str(npz_path.relative_to(ROOT).as_posix()),
        "logits_sha256": _sha256_file(npz_path),
        "metrics": metrics,
    }
    meta_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(
        f"[DONE] {run_key} | ep={best_ep} | {train_s}s | vram={peak_vram_mb}MB | "
        f"val_bal={best_bal_val:.4f} | nat={metrics['nat_test']['macro_f1']:.4f} | "
        f"ml={metrics['ml_test']['macro_f1']:.4f} "
        f"(real={metrics['ml_test']['by_real_vs_curated'].get('real_public',{}).get('macro_f1')}, "
        f"cur={metrics['ml_test']['by_real_vs_curated'].get('curated_stress',{}).get('macro_f1')}) | "
        f"hr70_off={metrics['hr70_dev_fb_off']['fn']} hr70_on={metrics['hr70_dev_fb_on']['fn']}",
        flush=True,
    )
    del model, encoder
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return record


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", default="g2loc")
    p.add_argument("--backbone", choices=sorted(BACKBONES.keys()), required=True)
    p.add_argument("--mode", default="lora_r32", help="lora_r32 | top8 | top12 | full_ft_adafactor")
    p.add_argument("--norm-mode", choices=("raw", "unicode_clean", "unicode_hinglish"), default="raw")
    p.add_argument("--ml-upsample", type=int, default=5)
    p.add_argument("--cw-power", type=float, default=0.0)
    p.add_argument("--enc-lr", type=float, default=1e-4)
    p.add_argument("--head-lr", type=float, default=5e-4)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--micro-bs", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--max-len", type=int, default=128)
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    for sd in args.seeds:
        run_single(
            run_id=args.run_id,
            backbone=args.backbone,
            mode=args.mode,
            norm_mode=args.norm_mode,
            ml_upsample=args.ml_upsample,
            cw_power=args.cw_power,
            enc_lr=args.enc_lr,
            head_lr=args.head_lr,
            epochs=args.epochs,
            micro_bs=args.micro_bs,
            grad_accum=args.grad_accum,
            max_len=args.max_len,
            seed=sd,
            force=args.force,
        )


if __name__ == "__main__":
    main()
