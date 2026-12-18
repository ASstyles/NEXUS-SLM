#!/usr/bin/env python3
"""Third controlled Kaggle T4 G2 & Safety improvement study for hing_roberta_cls (V3).

Motivated by the V1/V2 empirical audit:
  1. Keeps encoder_only (concat) architecture so CPU P95 latency stays ~125 ms (<= 150 ms G6).
  2. Drops destructive regex word-mutation augmentation that hurt V2 (0.7804 -> 0.7482).
  3. Tests leak-free Domain-Adaptive MLM (DAPT on train texts only), R-Drop consistency
     regularization (preventing overfitting on repeated ml_train rows), class-weighted CE /
     Focal loss for tail categories (refund_request, payment_failure, order_cancel,
     account_access, order_tracking), and high-risk nat_train preservation.

Phase 1 (Validation-Only Screening, seed=42):
    Evaluates all 5 arms solely on v5_natural_val (N=290) and v5_multilingual_val (N=64).
Phase 2 (Locked 5-Seed Evaluation [7, 42, 99, 1337, 2026]):
    Freezes the single validation-selected winner and evaluates all 7 locked test splits.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from transformers import AutoConfig, AutoModel, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from nexus.research_runner import (  # noqa: E402
    ENCODER_REGISTRY,
    MultilingualTicketDataset,
    ScriptAwareDualStreamClassifier,
    _build_bucketed_batches,
    _compute_binary_risk_metrics,
    _from_pretrained_safe,
    _load_validated_tokenizer,
    _resolve_hf_source,
    _run_dapt_mlm,
    _validate_structured_outputs,
    encode_unicode_chars_batch,
    encode_utf8_bytes_batch,
    extract_script_linguistic_features,
    fit_temperature_scaler,
    inspect_gpu_environment,
    load_jsonl,
    make_python_rng,
    make_torch_generator,
)
from nexus.statistical_validation import evaluate_full_prediction_bundle  # noqa: E402
from src.inference.policy import HumanEscalationPolicy  # noqa: E402
from src.inference.rules import detect_language  # noqa: E402
from src.utils.constants import CATEGORIES, PRIORITIES  # noqa: E402

CANONICAL_SEEDS = [7, 42, 99, 1337, 2026]

STUDY_ARMS_V3: List[Dict[str, Any]] = [
    {
        "arm_id": "v3_arm0_arm4_ctrl",
        "hypothesis": "Control parity with V1 winner arm4_ml5x_full_ft_ep8 (5x ml_train, encoder_only, cw=0, lr=4e-5, ep=8).",
        "ml_orig_x": 5,
        "val_ml_oversample": 4,
        "safety_nat_upsample": 1,
        "cw_power": 0.0,
        "focal_gamma": 0.0,
        "rdrop_alpha": 0.0,
        "use_dapt": False,
        "dapt_epochs": 0,
        "epochs": 8,
        "max_len": 160,
        "batch_size": 16,
        "enc_lr": 4e-5,
        "risk_loss_weight": 0.20,
    },
    {
        "arm_id": "v3_arm1_langbal_cw035",
        "hypothesis": "6x clean ml_train + mild class-weighting (cw_power=0.35) + 2x safety nat_train + lr=3e-5 (no synthetic text mutation).",
        "ml_orig_x": 6,
        "val_ml_oversample": 4,
        "safety_nat_upsample": 2,
        "cw_power": 0.35,
        "focal_gamma": 0.0,
        "rdrop_alpha": 0.0,
        "use_dapt": False,
        "dapt_epochs": 0,
        "epochs": 8,
        "max_len": 160,
        "batch_size": 16,
        "enc_lr": 3e-5,
        "risk_loss_weight": 0.35,
    },
    {
        "arm_id": "v3_arm2_rdrop_cw035",
        "hypothesis": "5x ml_train + R-Drop consistency (alpha=0.5) to prevent memorization of repeated ML rows + cw_power=0.35 + 2x safety.",
        "ml_orig_x": 5,
        "val_ml_oversample": 4,
        "safety_nat_upsample": 2,
        "cw_power": 0.35,
        "focal_gamma": 0.0,
        "rdrop_alpha": 0.5,
        "use_dapt": False,
        "dapt_epochs": 0,
        "epochs": 8,
        "max_len": 160,
        "batch_size": 16,
        "enc_lr": 3e-5,
        "risk_loss_weight": 0.35,
    },
    {
        "arm_id": "v3_arm3_dapt_mlm_cw035",
        "hypothesis": "Domain-Adaptive MLM (2 ep on train texts ONLY) + 5x ml_train + cw_power=0.35 + 2x safety.",
        "ml_orig_x": 5,
        "val_ml_oversample": 4,
        "safety_nat_upsample": 2,
        "cw_power": 0.35,
        "focal_gamma": 0.0,
        "rdrop_alpha": 0.0,
        "use_dapt": True,
        "dapt_epochs": 2,
        "epochs": 8,
        "max_len": 160,
        "batch_size": 16,
        "enc_lr": 3.5e-5,
        "risk_loss_weight": 0.35,
    },
    {
        "arm_id": "v3_arm4_dapt_rdrop_focal",
        "hypothesis": "DAPT MLM (2 ep on train texts) + R-Drop (alpha=0.4) + class-weighted Focal Loss (gamma=1.5, cw=0.35) + 6x ml_train + 2x safety.",
        "ml_orig_x": 6,
        "val_ml_oversample": 4,
        "safety_nat_upsample": 2,
        "cw_power": 0.35,
        "focal_gamma": 1.5,
        "rdrop_alpha": 0.4,
        "use_dapt": True,
        "dapt_epochs": 2,
        "epochs": 9,
        "max_len": 160,
        "batch_size": 16,
        "enc_lr": 3e-5,
        "risk_loss_weight": 0.35,
    },
]


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_splits(root: Path) -> Dict[str, List[Dict[str, Any]]]:
    return {
        "nat_train": load_jsonl(root / "data" / "v5" / "natural" / "train.jsonl"),
        "nat_val": load_jsonl(root / "data" / "v5" / "natural" / "val.jsonl"),
        "nat_cal": load_jsonl(root / "data" / "v5" / "natural" / "cal.jsonl"),
        "ml_train": load_jsonl(root / "data" / "v5" / "multilingual" / "train.jsonl"),
        "ml_val": load_jsonl(root / "data" / "v5" / "multilingual" / "val.jsonl"),
        "ml_cal": load_jsonl(root / "data" / "v5" / "multilingual" / "cal.jsonl"),
        "v5_natural_test": load_jsonl(root / "data" / "v5" / "natural" / "test.jsonl"),
        "v5_unseen_org": load_jsonl(root / "data" / "v5" / "natural" / "test_unseen_org.jsonl"),
        "v5_future_time": load_jsonl(root / "data" / "v5" / "natural" / "test_future_time.jsonl"),
        "v5_multilingual_test": load_jsonl(root / "data" / "v5" / "multilingual" / "test.jsonl"),
        "v4_test": load_jsonl(root / "data" / "v4" / "test.jsonl"),
        "v5_challenge": load_jsonl(root / "data" / "v5" / "challenge" / "enriched_safety_challenge_v5.jsonl"),
        "hr70_challenge": load_jsonl(root / "data" / "evaluation" / "high_risk_challenge_set.jsonl"),
    }


def _build_v3_train_val_cal(
    splits: Dict[str, List[Dict[str, Any]]],
    arm: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    train_rows: List[Dict[str, Any]] = [dict(r) for r in splits["nat_train"]]
    safety_up = int(arm.get("safety_nat_upsample", 1))
    if safety_up > 1:
        for r in splits["nat_train"]:
            if bool(r.get("requires_human")) or r.get("priority") in ("high", "critical"):
                for _ in range(safety_up - 1):
                    train_rows.append(dict(r))

    for _ in range(int(arm["ml_orig_x"])):
        for r in splits["ml_train"]:
            train_rows.append(dict(r))

    val_rows = list(splits["nat_val"]) + list(splits["ml_val"]) * int(arm["val_ml_oversample"])
    cal_rows = list(splits["nat_cal"]) + list(splits["ml_cal"])
    return train_rows, val_rows, cal_rows


def _focal_ce(logits: torch.Tensor, targets: torch.Tensor, weight: torch.Tensor, gamma: float, label_smoothing: float = 0.03) -> torch.Tensor:
    if gamma <= 0.0:
        return F.cross_entropy(logits, targets, weight=weight, label_smoothing=label_smoothing)
    ce = F.cross_entropy(logits, targets, weight=weight, reduction="none", label_smoothing=label_smoothing)
    log_pt = -F.cross_entropy(logits, targets, reduction="none")
    pt = torch.exp(log_pt).clamp(1e-6, 1.0)
    return (((1.0 - pt) ** gamma) * ce).mean()


def _sym_kl(logits1: torch.Tensor, logits2: torch.Tensor) -> torch.Tensor:
    p = F.log_softmax(logits1, dim=-1)
    q = F.log_softmax(logits2, dim=-1)
    p_prob = torch.exp(p)
    q_prob = torch.exp(q)
    kl_pq = (p_prob * (p - q)).sum(dim=-1)
    kl_qp = (q_prob * (q - p)).sum(dim=-1)
    return 0.5 * (kl_pq + kl_qp).mean()


def train_and_evaluate_v3(
    *,
    arm: Dict[str, Any],
    encoder_repo: str,
    train_rows: List[Dict[str, Any]],
    val_rows: List[Dict[str, Any]],
    cal_rows: List[Dict[str, Any]],
    eval_splits: Dict[str, List[Dict[str, Any]]],
    seed: int,
    measure_cpu_bench: bool = False,
    allow_hf_download: bool = False,
    checkpoint_dir: Optional[Path] = None,
    dapt_cache: Optional[Dict[int, Dict[str, torch.Tensor]]] = None,
) -> Dict[str, Any]:
    set_deterministic_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    src, local_only, _ = _resolve_hf_source(encoder_repo, allow_download=allow_hf_download)
    if src is None:
        raise RuntimeError(f"Model {encoder_repo} not found locally and allow_hf_download=False")

    tok = _load_validated_tokenizer(AutoTokenizer, src, local_files_only=local_only)
    cfg = _from_pretrained_safe(AutoConfig, src, local_files_only=local_only)
    hidden_size = int(getattr(cfg, "hidden_size", 768))

    dapt_state = None
    if arm.get("use_dapt"):
        if dapt_cache is not None and seed in dapt_cache:
            dapt_state = dapt_cache[seed]
        else:
            # Strict zero-leakage: unlabeled unique texts from train_rows ONLY
            unique_train_texts = list(dict.fromkeys(r["text"] for r in train_rows))
            dapt_state = _run_dapt_mlm(
                encoder_repo,
                unique_train_texts,
                max_len=int(arm["max_len"]),
                epochs=int(arm.get("dapt_epochs", 2)),
                seed=seed,
                allow_hf_download=allow_hf_download,
            )
            if dapt_cache is not None:
                dapt_cache[seed] = dapt_state

    encoder = _from_pretrained_safe(AutoModel, src, local_files_only=local_only)
    encoder.float()
    if dapt_state is not None:
        encoder.load_state_dict(dapt_state, strict=False)

    model = ScriptAwareDualStreamClassifier(
        encoder=encoder,
        hidden_size=hidden_size,
        num_categories=len(CATEGORIES),
        num_priorities=len(PRIORITIES),
        fusion_type="concat",
        ablation_mode="encoder_only",
        proj_dim=256,
        dropout=0.2,
    )
    for mod_name, child in model.named_children():
        if mod_name == "encoder" and child is not None:
            child.to(device)
        elif child is not None:
            child.to(device=device, dtype=torch.float32)
    for buf_name, buf in model.named_buffers():
        if not buf_name.startswith("encoder."):
            buf.data = buf.data.to(device=device)

    max_len = int(arm["max_len"])
    epochs = int(arm["epochs"])
    batch_size = int(arm["batch_size"])
    cw_power = float(arm["cw_power"])
    focal_gamma = float(arm.get("focal_gamma", 0.0))
    rdrop_alpha = float(arm.get("rdrop_alpha", 0.0))
    risk_loss_weight = float(arm["risk_loss_weight"])

    ds_tr = MultilingualTicketDataset(train_rows, tok, max_len=max_len)
    ds_val = MultilingualTicketDataset(val_rows, tok, max_len=max_len)
    ds_cal = MultilingualTicketDataset(cal_rows, tok, max_len=max_len)

    cat_counts = Counter(r["category"] for r in train_rows)
    if cw_power > 0.0:
        cat_weights = torch.tensor(
            [1.0 / (max(1, cat_counts.get(c, 1)) ** cw_power) for c in CATEGORIES],
            dtype=torch.float32,
            device=device,
        )
        cat_weights = cat_weights / cat_weights.mean()
    else:
        cat_weights = torch.ones(len(CATEGORIES), dtype=torch.float32, device=device)

    val_batches = _build_bucketed_batches(ds_val, batch_size=128, shuffle=False)
    cal_batches = _build_bucketed_batches(ds_cal, batch_size=128, shuffle=False)

    enc_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("encoder.")]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("encoder.")]
    opt = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": float(arm["enc_lr"])},
            {"params": head_params, "lr": 5e-4},
        ],
        weight_decay=0.01,
    )
    est_batches = max(1, math.ceil(len(ds_tr) / batch_size))
    total_steps = max(1, est_batches * epochs)
    warmup_steps = max(1, int(0.10 * total_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)

    def _infer(mdl: torch.nn.Module, batches: Sequence[Dict[str, torch.Tensor]], total_n: int, dev: torch.device):
        mdl.eval()
        c_lg = np.zeros((total_n, len(CATEGORIES)), dtype=np.float32)
        p_lg = np.zeros((total_n, len(PRIORITIES)), dtype=np.float32)
        r_lg = np.zeros(total_n, dtype=np.float32)
        c_y = np.zeros(total_n, dtype=np.int64)
        p_y = np.zeros(total_n, dtype=np.int64)
        r_y = np.zeros(total_n, dtype=np.float32)
        with torch.no_grad():
            for b in batches:
                idxs = b["idx"].numpy()
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    out = mdl(
                        b["input_ids"].to(dev),
                        b["attention_mask"].to(dev),
                        b["byte_ids"].to(dev),
                        b["byte_mask"].to(dev),
                        b["script_feats"].to(dev),
                        char_ids=b["char_ids"].to(dev),
                        char_mask=b["char_mask"].to(dev),
                    )
                c_lg[idxs] = out["cat_logits"].float().cpu().numpy()
                p_lg[idxs] = out["prio_logits"].float().cpu().numpy()
                r_lg[idxs] = out["risk_logit"].float().cpu().numpy()
                c_y[idxs] = b["cat_y"].numpy()
                p_y[idxs] = b["prio_y"].numpy()
                r_y[idxs] = b["risk_y"].numpy()
        return c_lg, p_lg, r_lg, c_y, p_y, r_y

    best_val_score = -1.0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_epoch = 0
    shuffle_rng = make_python_rng(seed)
    sample_gen = make_torch_generator(seed)
    t_start = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    ord_idx = torch.arange(4, device=device, dtype=torch.float32)

    for ep in range(1, epochs + 1):
        model.train()
        tr_batches = _build_bucketed_batches(
            ds_tr,
            batch_size=batch_size,
            shuffle=True,
            rng=shuffle_rng,
            torch_generator=sample_gen,
        )
        ep_loss = 0.0
        for b in tr_batches:
            opt.zero_grad(set_to_none=True)
            ids = b["input_ids"].to(device)
            amask = b["attention_mask"].to(device)
            bids = b["byte_ids"].to(device)
            bmask = b["byte_mask"].to(device)
            sf = b["script_feats"].to(device)
            cids = b["char_ids"].to(device)
            cmask = b["char_mask"].to(device)
            cy = b["cat_y"].to(device)
            py = b["prio_y"].to(device)
            ry = b["risk_y"].to(device)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                out1 = model(ids, amask, bids, bmask, sf, char_ids=cids, char_mask=cmask)
                cat1 = out1["cat_logits"].float()
                prio1 = out1["prio_logits"].float()
                risk1 = out1["risk_logit"].float()

                if rdrop_alpha > 0.0:
                    out2 = model(ids, amask, bids, bmask, sf, char_ids=cids, char_mask=cmask)
                    cat2 = out2["cat_logits"].float()
                    prio2 = out2["prio_logits"].float()
                    risk2 = out2["risk_logit"].float()
                    loss_c = 0.5 * (_focal_ce(cat1, cy, cat_weights, focal_gamma) + _focal_ce(cat2, cy, cat_weights, focal_gamma))
                    loss_c = loss_c + rdrop_alpha * _sym_kl(cat1, cat2)
                    loss_p = 0.5 * (F.cross_entropy(prio1, py) + F.cross_entropy(prio2, py))
                    loss_r = 0.5 * (
                        F.binary_cross_entropy_with_logits(risk1, ry)
                        + F.binary_cross_entropy_with_logits(risk2, ry)
                    )
                    p_probs = 0.5 * (F.softmax(prio1, dim=-1) + F.softmax(prio2, dim=-1))
                else:
                    loss_c = _focal_ce(cat1, cy, cat_weights, focal_gamma)
                    loss_p = F.cross_entropy(prio1, py)
                    loss_r = F.binary_cross_entropy_with_logits(risk1, ry)
                    p_probs = F.softmax(prio1, dim=-1)

                loss_ord = F.mse_loss((p_probs * ord_idx).sum(dim=-1), py.to(torch.float32))
                loss = loss_c + 0.65 * loss_p + 0.15 * loss_ord + risk_loss_weight * loss_r

            ep_loss += float(loss.detach().item())
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            old_scale = scaler.get_scale() if scaler.is_enabled() else 1.0
            scaler.step(opt)
            scaler.update()
            if not (scaler.is_enabled() and scaler.get_scale() < old_scale):
                sched.step()

        vc_lg, vp_lg, _, vc_y, vp_y, _ = _infer(model, val_batches, len(ds_val), device)
        v_cat_f1 = float(f1_score(vc_y, vc_lg.argmax(axis=1), average="macro", zero_division=0))
        v_prio_f1 = float(f1_score(vp_y, vp_lg.argmax(axis=1), average="macro", zero_division=0))
        comb = 0.65 * v_cat_f1 + 0.35 * v_prio_f1
        print(
            f"      [{arm['arm_id']} s={seed}] ep={ep}/{epochs} loss={ep_loss/max(1,len(tr_batches)):.4f} "
            f"val_cat={v_cat_f1:.4f} val_prio={v_prio_f1:.4f}",
            flush=True,
        )
        if comb > best_val_score:
            best_val_score = comb
            best_epoch = ep
            best_state = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}

    train_secs = round(time.perf_counter() - t_start, 2)
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024**2), 1) if torch.cuda.is_available() else 0.0

    if best_state is not None:
        pmap = dict(model.named_parameters())
        for n, t in best_state.items():
            pmap[n].data.copy_(t.to(pmap[n].device))

    temp_cat = 1.0
    temp_prio = 1.0
    if len(ds_cal) > 0:
        cc_lg, cp_lg, _, cc_y, cp_y, _ = _infer(model, cal_batches, len(ds_cal), device)
        temp_cat = fit_temperature_scaler(cc_lg, cc_y)
        temp_prio = fit_temperature_scaler(cp_lg, cp_y)
        model.get_buffer("temperature_cat").fill_(temp_cat)
        model.get_buffer("temperature_prio").fill_(temp_prio)

    eval_out: Dict[str, Any] = {}
    for sp_name, rows in eval_splits.items():
        if not rows:
            continue
        ds_sp = MultilingualTicketDataset(rows, tok, max_len=max_len)
        sp_batches = _build_bucketed_batches(ds_sp, batch_size=128, shuffle=False)
        sc_lg, sp_lg, sr_lg, _, _, sr_y = _infer(model, sp_batches, len(ds_sp), device)
        sc_probs = torch.softmax(torch.tensor(sc_lg) / temp_cat, dim=-1).numpy()
        sp_probs = torch.softmax(torch.tensor(sp_lg) / temp_prio, dim=-1).numpy()
        risk_probs = (1.0 / (1.0 + np.exp(-np.clip(sr_lg, -30.0, 30.0)))).tolist()
        pc = [CATEGORIES[i] for i in sc_probs.argmax(axis=1)]
        pp = [PRIORITIES[i] for i in sp_probs.argmax(axis=1)]
        pl = [detect_language(r["text"]) for r in rows]
        confs = [float(np.max(p)) for p in sc_probs]
        escs = [
            bool(
                HumanEscalationPolicy.evaluate_escalation(
                    r["text"], c, pr, lg, raw_confidence=cf, inference_mode="neural", enforce_devanagari_fallback=False
                )[0]
            )
            for r, c, pr, lg, cf in zip(rows, pc, pp, pl, confs)
        ]
        escs_rc = [
            bool(
                HumanEscalationPolicy.evaluate_escalation(
                    r["text"],
                    c,
                    pr,
                    lg,
                    raw_confidence=cf,
                    inference_mode="neural",
                    model_requires_human=(rp >= 0.5),
                    enforce_devanagari_fallback=False,
                )[0]
            )
            for r, c, pr, lg, cf, rp in zip(rows, pc, pp, pl, confs, risk_probs)
        ]
        jflags = _validate_structured_outputs(pc, pp, pl, escs)
        bundle = evaluate_full_prediction_bundle(rows, pc, pp, confs, escs, seed=seed, pred_langs=pl, json_valid_flags=jflags)
        bundle["risk_head_metrics"] = _compute_binary_risk_metrics(sr_y, np.array(risk_probs))
        rc_bundle = evaluate_full_prediction_bundle(
            rows, pc, pp, confs, escs_rc, n_boot=0, seed=seed, pred_langs=pl, json_valid_flags=jflags
        )
        bundle["risk_coupled_escalation"] = rc_bundle["escalation"]
        bundle["risk_coupled_high_risk_recall"] = rc_bundle["high_risk_recall"]

        sp_rec: Dict[str, Any] = {"metrics": bundle}
        if sp_name in ("v5_multilingual_test", "hr70_challenge"):
            sp_rec["predictions"] = [
                {
                    "id": r["id"],
                    "pred_cat": c,
                    "pred_prio": p,
                    "pred_lang": lg,
                    "conf": round(cf, 4),
                    "esc": e,
                    "esc_rc": e_rc,
                    "risk_prob": round(float(rp), 4),
                }
                for r, c, p, lg, cf, e, e_rc, rp in zip(rows, pc, pp, pl, confs, escs, escs_rc, risk_probs)
            ]
        eval_out[sp_name] = sp_rec

    cpu_bench = None
    if measure_cpu_bench and eval_splits.get("v5_natural_test"):
        import psutil
        model_cpu = model.to("cpu").eval()
        proc = psutil.Process()
        rss_before = proc.memory_info().rss / (1024**2)
        texts = [r["text"] for r in eval_splits["v5_natural_test"][:31]]
        cold_ms = 0.0
        warm_lats: List[float] = []
        with torch.no_grad():
            for idx_s, txt in enumerate(texts):
                t0 = time.perf_counter()
                sf = torch.tensor(extract_script_linguistic_features([txt]), dtype=torch.float32)
                bids, bmask = encode_utf8_bytes_batch([txt], max_bytes=512)
                cids, cmask = encode_unicode_chars_batch([txt], max_chars=256)
                enc = tok([txt], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
                _ = model_cpu(enc["input_ids"], enc["attention_mask"], bids, bmask, sf, char_ids=cids, char_mask=cmask)
                dt = (time.perf_counter() - t0) * 1000.0
                if idx_s == 0:
                    cold_ms = dt
                else:
                    warm_lats.append(dt)
        arr = np.asarray(warm_lats, dtype=float)
        cpu_bench = {
            "cold_ms": round(cold_ms, 2),
            "warm_n": len(warm_lats),
            "warm_mean_ms": round(float(arr.mean()), 2),
            "warm_p50_ms": round(float(np.percentile(arr, 50)), 2),
            "warm_p95_ms": round(float(np.percentile(arr, 95)), 2),
            "warm_p99_ms": round(float(np.percentile(arr, 99)), 2),
            "peak_process_rss_mb": round(proc.memory_info().rss / (1024**2), 1),
            "model_delta_rss_mb": round(max(0.0, proc.memory_info().rss / (1024**2) - rss_before), 1),
        }

    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        ckpt_file = checkpoint_dir / f"{arm['arm_id']}_s{seed}.pt"
        torch.save(
            {
                "arm": arm,
                "seed": seed,
                "best_epoch": best_epoch,
                "temperature_cat": float(temp_cat),
                "temperature_prio": float(temp_prio),
                "trainable_state_dict": best_state,
            },
            ckpt_file,
        )

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    del model, encoder, opt, ds_tr, ds_val, ds_cal
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "status": "COMPLETED",
        "arm_id": arm["arm_id"],
        "seed": seed,
        "best_epoch": best_epoch,
        "train_seconds": train_secs,
        "peak_vram_mb": peak_vram,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "temperature_cat": round(float(temp_cat), 4),
        "temperature_prio": round(float(temp_prio), 4),
        "splits": eval_out,
        "cpu_benchmark": cpu_bench,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run V3 hing_roberta_cls controlled G2 & safety study")
    parser.add_argument("--out-dir", type=Path, default=Path("experiments/artifacts/research_v5/final_promotion_study_v3"))
    parser.add_argument("--allow-hf-download", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = _load_splits(PROJECT_ROOT)

    if args.dry_run:
        print(json.dumps({"dry_run": True, "arms": STUDY_ARMS_V3, "seeds": CANONICAL_SEEDS}, indent=2))
        return

    encoder_repo = ENCODER_REGISTRY["hing_roberta"]["repo"]
    gpu_env = inspect_gpu_environment()
    dapt_cache: Dict[int, Dict[str, torch.Tensor]] = {}

    val_eval_splits = {"v5_natural_val": splits["nat_val"], "v5_multilingual_val": splits["ml_val"]}
    screening_results: List[Dict[str, Any]] = []
    for arm in STUDY_ARMS_V3:
        print(f"\n[V3 Phase 1 Screening] {arm['arm_id']} (seed=42)...", flush=True)
        tr_rows, val_rows, cal_rows = _build_v3_train_val_cal(splits, arm)
        res = train_and_evaluate_v3(
            arm=arm,
            encoder_repo=encoder_repo,
            train_rows=tr_rows,
            val_rows=val_rows,
            cal_rows=cal_rows,
            eval_splits=val_eval_splits,
            seed=42,
            measure_cpu_bench=False,
            allow_hf_download=args.allow_hf_download,
            checkpoint_dir=out_dir / "checkpoints" / "screening",
            dapt_cache=dapt_cache,
        )
        nat_m = res["splits"]["v5_natural_val"]["metrics"]
        ml_m = res["splits"]["v5_multilingual_val"]["metrics"]
        bal_f1 = 0.5 * nat_m["category_macro_f1"] + 0.5 * ml_m["category_macro_f1"]
        screening_results.append(
            {
                "arm": arm,
                "status": res["status"],
                "best_epoch": res["best_epoch"],
                "train_seconds": res["train_seconds"],
                "peak_vram_mb": res["peak_vram_mb"],
                "v5_natural_val_macro_f1": nat_m["category_macro_f1"],
                "v5_multilingual_val_macro_f1": ml_m["category_macro_f1"],
                "v5_natural_val_prio_f1": nat_m["priority_macro_f1"],
                "v5_multilingual_val_prio_f1": ml_m["priority_macro_f1"],
                "val_balanced_cat_f1": round(bal_f1, 4),
            }
        )

    ctrl_nat = screening_results[0]["v5_natural_val_macro_f1"]
    eligible = [r for r in screening_results if r["v5_natural_val_macro_f1"] >= ctrl_nat - 0.015]
    winner_rec = max(eligible, key=lambda r: (r["val_balanced_cat_f1"], r["v5_multilingual_val_macro_f1"]))
    winning_arm = winner_rec["arm"]
    print(
        f"\n[V3 Validation Winner] {winning_arm['arm_id']} | ml_val={winner_rec['v5_multilingual_val_macro_f1']} "
        f"| nat_val={winner_rec['v5_natural_val_macro_f1']} | bal={winner_rec['val_balanced_cat_f1']}",
        flush=True,
    )

    test_splits = {
        k: splits[k]
        for k in ("v5_natural_test", "v5_unseen_org", "v5_future_time", "v5_multilingual_test", "v4_test", "v5_challenge", "hr70_challenge")
    }
    winner_runs: List[Dict[str, Any]] = []
    tr_rows, val_rows, cal_rows = _build_v3_train_val_cal(splits, winning_arm)
    for sd in CANONICAL_SEEDS:
        print(f"\n[V3 Phase 2 5-Seed] {winning_arm['arm_id']} seed={sd}...", flush=True)
        run_res = train_and_evaluate_v3(
            arm=winning_arm,
            encoder_repo=encoder_repo,
            train_rows=tr_rows,
            val_rows=val_rows,
            cal_rows=cal_rows,
            eval_splits=test_splits,
            seed=sd,
            measure_cpu_bench=(sd == 42),
            allow_hf_download=args.allow_hf_download,
            checkpoint_dir=out_dir / "checkpoints" / "winner_5seed",
            dapt_cache=dapt_cache,
        )
        winner_runs.append(run_res)

    def _agg(sp: str, key: str) -> Dict[str, float]:
        vals = [float(r["splits"][sp]["metrics"][key]) for r in winner_runs]
        arr = np.asarray(vals, dtype=float)
        return {"n": len(vals), "mean": round(float(arr.mean()), 4), "std": round(float(arr.std(ddof=1)), 4), "min": round(float(arr.min()), 4), "max": round(float(arr.max()), 4)}

    nat_ece = [float(r["splits"]["v5_natural_test"]["metrics"]["calibration"]["ece"]) for r in winner_runs]
    nat_aurc = [float(r["splits"]["v5_natural_test"]["metrics"]["calibration"]["aurc"]) for r in winner_runs]
    ml_ece = [float(r["splits"]["v5_multilingual_test"]["metrics"]["calibration"]["ece"]) for r in winner_runs]
    ml_aurc = [float(r["splits"]["v5_multilingual_test"]["metrics"]["calibration"]["aurc"]) for r in winner_runs]
    hr70_fns = [int(r["splits"]["hr70_challenge"]["metrics"]["risk_coupled_escalation"]["false_negatives"]) for r in winner_runs]

    summary = {
        "winning_arm": winning_arm,
        "seeds": CANONICAL_SEEDS,
        "v5_natural_test_macro_f1": _agg("v5_natural_test", "category_macro_f1"),
        "v5_multilingual_test_macro_f1": _agg("v5_multilingual_test", "category_macro_f1"),
        "v5_unseen_org_macro_f1": _agg("v5_unseen_org", "category_macro_f1"),
        "v5_future_time_macro_f1": _agg("v5_future_time", "category_macro_f1"),
        "v5_challenge_macro_f1": _agg("v5_challenge", "category_macro_f1"),
        "v5_natural_test_ece": {"mean": round(float(np.mean(nat_ece)), 4), "std": round(float(np.std(nat_ece, ddof=1)), 4)},
        "v5_natural_test_aurc": {"mean": round(float(np.mean(nat_aurc)), 4), "std": round(float(np.std(nat_aurc, ddof=1)), 4)},
        "v5_multilingual_test_ece": {"mean": round(float(np.mean(ml_ece)), 4), "std": round(float(np.std(ml_ece, ddof=1)), 4)},
        "v5_multilingual_test_aurc": {"mean": round(float(np.mean(ml_aurc)), 4), "std": round(float(np.std(ml_aurc, ddof=1)), 4)},
        "hr70_challenge_false_negatives": hr70_fns,
        "cpu_benchmark_seed42": winner_runs[1].get("cpu_benchmark"),
    }

    payload = {
        "schema_version": "1.0.0",
        "study_id": "hing_roberta_cls_promotion_study_v3",
        "gpu_environment": gpu_env,
        "dataset_manifest_sha256": hashlib.sha256((PROJECT_ROOT / "data" / "v5" / "dataset_v5_manifest.json").read_bytes()).hexdigest(),
        "phase1_validation_screening": screening_results,
        "validation_winner": winner_rec,
        "phase2_five_seed_summary": summary,
        "phase2_five_seed_runs": winner_runs,
    }
    (out_dir / "study_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\nSAVED V3 study_results.json! Multilingual 5-seed Macro-F1:", summary["v5_multilingual_test_macro_f1"], flush=True)


if __name__ == "__main__":
    main()
