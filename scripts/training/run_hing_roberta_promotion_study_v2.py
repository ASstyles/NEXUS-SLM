#!/usr/bin/env python3
"""Second controlled Kaggle T4 G2 improvement study for hing_roberta_cls.

Addresses the two findings from final_promotion_study (arm4_ml5x_full_ft_ep8):
  1. v5_multilingual_test Macro-F1 reached 0.7804 +/- 0.0206 (gap -0.0696 to 0.85),
     driven by 5 tail/confused categories: refund_request (0.4603), payment_failure (0.6059),
     order_tracking (0.6769), account_access (0.6865), order_cancel (0.7010).
  2. arm4's 5x verbatim ml_train upsampling induced a 1-FN regression on hr70_challenge
     in 4/5 seeds (G5 FAIL).

Phase 1 (Validation-Only Screening, seed=42):
    Screens 5 distinct controlled arms solely on v5_natural_val (N=290) and
    v5_multilingual_val (N=64). Locked test splits are NOT accessed during screening.
Phase 2 (Locked 5-Seed Evaluation [7, 42, 99, 1337, 2026]):
    Evaluates ONLY the single validation-selected winning arm on all 7 locked
    benchmark splits without altering any G1-G8 threshold.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import random
import re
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


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
from nexus.statistical_validation import evaluate_full_prediction_bundle  # noqa: E402
from src.inference.policy import HumanEscalationPolicy  # noqa: E402
from src.inference.rules import detect_language  # noqa: E402
from src.utils.constants import CATEGORIES, PRIORITIES  # noqa: E402

CANONICAL_SEEDS = [7, 42, 99, 1337, 2026]
TAIL_CATEGORIES = {"refund_request", "payment_failure", "order_tracking", "account_access", "order_cancel"}

# Deterministic Romanized-Hindi spelling / code-mix equivalence pairs (train augmentation ONLY)
HINGLISH_VARIANT_PAIRS: List[Tuple[str, str]] = [
    (r"\bnahi\b", "nhi"),
    (r"\bnhi\b", "nahi"),
    (r"\bkaro\b", "kro"),
    (r"\bkro\b", "karo"),
    (r"\bmera\b", "mra"),
    (r"\bmra\b", "mera"),
    (r"\bhai\b", "h"),
    (r"\bmein\b", "m"),
    (r"\bpaise\b", "paisa"),
    (r"\bpaisa\b", "paise"),
    (r"\bwapas\b", "refund"),
    (r"\bkhata\b", "account"),
    (r"\bband\b", "block"),
    (r"\bchalu\b", "activate"),
    (r"\bkat\b", "deduct"),
    (r"\bkata\b", "deducted"),
    (r"\bplease\b", "pls"),
    (r"\bpls\b", "please"),
    (r"\babhi\b", "abhi tak"),
]

DEVANAGARI_PUNCT_MAP = str.maketrans({"।": ".", "॥": "."})

STUDY_ARMS_V2: List[Dict[str, Any]] = [
    {
        "arm_id": "v2_arm0_arm4_ref",
        "hypothesis": "Reference parity with V1 winner arm4_ml5x_full_ft_ep8 (5x verbatim ml_train, uniform CE, encoder_only, rw=0.20).",
        "ml_orig_x": 5,
        "ml_aug_x": 0,
        "val_ml_oversample": 4,
        "safety_nat_upsample": 1,
        "cw_power": 0.0,
        "hard_mine": False,
        "fusion_type": "concat",
        "ablation_mode": "encoder_only",
        "epochs": 8,
        "max_len": 160,
        "batch_size": 16,
        "enc_lr": 4e-5,
        "risk_loss_weight": 0.20,
    },
    {
        "arm_id": "v2_arm1_classbal_safety",
        "hypothesis": "Class-weighted CE (power=0.5) + 2x high-risk nat_train preservation + rw=0.35 to fix tail categories and hr70 FN regression.",
        "ml_orig_x": 5,
        "ml_aug_x": 0,
        "val_ml_oversample": 4,
        "safety_nat_upsample": 2,
        "cw_power": 0.50,
        "hard_mine": False,
        "fusion_type": "concat",
        "ablation_mode": "encoder_only",
        "epochs": 8,
        "max_len": 160,
        "batch_size": 16,
        "enc_lr": 4e-5,
        "risk_loss_weight": 0.35,
    },
    {
        "arm_id": "v2_arm2_aug_classbal_safety",
        "hypothesis": "2x original + 3x controlled Hinglish/Devanagari augmentation on ml_train + class-weighted CE (power=0.55) + 2x safety preservation.",
        "ml_orig_x": 2,
        "ml_aug_x": 3,
        "val_ml_oversample": 4,
        "safety_nat_upsample": 2,
        "cw_power": 0.55,
        "hard_mine": False,
        "fusion_type": "concat",
        "ablation_mode": "encoder_only",
        "epochs": 8,
        "max_len": 160,
        "batch_size": 16,
        "enc_lr": 4e-5,
        "risk_loss_weight": 0.35,
    },
    {
        "arm_id": "v2_arm3_dualstream_aug_classbal",
        "hypothesis": "Dual-stream gated fusion (Byte-CNN + Unicode Char-CNN + Script features) + controlled ML augmentation + class-weighted CE + 2x safety.",
        "ml_orig_x": 2,
        "ml_aug_x": 3,
        "val_ml_oversample": 4,
        "safety_nat_upsample": 2,
        "cw_power": 0.55,
        "hard_mine": False,
        "fusion_type": "gated",
        "ablation_mode": "full",
        "epochs": 8,
        "max_len": 160,
        "batch_size": 16,
        "enc_lr": 4e-5,
        "risk_loss_weight": 0.35,
    },
    {
        "arm_id": "v2_arm4_hardmine_aug_dualstream",
        "hypothesis": "Dual-stream gated fusion + ML augmentation + training-set hard-example mining (1.8x tail/mixed) + cw_power=0.60 + 10 epochs.",
        "ml_orig_x": 2,
        "ml_aug_x": 3,
        "val_ml_oversample": 4,
        "safety_nat_upsample": 2,
        "cw_power": 0.60,
        "hard_mine": True,
        "fusion_type": "gated",
        "ablation_mode": "full",
        "epochs": 10,
        "max_len": 160,
        "batch_size": 16,
        "enc_lr": 3.5e-5,
        "risk_loss_weight": 0.35,
    },
]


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


def _augment_ticket_text(text: str, rng: random.Random, variant_idx: int) -> str:
    """Deterministic, label-preserving multilingual/Hinglish training augmentation."""
    out = text
    # 1. Devanagari punctuation normalization on half the variants
    if variant_idx % 2 == 0:
        out = out.translate(DEVANAGARI_PUNCT_MAP)

    # 2. Romanized-Hindi spelling variant substitution (1-2 random applicable pairs)
    applicable = [(pat, rep) for pat, rep in HINGLISH_VARIANT_PAIRS if re.search(pat, out, flags=re.IGNORECASE)]
    if applicable:
        rng.shuffle(applicable)
        for pat, rep in applicable[:2]:
            out = re.sub(pat, rep, out, count=1, flags=re.IGNORECASE)

    # 3. Mild token dropout (<= 10%, preserving >= 5 words) on non-first variants
    words = out.split()
    if len(words) >= 8 and variant_idx >= 1:
        drop_idx = rng.randrange(1, len(words) - 1)
        if len(words[drop_idx]) <= 4:  # only drop short function/filler tokens
            words = words[:drop_idx] + words[drop_idx + 1 :]
        out = " ".join(words)

    return out


def _build_v2_train_val_cal(
    splits: Dict[str, List[Dict[str, Any]]],
    arm: Dict[str, Any],
    seed: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    rng = random.Random(seed + 4242)
    train_rows: List[Dict[str, Any]] = list(splits["nat_train"])

    # Safety preservation: upsample high-risk/critical nat_train rows so ML upsampling does not dilute safety recall
    safety_up = int(arm.get("safety_nat_upsample", 1))
    if safety_up > 1:
        for r in splits["nat_train"]:
            if bool(r.get("requires_human")) or r.get("priority") in ("high", "critical"):
                for _ in range(safety_up - 1):
                    train_rows.append(dict(r))

    # Original multilingual training rows
    for _ in range(int(arm["ml_orig_x"])):
        for r in splits["ml_train"]:
            train_rows.append(dict(r))

    # Controlled augmented multilingual training rows (NEVER applied to val/cal/test)
    for aug_i in range(int(arm["ml_aug_x"])):
        for r in splits["ml_train"]:
            aug_row = copy.deepcopy(r)
            aug_row["text"] = _augment_ticket_text(r["text"], rng, aug_i)
            aug_row["id"] = f"{r['id']}__aug{aug_i}"
            train_rows.append(aug_row)

    val_rows = list(splits["nat_val"]) + list(splits["ml_val"]) * int(arm["val_ml_oversample"])
    cal_rows = list(splits["nat_cal"]) + list(splits["ml_cal"])
    return train_rows, val_rows, cal_rows


def train_and_evaluate_v2(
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
    encoder = _from_pretrained_safe(AutoModel, src, local_files_only=local_only)
    encoder.float()

    model = ScriptAwareDualStreamClassifier(
        encoder=encoder,
        hidden_size=hidden_size,
        num_categories=len(CATEGORIES),
        num_priorities=len(PRIORITIES),
        fusion_type=arm["fusion_type"],
        ablation_mode=arm["ablation_mode"],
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

    hard_sample_weights = None
    if arm.get("hard_mine"):
        hard_sample_weights = [
            1.8
            if (
                r.get("category") in TAIL_CATEGORIES
                or r.get("multi_intent")
                or r.get("script_type") in ("romanized_hinglish", "mixed_script")
            )
            else 1.0
            for r in train_rows
        ]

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
        ep_loss = 0.0
        for b in tr_batches:
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                out = model(
                    b["input_ids"].to(device),
                    b["attention_mask"].to(device),
                    b["byte_ids"].to(device),
                    b["byte_mask"].to(device),
                    b["script_feats"].to(device),
                    char_ids=b["char_ids"].to(device),
                    char_mask=b["char_mask"].to(device),
                )
                cy = b["cat_y"].to(device)
                py = b["prio_y"].to(device)
                ry = b["risk_y"].to(device)
                cat_fp = out["cat_logits"].float()
                prio_fp = out["prio_logits"].float()
                risk_fp = out["risk_logit"].float()
                loss_c = F.cross_entropy(cat_fp, cy, weight=cat_weights, label_smoothing=0.03)
                loss_p = F.cross_entropy(prio_fp, py)
                loss_r = F.binary_cross_entropy_with_logits(risk_fp, ry)
                p_probs = F.softmax(prio_fp, dim=-1)
                ord_idx = torch.arange(4, device=device, dtype=torch.float32)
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
        eval_out[sp_name] = {"metrics": bundle}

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
    parser = argparse.ArgumentParser(description="Run V2 hing_roberta_cls controlled G2 improvement study")
    parser.add_argument("--out-dir", type=Path, default=Path("experiments/artifacts/research_v5/final_promotion_study_v2"))
    parser.add_argument("--allow-hf-download", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = _load_splits(PROJECT_ROOT)

    if args.dry_run:
        print(json.dumps({"dry_run": True, "arms": STUDY_ARMS_V2, "seeds": CANONICAL_SEEDS}, indent=2))
        return

    encoder_repo = ENCODER_REGISTRY["hing_roberta"]["repo"]
    gpu_env = inspect_gpu_environment()

    val_eval_splits = {"v5_natural_val": splits["nat_val"], "v5_multilingual_val": splits["ml_val"]}
    screening_results: List[Dict[str, Any]] = []
    for arm in STUDY_ARMS_V2:
        print(f"\n[V2 Phase 1 Screening] {arm['arm_id']} (seed=42)...", flush=True)
        tr_rows, val_rows, cal_rows = _build_v2_train_val_cal(splits, arm, seed=42)
        res = train_and_evaluate_v2(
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
        )
        nat_m = res["splits"]["v5_natural_val"]["metrics"]
        ml_m = res["splits"]["v5_multilingual_val"]["metrics"]
        bal_f1 = 0.5 * nat_m["category_macro_f1"] + 0.5 * ml_m["category_macro_f1"]
        # Weighted slightly toward ml_val since G2 is the target, while requiring nat_val >= ref - 0.015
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

    ref_nat = screening_results[0]["v5_natural_val_macro_f1"]
    eligible = [r for r in screening_results[1:] if r["v5_natural_val_macro_f1"] >= ref_nat - 0.015]
    if not eligible:
        eligible = screening_results
    winner_rec = max(eligible, key=lambda r: (r["v5_multilingual_val_macro_f1"], r["val_balanced_cat_f1"]))
    winning_arm = winner_rec["arm"]
    print(
        f"\n[V2 Validation Winner] {winning_arm['arm_id']} | ml_val={winner_rec['v5_multilingual_val_macro_f1']} "
        f"| nat_val={winner_rec['v5_natural_val_macro_f1']} | bal={winner_rec['val_balanced_cat_f1']}",
        flush=True,
    )

    test_splits = {
        k: splits[k]
        for k in ("v5_natural_test", "v5_unseen_org", "v5_future_time", "v5_multilingual_test", "v4_test", "v5_challenge", "hr70_challenge")
    }
    winner_runs: List[Dict[str, Any]] = []
    for sd in CANONICAL_SEEDS:
        print(f"\n[V2 Phase 2 5-Seed] {winning_arm['arm_id']} seed={sd}...", flush=True)
        tr_rows, val_rows, cal_rows = _build_v2_train_val_cal(splits, winning_arm, seed=sd)
        run_res = train_and_evaluate_v2(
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
        "study_id": "hing_roberta_cls_promotion_study_v2",
        "gpu_environment": gpu_env,
        "dataset_manifest_sha256": hashlib.sha256((PROJECT_ROOT / "data" / "v5" / "dataset_v5_manifest.json").read_bytes()).hexdigest(),
        "phase1_validation_screening": screening_results,
        "validation_winner": winner_rec,
        "phase2_five_seed_summary": summary,
        "phase2_five_seed_runs": winner_runs,
    }
    (out_dir / "study_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\nSAVED V2 study_results.json! Multilingual 5-seed Macro-F1:", summary["v5_multilingual_test_macro_f1"], flush=True)


if __name__ == "__main__":
    main()
