#!/usr/bin/env python3
"""V4 Cross-Backbone, Train-Only NLLB-200 MT Expansion, LLRD & Ensemble Kaggle T4 Study.

Scientific design (strictly zero test peeking, frozen V5 splits untouched):
  - Phase A: Train-only EN->HI Devanagari translation of data/v5/natural/train.jsonl (1,624 rows)
    via pinned facebook/nllb-200-distilled-600M (CC-BY-NC-4.0, research-only arm isolation).
    Every MT row is tagged as non-real synthetic MT and checked for exact/normalized/char-3gram
    (>=0.85) overlap against ALL held-out val/cal/test/unseen_org/future_time splits.
  - Phase B (Validation-Only Screening, seed=42):
    Tests 4 untested/updated clean backbones (hing_roberta, muril, indicbert_v2, xlmr) with
    full FT + LLRD (0.95) + cosine warmup + bs=8 + encoder_only (G6<=150ms), PLUS 3
    MT-augmented arms (hing_roberta, muril, indicbert_v2). Selection uses strictly
    0.5 * nat_val_macro_f1 + 0.5 * ml_val_macro_f1 (zero test peeking!).
  - Phase C (Locked 5-Seed Confirmation [7, 42, 99, 1337, 2026]):
    Runs 5 seeds on: (1) top clean backbone, (2) top MT backbone (if distinct or stronger),
    and (3) top remaining distinct backbone for a diverse calibrated 3-backbone probability
    ensemble (weights tuned strictly on val, separate EN/ML temperature scaling on nat_cal/ml_cal).
    Saves compact FP16 state dicts for the final best checkpoint per winner + all logits NPZ.
"""

from __future__ import annotations

import argparse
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
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from transformers import AutoConfig, AutoModel, AutoModelForSeq2SeqLM, AutoTokenizer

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
    fit_temperature_scaler,
    inspect_gpu_environment,
    load_jsonl,
    make_python_rng,
    make_torch_generator,
)
from nexus.statistical_validation import evaluate_full_prediction_bundle  # noqa: E402
from src.inference.policy import HumanEscalationPolicy  # noqa: E402
from src.inference.rules import detect_language  # noqa: E402
from src.models.loader import resolve_hf_revision  # noqa: E402
from src.utils.constants import CATEGORIES, PRIORITIES  # noqa: E402

CANONICAL_SEEDS = [7, 42, 99, 1337, 2026]
NLLB_REPO = "facebook/nllb-200-distilled-600M"
NLLB_REV = resolve_hf_revision(NLLB_REPO) or "f8d333a098d19b4fd9a8b18f94170487ad3f821d"

STUDY_ARMS_V4: List[Dict[str, Any]] = [
    {
        "arm_id": "v4_arm0_hing_roberta_clean",
        "backbone": "hing_roberta",
        "use_mt": False,
        "ml_orig_x": 5,
        "safety_nat_upsample": 1,
        "cw_power": 0.0,
        "label_smoothing": 0.0,
        "batch_size": 16,
        "epochs": 8,
        "max_len": 160,
        "enc_lr": 4e-5,
        "llrd": 1.0,
        "risk_loss_weight": 0.20,
        "hypothesis": "Clean V1-winner parity control: HingRoBERTa full FT + bs=16 + lr=4e-5 + 5x ml_train.",
    },
    {
        "arm_id": "v4_arm1_muril_clean",
        "backbone": "muril",
        "use_mt": False,
        "ml_orig_x": 5,
        "safety_nat_upsample": 1,
        "cw_power": 0.0,
        "label_smoothing": 0.0,
        "batch_size": 16,
        "epochs": 8,
        "max_len": 160,
        "enc_lr": 4e-5,
        "llrd": 1.0,
        "risk_loss_weight": 0.20,
        "hypothesis": "Untested full FT on MuRIL (best Indic fertility 1.116, fastest CPU P95 110.7ms).",
    },
    {
        "arm_id": "v4_arm2_indicbertv2_clean",
        "backbone": "indicbert_v2",
        "use_mt": False,
        "ml_orig_x": 5,
        "safety_nat_upsample": 1,
        "cw_power": 0.0,
        "label_smoothing": 0.0,
        "batch_size": 16,
        "epochs": 8,
        "max_len": 160,
        "enc_lr": 4e-5,
        "llrd": 1.0,
        "risk_loss_weight": 0.20,
        "hypothesis": "Untested full FT on IndicBERTv2-MLM-only (#1 single-seed LoRA ml_test=0.7386, fertility 1.084).",
    },
    {
        "arm_id": "v4_arm3_xlmr_clean",
        "backbone": "xlmr",
        "use_mt": False,
        "ml_orig_x": 5,
        "safety_nat_upsample": 1,
        "cw_power": 0.0,
        "label_smoothing": 0.0,
        "batch_size": 16,
        "epochs": 8,
        "max_len": 160,
        "enc_lr": 3e-5,
        "llrd": 1.0,
        "risk_loss_weight": 0.20,
        "hypothesis": "Untested full FT on XLM-RoBERTa-base (strong unseen_org=0.8308, future_time=0.4388).",
    },
    {
        "arm_id": "v4_arm4_hing_roberta_mt",
        "backbone": "hing_roberta",
        "use_mt": True,
        "ml_orig_x": 5,
        "safety_nat_upsample": 1,
        "cw_power": 0.20,
        "label_smoothing": 0.0,
        "batch_size": 16,
        "epochs": 8,
        "max_len": 160,
        "enc_lr": 3.5e-5,
        "llrd": 0.95,
        "risk_loss_weight": 0.25,
        "hypothesis": "RESEARCH-ONLY: HingRoBERTa + 1,621 leak-filtered NLLB-200 EN->HI nat_train rows.",
    },
    {
        "arm_id": "v4_arm5_muril_mt",
        "backbone": "muril",
        "use_mt": True,
        "ml_orig_x": 5,
        "safety_nat_upsample": 1,
        "cw_power": 0.20,
        "label_smoothing": 0.0,
        "batch_size": 16,
        "epochs": 8,
        "max_len": 160,
        "enc_lr": 4e-5,
        "llrd": 0.95,
        "risk_loss_weight": 0.25,
        "hypothesis": "RESEARCH-ONLY: MuRIL + 1,621 leak-filtered NLLB-200 EN->HI nat_train rows.",
    },
    {
        "arm_id": "v4_arm6_indicbertv2_mt",
        "backbone": "indicbert_v2",
        "use_mt": True,
        "ml_orig_x": 5,
        "safety_nat_upsample": 1,
        "cw_power": 0.20,
        "label_smoothing": 0.0,
        "batch_size": 16,
        "epochs": 8,
        "max_len": 160,
        "enc_lr": 4e-5,
        "llrd": 0.95,
        "risk_loss_weight": 0.25,
        "hypothesis": "RESEARCH-ONLY: IndicBERTv2 + 1,621 leak-filtered NLLB-200 EN->HI nat_train rows.",
    },
]


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\u0900-\u097f]+", " ", str(s or "").lower())).strip()


def _devanagari_ratio(s: str) -> float:
    chars = [c for c in s if not c.isspace() and not c.isdigit()]
    if not chars:
        return 0.0
    return sum(1 for c in chars if "\u0900" <= c <= "\u097f") / len(chars)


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


def generate_nllb_train_only_hi(
    splits: Dict[str, List[Dict[str, Any]]],
    out_path: Path,
    *,
    batch_size: int = 32,
    max_input_len: int = 192,
    max_new_tokens: int = 160,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Translate strictly nat_train EN -> HI (Devanagari) with zero held-out leak checks."""
    if out_path.exists():
        rows = load_jsonl(out_path)
        sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
        return rows, {"cached": True, "kept_rows": len(rows), "sha256": sha}

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = device.type == "cuda"
    print(f"[Phase A] Loading {NLLB_REPO}@{NLLB_REV[:10]} for train-only EN->HI MT...", flush=True)
    tok = AutoTokenizer.from_pretrained(NLLB_REPO, revision=NLLB_REV, src_lang="eng_Latn", trust_remote_code=False)
    mt_model = AutoModelForSeq2SeqLM.from_pretrained(
        NLLB_REPO,
        revision=NLLB_REV,
        torch_dtype=torch.float16 if use_fp16 else torch.float32,
        trust_remote_code=False,
    ).to(device)
    mt_model.eval()
    hin_id = tok.convert_tokens_to_ids("hin_Deva")

    src_rows = splits["nat_train"]
    texts = [str(r["text"]).strip() for r in src_rows]
    translations: List[str] = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_input_len).to(device)
            gen = mt_model.generate(
                **enc,
                forced_bos_token_id=hin_id,
                max_new_tokens=max_new_tokens,
                num_beams=1,
                do_sample=False,
            )
            decoded = tok.batch_decode(gen, skip_special_tokens=True)
            translations.extend([d.strip() for d in decoded])
            if (i // batch_size) % 10 == 0:
                print(f"  MT translated {min(i + batch_size, len(texts))}/{len(texts)}", flush=True)

    del mt_model, tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Leak filter against ALL held-out splits (val, cal, test, unseen_org, future_time, ml_val/cal/test)
    held_texts: List[str] = []
    for sp_name in ("nat_val", "nat_cal", "v5_natural_test", "v5_unseen_org", "v5_future_time", "ml_val", "ml_cal", "v5_multilingual_test"):
        held_texts.extend(_norm_text(r["text"]) for r in splits[sp_name])
    held_set = set(held_texts)
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1)
    held_mat = vec.fit_transform(held_texts)

    kept: List[Dict[str, Any]] = []
    seen_norm = set(_norm_text(r["text"]) for r in splits["ml_train"])
    dropped_low_dev = 0
    dropped_dup = 0
    dropped_leak = 0

    cand_norms = [_norm_text(t) for t in translations]
    cand_mat = vec.transform(cand_norms)
    max_sims = np.asarray((cand_mat @ held_mat.T).max(axis=1).toarray()).reshape(-1)

    for src_r, hi_text, hi_norm, sim in zip(src_rows, translations, cand_norms, max_sims):
        if not hi_text or _devanagari_ratio(hi_text) < 0.30:
            dropped_low_dev += 1
            continue
        if hi_norm in seen_norm:
            dropped_dup += 1
            continue
        if hi_norm in held_set or float(sim) >= 0.85:
            dropped_leak += 1
            continue
        seen_norm.add(hi_norm)
        kept.append(
            {
                "id": f"mt_nllb200_hi_{src_r.get('id', len(kept))}",
                "text": hi_text,
                "category": src_r["category"],
                "priority": src_r["priority"],
                "language": "hindi",
                "script": "devanagari",
                "requires_human": bool(src_r.get("requires_human", False)),
                "source": "nllb200_mt_train_only_from_nat_train",
                "usage_class": "RESEARCH_ONLY_MT_AUGMENTED_CC_BY_NC_4_0",
                "is_real_public": False,
                "is_synthetic_or_curated": True,
                "natural_distribution": False,
                "parent_train_id": src_r.get("id"),
            }
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    stats = {
        "cached": False,
        "mt_model": NLLB_REPO,
        "mt_revision": NLLB_REV,
        "source_split": "data/v5/natural/train.jsonl",
        "source_rows": len(src_rows),
        "kept_rows": len(kept),
        "dropped_low_devanagari": dropped_low_dev,
        "dropped_dup_against_ml_train_or_self": dropped_dup,
        "dropped_near_dup_leak_ge_085": dropped_leak,
        "seconds": round(time.perf_counter() - t0, 2),
        "sha256": sha,
        "license_note": "CC-BY-NC-4.0 (NLLB-200); research-only, excluded from commercial subset.",
    }
    print(f"[Phase A] MT complete: {json.dumps(stats)}", flush=True)
    return kept, stats


def _build_llrd_param_groups(model: torch.nn.Module, enc_lr: float, head_lr: float, llrd: float, weight_decay: float):
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias", "layer_norm.weight", "layer_norm.bias")
    groups: Dict[Tuple[float, float], List[torch.nn.Parameter]] = {}

    def _add(p: torch.nn.Parameter, lr: float, wd: float) -> None:
        groups.setdefault((round(lr, 10), wd), []).append(p)

    num_layers = 12
    for n, _ in model.named_parameters():
        m = re.search(r"encoder\.layer\.(\d+)\.", n)
        if m:
            num_layers = max(num_layers, int(m.group(1)) + 1)

    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        wd = 0.0 if any(nd in n for nd in no_decay) else weight_decay
        if not n.startswith("encoder."):
            _add(p, head_lr, wd)
        elif "embeddings" in n:
            _add(p, enc_lr * (llrd ** num_layers), wd)
        else:
            m = re.search(r"encoder\.layer\.(\d+)\.", n)
            if m:
                layer_idx = int(m.group(1))
                _add(p, enc_lr * (llrd ** (num_layers - 1 - layer_idx)), wd)
            else:
                _add(p, enc_lr, wd)

    return [{"params": ps, "lr": lr, "weight_decay": wd} for (lr, wd), ps in groups.items()]


def _build_train_rows(splits: Dict[str, List[Dict[str, Any]]], arm: Dict[str, Any], mt_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows = [dict(r) for r in splits["nat_train"]]
    safety_up = int(arm.get("safety_nat_upsample", 1))
    if safety_up > 1:
        for r in splits["nat_train"]:
            if bool(r.get("requires_human")) or r.get("priority") in ("high", "critical"):
                for _ in range(safety_up - 1):
                    rows.append(dict(r))
    for _ in range(int(arm["ml_orig_x"])):
        for r in splits["ml_train"]:
            rows.append(dict(r))
    if arm.get("use_mt"):
        rows.extend(dict(r) for r in mt_rows)
    return rows


def _eval_split_from_logits(
    records: List[Dict[str, Any]],
    c_lg: np.ndarray,
    p_lg: np.ndarray,
    r_lg: np.ndarray,
    temp_cat: float,
    temp_prio: float,
    *,
    enforce_devanagari_fallback: bool = False,
    n_boot: int = 200,
) -> Dict[str, Any]:
    c_scaled = c_lg / max(0.1, min(10.0, float(temp_cat)))
    p_scaled = p_lg / max(0.1, min(10.0, float(temp_prio)))
    c_prob = torch.softmax(torch.tensor(c_scaled, dtype=torch.float64), dim=-1).numpy()
    p_prob = torch.softmax(torch.tensor(p_scaled, dtype=torch.float64), dim=-1).numpy()
    r_prob = 1.0 / (1.0 + np.exp(-np.clip(r_lg.astype(np.float64), -30, 30)))

    pc: List[str] = []
    pp: List[str] = []
    pl: List[str] = []
    confs: List[float] = []
    escs_rc: List[bool] = []
    risk_probs: List[float] = []
    for i, rec in enumerate(records):
        ci = int(np.argmax(c_prob[i]))
        pi = int(np.argmax(p_prob[i]))
        cat = CATEGORIES[ci]
        prio = PRIORITIES[pi]
        conf = float(c_prob[i, ci])
        lang = detect_language(str(rec["text"]))
        rp = float(r_prob[i])
        req_h, _, _, final_cat, final_prio = HumanEscalationPolicy.evaluate_escalation(
            text=str(rec["text"]),
            category=cat,
            priority=prio,
            language=lang,
            raw_confidence=conf,
            inference_mode="neural",
            model_requires_human=(rp >= 0.5),
            enforce_devanagari_fallback=enforce_devanagari_fallback,
        )
        pc.append(final_cat)
        pp.append(final_prio)
        pl.append(lang)
        confs.append(round(conf, 4))
        escs_rc.append(bool(req_h))
        risk_probs.append(rp)

    jflags = [True] * len(records)
    bundle = evaluate_full_prediction_bundle(
        records,
        pc,
        pp,
        confs,
        escs_rc,
        n_boot=n_boot,
        seed=42,
        pred_langs=pl,
        json_valid_flags=jflags,
    )
    risk_y = np.asarray([1 if r.get("requires_human") else 0 for r in records], dtype=np.int64)
    bundle["risk_head_metrics"] = _compute_binary_risk_metrics(risk_y, np.asarray(risk_probs))
    bundle["risk_coupled_escalation"] = bundle["escalation"]
    bundle["risk_coupled_high_risk_recall"] = bundle["high_risk_recall"]
    # Also compute real_public_only vs curated_stress sub-slices for multilingual transparency
    sub_slices: Dict[str, Any] = {}
    for label_key, pred_fn in (
        ("real_public_only", lambda r: bool(r.get("natural_distribution", False))),
        ("curated_stress", lambda r: not bool(r.get("natural_distribution", False))),
    ):
        idxs = [i for i, r in enumerate(records) if pred_fn(r)]
        if 0 < len(idxs) < len(records):
            yt_s = [records[i]["category"] for i in idxs]
            yp_s = [pc[i] for i in idxs]
            sub_slices[label_key] = {
                "n": len(idxs),
                "category_macro_f1": round(float(f1_score(yt_s, yp_s, labels=sorted(set(yt_s)), average="macro", zero_division=0)), 4),
            }
    if sub_slices:
        bundle["provenance_slices"] = sub_slices
    return {"metrics": bundle}


def train_and_eval_arm(
    *,
    arm: Dict[str, Any],
    train_rows: List[Dict[str, Any]],
    splits: Dict[str, List[Dict[str, Any]]],
    eval_split_names: Sequence[str],
    seed: int,
    allow_hf_download: bool,
    logits_dir: Path,
    checkpoint_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    run_key = f"{arm['arm_id']}_s{seed}"
    logit_file = logits_dir / f"{run_key}.npz"
    meta_file = logits_dir / f"{run_key}.json"
    if meta_file.exists() and logit_file.exists():
        print(f"  [RESUME] Reusing completed {run_key}", flush=True)
        return json.loads(meta_file.read_text(encoding="utf-8"))

    set_deterministic_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", init_scale=8192.0, enabled=(use_amp and amp_dtype == torch.float16))

    repo = ENCODER_REGISTRY[arm["backbone"]]["repo"]
    src, local_only, rev = _resolve_hf_source(repo, allow_download=allow_hf_download)
    assert src is not None, f"Model {repo} unavailable locally"
    tok = _load_validated_tokenizer(AutoTokenizer, src, local_files_only=local_only, revision=rev)
    cfg = _from_pretrained_safe(AutoConfig, src, local_files_only=local_only, revision=rev)
    encoder = _from_pretrained_safe(AutoModel, src, local_files_only=local_only, revision=rev)
    encoder.float()

    model = ScriptAwareDualStreamClassifier(
        encoder=encoder,
        hidden_size=int(getattr(cfg, "hidden_size", 768)),
        num_categories=len(CATEGORIES),
        num_priorities=len(PRIORITIES),
        fusion_type="concat",
        ablation_mode="encoder_only",
        proj_dim=256,
        dropout=0.2,
    )
    model.to(device)

    max_len = int(arm["max_len"])
    epochs = int(arm["epochs"])
    batch_size = int(arm["batch_size"])
    cw_power = float(arm["cw_power"])
    label_smooth = float(arm.get("label_smoothing", 0.03))
    risk_lw = float(arm["risk_loss_weight"])

    ds_tr = MultilingualTicketDataset(train_rows, tok, max_len=max_len)
    ds_nat_val = MultilingualTicketDataset(splits["nat_val"], tok, max_len=max_len)
    ds_ml_val = MultilingualTicketDataset(splits["ml_val"], tok, max_len=max_len)
    ds_nat_cal = MultilingualTicketDataset(splits["nat_cal"], tok, max_len=max_len)
    ds_ml_cal = MultilingualTicketDataset(splits["ml_cal"], tok, max_len=max_len)

    cat_counts = Counter(r["category"] for r in train_rows)
    if cw_power > 0:
        cat_w = torch.tensor([1.0 / (max(1, cat_counts.get(c, 1)) ** cw_power) for c in CATEGORIES], device=device)
        cat_w = cat_w / cat_w.mean()
    else:
        cat_w = torch.ones(len(CATEGORIES), device=device)

    param_groups = _build_llrd_param_groups(model, float(arm["enc_lr"]), 5e-4, float(arm.get("llrd", 0.95)), 0.01)
    opt = torch.optim.AdamW(param_groups)
    total_steps = max(1, math.ceil(len(ds_tr) / batch_size) * epochs)
    warmup_steps = max(1, int(0.10 * total_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)

    def _infer(mdl: torch.nn.Module, ds: MultilingualTicketDataset):
        mdl.eval()
        n = len(ds)
        c_lg = np.zeros((n, len(CATEGORIES)), dtype=np.float32)
        p_lg = np.zeros((n, len(PRIORITIES)), dtype=np.float32)
        r_lg = np.zeros(n, dtype=np.float32)
        c_y = np.zeros(n, dtype=np.int64)
        p_y = np.zeros(n, dtype=np.int64)
        batches = _build_bucketed_batches(ds, batch_size=128, shuffle=False)
        with torch.no_grad():
            for b in batches:
                idxs = b["idx"].numpy()
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    out = mdl(
                        b["input_ids"].to(device),
                        b["attention_mask"].to(device),
                        b["byte_ids"].to(device),
                        b["byte_mask"].to(device),
                        b["script_feats"].to(device),
                        char_ids=b["char_ids"].to(device),
                        char_mask=b["char_mask"].to(device),
                    )
                c_lg[idxs] = out["cat_logits"].float().cpu().numpy()
                p_lg[idxs] = out["prio_logits"].float().cpu().numpy()
                r_lg[idxs] = out["risk_logit"].float().cpu().numpy()
                c_y[idxs] = b["cat_y"].numpy()
                p_y[idxs] = b["prio_y"].numpy()
        return c_lg, p_lg, r_lg, c_y, p_y

    best_score = -1.0
    best_ep = 0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    rng = make_python_rng(seed)
    gen = make_torch_generator(seed)
    t0 = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    for ep in range(1, epochs + 1):
        model.train()
        tr_batches = _build_bucketed_batches(ds_tr, batch_size=batch_size, shuffle=True, rng=rng, torch_generator=gen)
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
                loss_c = F.cross_entropy(out["cat_logits"].float(), b["cat_y"].to(device), weight=cat_w, label_smoothing=label_smooth)
                loss_p = F.cross_entropy(out["prio_logits"].float(), b["prio_y"].to(device))
                loss_r = F.binary_cross_entropy_with_logits(out["risk_logit"].float(), b["risk_y"].to(device))
                loss = loss_c + 0.35 * loss_p + risk_lw * loss_r
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
            ep_loss += float(loss.item())

        # Strictly balanced val-only checkpoint selection (zero test peeking!)
        nc_lg, np_lg, _, nc_y, np_y = _infer(model, ds_nat_val)
        mc_lg, mp_lg, _, mc_y, mp_y = _infer(model, ds_ml_val)
        nat_f1 = float(f1_score(nc_y, np.argmax(nc_lg, axis=1), average="macro", zero_division=0))
        ml_f1 = float(f1_score(mc_y, np.argmax(mc_lg, axis=1), average="macro", zero_division=0))
        bal_f1 = 0.5 * nat_f1 + 0.5 * ml_f1
        if bal_f1 > best_score:
            best_score = bal_f1
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"    [{run_key}] ep={ep}/{epochs} loss={ep_loss/max(1,len(tr_batches)):.4f} nat_val={nat_f1:.4f} ml_val={ml_f1:.4f} bal={bal_f1:.4f}", flush=True)

    train_secs = round(time.perf_counter() - t0, 2)
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0
    assert best_state is not None
    print(f"    [{run_key}] post-train best_ep={best_ep} loading state_dict...", flush=True)
    model.load_state_dict(best_state)
    # Free optimizer memory immediately before eval/save
    del opt, sched
    gc.collect()

    # Fit separate EN & ML temperature scalers strictly on cal splits
    nat_cal_out = _infer(model, ds_nat_cal)
    ml_cal_out = _infer(model, ds_ml_cal)
    print(f"    [{run_key}] fitting EN/ML temperature scalers...", flush=True)
    t_nat_cat = float(fit_temperature_scaler(nat_cal_out[0], nat_cal_out[3]))
    t_nat_prio = float(fit_temperature_scaler(nat_cal_out[1], nat_cal_out[4]))
    t_ml_cat = float(fit_temperature_scaler(ml_cal_out[0], ml_cal_out[3]))
    t_ml_prio = float(fit_temperature_scaler(ml_cal_out[1], ml_cal_out[4]))

    saved_arrays: Dict[str, np.ndarray] = {}
    eval_out: Dict[str, Any] = {}
    n_boot_eff = 200 if eval_split_names else 0
    for sp_name in ["nat_val", "ml_val", "nat_cal", "ml_cal", *eval_split_names]:
        if f"{sp_name}_cat" in saved_arrays:
            continue
        ds_sp = MultilingualTicketDataset(splits[sp_name], tok, max_len=max_len)
        c_lg, p_lg, r_lg, _, _ = _infer(model, ds_sp)
        saved_arrays[f"{sp_name}_cat"] = c_lg
        saved_arrays[f"{sp_name}_prio"] = p_lg
        saved_arrays[f"{sp_name}_risk"] = r_lg
        is_ml = sp_name.startswith("ml_") or sp_name == "v5_multilingual_test"
        eval_out[sp_name] = _eval_split_from_logits(
            splits[sp_name],
            c_lg,
            p_lg,
            r_lg,
            t_ml_cat if is_ml else t_nat_cat,
            t_ml_prio if is_ml else t_nat_prio,
            enforce_devanagari_fallback=False,
            n_boot=n_boot_eff,
        )
    print(f"    [{run_key}] saving logits NPZ...", flush=True)

    logits_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(logit_file, **saved_arrays)

    ckpt_sha = None
    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        ckpt_p = checkpoint_dir / f"{run_key}.pt"
        fp16_state = {k: (v.half() if v.is_floating_point() else v) for k, v in best_state.items()}
        torch.save(
            {
                "backbone": arm["backbone"],
                "repo": repo,
                "revision": rev,
                "seed": seed,
                "max_len": max_len,
                "temperature_nat_cat": t_nat_cat,
                "temperature_nat_prio": t_nat_prio,
                "temperature_ml_cat": t_ml_cat,
                "temperature_ml_prio": t_ml_prio,
                "state_dict_fp16": fp16_state,
            },
            ckpt_p,
        )
        ckpt_sha = hashlib.sha256(ckpt_p.read_bytes()).hexdigest()

    rec = {
        "status": "COMPLETED",
        "run_key": run_key,
        "arm_id": arm["arm_id"],
        "backbone": arm["backbone"],
        "repo": repo,
        "revision": rev,
        "use_mt": bool(arm["use_mt"]),
        "seed": seed,
        "best_epoch": best_ep,
        "best_val_balanced_f1": round(best_score, 4),
        "train_seconds": train_secs,
        "peak_vram_mb": peak_vram,
        "temperature_nat_cat": round(t_nat_cat, 4),
        "temperature_nat_prio": round(t_nat_prio, 4),
        "temperature_ml_cat": round(t_ml_cat, 4),
        "temperature_ml_prio": round(t_ml_prio, 4),
        "logits_sha256": hashlib.sha256(logit_file.read_bytes()).hexdigest(),
        "checkpoint_sha256": ckpt_sha,
        "metrics_summary": {
            sp: {
                "category_macro_f1": ev["metrics"]["category_macro_f1"],
                "priority_macro_f1": ev["metrics"]["priority_macro_f1"],
                "ece": ev["metrics"]["calibration"]["ece"],
                "brier": ev["metrics"]["calibration"].get("brier") or ev["metrics"]["calibration"].get("brier_score"),
                "aurc": ev["metrics"]["calibration"]["aurc"],
                "hr_fn": ev["metrics"]["risk_coupled_escalation"]["false_negatives"],
                "hr_fp": ev["metrics"]["risk_coupled_escalation"]["false_positives"],
                "provenance_slices": ev["metrics"].get("provenance_slices"),
            }
            for sp, ev in eval_out.items()
        },
        "full_splits": eval_out if eval_split_names else {},
    }
    meta_file.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    del model, encoder, best_state, ds_tr, ds_nat_val, ds_ml_val, ds_nat_cal, ds_ml_cal
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rec


def _evaluate_ensemble(
    label: str,
    arm_runs_map: Dict[str, List[Dict[str, Any]]],
    splits: Dict[str, List[Dict[str, Any]]],
    logits_dir: Path,
    eval_split_names: Sequence[str],
) -> Dict[str, Any]:
    """Tune ensemble weights strictly on nat_val+ml_val (zero test peeking), eval per seed & mean."""
    arm_ids = list(arm_runs_map.keys())
    if len(arm_ids) < 2:
        return {}

    def _load_prob_pair(run_key: str, sp_name: str, t_c: float, t_p: float):
        d = np.load(logits_dir / f"{run_key}.npz")
        c = torch.softmax(torch.tensor(d[f"{sp_name}_cat"] / max(0.1, min(10.0, t_c)), dtype=torch.float64), dim=-1).numpy()
        p = torch.softmax(torch.tensor(d[f"{sp_name}_prio"] / max(0.1, min(10.0, t_p)), dtype=torch.float64), dim=-1).numpy()
        r = d[f"{sp_name}_risk"].astype(np.float64)
        return c, p, r

    # Weight grid strictly on seed=42 validation splits (0.5*nat_val + 0.5*ml_val)
    nat_val_y = np.asarray([CATEGORIES.index(r["category"]) for r in splits["nat_val"]])
    ml_val_y = np.asarray([CATEGORIES.index(r["category"]) for r in splits["ml_val"]])
    val_preds = []
    for aid in arm_ids:
        r42 = next(x for x in arm_runs_map[aid] if x["seed"] == 42)
        nv = _load_prob_pair(r42["run_key"], "nat_val", r42["temperature_nat_cat"], r42["temperature_nat_prio"])[0]
        mv = _load_prob_pair(r42["run_key"], "ml_val", r42["temperature_ml_cat"], r42["temperature_ml_prio"])[0]
        val_preds.append((nv, mv))

    best_w = [1.0 / len(arm_ids)] * len(arm_ids)
    best_val = -1.0
    if len(arm_ids) == 2:
        for w0 in np.linspace(0.1, 0.9, 17):
            ws = [float(w0), float(1.0 - w0)]
            nv = ws[0] * val_preds[0][0] + ws[1] * val_preds[1][0]
            mv = ws[0] * val_preds[0][1] + ws[1] * val_preds[1][1]
            sc = 0.5 * f1_score(nat_val_y, np.argmax(nv, axis=1), average="macro", zero_division=0) + 0.5 * f1_score(ml_val_y, np.argmax(mv, axis=1), average="macro", zero_division=0)
            if sc > best_val:
                best_val, best_w = float(sc), ws
    else:
        for w0 in np.linspace(0.1, 0.8, 8):
            for w1 in np.linspace(0.1, 0.8, 8):
                w2 = 1.0 - w0 - w1
                if w2 < 0.05:
                    continue
                ws = [float(w0), float(w1), float(w2)]
                nv = sum(w * vp[0] for w, vp in zip(ws, val_preds))
                mv = sum(w * vp[1] for w, vp in zip(ws, val_preds))
                sc = 0.5 * f1_score(nat_val_y, np.argmax(nv, axis=1), average="macro", zero_division=0) + 0.5 * f1_score(ml_val_y, np.argmax(mv, axis=1), average="macro", zero_division=0)
                if sc > best_val:
                    best_val, best_w = float(sc), ws

    per_seed: List[Dict[str, Any]] = []
    for sd in CANONICAL_SEEDS:
        sp_out: Dict[str, Any] = {}
        for sp_name in eval_split_names:
            is_ml = sp_name == "v5_multilingual_test"
            cs, ps, rs = [], [], []
            for aid in arm_ids:
                rr = next(x for x in arm_runs_map[aid] if x["seed"] == sd)
                tc = rr["temperature_ml_cat"] if is_ml else rr["temperature_nat_cat"]
                tp = rr["temperature_ml_prio"] if is_ml else rr["temperature_nat_prio"]
                c, p, r = _load_prob_pair(rr["run_key"], sp_name, tc, tp)
                cs.append(c)
                ps.append(p)
                rs.append(r)
            c_ens = sum(w * c for w, c in zip(best_w, cs))
            p_ens = sum(w * p for w, p in zip(best_w, ps))
            r_ens = sum(w * r for w, r in zip(best_w, rs))
            # Pass log-probs with T=1.0 into helper so softmax returns calibrated ensemble probs
            sp_out[sp_name] = _eval_split_from_logits(
                splits[sp_name],
                np.log(np.clip(c_ens, 1e-12, 1.0)),
                np.log(np.clip(p_ens, 1e-12, 1.0)),
                r_ens,
                1.0,
                1.0,
                enforce_devanagari_fallback=False,
            )
        per_seed.append({"seed": sd, "metrics": {k: {"category_macro_f1": v["metrics"]["category_macro_f1"], "ece": v["metrics"]["calibration"]["ece"], "hr_fn": v["metrics"]["risk_coupled_escalation"]["false_negatives"]} for k, v in sp_out.items()}})

    agg: Dict[str, Any] = {}
    for sp_name in eval_split_names:
        vals = np.asarray([s["metrics"][sp_name]["category_macro_f1"] for s in per_seed], dtype=float)
        eces = np.asarray([s["metrics"][sp_name]["ece"] for s in per_seed], dtype=float)
        fns = [int(s["metrics"][sp_name]["hr_fn"]) for s in per_seed]
        agg[sp_name] = {
            "mean": round(float(vals.mean()), 4),
            "std": round(float(vals.std(ddof=1)), 4),
            "per_seed": [round(float(v), 4) for v in vals],
            "ece_mean": round(float(eces.mean()), 4),
            "hr_fns": fns,
        }
    return {"label": label, "arms": arm_ids, "weights_val_tuned": [round(w, 4) for w in best_w], "val_balanced_f1_s42": round(best_val, 4), "summary": agg, "per_seed": per_seed}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run V4 Cross-Backbone + NLLB-200 MT + Ensemble study")
    parser.add_argument("--out-dir", type=Path, default=Path("experiments/artifacts/research_v5/final_promotion_study_v4"))
    parser.add_argument("--allow-hf-download", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    logits_dir = out_dir / "logits"
    ckpt_dir = out_dir / "checkpoints"
    splits = _load_splits(PROJECT_ROOT)

    if args.dry_run:
        print(json.dumps({"dry_run": True, "arms": STUDY_ARMS_V4, "seeds": CANONICAL_SEEDS, "nllb_rev": NLLB_REV}, indent=2))
        return

    gpu_env = inspect_gpu_environment()
    print("GPU env:", json.dumps(gpu_env), flush=True)

    # Phase A: Train-only NLLB-200 EN->HI Devanagari MT (prefer pre-verified cached file in repo bundle!)
    cached_mt_repo = PROJECT_ROOT / "experiments" / "artifacts" / "research_v5" / "final_promotion_study_v4" / "mt_train_only_hi.jsonl"
    mt_path = out_dir / "mt_train_only_hi.jsonl"
    if not mt_path.exists() and cached_mt_repo.exists():
        mt_path.write_bytes(cached_mt_repo.read_bytes())
    mt_rows, mt_stats = generate_nllb_train_only_hi(splits, mt_path)

    # Phase B: Strictly validation-only screening (seed=42, zero test peeking!)
    screening: List[Dict[str, Any]] = []
    for arm in STUDY_ARMS_V4:
        print(f"\n[V4 Phase B Screening] {arm['arm_id']} (seed=42)...", flush=True)
        tr_rows = _build_train_rows(splits, arm, mt_rows)
        rec = train_and_eval_arm(
            arm=arm,
            train_rows=tr_rows,
            splits=splits,
            eval_split_names=[],
            seed=42,
            allow_hf_download=args.allow_hf_download,
            logits_dir=logits_dir,
            checkpoint_dir=None,
        )
        nv = rec["metrics_summary"]["nat_val"]["category_macro_f1"]
        mv = rec["metrics_summary"]["ml_val"]["category_macro_f1"]
        bal = round(0.5 * nv + 0.5 * mv, 4)
        screening.append(
            {
                "arm_id": arm["arm_id"],
                "backbone": arm["backbone"],
                "use_mt": arm["use_mt"],
                "best_epoch": rec["best_epoch"],
                "train_seconds": rec["train_seconds"],
                "peak_vram_mb": rec["peak_vram_mb"],
                "nat_val_macro_f1": nv,
                "ml_val_macro_f1": mv,
                "val_balanced_f1": bal,
            }
        )
        print(f"  => {arm['arm_id']}: nat_val={nv:.4f} ml_val={mv:.4f} bal={bal:.4f}", flush=True)
        (out_dir / "study_results_v4.json").write_text(
            json.dumps(
                {
                    "schema_version": "1.0.0",
                    "study_id": "g2_breakthrough_study_v4",
                    "gpu_environment": gpu_env,
                    "mt_expansion_stats": mt_stats,
                    "phase_b_validation_screening": screening,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    # Select top 2 clean backbones + top 1 MT arm strictly from val_balanced_f1
    clean_scr = sorted([s for s in screening if not s["use_mt"]], key=lambda s: s["val_balanced_f1"], reverse=True)
    mt_scr = sorted([s for s in screening if s["use_mt"]], key=lambda s: s["val_balanced_f1"], reverse=True)

    selected_ids: List[str] = [clean_scr[0]["arm_id"]]
    if len(clean_scr) > 1 and clean_scr[1]["backbone"] != clean_scr[0]["backbone"]:
        selected_ids.append(clean_scr[1]["arm_id"])
    if mt_scr:
        selected_ids.append(mt_scr[0]["arm_id"])
    # Ensure at least 3 distinct arms if available for ensemble comparison
    for cand in clean_scr + mt_scr:
        if len(selected_ids) >= 3:
            break
        if cand["arm_id"] not in selected_ids:
            selected_ids.append(cand["arm_id"])

    print(f"\n[V4 Phase C Selected 5-Seed Arms (val-only)] {selected_ids}", flush=True)

    test_split_names = [
        "v5_natural_test",
        "v5_unseen_org",
        "v5_future_time",
        "v5_multilingual_test",
        "v4_test",
        "v5_challenge",
        "hr70_challenge",
    ]
    arm_by_id = {a["arm_id"]: a for a in STUDY_ARMS_V4}
    five_seed_runs: Dict[str, List[Dict[str, Any]]] = {}
    five_seed_summary: Dict[str, Any] = {}

    for aid in selected_ids:
        arm = arm_by_id[aid]
        tr_rows = _build_train_rows(splits, arm, mt_rows)
        runs: List[Dict[str, Any]] = []
        for sd in CANONICAL_SEEDS:
            print(f"\n[V4 Phase C 5-Seed] {aid} seed={sd}...", flush=True)
            # Re-run seed=42 with test_split_names if screening didn't store test logits
            run_key = f"{aid}_s{sd}"
            old_meta = logits_dir / f"{run_key}.json"
            if sd == 42 and old_meta.exists():
                old = json.loads(old_meta.read_text(encoding="utf-8"))
                if not old.get("full_splits"):
                    old_meta.unlink(missing_ok=True)
                    (logits_dir / f"{run_key}.npz").unlink(missing_ok=True)
            rec = train_and_eval_arm(
                arm=arm,
                train_rows=tr_rows,
                splits=splits,
                eval_split_names=test_split_names,
                seed=sd,
                allow_hf_download=args.allow_hf_download,
                logits_dir=logits_dir,
                checkpoint_dir=(ckpt_dir if sd == 42 else None),
            )
            runs.append(rec)
        five_seed_runs[aid] = runs

        agg: Dict[str, Any] = {}
        for sp in test_split_names:
            vals = np.asarray([r["metrics_summary"][sp]["category_macro_f1"] for r in runs], dtype=float)
            eces = np.asarray([r["metrics_summary"][sp]["ece"] for r in runs], dtype=float)
            fns = [int(r["metrics_summary"][sp]["hr_fn"]) for r in runs]
            agg[sp] = {
                "n": len(vals),
                "mean": round(float(vals.mean()), 4),
                "std": round(float(vals.std(ddof=1)), 4),
                "min": round(float(vals.min()), 4),
                "max": round(float(vals.max()), 4),
                "per_seed": [round(float(v), 4) for v in vals],
                "ece_mean": round(float(eces.mean()), 4),
                "hr_fns": fns,
            }
        five_seed_summary[aid] = {"backbone": arm["backbone"], "use_mt": arm["use_mt"], "splits": agg}
        print(f"  => 5-seed {aid} ml_test={agg['v5_multilingual_test']}", flush=True)

        # Persist incrementally after every completed arm!
        partial_path = out_dir / "study_results_v4.json"
        partial_path.write_text(
            json.dumps(
                {
                    "schema_version": "1.0.0",
                    "study_id": "g2_breakthrough_study_v4",
                    "gpu_environment": gpu_env,
                    "mt_expansion_stats": mt_stats,
                    "phase_b_validation_screening": screening,
                    "phase_c_selected_arms": selected_ids,
                    "phase_c_five_seed_summary": five_seed_summary,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    # Evaluate calibrated ensembles (clean-only & all-selected) strictly tuned on val!
    ensembles: Dict[str, Any] = {}
    clean_selected = [aid for aid in selected_ids if not arm_by_id[aid]["use_mt"]]
    if len(clean_selected) >= 2:
        ensembles["clean_ensemble"] = _evaluate_ensemble(
            "clean_multi_backbone_ensemble",
            {k: five_seed_runs[k] for k in clean_selected},
            splits,
            logits_dir,
            test_split_names,
        )
    if len(selected_ids) >= 2:
        ensembles["all_selected_ensemble"] = _evaluate_ensemble(
            "all_selected_multi_backbone_ensemble",
            {k: five_seed_runs[k] for k in selected_ids},
            splits,
            logits_dir,
            test_split_names,
        )

    final_payload = {
        "schema_version": "1.0.0",
        "study_id": "g2_breakthrough_study_v4",
        "dataset_manifest_sha256": hashlib.sha256((PROJECT_ROOT / "data" / "v5" / "dataset_v5_manifest.json").read_bytes()).hexdigest(),
        "gpu_environment": gpu_env,
        "mt_expansion_stats": mt_stats,
        "phase_b_validation_screening": screening,
        "phase_c_selected_arms": selected_ids,
        "phase_c_five_seed_summary": five_seed_summary,
        "phase_c_ensembles": ensembles,
        "phase_c_five_seed_runs_compact": {
            aid: [{k: v for k, v in r.items() if k != "full_splits"} for r in rs]
            for aid, rs in five_seed_runs.items()
        },
    }
    (out_dir / "study_results_v4.json").write_text(json.dumps(final_payload, indent=2), encoding="utf-8")
    print("\nSAVED V4 study_results_v4.json! Ensembles:", json.dumps({k: v.get("summary", {}).get("v5_multilingual_test") for k, v in ensembles.items()}), flush=True)


if __name__ == "__main__":
    main()
