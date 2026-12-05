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
from typing import Any, Dict, List, Optional, Sequence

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
from src.inference.policy import HumanEscalationPolicy
from src.inference.rules import detect_language, get_fallback_prediction
from src.models.multilingual_dual_stream import (
    ScriptAwareDualStreamClassifier,
    encode_unicode_chars_batch,
    encode_utf8_bytes_batch,
    extract_script_linguistic_features,
    fit_temperature_scaler,
)
from src.utils.constants import CATEGORIES, PRIORITIES
from src.utils.hashing import sha256_canonical_lf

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


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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

    cuda_avail = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if cuda_avail else "CPU"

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
        "transformers_version": transformers_ver,
        "sklearn_version": sklearn_ver,
        "cuda_available": cuda_avail,
        "device_name": device_name,
        "gpu_count": torch.cuda.device_count() if cuda_avail else 0,
        "cpu_count": os.cpu_count(),
    }


# ==============================================================================
# 1. Classical & Heuristic Baselines
# ==============================================================================
def run_classical_and_heuristic_eval(
    train_rows: Sequence[Dict[str, Any]],
    val_rows: Sequence[Dict[str, Any]],
    cal_rows: Sequence[Dict[str, Any]],
    eval_splits: Dict[str, List[Dict[str, Any]]],
    seed: int = 42,
) -> Dict[str, Any]:
    results: Dict[str, Any] = {}

    # 1. Heuristic V3.1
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
        "splits": heur_preds,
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
        if clf_kind == "lr":
            cat_clf = LogisticRegression(C=best_c, class_weight="balanced", max_iter=1500, random_state=seed)
            prio_clf = LogisticRegression(C=best_c, class_weight="balanced", max_iter=1500, random_state=seed)
        else:
            cat_clf = CalibratedClassifierCV(
                LinearSVC(C=best_c, class_weight="balanced", random_state=seed, max_iter=3000), cv=3
            )
            prio_clf = CalibratedClassifierCV(
                LinearSVC(C=best_c, class_weight="balanced", random_state=seed, max_iter=3000), cv=3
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
            escs = [
                bool(HumanEscalationPolicy.evaluate_escalation(
                    r["text"], c, pr, r.get("language", detect_language(r["text"])),
                    raw_confidence=cf, inference_mode="neural", enforce_devanagari_fallback=False,
                )[0])
                for r, c, pr, cf in zip(rows, pc, pp, confs)
            ]
            sp_out[sp_name] = {
                "metrics": evaluate_full_prediction_bundle(rows, pc, pp, confs, escs, seed=seed),
                "predictions": [{"id": r["id"], "pred_cat": c, "pred_prio": p, "conf": round(cf, 4), "esc": e}
                                for r, c, p, cf, e in zip(rows, pc, pp, confs, escs)],
            }
        # Measure single-request CPU latency on 100 val samples
        for sample_t in x_val[:100]:
            t0 = time.perf_counter()
            c_p = cat_pipe.predict([sample_t])[0]
            _ = cat_pipe.predict_proba([sample_t])
            p_p = prio_pipe.predict([sample_t])[0]
            _ = HumanEscalationPolicy.evaluate_escalation(sample_t, c_p, p_p, "english", raw_confidence=0.8, inference_mode="neural")
            lats.append((time.perf_counter() - t0) * 1000.0)

        results[name] = {
            "best_c": best_c,
            "val_macro_f1": round(best_f1, 4),
            "cpu_latency_p50_ms": round(float(np.percentile(lats, 50)), 3) if lats else 0.0,
            "cpu_latency_p95_ms": round(float(np.percentile(lats, 95)), 3) if lats else 0.0,
            "splits": sp_out,
        }
    return results


# ==============================================================================
# 2. PyTorch Dataset & Training Engine for Encoders & Dual-Stream Model
# ==============================================================================
def _get_lora_targets(repo_id: str, all_proj: bool = True) -> List[str]:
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
        target_modules=_get_lora_targets(repo_id, all_proj=all_proj),
    )
    peft_enc = get_peft_model(encoder, lcfg)
    for p in peft_enc.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    return peft_enc


class MultilingualTicketDataset(Dataset):
    def __init__(self, rows: Sequence[Dict[str, Any]], tokenizer, max_len: int = 128, max_bytes: int = 512, max_chars: int = 256):
        self.rows = list(rows)
        self.texts = [r["text"] for r in self.rows]
        self.max_len = max_len
        if tokenizer is not None:
            enc = tokenizer(
                self.texts,
                padding=False,
                truncation=True,
                max_length=max_len,
            )
            self.token_ids = [torch.tensor(ids, dtype=torch.long) for ids in enc["input_ids"]]
            self.token_lens = [len(ids) for ids in enc["input_ids"]]
            self.pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
        else:
            self.token_ids = [torch.zeros(8, dtype=torch.long) for _ in self.rows]
            self.token_lens = [8 for _ in self.rows]
            self.pad_id = 0
        self.byte_ids, self.byte_mask = encode_utf8_bytes_batch(self.texts, max_bytes=max_bytes)
        self.char_ids, self.char_mask = encode_unicode_chars_batch(self.texts, max_chars=max_chars)
        self.script_feats = torch.tensor(extract_script_linguistic_features(self.texts), dtype=torch.float32)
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
) -> List[Dict[str, torch.Tensor]]:
    n = len(ds)
    if n == 0:
        return []
    if sample_weights is not None:
        w = torch.tensor(sample_weights, dtype=torch.float64)
        sampled = torch.multinomial(w, num_samples=n, replacement=True).tolist()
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
                random.shuffle(blk)
                new_order.extend(blk)
            order = new_order
    chunks = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    if shuffle:
        random.shuffle(chunks)
    return [_collate_bucket(ds, ch) for ch in chunks]


def _run_dapt_mlm(repo_id: str, train_texts: Sequence[str], max_len: int = 128, epochs: int = 2, seed: int = 42):
    """Unsupervised Masked LM Domain-Adaptive Pretraining strictly on unlabelled train texts (LoRA-DAPT on 4GB GPU)."""
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForMaskedLM, AutoTokenizer, DataCollatorForLanguageModeling

    snap = resolve_cached_hf_snapshot(repo_id)
    if not snap:
        return None
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
    mlm_model = AutoModelForMaskedLM.from_pretrained(
        snap, local_files_only=True, dtype=(torch.bfloat16 if use_bf16 else None)
    )
    lcfg = LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=_get_lora_targets(repo_id, all_proj=True),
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
    dl = DataLoader(_TxtDS(), batch_size=8, shuffle=True, collate_fn=collator)
    opt = torch.optim.AdamW([p for p in mlm_model.parameters() if p.requires_grad], lr=3e-4, weight_decay=0.01)

    mlm_model.train()
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        for step_idx, batch in enumerate(dl, start=1):
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            lbls = batch["labels"].to(device)
            with torch.amp.autocast("cuda", dtype=(torch.bfloat16 if use_bf16 else torch.float16), enabled=(device.type == "cuda")):
                loss = mlm_model(input_ids=ids, attention_mask=mask, labels=lbls).loss.float() / 2.0
            loss.backward()
            if step_idx % 2 == 0 or step_idx == len(dl):
                torch.nn.utils.clip_grad_norm_(mlm_model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)

    merged_mlm = mlm_model.merge_and_unload()
    base_prefix = next((attr for attr in ("roberta", "bert", "distilbert", "albert") if hasattr(merged_mlm, attr)), None)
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
    measure_cpu_bench: bool = False,
) -> Dict[str, Any]:
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    tok = None
    encoder = None
    hidden_size = 256
    snap = resolve_cached_hf_snapshot(encoder_repo) if encoder_repo and ablation_mode != "char_script_only" else None
    is_lora_mode = adaptation_mode in ("lora_r16", "lora", "lora_r8", "class_balanced", "hard_neg", "dapt_lora", "dapt_full_ft")

    if encoder_repo and ablation_mode != "char_script_only":
        if not snap:
            return {"status": "SKIPPED_MISSING_MODEL_CACHE", "repo": encoder_repo}
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
        cfg = AutoConfig.from_pretrained(snap, local_files_only=True)
        hidden_size = int(getattr(cfg, "hidden_size", 768))

        dapt_state = None
        if adaptation_mode in ("dapt_lora", "dapt_full_ft"):
            dapt_state = _run_dapt_mlm(encoder_repo, [r["text"] for r in train_rows], max_len=max_len, epochs=2, seed=seed)

        # Keep base frozen/LoRA weights BF16 for <1.6GB VRAM and zero BF16 underflow via FP32 LoRA/heads
        base_dtype = torch.bfloat16 if (use_bf16 and (is_lora_mode or adaptation_mode == "frozen")) else None
        encoder = AutoModel.from_pretrained(snap, local_files_only=True, dtype=base_dtype)
        if dapt_state is not None:
            cast_state = {k: (v.to(torch.bfloat16) if base_dtype == torch.bfloat16 else v) for k, v in dapt_state.items()}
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

    # Keep classification, char-CNN, script, and fusion modules in FP32 so small gradient steps never underflow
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
    if model.encoder is not None:
        model.encoder = model.encoder.to(device)
    model.ctx_proj = model.ctx_proj.to(device=device, dtype=torch.float32)
    model.char_stream = model.char_stream.to(device=device, dtype=torch.float32)
    model.script_proj = model.script_proj.to(device=device, dtype=torch.float32)
    model.fuse = model.fuse.to(device=device, dtype=torch.float32)
    model.cat_head = model.cat_head.to(device=device, dtype=torch.float32)
    model.prio_head = model.prio_head.to(device=device, dtype=torch.float32)
    model.temperature_cat = model.temperature_cat.to(device=device)
    model.temperature_prio = model.temperature_prio.to(device=device)
    for opt_mod_name in ("gate_net", "attn", "res_proj"):
        if hasattr(model, opt_mod_name):
            setattr(model, opt_mod_name, getattr(model, opt_mod_name).to(device=device, dtype=torch.float32))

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
    val_batches = _build_bucketed_batches(ds_val, batch_size=32, shuffle=False)
    cal_batches = _build_bucketed_batches(ds_cal, batch_size=32, shuffle=False)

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
        cat_ys = np.zeros(total_n, dtype=np.int64)
        prio_ys = np.zeros(total_n, dtype=np.int64)
        with torch.no_grad():
            for b in batches:
                idxs = b["idx"].numpy()
                with torch.amp.autocast("cuda", dtype=(torch.bfloat16 if use_bf16 else torch.float16), enabled=(infer_dev.type == "cuda")):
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
                cat_ys[idxs] = b["cat_y"].numpy()
                prio_ys[idxs] = b["prio_y"].numpy()
        return cat_lgs, prio_lgs, cat_ys, prio_ys

    best_val_f1 = -1.0
    best_trainable_state: Optional[Dict[str, torch.Tensor]] = None
    best_epoch = 0
    t_train_start = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    for ep in range(1, epochs + 1):
        model.train()
        tr_batches = _build_bucketed_batches(
            ds_tr, batch_size=batch_size, shuffle=True, sample_weights=hard_sample_weights
        )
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
            with torch.amp.autocast("cuda", dtype=(torch.bfloat16 if use_bf16 else torch.float16), enabled=(device.type == "cuda")):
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
                loss = loss_c + 0.65 * loss_p + 0.15 * loss_ord + 0.20 * loss_r
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            sched.step()

        vc_lg, vp_lg, vc_y, vp_y = _infer_logits(model, val_batches, len(ds_val), device)
        v_cat_f1 = float(f1_score(vc_y, vc_lg.argmax(axis=1), average="macro", zero_division=0))
        v_prio_f1 = float(f1_score(vp_y, vp_lg.argmax(axis=1), average="macro", zero_division=0))
        comb = 0.65 * v_cat_f1 + 0.35 * v_prio_f1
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
    if len(ds_cal) > 0:
        cc_lg, cp_lg, cc_y, cp_y = _infer_logits(model, cal_batches, len(ds_cal), device)
        temp_cat = fit_temperature_scaler(cc_lg, cc_y)
        temp_prio = fit_temperature_scaler(cp_lg, cp_y)
        model.get_buffer("temperature_cat").fill_(temp_cat)
        model.get_buffer("temperature_prio").fill_(temp_prio)

        uncal_p = torch.softmax(torch.tensor(cc_lg), dim=-1).numpy().max(axis=1)
        cal_p = torch.softmax(torch.tensor(cc_lg) / temp_cat, dim=-1).numpy().max(axis=1)
        corr = (cc_lg.argmax(axis=1) == cc_y).astype(int)
        from nexus.statistical_validation import compute_calibration_and_abstention

        uncal_cal_ece = compute_calibration_and_abstention(corr, uncal_p)["ece"]
        cal_cal_ece = compute_calibration_and_abstention(corr, cal_p)["ece"]

    eval_out: Dict[str, Any] = {}
    for sp_name, rows in eval_splits.items():
        if not rows:
            continue
        ds_sp = MultilingualTicketDataset(rows, tok, max_len=max_len)
        sp_batches = _build_bucketed_batches(ds_sp, batch_size=32, shuffle=False)
        sc_lg, sp_lg, _, _ = _infer_logits(model, sp_batches, len(ds_sp), device)
        sc_probs = torch.softmax(torch.tensor(sc_lg) / temp_cat, dim=-1).numpy()
        sp_probs = torch.softmax(torch.tensor(sp_lg) / temp_prio, dim=-1).numpy()
        pc = [CATEGORIES[i] for i in sc_probs.argmax(axis=1)]
        pp = [PRIORITIES[i] for i in sp_probs.argmax(axis=1)]
        confs = [float(np.max(p)) for p in sc_probs]
        escs = [
            bool(HumanEscalationPolicy.evaluate_escalation(
                r["text"], c, pr, r.get("language", detect_language(r["text"])),
                raw_confidence=cf, inference_mode="neural", enforce_devanagari_fallback=False,
            )[0])
            for r, c, pr, cf in zip(rows, pc, pp, confs)
        ]
        eval_out[sp_name] = {
            "metrics": evaluate_full_prediction_bundle(rows, pc, pp, confs, escs, seed=seed),
            "predictions": [{"id": r["id"], "pred_cat": c, "pred_prio": p, "conf": round(cf, 4), "esc": e}
                            for r, c, p, cf, e in zip(rows, pc, pp, confs, escs)],
        }

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    cpu_bench = {}
    if measure_cpu_bench:
        model_cpu = model.to(torch.device("cpu")).float()
        if model_cpu.encoder is not None and hasattr(model_cpu.encoder, "merge_and_unload"):
            merge_fn = getattr(model_cpu.encoder, "merge_and_unload")
            model_cpu.encoder = merge_fn()
        model_cpu.eval()
        merged_fp32_mb = round(sum(p.numel() * 4 for p in model_cpu.parameters()) / (1024 ** 2), 1)
        proc = psutil.Process()
        rss_before = proc.memory_info().rss / (1024 ** 2)
        sample_texts = [r["text"] for r in val_rows[:51]] or [r["text"] for r in train_rows[:30]]
        cold_ms = 0.0
        warm_lats: List[float] = []
        with torch.no_grad():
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
            "warm_mean_ms": round(float(np.mean(warm_lats)), 2) if warm_lats else 0.0,
            "warm_p50_ms": round(float(np.percentile(warm_lats, 50)), 2) if warm_lats else 0.0,
            "warm_p95_ms": round(float(np.percentile(warm_lats, 95)), 2) if warm_lats else 0.0,
            "warm_p99_ms": round(float(np.percentile(warm_lats, 99)), 2) if warm_lats else 0.0,
            "peak_process_rss_mb": round(rss_after, 1),
            "model_fp32_weights_mb": merged_fp32_mb,
            "model_delta_rss_mb": round(max(0.0, rss_after - rss_before), 1),
        }

    print(f"    [{model_key} seed={seed}] done in {train_secs}s | best_ep={best_epoch}/{epochs} | val_f1={best_val_f1:.4f} | vram={peak_vram_mb}MB", flush=True)

    del model, encoder, opt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "status": "COMPLETED",
        "model_key": model_key,
        "encoder_repo": encoder_repo,
        "fusion_type": fusion_type,
        "ablation_mode": ablation_mode,
        "adaptation_mode": adaptation_mode,
        "max_len": max_len,
        "seed": seed,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "best_epoch": best_epoch,
        "val_combined_score": round(best_val_f1, 4),
        "train_seconds": train_secs,
        "peak_vram_mb": peak_vram_mb,
        "calibration_fit": {
            "temperature_cat": round(temp_cat, 4),
            "temperature_prio": round(temp_prio, 4),
            "cal_uncalibrated_ece": uncal_cal_ece,
            "cal_calibrated_ece": cal_cal_ece,
        },
        "cpu_benchmark": cpu_bench,
        "splits": eval_out,
    }


# ==============================================================================
# 3. Tokenizer Fragmentation & Sequence Length Study
# ==============================================================================
def run_tokenizer_fertility_study(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    from transformers import AutoTokenizer

    report: Dict[str, Any] = {}
    tokenizers_to_check = {k: v["repo"] for k, v in ENCODER_REGISTRY.items()}
    tokenizers_to_check["qwen25_05b"] = "Qwen/Qwen2.5-0.5B-Instruct"

    by_script: Dict[str, List[str]] = {}
    for r in rows:
        sc = r.get("script_type", r.get("language", "english"))
        by_script.setdefault(sc, []).append(r["text"])

    for tkey, repo in tokenizers_to_check.items():
        snap = resolve_cached_hf_snapshot(repo)
        if not snap:
            report[tkey] = {"status": "SKIPPED_NOT_CACHED"}
            continue
        tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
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
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _load_existing_json(path: Path) -> Dict[str, Any]:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def run_all_research_experiments(
    out_dir: Path = ROOT / "experiments/artifacts/research_v5",
    resume: bool = True,
    stage: str = "all",
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    valid_stages = {"all", "tokenizer", "classical", "neural", "ablations", "multiseed"}
    if stage not in valid_stages:
        raise ValueError(f"Unsupported stage '{stage}'. Choose from {sorted(valid_stages)}")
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
            _write_json(tok_p, run_tokenizer_fertility_study(ml_val + nat_val[:200]))

    cl_p = out_dir / "classical_baselines.json"
    if stage in ("all", "classical"):
        if resume and cl_p.exists():
            print("[Research] 2/5 Reusing existing classical_baselines.json", flush=True)
        else:
            print("[Research] 2/5 Running Classical & Heuristic Baselines...", flush=True)
            _write_json(cl_p, run_classical_and_heuristic_eval(comb_train, comb_val, comb_cal, eval_splits, seed=42))

    # 3. Single-Stream Multilingual Backbones + Proposed Dual-Stream (BF16 base + FP32 LoRA r=16 controlled budget)
    nl_p = out_dir / "model_ladder_neural.json"
    neural_models_res: Dict[str, Any] = _load_existing_json(nl_p) if nl_p.exists() else {}
    best_enc_key = None
    best_enc_val = -1.0
    if stage in ("all", "neural"):
        print("[Research] 3/5 Training & Evaluating Multilingual Backbones + Dual-Stream...", flush=True)
        if not resume:
            neural_models_res = {}

        if neural_models_res.get("char_cnn_script_only", {}).get("status") != "COMPLETED":
            neural_models_res["char_cnn_script_only"] = train_and_evaluate_neural(
                "char_cnn_script_only", None, comb_train, comb_val, comb_cal, eval_splits,
                fusion_type="concat", ablation_mode="char_script_only", adaptation_mode="full_ft",
                epochs=12, batch_size=32, seed=42, measure_cpu_bench=True,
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
    for k in (best_enc_key, "muril", "xlmr", "hing_roberta", "distil_mbert"):
        if k and k in ENCODER_REGISTRY and resolve_cached_hf_snapshot(ENCODER_REGISTRY[k]["repo"]) and k not in ds_candidates:
            ds_candidates.append(k)
        if len(ds_candidates) >= 2:
            break

    best_ds_key = ds_candidates[0] if ds_candidates else "xlmr"
    best_ds_val = -1.0
    if stage in ("all", "neural"):
        for k in ds_candidates:
            dk = f"dual_stream_gated_{k}"
            if neural_models_res.get(dk, {}).get("status") != "COMPLETED":
                print(f"  -> Training Proposed Dual-Stream Gated on {k}...", flush=True)
                neural_models_res[dk] = train_and_evaluate_neural(
                    dk, ENCODER_REGISTRY[k]["repo"], comb_train, comb_val, comb_cal, eval_splits,
                    fusion_type="gated", ablation_mode="full", adaptation_mode="lora_r16",
                    epochs=6, batch_size=16, seed=42, measure_cpu_bench=True,
                )
                _write_json(nl_p, neural_models_res)
            if neural_models_res[dk].get("val_combined_score", -1.0) > best_ds_val:
                best_ds_val = neural_models_res[dk]["val_combined_score"]
                best_ds_key = k

    if stage in ("all", "ablations"):
        # 4. Controlled Ablations on best_ds_key
        print(f"[Research] 4/5 Running Controlled Ablations & Learning Curves on {best_ds_key}...", flush=True)
        ab_p = out_dir / "ablations_and_curves.json"
        ablations: Dict[str, Any] = _load_existing_json(ab_p) if resume else {}
    for sec in ("fusion", "component", "adaptation", "seq_len", "learning_curve"):
        ablations.setdefault(sec, {})

    best_repo = ENCODER_REGISTRY[best_ds_key]["repo"]
    ablation_eval_splits = {
        "v5_natural_test": nat_test,
        "v5_multilingual_test": ml_test,
        "v5_unseen_org": nat_unseen_org,
        "v5_future_time": nat_future,
    }

    # Fusion ablations (reuse gated 6ep result if completed cleanly, or run unified 5ep for direct epoch parity!)
    for ftype in ("concat", "gated", "attention", "residual"):
        if ablations["fusion"].get(ftype, {}).get("status") != "COMPLETED":
            ablations["fusion"][ftype] = train_and_evaluate_neural(
                f"ablate_fusion_{ftype}", best_repo, comb_train, comb_val, comb_cal, ablation_eval_splits,
                fusion_type=ftype, ablation_mode="full", adaptation_mode="lora_r16",
                epochs=5, batch_size=16, seed=42,
            )
            _write_json(ab_p, ablations)

    # Component ablations (reuse gated from fusion if cmode == 'full')
    for cmode in ("full", "encoder_only", "encoder_char", "encoder_script"):
        if ablations["component"].get(cmode, {}).get("status") != "COMPLETED":
            if cmode == "full" and ablations["fusion"].get("gated", {}).get("status") == "COMPLETED":
                ablations["component"][cmode] = ablations["fusion"]["gated"]
            else:
                ablations["component"][cmode] = train_and_evaluate_neural(
                    f"ablate_comp_{cmode}", best_repo, comb_train, comb_val, comb_cal, ablation_eval_splits,
                    fusion_type="gated", ablation_mode=cmode, adaptation_mode="lora_r16",
                    epochs=5, batch_size=16, seed=42,
                )
            _write_json(ab_p, ablations)

    # Adaptation regime ablations (plus full_ft vs lora_r16 comparison on 135M Distil-mBERT within 4GB VRAM)
    for amode in ("frozen", "lora_r8", "lora_r16", "class_balanced", "hard_neg", "dapt_lora"):
        if ablations["adaptation"].get(amode, {}).get("status") != "COMPLETED":
            if amode == "lora_r16" and ablations["fusion"].get("gated", {}).get("status") == "COMPLETED":
                ablations["adaptation"][amode] = ablations["fusion"]["gated"]
            else:
                ablations["adaptation"][amode] = train_and_evaluate_neural(
                    f"ablate_adapt_{amode}", best_repo, comb_train, comb_val, comb_cal, ablation_eval_splits,
                    fusion_type="gated", ablation_mode="full", adaptation_mode=amode,
                    epochs=5, batch_size=16, seed=42,
                )
            _write_json(ab_p, ablations)

        for sc_sp in ("fusion", "component", "adaptation"):
            pass

    if stage in ("all", "ablations"):
        # Wrap remaining ablations inside the ablations guard
        if ablations["adaptation"].get("distil_full_ft_fp32", {}).get("status") != "COMPLETED":
            ablations["adaptation"]["distil_full_ft_fp32"] = train_and_evaluate_neural(
                "ablate_distil_full_ft_fp32", ENCODER_REGISTRY["distil_mbert"]["repo"],
                comb_train, comb_val, comb_cal, ablation_eval_splits,
                fusion_type="gated", ablation_mode="full", adaptation_mode="full_ft",
                epochs=5, batch_size=16, seed=42,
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
                )
                _write_json(ab_p, ablations)

        rng_lc = random.Random(42)
        shuffled_tr = list(comb_train)
        rng_lc.shuffle(shuffled_tr)
        for frac in (0.10, 0.25, 0.50, 0.75, 1.00):
            lc_key = f"{int(frac * 100)}pct"
            if lc_key not in ablations["learning_curve"]:
                sub_n = max(40, int(round(len(shuffled_tr) * frac)))
                sub_tr = shuffled_tr[:sub_n]
                cl_lc = run_classical_and_heuristic_eval(sub_tr, comb_val, comb_cal, {"v5_natural_test": nat_test, "v5_multilingual_test": ml_test}, seed=42)
                if frac == 1.00 and ablations["fusion"].get("gated", {}).get("status") == "COMPLETED":
                    ds_lc = ablations["fusion"]["gated"]
                else:
                    ds_lc = train_and_evaluate_neural(
                        f"lc_dual_{int(frac * 100)}", best_repo, sub_tr, comb_val, comb_cal,
                        {"v5_natural_test": nat_test, "v5_multilingual_test": ml_test},
                        fusion_type="gated", ablation_mode="full", adaptation_mode="lora_r16",
                        epochs=5, batch_size=16, seed=42,
                    )
                ablations["learning_curve"][lc_key] = {
                    "n_train": sub_n,
                    "calibrated_linear_svm": cl_lc["calibrated_linear_svm"]["splits"],
                    "dual_stream_gated": ds_lc["splits"],
                }
                _write_json(ab_p, ablations)

    # 5. 5-Seed Statistical Evaluation on strongest candidates
    if stage in ("all", "multiseed"):
        print("[Research] 5/5 Running 5-Seed Multi-Seed Runs on Strongest Models...", flush=True)
        ms_p = out_dir / "multiseed_runs.json"
        multiseed: Dict[str, Any] = _load_existing_json(ms_p) if resume else {}
        best_cls_key = f"{best_ds_key}_cls"
        best_dual_key = f"dual_stream_gated_{best_ds_key}"
        if not multiseed or multiseed.get("best_backbone") != best_ds_key:
            multiseed = {
                "seeds": FIVE_SEEDS,
                "best_backbone": best_ds_key,
                "models": {
                    "calibrated_linear_svm": [],
                    "char_cnn_script_only": [],
                    best_cls_key: [],
                    best_dual_key: [],
                },
            }

        done_svm_seeds = {r["seed"] for r in multiseed["models"]["calibrated_linear_svm"]}
        done_cnn_seeds = {r["seed"] for r in multiseed["models"]["char_cnn_script_only"]}
        done_cls_seeds = {r["seed"] for r in multiseed["models"][best_cls_key]}
        done_dual_seeds = {r["seed"] for r in multiseed["models"][best_dual_key]}

        for sd in FIVE_SEEDS:
            if sd not in done_svm_seeds:
                cl_s = run_classical_and_heuristic_eval(comb_train, comb_val, comb_cal, eval_splits, seed=sd)
                multiseed["models"]["calibrated_linear_svm"].append({"seed": sd, "splits": cl_s["calibrated_linear_svm"]["splits"]})
                _write_json(ms_p, multiseed)
            if sd not in done_cnn_seeds:
                if sd == 42 and neural_models_res.get("char_cnn_script_only", {}).get("status") == "COMPLETED":
                    multiseed["models"]["char_cnn_script_only"].append(neural_models_res["char_cnn_script_only"])
                else:
                    multiseed["models"]["char_cnn_script_only"].append(
                        train_and_evaluate_neural(
                            "char_cnn_script_only", None, comb_train, comb_val, comb_cal, eval_splits,
                            fusion_type="concat", ablation_mode="char_script_only", adaptation_mode="full_ft",
                            epochs=12, batch_size=32, seed=sd,
                        )
                    )
                _write_json(ms_p, multiseed)
            if sd not in done_cls_seeds:
                if sd == 42 and neural_models_res.get(best_cls_key, {}).get("status") == "COMPLETED":
                    multiseed["models"][best_cls_key].append(neural_models_res[best_cls_key])
                else:
                    multiseed["models"][best_cls_key].append(
                        train_and_evaluate_neural(
                            best_cls_key, best_repo, comb_train, comb_val, comb_cal, eval_splits,
                            fusion_type="concat", ablation_mode="encoder_only", adaptation_mode="lora_r16",
                            epochs=6, batch_size=16, seed=sd,
                        )
                    )
                _write_json(ms_p, multiseed)
            if sd not in done_dual_seeds:
                if sd == 42 and neural_models_res.get(best_dual_key, {}).get("status") == "COMPLETED":
                    multiseed["models"][best_dual_key].append(neural_models_res[best_dual_key])
                else:
                    multiseed["models"][best_dual_key].append(
                        train_and_evaluate_neural(
                            best_dual_key, best_repo, comb_train, comb_val, comb_cal, eval_splits,
                            fusion_type="gated", ablation_mode="full", adaptation_mode="lora_r16",
                            epochs=6, batch_size=16, seed=sd,
                        )
                    )
                _write_json(ms_p, multiseed)

    summary_index = {
        "best_backbone": best_ds_key,
        "stage_executed": stage,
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
    ap.add_argument("--stage", default="all", choices=["all", "tokenizer", "classical", "neural", "ablations", "multiseed"])
    ap.add_argument("--no-resume", action="store_true", help="Re-run all stages from scratch instead of resuming completed runs")
    args = ap.parse_args()
    res = run_all_research_experiments(out_dir=args.out_dir, resume=not args.no_resume, stage=args.stage)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
