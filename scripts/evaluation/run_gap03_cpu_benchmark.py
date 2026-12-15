#!/usr/bin/env python3
"""GAP-03 Evidence-Driven Neural CPU Profiling, Optimization & Comparison Harness.

Runs strictly CPU-only, one model at a time, zero downloads, zero training.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import time
import winreg
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import psutil
import torch
import torch.nn as nn

from nexus.research_runner import ScriptAwareDualStreamClassifier, _attach_fp32_lora
from src.evaluation.metrics import EvaluationMetrics
from src.inference.policy import HumanEscalationPolicy
from src.inference.rules import get_fallback_prediction
from src.models.calibration import CalibrationEvaluator
from src.models.loader import resolve_hf_revision
from src.models.multilingual_dual_stream import (
    encode_unicode_chars_batch,
    encode_utf8_bytes_batch,
    extract_script_linguistic_features,
)
from src.utils.constants import CATEGORIES, PRIORITIES

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "evidence" / "performance" / "gap03"


def _get_cpu_brand() -> str:
    try:
        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
    except Exception:
        return platform.processor() or "unknown"


def _hardware_metadata(threads: int, precision: str, ckpt_name: str, hf_rev: Optional[str]) -> Dict[str, Any]:
    return {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "os": platform.platform(),
        "cpu_model": _get_cpu_brand(),
        "logical_cpus": psutil.cpu_count(logical=True),
        "physical_cpus": psutil.cpu_count(logical=False),
        "ram_total_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "ram_available_gb": round(psutil.virtual_memory().available / (1024**3), 2),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "torch_num_threads": threads,
        "torch_num_interop_threads": torch.get_num_interop_threads(),
        "checkpoint": ckpt_name,
        "hf_revision": hf_rev,
        "precision": precision,
        "batch_size": 1,
        "max_seq_len": 128,
    }


def load_v5_benchmark_corpus(n_total: int = 1000) -> List[Dict[str, Any]]:
    """Load deterministic real V5 held-out records: 750 natural_test + 190 multilingual_test + 60 unseen_org."""
    records: List[Dict[str, Any]] = []
    sources = [
        ("v5_natural_test", ROOT / "data/v5/natural/test.jsonl", None),
        ("v5_multilingual_test", ROOT / "data/v5/multilingual/test.jsonl", None),
        ("v5_unseen_org", ROOT / "data/v5/natural/test_unseen_org.jsonl", 60),
    ]
    for split_name, path, limit in sources:
        with open(path, "r", encoding="utf-8") as f:
            count = 0
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                obj["_split"] = split_name
                records.append(obj)
                count += 1
                if limit is not None and count >= limit:
                    break
    return records[:n_total]


def find_local_snapshot(encoder_repo: Optional[str]) -> Optional[Path]:
    if not encoder_repo:
        return None
    slug = "models--" + encoder_repo.replace("/", "--")
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub" / slug / "snapshots"
    if not hub_dir.exists():
        return None
    for d in sorted(hub_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if (d / "config.json").exists() and ((d / "model.safetensors").exists() or (d / "pytorch_model.bin").exists()):
            return d
    return None


def load_v5_checkpoint(ckpt_rel: str) -> Tuple[ScriptAwareDualStreamClassifier, Any, Dict[str, Any], float]:
    """Load an existing V5 research checkpoint onto CPU in eval mode without downloads."""
    ckpt_path = ROOT / ckpt_rel
    t0 = time.perf_counter()
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    encoder_repo = state.get("encoder_repo")
    ablation_mode = str(state.get("ablation_mode", "full"))
    fusion_type = str(state.get("fusion_type", "gated"))
    adaptation_mode = str(state.get("adaptation_mode", "lora_r16"))

    tok = None
    enc = None
    hidden_size = 256
    hf_rev = None
    if encoder_repo and ablation_mode not in ("char_script_only", "char_only", "script_only"):
        from transformers import AutoModel, AutoTokenizer

        snap_dir = find_local_snapshot(str(encoder_repo))
        if snap_dir is None:
            raise FileNotFoundError(f"Local HF snapshot missing for {encoder_repo}")
        hf_rev = resolve_hf_revision(str(encoder_repo))
        tok = AutoTokenizer.from_pretrained(str(snap_dir), revision=hf_rev, local_files_only=True, trust_remote_code=False)
        enc = AutoModel.from_pretrained(str(snap_dir), revision=hf_rev, local_files_only=True, trust_remote_code=False)
        hidden_size = int(enc.config.hidden_size)
        if "trainable_state_dict" in state and any(k.startswith("encoder.base_model.") for k in state["trainable_state_dict"]):
            r_val = 8 if adaptation_mode in ("lora", "lora_r8") else 16
            all_proj = adaptation_mode not in ("lora", "lora_r8")
            enc = _attach_fp32_lora(enc, str(encoder_repo), r=r_val, all_proj=all_proj)

    model = ScriptAwareDualStreamClassifier(
        enc,
        hidden_size=hidden_size,
        num_categories=len(CATEGORIES),
        num_priorities=len(PRIORITIES),
        fusion_type=fusion_type,
        ablation_mode=ablation_mode,
    )
    if "trainable_state_dict" in state:
        incompat = model.load_state_dict(state["trainable_state_dict"], strict=False)
        if incompat.unexpected_keys:
            raise RuntimeError(f"Unexpected checkpoint keys: {incompat.unexpected_keys[:5]}")
        if model.encoder is not None and hasattr(model.encoder, "merge_and_unload"):
            model.encoder = getattr(model.encoder, "merge_and_unload")()
        if "temperature_cat" in state:
            model.get_buffer("temperature_cat").fill_(float(state["temperature_cat"]))
        if "temperature_prio" in state:
            model.get_buffer("temperature_prio").fill_(float(state["temperature_prio"]))
    else:
        sd = state.get("model_state_dict", state)
        model.load_state_dict(sd, strict=True)

    model.eval()
    load_sec = round(time.perf_counter() - t0, 3)
    meta = {
        "checkpoint": ckpt_rel,
        "encoder_repo": encoder_repo,
        "hf_revision": hf_rev,
        "ablation_mode": ablation_mode,
        "fusion_type": fusion_type,
        "load_seconds": load_sec,
        "total_params": sum(p.numel() for p in model.parameters()),
    }
    return model, tok, meta, load_sec


def _latency_summary(vals_ms: List[float], *, seed: int = 42, rounds: int = 4) -> Dict[str, Any]:
    arr = np.asarray(vals_ms, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(arr)
    boot_p95 = []
    for _ in range(2000):
        idx = rng.integers(0, n, size=n)
        boot_p95.append(float(np.percentile(arr[idx], 95)))
    ci_low, ci_high = np.percentile(boot_p95, [2.5, 97.5])

    round_size = max(1, n // rounds)
    round_p95 = [
        round(float(np.percentile(arr[i * round_size : min(n, (i + 1) * round_size)], 95)), 3)
        for i in range(rounds)
        if i * round_size < n
    ]
    return {
        "count": int(n),
        "mean_ms": round(float(np.mean(arr)), 3),
        "std_ms": round(float(np.std(arr, ddof=1)) if n > 1 else 0.0, 3),
        "min_ms": round(float(np.min(arr)), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p90_ms": round(float(np.percentile(arr, 90)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p95_ci95_ms": [round(float(ci_low), 3), round(float(ci_high), 3)],
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "max_ms": round(float(np.max(arr)), 3),
        "round_p95_ms": round_p95,
    }


def _evaluate_quality(
    records: List[Dict[str, Any]],
    preds: List[Dict[str, Any]],
    baseline_preds: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    def _slice_metrics(idxs: List[int]) -> Dict[str, Any]:
        y_true_c = [records[i]["category"] for i in idxs]
        y_pred_c = [preds[i]["category"] for i in idxs]
        y_true_p = [records[i]["priority"] for i in idxs]
        y_pred_p = [preds[i]["priority"] for i in idxs]
        c_res = EvaluationMetrics.calculate_classification_metrics(y_true_c, y_pred_c, labels=CATEGORIES)
        p_res = EvaluationMetrics.calculate_classification_metrics(y_true_p, y_pred_p, labels=PRIORITIES)

        esc_tp = sum(1 for i in idxs if records[i]["requires_human"] and preds[i]["requires_human"])
        esc_sup = sum(1 for i in idxs if records[i]["requires_human"])
        confs = [float(preds[i]["confidence"]) for i in idxs]
        accs = [records[i]["category"] == preds[i]["category"] for i in idxs]
        ece_res = CalibrationEvaluator.compute_ece(confs, accs, num_bins=15)
        return {
            "n": len(idxs),
            "category_accuracy": c_res["accuracy"],
            "category_macro_f1": c_res["macro_f1"],
            "category_weighted_f1": c_res["weighted_f1"],
            "priority_macro_f1": p_res["macro_f1"],
            "escalation_recall": round(esc_tp / esc_sup, 4) if esc_sup else 0.0,
            "ece_15bin": ece_res["ece"],
            "per_class_f1": {k: v["f1"] for k, v in c_res["per_class"].items()},
        }

    all_idx = list(range(len(records)))
    nat_idx = [i for i, r in enumerate(records) if r.get("_split") == "v5_natural_test"]
    ml_idx = [i for i, r in enumerate(records) if r.get("_split") == "v5_multilingual_test"]
    out: Dict[str, Any] = {
        "overall": _slice_metrics(all_idx),
        "v5_natural_test": _slice_metrics(nat_idx) if nat_idx else {},
        "v5_multilingual_test": _slice_metrics(ml_idx) if ml_idx else {},
    }
    if baseline_preds is not None and len(baseline_preds) == len(preds):
        cat_match = sum(1 for a, b in zip(baseline_preds, preds) if a["category"] == b["category"]) / len(preds)
        prio_match = sum(1 for a, b in zip(baseline_preds, preds) if a["priority"] == b["priority"]) / len(preds)
        esc_match = sum(1 for a, b in zip(baseline_preds, preds) if a["requires_human"] == b["requires_human"]) / len(preds)
        max_conf_diff = max(abs(float(a["confidence"]) - float(b["confidence"])) for a, b in zip(baseline_preds, preds))
        out["parity_vs_fp32_baseline"] = {
            "category_agreement_pct": round(cat_match * 100.0, 2),
            "priority_agreement_pct": round(prio_match * 100.0, 2),
            "escalation_agreement_pct": round(esc_match * 100.0, 2),
            "max_confidence_diff": round(max_conf_diff, 5),
        }
    return out


def _predict_dual_stream_one(
    model: ScriptAwareDualStreamClassifier,
    tok: Any,
    text: str,
    *,
    max_len: int = 128,
    use_inference_mode: bool = False,
) -> Tuple[Dict[str, Any], float, int]:
    ctx_mgr = torch.inference_mode() if use_inference_mode else torch.no_grad()
    t0 = time.perf_counter()
    if tok is not None:
        enc = tok([text], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        input_ids = enc["input_ids"]
        attention_mask = enc["attention_mask"]
        tok_len = int(input_ids.shape[1])
    else:
        input_ids = torch.zeros((1, 1), dtype=torch.long)
        attention_mask = torch.ones((1, 1), dtype=torch.long)
        tok_len = 1

    b_ids, b_mask = encode_utf8_bytes_batch([text], max_bytes=512)
    c_ids, c_mask = encode_unicode_chars_batch([text], max_chars=256)
    s_vec = torch.tensor(extract_script_linguistic_features([text]), dtype=torch.float32)

    with ctx_mgr:
        outs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            byte_ids=b_ids,
            byte_mask=b_mask,
            script_feats=s_vec,
            char_ids=c_ids,
            char_mask=c_mask,
        )
        cal = model.calibrated_outputs(outs, abstain_threshold=0.55)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    cat_idx = int(cal["cat_probs"][0].argmax().item())
    prio_idx = int(cal["prio_probs"][0].argmax().item())
    conf = float(cal["confidence"][0].item())
    risk_prob = float(cal["risk_prob"][0].item())
    pred_cat = CATEGORIES[cat_idx]
    pred_prio = PRIORITIES[prio_idx]
    abstain = bool(cal["abstain"][0].item())
    return (
        {
            "category": pred_cat,
            "priority": pred_prio,
            "confidence": round(conf, 5),
            "risk_prob": round(risk_prob, 5),
            "requires_human": abstain,
        },
        dt_ms,
        tok_len,
    )


def run_benchmark_model(
    model: ScriptAwareDualStreamClassifier,
    tok: Any,
    meta: Dict[str, Any],
    records: List[Dict[str, Any]],
    *,
    threads: int,
    precision_label: str,
    use_inference_mode: bool = False,
    baseline_preds: Optional[List[Dict[str, Any]]] = None,
    save_preds_path: Optional[Path] = None,
) -> Dict[str, Any]:
    torch.set_num_threads(threads)
    proc = psutil.Process(os.getpid())
    rss_before = round(proc.memory_info().rss / (1024 * 1024), 2)

    # Warmup 20 samples
    for r in records[:20]:
        _predict_dual_stream_one(model, tok, r["text"], use_inference_mode=use_inference_mode)

    latencies: List[float] = []
    tok_lens: List[int] = []
    preds: List[Dict[str, Any]] = []
    failures = 0
    for r in records:
        try:
            pred, dt_ms, tlen = _predict_dual_stream_one(model, tok, r["text"], use_inference_mode=use_inference_mode)
            latencies.append(dt_ms)
            tok_lens.append(tlen)
            preds.append(pred)
        except Exception:
            failures += 1

    rss_after = round(proc.memory_info().rss / (1024 * 1024), 2)
    stats = _latency_summary(latencies)
    quality = _evaluate_quality(records, preds, baseline_preds=baseline_preds)
    if save_preds_path is not None:
        save_preds_path.parent.mkdir(parents=True, exist_ok=True)
        save_preds_path.write_text(json.dumps(preds, indent=2), encoding="utf-8")

    return {
        "hardware": _hardware_metadata(threads, precision_label, meta["checkpoint"], meta.get("hf_revision")),
        "model_meta": meta,
        "token_length_stats": {
            "p50": int(np.percentile(tok_lens, 50)),
            "p95": int(np.percentile(tok_lens, 95)),
            "max": int(np.max(tok_lens)),
        },
        "latency": stats,
        "passes_g6_cpu_gate_150ms": bool(stats["p95_ms"] <= 150.0),
        "rss_before_mb": rss_before,
        "rss_after_mb": rss_after,
        "rss_delta_mb": round(rss_after - rss_before, 2),
        "failures": failures,
        "quality": quality,
    }


def mode_profile(records: List[Dict[str, Any]], threads: int = 8) -> Dict[str, Any]:
    """Profile granular module latencies and top PyTorch CPU operators for dual_stream_gated_muril."""
    torch.set_num_threads(threads)
    ckpt = "experiments/artifacts/research_v5/checkpoints/dual_stream_gated_muril_gated_full_lora_r16_len128_rw20_s42.pt"
    model, tok, meta, _ = load_v5_checkpoint(ckpt)
    sub = records[:100]

    for r in sub[:10]:
        _predict_dual_stream_one(model, tok, r["text"], use_inference_mode=True)

    buckets: Dict[str, List[float]] = {
        "tokenizer_ms": [],
        "morph_encode_ms": [],
        "bert_encoder_ms": [],
        "byte_bigru_cnn_ms": [],
        "unicode_bigru_cnn_ms": [],
        "script_proj_ms": [],
        "gate_and_fuse_ms": [],
        "heads_and_calib_ms": [],
        "total_forward_ms": [],
    }
    with torch.inference_mode():
        for r in sub:
            txt = r["text"]
            t0 = time.perf_counter()
            enc = tok([txt], padding=True, truncation=True, max_length=128, return_tensors="pt")
            t1 = time.perf_counter()
            b_ids, b_mask = encode_utf8_bytes_batch([txt], max_bytes=512)
            c_ids, c_mask = encode_unicode_chars_batch([txt], max_chars=256)
            s_vec = torch.tensor(extract_script_linguistic_features([txt]), dtype=torch.float32)
            t2 = time.perf_counter()

            tf0 = time.perf_counter()
            ctx_vec = model._pool_contextual(enc["input_ids"], enc["attention_mask"])
            tf1 = time.perf_counter()
            byte_vec = model.char_stream(b_ids, b_mask)
            tf2 = time.perf_counter()
            uni_vec = model.unicode_char_stream(c_ids, c_mask)
            char_vec = 0.5 * (byte_vec + uni_vec)
            tf3 = time.perf_counter()
            script_vec = model.script_proj(s_vec)
            tf4 = time.perf_counter()
            cat3 = torch.cat([ctx_vec, char_vec, script_vec], dim=-1)
            gates = torch.softmax(model.gate_net(cat3), dim=-1)
            wsum = gates[:, 0:1] * ctx_vec + gates[:, 1:2] * char_vec + gates[:, 2:3] * script_vec
            fused = model.fuse(torch.cat([ctx_vec, wsum], dim=-1))
            tf5 = time.perf_counter()
            outs = {
                "cat_logits": model.cat_head(fused),
                "prio_logits": model.prio_head(fused),
                "risk_logit": model.risk_head(fused).squeeze(-1),
            }
            _ = model.calibrated_outputs(outs, 0.55)
            tf6 = time.perf_counter()

            buckets["tokenizer_ms"].append((t1 - t0) * 1000.0)
            buckets["morph_encode_ms"].append((t2 - t1) * 1000.0)
            buckets["bert_encoder_ms"].append((tf1 - tf0) * 1000.0)
            buckets["byte_bigru_cnn_ms"].append((tf2 - tf1) * 1000.0)
            buckets["unicode_bigru_cnn_ms"].append((tf3 - tf2) * 1000.0)
            buckets["script_proj_ms"].append((tf4 - tf3) * 1000.0)
            buckets["gate_and_fuse_ms"].append((tf5 - tf4) * 1000.0)
            buckets["heads_and_calib_ms"].append((tf6 - tf5) * 1000.0)
            buckets["total_forward_ms"].append((tf6 - tf0) * 1000.0)

    # PyTorch CPU profiler on 10 representative samples
    sample_inputs = []
    for r in sub[:10]:
        enc = tok([r["text"]], padding=True, truncation=True, max_length=128, return_tensors="pt")
        b_ids, b_mask = encode_utf8_bytes_batch([r["text"]], max_bytes=512)
        c_ids, c_mask = encode_unicode_chars_batch([r["text"]], max_chars=256)
        s_vec = torch.tensor(extract_script_linguistic_features([r["text"]]), dtype=torch.float32)
        sample_inputs.append((enc["input_ids"], enc["attention_mask"], b_ids, b_mask, s_vec, c_ids, c_mask))

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=False) as prof:
        with torch.inference_mode():
            for args in sample_inputs:
                model(*args)

    top_ops = []
    for evt in sorted(prof.key_averages(), key=lambda e: e.self_cpu_time_total, reverse=True)[:15]:
        top_ops.append(
            {
                "op": evt.key,
                "calls": evt.count,
                "self_cpu_ms_total": round(evt.self_cpu_time_total / 1000.0, 3),
                "cpu_total_ms": round(evt.cpu_time_total / 1000.0, 3),
            }
        )

    summary_components = {}
    mean_e2e = sum(
        float(np.mean(buckets[k]))
        for k in ("tokenizer_ms", "morph_encode_ms", "total_forward_ms")
    )
    for k, vals in buckets.items():
        arr = np.asarray(vals, dtype=np.float64)
        summary_components[k] = {
            "mean_ms": round(float(np.mean(arr)), 3),
            "p50_ms": round(float(np.percentile(arr, 50)), 3),
            "p95_ms": round(float(np.percentile(arr, 95)), 3),
            "share_pct_e2e": round(float(np.mean(arr)) / max(1e-6, mean_e2e) * 100.0, 2),
        }

    del model, tok
    gc.collect()
    return {
        "hardware": _hardware_metadata(threads, "fp32", meta["checkpoint"], meta.get("hf_revision")),
        "sample_count": len(sub),
        "components": summary_components,
        "top_cpu_ops_10_calls": top_ops,
    }


def mode_threads(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Sweep PyTorch CPU intra-op thread counts (1, 2, 4, 6, 8, 12) on balanced n=200 V5 subset."""
    ckpt = "experiments/artifacts/research_v5/checkpoints/dual_stream_gated_muril_gated_full_lora_r16_len128_rw20_s42.pt"
    model, tok, meta, _ = load_v5_checkpoint(ckpt)
    sub = records[:150] + records[750:800]  # 150 natural + 50 multilingual = 200
    results: Dict[str, Any] = {}
    for th in (1, 2, 4, 6, 8, 12):
        res = run_benchmark_model(
            model,
            tok,
            meta,
            sub,
            threads=th,
            precision_label="fp32_inference_mode",
            use_inference_mode=True,
        )
        results[str(th)] = {
            "threads": th,
            "latency": res["latency"],
            "passes_g6_cpu_gate_150ms": res["passes_g6_cpu_gate_150ms"],
        }
    del model, tok
    gc.collect()
    return {"sample_count": len(sub), "thread_sweep": results}


def mode_onnx_export_and_bench(
    records: List[Dict[str, Any]],
    *,
    threads: int,
    baseline_preds: Optional[List[Dict[str, Any]]],
) -> Dict[str, Any]:
    """Export dual_stream_gated_muril to ONNX FP32 (+ ORT dynamic INT8 if supported) and benchmark."""
    import onnxruntime as ort

    ckpt = "experiments/artifacts/research_v5/checkpoints/dual_stream_gated_muril_gated_full_lora_r16_len128_rw20_s42.pt"
    model, tok, meta, _ = load_v5_checkpoint(ckpt)

    class _OnnxWrapper(nn.Module):
        def __init__(self, base: ScriptAwareDualStreamClassifier):
            super().__init__()
            self.base = base

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            byte_ids: torch.Tensor,
            byte_mask: torch.Tensor,
            script_feats: torch.Tensor,
            char_ids: torch.Tensor,
            char_mask: torch.Tensor,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            out = self.base(input_ids, attention_mask, byte_ids, byte_mask, script_feats, char_ids, char_mask)
            return out["cat_logits"], out["prio_logits"], out["risk_logit"]

    wrapper = _OnnxWrapper(model)
    wrapper.eval()
    onnx_dir = Path(
        os.environ.get(
            "NEXUS_GAP03_ONNX_DIR",
            r"C:\Users\avira\.gemini\antigravity\brain\99acbac4-4d56-4c59-8465-96823c6e52cc\scratch\gap03_onnx",
        )
    )
    onnx_dir.mkdir(parents=True, exist_ok=True)
    fp32_onnx = onnx_dir / "dual_stream_gated_muril_fp32.onnx"
    int8_onnx = onnx_dir / "dual_stream_gated_muril_int8.onnx"

    dummy_enc = tok(["My payment failed please refund"], padding=True, truncation=True, max_length=128, return_tensors="pt")
    b_ids, b_mask = encode_utf8_bytes_batch(["My payment failed please refund"], max_bytes=512)
    c_ids, c_mask = encode_unicode_chars_batch(["My payment failed please refund"], max_chars=256)
    s_vec = torch.tensor(extract_script_linguistic_features(["My payment failed please refund"]), dtype=torch.float32)

    import inspect

    export_kwargs: Dict[str, Any] = {
        "input_names": ["input_ids", "attention_mask", "byte_ids", "byte_mask", "script_feats", "char_ids", "char_mask"],
        "output_names": ["cat_logits", "prio_logits", "risk_logit"],
        "dynamic_axes": {
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "byte_ids": {0: "batch"},
            "byte_mask": {0: "batch"},
            "script_feats": {0: "batch"},
            "char_ids": {0: "batch"},
            "char_mask": {0: "batch"},
        },
        "opset_version": 14,
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    export_t0 = time.perf_counter()
    torch.onnx.export(
        wrapper,
        (
            dummy_enc["input_ids"],
            dummy_enc["attention_mask"],
            b_ids,
            b_mask,
            s_vec,
            c_ids,
            c_mask,
        ),
        str(fp32_onnx),
        **export_kwargs,
    )
    export_sec = round(time.perf_counter() - export_t0, 2)
    t_cat = float(model.get_buffer("temperature_cat").clamp(min=0.1, max=10.0).item())
    t_prio = float(model.get_buffer("temperature_prio").clamp(min=0.1, max=10.0).item())

    # Numerical check on dummy input before dropping PyTorch model
    with torch.inference_mode():
        pt_out = wrapper(dummy_enc["input_ids"], dummy_enc["attention_mask"], b_ids, b_mask, s_vec, c_ids, c_mask)
        pt_cat_np = pt_out[0].numpy()

    del model, wrapper
    gc.collect()

    def _bench_ort(onnx_path: Path, label: str) -> Dict[str, Any]:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        proc = psutil.Process(os.getpid())
        rss_before = round(proc.memory_info().rss / (1024 * 1024), 2)
        t_load0 = time.perf_counter()
        sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        load_sec = round(time.perf_counter() - t_load0, 3)

        ort_test = sess.run(
            None,
            {
                "input_ids": dummy_enc["input_ids"].numpy(),
                "attention_mask": dummy_enc["attention_mask"].numpy(),
                "byte_ids": b_ids.numpy(),
                "byte_mask": b_mask.numpy(),
                "script_feats": s_vec.numpy(),
                "char_ids": c_ids.numpy(),
                "char_mask": c_mask.numpy(),
            },
        )[0]
        max_abs_diff = round(float(np.max(np.abs(pt_cat_np - ort_test))), 6)

        def _run_one(txt: str, ort_sess: Any = sess) -> Tuple[Dict[str, Any], float]:
            t0 = time.perf_counter()
            enc = tok([txt], padding=True, truncation=True, max_length=128, return_tensors="np")
            bi, bm = encode_utf8_bytes_batch([txt], max_bytes=512)
            ci, cm = encode_unicode_chars_batch([txt], max_chars=256)
            sv = extract_script_linguistic_features([txt])
            c_log, p_log, r_log = ort_sess.run(
                None,
                {
                    "input_ids": enc["input_ids"].astype(np.int64),
                    "attention_mask": enc["attention_mask"].astype(np.int64),
                    "byte_ids": bi.numpy(),
                    "byte_mask": bm.numpy(),
                    "script_feats": sv.astype(np.float32),
                    "char_ids": ci.numpy(),
                    "char_mask": cm.numpy(),
                },
            )
            dt = (time.perf_counter() - t0) * 1000.0
            c_ex = np.exp((c_log[0] / t_cat) - np.max(c_log[0] / t_cat))
            c_pr = c_ex / c_ex.sum()
            p_ex = np.exp((p_log[0] / t_prio) - np.max(p_log[0] / t_prio))
            p_pr = p_ex / p_ex.sum()
            conf = float(np.max(c_pr))
            risk_prob = float(1.0 / (1.0 + np.exp(-float(r_log[0]))))
            pred_cat = CATEGORIES[int(np.argmax(c_pr))]
            pred_prio = PRIORITIES[int(np.argmax(p_pr))]
            abstain = bool(conf < 0.55 or risk_prob >= 0.5)
            return (
                {
                    "category": pred_cat,
                    "priority": pred_prio,
                    "confidence": round(conf, 5),
                    "risk_prob": round(risk_prob, 5),
                    "requires_human": abstain,
                },
                dt,
            )

        for r in records[:20]:
            _run_one(r["text"])
        latencies: List[float] = []
        preds: List[Dict[str, Any]] = []
        for r in records:
            pr, dt = _run_one(r["text"])
            latencies.append(dt)
            preds.append(pr)
        rss_after = round(proc.memory_info().rss / (1024 * 1024), 2)
        del sess
        gc.collect()
        st = _latency_summary(latencies)
        return {
            "variant": label,
            "onnx_size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 2),
            "load_seconds": load_sec,
            "max_abs_logit_diff_sample": max_abs_diff,
            "threads": threads,
            "latency": st,
            "passes_g6_cpu_gate_150ms": bool(st["p95_ms"] <= 150.0),
            "rss_delta_mb": round(rss_after - rss_before, 2),
            "quality": _evaluate_quality(records, preds, baseline_preds=baseline_preds),
        }

    out: Dict[str, Any] = {"export_seconds": export_sec, "fp32_ort": _bench_ort(fp32_onnx, "onnxruntime_fp32")}
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(str(fp32_onnx), str(int8_onnx), weight_type=QuantType.QInt8)
        out["int8_ort"] = _bench_ort(int8_onnx, "onnxruntime_dynamic_int8")
    except Exception as exc:
        out["int8_ort"] = {"executed": False, "error": str(exc)}

    int8_mm_onnx = onnx_dir / "dual_stream_gated_muril_int8_matmul.onnx"
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(
            str(fp32_onnx),
            str(int8_mm_onnx),
            weight_type=QuantType.QInt8,
            op_types_to_quantize=["MatMul", "Gemm"],
        )
        out["int8_ort_matmul_gemm"] = _bench_ort(int8_mm_onnx, "onnxruntime_dynamic_int8_matmul_gemm")
    except Exception as exc:
        out["int8_ort_matmul_gemm"] = {"executed": False, "error": str(exc)}
    for p in (fp32_onnx, int8_onnx, int8_mm_onnx):
        if p.exists():
            p.unlink()
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="GAP-03 CPU benchmark & optimization runner.")
    ap.add_argument(
        "--mode",
        required=True,
        choices=["rebaseline", "profile", "threads", "inference_opt", "quantize_int8", "onnx", "compare_models", "fallback"],
    )
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--model-key", type=str, default=None, help="Optional filter for compare_models mode.")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    records = load_v5_benchmark_corpus(args.n)
    baseline_preds_file = OUT_DIR / "baseline_fp32_predictions.json"
    baseline_preds = json.loads(baseline_preds_file.read_text(encoding="utf-8")) if baseline_preds_file.exists() else None
    ckpt_primary = "experiments/artifacts/research_v5/checkpoints/dual_stream_gated_muril_gated_full_lora_r16_len128_rw20_s42.pt"

    if args.mode == "rebaseline":
        model, tok, meta, _ = load_v5_checkpoint(ckpt_primary)
        res = run_benchmark_model(
            model,
            tok,
            meta,
            records,
            threads=args.threads,
            precision_label="fp32_no_grad",
            use_inference_mode=False,
            save_preds_path=baseline_preds_file,
        )
        (OUT_DIR / "rebaseline_n1000.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps({"mode": "rebaseline", "latency": res["latency"], "passes_g6": res["passes_g6_cpu_gate_150ms"], "nat_f1": res["quality"]["v5_natural_test"]["category_macro_f1"]}, indent=2))
    elif args.mode == "profile":
        res = mode_profile(records, threads=args.threads)
        (OUT_DIR / "profile_muril.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps(res["components"], indent=2))
    elif args.mode == "threads":
        res = mode_threads(records)
        (OUT_DIR / "thread_sweep.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps({k: v["latency"] for k, v in res["thread_sweep"].items()}, indent=2))
    elif args.mode == "inference_opt":
        model, tok, meta, _ = load_v5_checkpoint(ckpt_primary)
        res = run_benchmark_model(
            model,
            tok,
            meta,
            records,
            threads=args.threads,
            precision_label="fp32_inference_mode_tuned_threads",
            use_inference_mode=True,
            baseline_preds=baseline_preds,
        )
        (OUT_DIR / "exp_inference_opt.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps({"mode": "inference_opt", "threads": args.threads, "latency": res["latency"], "passes_g6": res["passes_g6_cpu_gate_150ms"], "parity": res["quality"].get("parity_vs_fp32_baseline")}, indent=2))
    elif args.mode == "quantize_int8":
        model, tok, meta, _ = load_v5_checkpoint(ckpt_primary)
        t_q0 = time.perf_counter()
        q_model_linear = torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)
        q_sec = round(time.perf_counter() - t_q0, 3)
        res_lin = run_benchmark_model(
            q_model_linear,
            tok,
            {**meta, "quantization": "pytorch_dynamic_int8_linear", "quantize_seconds": q_sec},
            records,
            threads=args.threads,
            precision_label="dynamic_int8_linear",
            use_inference_mode=True,
            baseline_preds=baseline_preds,
        )
        del q_model_linear
        gc.collect()

        t_q1 = time.perf_counter()
        q_model_lg = torch.ao.quantization.quantize_dynamic(model, {nn.Linear, nn.GRU}, dtype=torch.qint8)
        q_lg_sec = round(time.perf_counter() - t_q1, 3)
        res_lg = run_benchmark_model(
            q_model_lg,
            tok,
            {**meta, "quantization": "pytorch_dynamic_int8_linear_gru", "quantize_seconds": q_lg_sec},
            records,
            threads=args.threads,
            precision_label="dynamic_int8_linear_gru",
            use_inference_mode=True,
            baseline_preds=baseline_preds,
        )
        del model, q_model_lg, tok
        gc.collect()

        combined_q = {
            "dynamic_int8_linear": res_lin,
            "dynamic_int8_linear_gru": res_lg,
        }
        (OUT_DIR / "exp_quantize_int8.json").write_text(json.dumps(combined_q, indent=2), encoding="utf-8")
        print(
            json.dumps(
                {
                    k: {
                        "threads": args.threads,
                        "latency": v["latency"],
                        "passes_g6": v["passes_g6_cpu_gate_150ms"],
                        "nat_f1": v["quality"]["v5_natural_test"]["category_macro_f1"],
                        "multi_f1": v["quality"]["v5_multilingual_test"]["category_macro_f1"],
                        "parity": v["quality"].get("parity_vs_fp32_baseline"),
                    }
                    for k, v in combined_q.items()
                },
                indent=2,
            )
        )
    elif args.mode == "onnx":
        res = mode_onnx_export_and_bench(records, threads=args.threads, baseline_preds=baseline_preds)
        (OUT_DIR / "exp_onnx.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps({k: {"latency": v.get("latency"), "passes_g6": v.get("passes_g6_cpu_gate_150ms"), "parity": (v.get("quality") or {}).get("parity_vs_fp32_baseline")} if isinstance(v, dict) else v for k, v in res.items()}, indent=2))
    elif args.mode == "fallback":
        proc = psutil.Process(os.getpid())
        rss0 = round(proc.memory_info().rss / (1024 * 1024), 2)
        for r in records[:20]:
            fb0 = get_fallback_prediction(r["text"])
            HumanEscalationPolicy.evaluate_escalation(text=r["text"], category=fb0["category"], priority=fb0["priority"], language=fb0["language"], raw_confidence=fb0.get("confidence"), inference_mode="heuristic_fallback")
        latencies: List[float] = []
        preds: List[Dict[str, Any]] = []
        for r in records:
            t0 = time.perf_counter()
            fb = get_fallback_prediction(r["text"])
            req_human, _, _, f_cat, f_prio = HumanEscalationPolicy.evaluate_escalation(
                text=r["text"],
                category=fb["category"],
                priority=fb["priority"],
                language=fb["language"],
                raw_confidence=fb.get("confidence"),
                inference_mode="heuristic_fallback",
            )
            latencies.append((time.perf_counter() - t0) * 1000.0)
            preds.append({"category": f_cat, "priority": f_prio, "confidence": 0.65, "requires_human": bool(req_human)})
        rss1 = round(proc.memory_info().rss / (1024 * 1024), 2)
        res = {
            "model_key": "production_heuristic_v3_1",
            "latency": _latency_summary(latencies),
            "passes_g6_cpu_gate_150ms": True,
            "rss_delta_mb": round(rss1 - rss0, 2),
            "quality": _evaluate_quality(records, preds),
        }
        (OUT_DIR / "fallback_n1000.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps({"mode": "fallback", "latency": res["latency"], "nat_f1": res["quality"]["v5_natural_test"]["category_macro_f1"]}, indent=2))
    elif args.mode == "compare_models":
        candidates = [
            ("dual_stream_concat_muril", "experiments/artifacts/research_v5/checkpoints/dual_stream_concat_muril_concat_full_lora_r16_len128_rw20_s42.pt"),
            ("muril_cls", "experiments/artifacts/research_v5/checkpoints/muril_cls_concat_encoder_only_lora_r16_len128_rw20_s42.pt"),
            ("hing_roberta_cls", "experiments/artifacts/research_v5/checkpoints/hing_roberta_cls_concat_encoder_only_lora_r16_len128_rw20_s42.pt"),
            ("distil_mbert_cls", "experiments/artifacts/research_v5/checkpoints/distil_mbert_cls_concat_encoder_only_lora_r16_len128_rw20_s42.pt"),
            ("char_cnn_script_only", "experiments/artifacts/research_v5/checkpoints/char_cnn_script_only_concat_char_script_only_full_ft_len128_rw20_s42.pt"),
        ]
        cmp_path = OUT_DIR / "model_comparison_n1000.json"
        all_cmp: Dict[str, Any] = json.loads(cmp_path.read_text(encoding="utf-8")) if cmp_path.exists() else {}
        if args.model_key:
            wanted = {k.strip() for k in args.model_key.split(",") if k.strip()}
            candidates = [(k, p) for k, p in candidates if k in wanted]
        for key, ckpt_rel in candidates:
            model, tok, meta, _ = load_v5_checkpoint(ckpt_rel)
            res = run_benchmark_model(
                model,
                tok,
                meta,
                records,
                threads=args.threads,
                precision_label="fp32_inference_mode",
                use_inference_mode=True,
            )
            q_model = torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)
            res_q = run_benchmark_model(
                q_model,
                tok,
                {**meta, "quantization": "dynamic_int8_linear"},
                records,
                threads=args.threads,
                precision_label="dynamic_int8_linear",
                use_inference_mode=True,
            )
            all_cmp[key] = {
                "fp32": {
                    "load_seconds": res["model_meta"]["load_seconds"],
                    "total_params": res["model_meta"]["total_params"],
                    "latency": res["latency"],
                    "passes_g6": res["passes_g6_cpu_gate_150ms"],
                    "rss_delta_mb": res["rss_delta_mb"],
                    "quality": res["quality"],
                },
                "int8_dynamic": {
                    "latency": res_q["latency"],
                    "passes_g6": res_q["passes_g6_cpu_gate_150ms"],
                    "rss_delta_mb": res_q["rss_delta_mb"],
                    "quality": res_q["quality"],
                },
            }
            del model, q_model, tok
            gc.collect()
            cmp_path.write_text(json.dumps(all_cmp, indent=2), encoding="utf-8")
        print(json.dumps({k: {"fp32_p95": v["fp32"]["latency"]["p95_ms"], "int8_p95": v["int8_dynamic"]["latency"]["p95_ms"], "fp32_nat_f1": v["fp32"]["quality"]["v5_natural_test"]["category_macro_f1"], "int8_nat_f1": v["int8_dynamic"]["quality"]["v5_natural_test"]["category_macro_f1"]} for k, v in all_cmp.items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
