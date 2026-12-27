#!/usr/bin/env python3
"""Reproducible CPU inference benchmark (n=200) verifying dynamic padding + ONNX FP32 G6 SLA."""

from __future__ import annotations

import csv
import json
import os
import platform
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnxruntime as ort
import psutil
import torch
from scipy.stats import spearmanr
from transformers import AutoConfig, AutoModel, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from nexus.research_runner import (  # noqa: E402
    ENCODER_REGISTRY,
    ScriptAwareDualStreamClassifier,
    _from_pretrained_safe,
    _load_validated_tokenizer,
    _resolve_hf_source,
    encode_unicode_chars_batch,
    encode_utf8_bytes_batch,
    extract_script_linguistic_features,
    load_jsonl,
)
from src.inference.rules import get_fallback_prediction  # noqa: E402
from src.utils.constants import CATEGORIES, PRIORITIES  # noqa: E402

import tempfile

SCRATCH_ONNX = Path(tempfile.gettempdir()) / "nexus_slm_onnx_bench"


def _stats(lats_ms: list[float], rss_before: float, rss_after: float) -> dict:
    arr = np.asarray(lats_ms, dtype=np.float64)
    total_s = float(arr.sum()) / 1000.0
    return {
        "n_measured": len(lats_ms),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "mean_ms": round(float(arr.mean()), 3),
        "min_ms": round(float(arr.min()), 3),
        "max_ms": round(float(arr.max()), 3),
        "throughput_req_per_sec": round(len(lats_ms) / max(1e-6, total_s), 2),
        "rss_before_mb": round(rss_before, 2),
        "rss_after_mb": round(rss_after, 2),
        "error_rate": 0.0,
        "passes_g6_cpu_150ms": bool(float(np.percentile(arr, 95)) <= 150.0),
    }


def main() -> None:
    torch.set_num_threads(4)
    proc = psutil.Process()
    texts = [r["text"] for r in load_jsonl(PROJECT_ROOT / "data" / "v5" / "natural" / "test.jsonl")[:210]]
    ml_texts = [r["text"] for r in load_jsonl(PROJECT_ROOT / "data" / "v5" / "multilingual" / "test.jsonl")[:50]]
    bench_texts = texts[:160] + ml_texts[:40]
    warmup_texts = texts[160:170]

    # 1. Deterministic fallback HumanEscalationPolicy V3.1 (n=1000 via 5x200)
    fb_lats = []
    rss0 = proc.memory_info().rss / (1024**2)
    for t in warmup_texts:
        get_fallback_prediction(t)
    for _ in range(5):
        for t in bench_texts:
            t0 = time.perf_counter()
            get_fallback_prediction(t)
            fb_lats.append((time.perf_counter() - t0) * 1000.0)
    rss1 = proc.memory_info().rss / (1024**2)
    results: dict = {
        "schema_version": "ultimate_cpu_inference_benchmark_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count_logical": os.cpu_count(),
            "torch_version": torch.__version__,
            "onnxruntime_version": ort.__version__,
            "torch_num_threads": torch.get_num_threads(),
        },
        "fallback_policy_v3_1_n1000": _stats(fb_lats, rss0, rss1),
    }

    # 2. Load MuRIL snapshot locally (dual_stream_gated_muril & encoder_only parity + ONNX FP32)
    muril_repo = ENCODER_REGISTRY["muril"]["repo"]
    src, local_only, rev = _resolve_hf_source(muril_repo, allow_download=False)
    if src is not None:
        tok = _load_validated_tokenizer(AutoTokenizer, src, local_files_only=local_only, revision=rev)
        cfg = _from_pretrained_safe(AutoConfig, src, local_files_only=local_only, revision=rev)
        enc = _from_pretrained_safe(AutoModel, src, local_files_only=local_only, revision=rev)
        enc.float().eval()

        ckpt_path = PROJECT_ROOT / "experiments" / "artifacts" / "research_v5" / "checkpoints" / "dual_stream_gated_muril_gated_full_lora_r16_len128_rw20_s42.pt"
        model = ScriptAwareDualStreamClassifier(
            encoder=enc,
            hidden_size=int(getattr(cfg, "hidden_size", 768)),
            num_categories=len(CATEGORIES),
            num_priorities=len(PRIORITIES),
            fusion_type="gated",
            ablation_mode="full",
            proj_dim=256,
            dropout=0.0,
        ).eval()
        ckpt_loaded = False
        if ckpt_path.exists():
            try:
                blob = torch.load(ckpt_path, map_location="cpu", weights_only=True)
                sd = blob.get("trainable_state_dict") or blob.get("model_state_dict") or {}
                model.load_state_dict(sd, strict=False)
                ckpt_loaded = True
            except Exception:
                ckpt_loaded = False

        diffs = []
        with torch.inference_mode():
            for t in bench_texts[:10]:
                e_tok = tok([t], padding=True, truncation=True, max_length=128, return_tensors="pt")
                sf = torch.tensor(extract_script_linguistic_features([t]), dtype=torch.float32)
                b_f, bm_f = encode_utf8_bytes_batch([t], max_bytes=512)
                c_f, cm_f = encode_unicode_chars_batch([t], max_chars=256)
                out_fixed = model(e_tok["input_ids"], e_tok["attention_mask"], b_f, bm_f, sf, char_ids=c_f, char_mask=cm_f)
                db = min(512, max(16, len(t.encode("utf-8")) + 2))
                dc = min(256, max(16, len(t) + 2))
                b_d, bm_d = encode_utf8_bytes_batch([t], max_bytes=db)
                c_d, cm_d = encode_unicode_chars_batch([t], max_chars=dc)
                out_dyn = model(e_tok["input_ids"], e_tok["attention_mask"], b_d, bm_d, sf, char_ids=c_d, char_mask=cm_d)
                diffs.append(float((out_fixed["cat_logits"] - out_dyn["cat_logits"]).abs().max().item()))

        fixed_lats = []
        rss0 = proc.memory_info().rss / (1024**2)
        with torch.inference_mode():
            for t in warmup_texts[:5]:
                e_tok = tok([t], padding=True, truncation=True, max_length=128, return_tensors="pt")
                sf = torch.tensor(extract_script_linguistic_features([t]), dtype=torch.float32)
                b_f, bm_f = encode_utf8_bytes_batch([t], max_bytes=512)
                c_f, cm_f = encode_unicode_chars_batch([t], max_chars=256)
                model(e_tok["input_ids"], e_tok["attention_mask"], b_f, bm_f, sf, char_ids=c_f, char_mask=cm_f)
            for t in bench_texts[:50]:
                t0 = time.perf_counter()
                e_tok = tok([t], padding=True, truncation=True, max_length=128, return_tensors="pt")
                sf = torch.tensor(extract_script_linguistic_features([t]), dtype=torch.float32)
                b_f, bm_f = encode_utf8_bytes_batch([t], max_bytes=512)
                c_f, cm_f = encode_unicode_chars_batch([t], max_chars=256)
                model(e_tok["input_ids"], e_tok["attention_mask"], b_f, bm_f, sf, char_ids=c_f, char_mask=cm_f)
                fixed_lats.append((time.perf_counter() - t0) * 1000.0)
        rss1 = proc.memory_info().rss / (1024**2)
        results["dual_stream_gated_muril_pytorch_fixed_512_256_n50"] = {**_stats(fixed_lats, rss0, rss1), "checkpoint_state_loaded": ckpt_loaded}

        dyn_lats = []
        rss0 = proc.memory_info().rss / (1024**2)
        with torch.inference_mode():
            for t in warmup_texts:
                e_tok = tok([t], padding=True, truncation=True, max_length=128, return_tensors="pt")
                sf = torch.tensor(extract_script_linguistic_features([t]), dtype=torch.float32)
                b_d, bm_d = encode_utf8_bytes_batch([t], max_bytes=min(512, max(16, len(t.encode("utf-8")) + 2)))
                c_d, cm_d = encode_unicode_chars_batch([t], max_chars=min(256, max(16, len(t) + 2)))
                model(e_tok["input_ids"], e_tok["attention_mask"], b_d, bm_d, sf, char_ids=c_d, char_mask=cm_d)
            for t in bench_texts:
                t0 = time.perf_counter()
                e_tok = tok([t], padding=True, truncation=True, max_length=128, return_tensors="pt")
                sf = torch.tensor(extract_script_linguistic_features([t]), dtype=torch.float32)
                b_d, bm_d = encode_utf8_bytes_batch([t], max_bytes=min(512, max(16, len(t.encode("utf-8")) + 2)))
                c_d, cm_d = encode_unicode_chars_batch([t], max_chars=min(256, max(16, len(t) + 2)))
                model(e_tok["input_ids"], e_tok["attention_mask"], b_d, bm_d, sf, char_ids=c_d, char_mask=cm_d)
                dyn_lats.append((time.perf_counter() - t0) * 1000.0)
        rss1 = proc.memory_info().rss / (1024**2)
        results["dual_stream_gated_muril_pytorch_dynamic_pack_n200"] = {
            **_stats(dyn_lats, rss0, rss1),
            "parity_vs_fixed_512_256_max_abs_logit_diff": round(max(diffs), 6),
        }

        enc_only = ScriptAwareDualStreamClassifier(
            encoder=enc,
            hidden_size=int(getattr(cfg, "hidden_size", 768)),
            num_categories=len(CATEGORIES),
            num_priorities=len(PRIORITIES),
            fusion_type="concat",
            ablation_mode="encoder_only",
            proj_dim=256,
            dropout=0.0,
        ).eval()

        class _EncOnlyWrapper(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, input_ids, attention_mask):
                b0 = torch.zeros((input_ids.shape[0], 1), dtype=torch.long)
                bm0 = torch.zeros((input_ids.shape[0], 1), dtype=torch.float32)
                sf0 = torch.zeros((input_ids.shape[0], 16), dtype=torch.float32)
                o = self.m(input_ids, attention_mask, b0, bm0, sf0, char_ids=b0, char_mask=bm0)
                return o["cat_logits"], o["prio_logits"], o["risk_logit"]

        SCRATCH_ONNX.mkdir(parents=True, exist_ok=True)
        onnx_file = SCRATCH_ONNX / "muril_encoder_only_fp32.onnx"
        wrap = _EncOnlyWrapper(enc_only).eval()
        sample_tok = tok(["Payment failed twice for my order"], padding=True, truncation=True, max_length=128, return_tensors="pt")
        torch.onnx.export(
            wrap,
            (sample_tok["input_ids"], sample_tok["attention_mask"]),
            str(onnx_file),
            input_names=["input_ids", "attention_mask"],
            output_names=["cat_logits", "prio_logits", "risk_logit"],
            dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"}},
            opset_version=17,
            dynamo=False,
        )
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.intra_op_num_threads = 4
        sess = ort.InferenceSession(str(onnx_file), sess_options=so, providers=["CPUExecutionProvider"])

        ort_diffs = []
        ort_agree = 0
        with torch.inference_mode():
            for t in bench_texts[:20]:
                e_pt = tok([t], padding=True, truncation=True, max_length=128, return_tensors="pt")
                c_pt, _, _ = wrap(e_pt["input_ids"], e_pt["attention_mask"])
                c_ort, _, _ = sess.run(None, {"input_ids": e_pt["input_ids"].numpy().astype(np.int64), "attention_mask": e_pt["attention_mask"].numpy().astype(np.int64)})
                ort_diffs.append(float(np.abs(c_pt.numpy() - c_ort).max()))
                if int(np.argmax(c_pt.numpy())) == int(np.argmax(c_ort)):
                    ort_agree += 1

        ort_lats = []
        rss0 = proc.memory_info().rss / (1024**2)
        for t in warmup_texts:
            en = tok([t], padding=True, truncation=True, max_length=128, return_tensors="np")
            sess.run(None, {"input_ids": en["input_ids"].astype(np.int64), "attention_mask": en["attention_mask"].astype(np.int64)})
        for t in bench_texts:
            t0 = time.perf_counter()
            en = tok([t], padding=True, truncation=True, max_length=128, return_tensors="np")
            sess.run(None, {"input_ids": en["input_ids"].astype(np.int64), "attention_mask": en["attention_mask"].astype(np.int64)})
            ort_lats.append((time.perf_counter() - t0) * 1000.0)
        rss1 = proc.memory_info().rss / (1024**2)
        results["muril_encoder_only_onnx_fp32_n200"] = {
            **_stats(ort_lats, rss0, rss1),
            "onnx_size_mb": round(onnx_file.stat().st_size / (1024**2), 2),
            "parity_max_abs_logit_diff": round(max(ort_diffs), 7),
            "parity_argmax_agreement": round(ort_agree / 20.0, 4),
        }

    ml_tr = load_jsonl(PROJECT_ROOT / "data" / "v5" / "multilingual" / "train.jsonl")
    nat_tr = load_jsonl(PROJECT_ROOT / "data" / "v5" / "natural" / "train.jsonl")
    tr_counts = Counter(r["category"] for r in ml_tr)
    tot_counts = Counter(r["category"] for r in (ml_tr + nat_tr))
    pc_csv = PROJECT_ROOT / "evaluation" / "reports" / "final_human_validation_multilingual_closure" / "PER_CLASS_RESULTS.csv"
    spearman_out = {}
    if pc_csv.exists():
        rows = list(csv.DictReader(pc_csv.open(encoding="utf-8")))
        by_model: dict[str, list[tuple[int, int, int, float]]] = {}
        for r in rows:
            m = r.get("candidate") or r.get("model") or "unknown"
            c = r.get("category") or ""
            if c in tr_counts and r.get("f1_mean"):
                by_model.setdefault(m, []).append((tr_counts[c], tot_counts[c], int(r.get("support", 0)), float(r["f1_mean"])))
        for m, pts in by_model.items():
            if len(pts) >= 5:
                ys = [p[3] for p in pts]
                r_ml, p_ml = spearmanr([p[0] for p in pts], ys)
                r_tot, p_tot = spearmanr([p[1] for p in pts], ys)
                r_sup, p_sup = spearmanr([p[2] for p in pts], ys)
                spearman_out[m] = {
                    "n_classes": len(pts),
                    "vs_ml_train_count": {"rho": round(float(r_ml), 4), "p_value": round(float(p_ml), 6)},
                    "vs_total_train_count": {"rho": round(float(r_tot), 4), "p_value": round(float(p_tot), 6)},
                    "vs_ml_test_support": {"rho": round(float(r_sup), 4), "p_value": round(float(p_sup), 6)},
                }
    results["ml_train_class_freq_vs_f1_spearman"] = spearman_out

    out_p = PROJECT_ROOT / "evidence" / "ultimate_completion" / "inference_benchmark_n200.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
