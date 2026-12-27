#!/usr/bin/env python3
"""ONNX FP32 & INT8 dynamic-quantization export + end-to-end CPU ensemble latency benchmark.

Measures ACTUAL end-to-end single-ticket latency including:
  1. Tokenization
  2. ONNX Runtime forward pass (FP32 and INT8 dynamic quantization)
  3. Temperature-scaled softmax + ensemble probability blend
  4. Layer A + Layer B HumanEscalationPolicy V3.1 execution

Compares:
  - Solo muril_cls (s42, real merged LoRA weights) FP32 & INT8
  - Solo hing_roberta_cls (s42, real merged LoRA weights) FP32 & INT8
  - Solo v3_arm3_dapt_mlm_cw035 (s42, real full-FT weights) FP32 & INT8
  - Sequential & 2-thread parallel ensembles (hing_roberta + muril, v3_arm3 + muril)

Also verifies numerical parity vs PyTorch FP32, argmax agreement, disk size, peak RSS,
and Macro-F1 / hr70 critical safety FN preservation on v5_multilingual_test & hr70.
Exports strictly to a temp directory (never commits weights to Git).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import onnxruntime as ort
import psutil
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from sklearn.metrics import f1_score
from transformers import AutoConfig, AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nexus.research_runner import (  # noqa: E402
    ENCODER_REGISTRY,
    ScriptAwareDualStreamClassifier,
    _attach_fp32_lora,
    _from_pretrained_safe,
    _load_validated_tokenizer,
    _resolve_hf_source,
    load_jsonl,
)
from src.inference.policy import HumanEscalationPolicy  # noqa: E402
from src.inference.rules import detect_language  # noqa: E402
from src.utils.constants import CATEGORIES, PRIORITIES  # noqa: E402

OUT_JSON = ROOT / "evidence" / "performance" / "onnx_ensemble_latency_v3.json"
CKPT_ROOT = ROOT / "experiments" / "artifacts" / "research_v5" / "checkpoints"
V3_CKPT_ROOT = ROOT / "experiments" / "artifacts" / "research_v5" / "final_promotion_study_v3" / "checkpoints" / "winner_5seed"


class _EncOnlyExportWrapper(torch.nn.Module):
    def __init__(self, m: ScriptAwareDualStreamClassifier):
        super().__init__()
        self.m = m

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        bsz = input_ids.shape[0]
        b0 = torch.zeros((bsz, 1), dtype=torch.long)
        bm0 = torch.zeros((bsz, 1), dtype=torch.float32)
        sf0 = torch.zeros((bsz, 16), dtype=torch.float32)
        o = self.m(input_ids, attention_mask, b0, bm0, sf0, char_ids=b0, char_mask=bm0)
        return o["cat_logits"], o["prio_logits"], o["risk_logit"]


def _softmax_1d(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = logits.astype(np.float64) / max(0.1, min(10.0, float(temp)))
    z = z - np.max(z)
    ex = np.exp(z)
    return ex / np.sum(ex)


def _export_and_quantize(
    name: str,
    encoder_key: str,
    ckpt_path: Path,
    kind: str,
    max_len: int,
    out_dir: Path,
) -> Dict[str, Any]:
    repo = ENCODER_REGISTRY[encoder_key]["repo"]
    src, local_only, rev = _resolve_hf_source(repo, allow_download=False)
    if not src:
        raise FileNotFoundError(f"HF cache missing for {repo}")
    tok = _load_validated_tokenizer(AutoTokenizer, src, local_files_only=local_only, revision=rev)
    cfg = _from_pretrained_safe(AutoConfig, src, local_files_only=local_only, revision=rev)
    enc = _from_pretrained_safe(AutoModel, src, local_files_only=local_only, revision=rev)
    enc.float()
    if kind == "lora":
        enc = _attach_fp32_lora(enc, repo, r=16, all_proj=True)
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sd = blob.get("trainable_state_dict") or blob.get("model_state_dict") or {}
    t_cat = float(blob.get("temperature_cat", 1.0))
    t_prio = float(blob.get("temperature_prio", 1.0))

    model = ScriptAwareDualStreamClassifier(
        encoder=enc,
        hidden_size=int(getattr(cfg, "hidden_size", 768)),
        num_categories=len(CATEGORIES),
        num_priorities=len(PRIORITIES),
        fusion_type="concat",
        ablation_mode="encoder_only",
        proj_dim=256,
        dropout=0.0,
    )
    model.load_state_dict(sd, strict=False)
    if kind == "lora" and hasattr(model.encoder, "merge_and_unload"):
        model.encoder = model.encoder.merge_and_unload()
    model.eval()

    wrap = _EncOnlyExportWrapper(model).eval()
    fp32_path = out_dir / f"{name}_fp32.onnx"
    int8_path = out_dir / f"{name}_int8.onnx"
    sample = tok(["Mera payment kat gaya par order confirm nahi hua"], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    torch.onnx.export(
        wrap,
        (sample["input_ids"], sample["attention_mask"]),
        str(fp32_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["cat_logits", "prio_logits", "risk_logit"],
        dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"}},
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul"],
    )
    return {
        "name": name,
        "tok": tok,
        "wrap": wrap,
        "fp32_path": fp32_path,
        "int8_path": int8_path,
        "fp32_size_mb": round(fp32_path.stat().st_size / (1024**2), 2),
        "int8_size_mb": round(int8_path.stat().st_size / (1024**2), 2),
        "t_cat": t_cat,
        "t_prio": t_prio,
        "max_len": max_len,
    }


def _make_session(onnx_path: Path, threads: int) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = max(1, int(threads))
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])


def _run_one(sess: ort.InferenceSession, tok: Any, text: str, max_len: int, t_cat: float, t_prio: float) -> Tuple[np.ndarray, np.ndarray, float]:
    enc = tok([text], padding=True, truncation=True, max_length=max_len, return_tensors="np")
    c_l, p_l, r_l = sess.run(
        None,
        {
            "input_ids": enc["input_ids"].astype(np.int64),
            "attention_mask": enc["attention_mask"].astype(np.int64),
        },
    )
    return _softmax_1d(c_l[0], t_cat), _softmax_1d(p_l[0], t_prio), float(1.0 / (1.0 + np.exp(-float(np.clip(r_l.reshape(-1)[0], -30.0, 30.0)))))


def _stats(lats_ms: List[float], rss0: float, rss1: float) -> Dict[str, Any]:
    arr = np.asarray(lats_ms, dtype=np.float64)
    p95 = float(np.percentile(arr, 95))
    return {
        "n_measured": len(lats_ms),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(p95, 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "mean_ms": round(float(arr.mean()), 3),
        "throughput_req_per_sec": round(len(lats_ms) / max(1e-6, float(arr.sum()) / 1000.0), 2),
        "rss_before_mb": round(rss0, 2),
        "rss_after_mb": round(rss1, 2),
        "passes_g6_cpu_150ms": bool(p95 <= 150.0),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="ONNX FP32/INT8 export & end-to-end ensemble CPU latency bench")
    parser.add_argument("--n-bench", type=int, default=120)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path, default=OUT_JSON)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    proc = psutil.Process()
    ml_test = load_jsonl(ROOT / "data" / "v5" / "multilingual" / "test.jsonl")
    nat_test = load_jsonl(ROOT / "data" / "v5" / "natural" / "test.jsonl")
    hr70 = load_jsonl(ROOT / "data" / "evaluation" / "high_risk_challenge_set.jsonl")
    bench_texts = [str(r["text"]) for r in nat_test[:80]] + [str(r["text"]) for r in ml_test[:40]]
    bench_texts = bench_texts[: args.n_bench]
    warmup = [str(r["text"]) for r in nat_test[80:90]]

    specs = [
        ("muril_cls_s42", "muril", CKPT_ROOT / "muril_cls_concat_encoder_only_lora_r16_len128_rw20_s42.pt", "lora", 128),
        ("hing_roberta_cls_s42", "hing_roberta", CKPT_ROOT / "hing_roberta_cls_concat_encoder_only_lora_r16_len128_rw20_s42.pt", "lora", 128),
        ("v3_arm3_dapt_s42", "hing_roberta", V3_CKPT_ROOT / "v3_arm3_dapt_mlm_cw035_s42.pt", "full_ft", 160),
    ]

    report: Dict[str, Any] = {
        "schema_version": "onnx_ensemble_latency_v3",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count_logical": os.cpu_count(),
            "torch_version": torch.__version__,
            "onnxruntime_version": ort.__version__,
            "threads_per_session": args.threads,
        },
        "models": {},
        "ensembles_end_to_end_with_policy": {},
    }

    with tempfile.TemporaryDirectory(prefix="nexus_onnx_v3_") as td:
        out_dir = Path(td)
        exported: Dict[str, Dict[str, Any]] = {}
        sessions: Dict[str, Dict[str, ort.InferenceSession]] = {}

        for name, ek, cp, kind, ml in specs:
            if not cp.exists():
                print(f"SKIP missing {cp}")
                continue
            print(f"Exporting & quantizing {name}...", flush=True)
            info = _export_and_quantize(name, ek, cp, kind, ml, out_dir)
            exported[name] = info
            sessions[name] = {
                "fp32": _make_session(info["fp32_path"], args.threads),
                "int8": _make_session(info["int8_path"], args.threads),
            }

            # Evaluate numerical parity & ml_test Macro-F1 + hr70 FNs for FP32 and INT8 vs PyTorch
            ml_y_true = [str(r["category"]) for r in ml_test]
            pt_preds, pt_logits_sample = [], []
            with torch.inference_mode():
                for i, r in enumerate(ml_test):
                    ep = info["tok"]([str(r["text"])], padding=True, truncation=True, max_length=ml, return_tensors="pt")
                    cl, _, _ = info["wrap"](ep["input_ids"], ep["attention_mask"])
                    arr = cl[0].numpy()
                    pt_preds.append(CATEGORIES[int(np.argmax(arr))])
                    if i < 40:
                        pt_logits_sample.append(arr)
            pt_f1 = round(float(f1_score(ml_y_true, pt_preds, labels=CATEGORIES, average="macro", zero_division=0)), 4)

            m_report: Dict[str, Any] = {
                "fp32_size_mb": info["fp32_size_mb"],
                "int8_size_mb": info["int8_size_mb"],
                "pytorch_fp32_ml_test_macro_f1": pt_f1,
            }

            for prec in ("fp32", "int8"):
                sess = sessions[name][prec]
                diffs, agree, ml_preds = [], 0, []
                for i, r in enumerate(ml_test):
                    enc = info["tok"]([str(r["text"])], padding=True, truncation=True, max_length=ml, return_tensors="np")
                    c_l, _, _ = sess.run(None, {"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)})
                    yp = CATEGORIES[int(np.argmax(c_l[0]))]
                    ml_preds.append(yp)
                    if i < 40:
                        diffs.append(float(np.abs(pt_logits_sample[i] - c_l[0]).max()))
                        if yp == pt_preds[i]:
                            agree += 1
                # End-to-end latency incl. tokenization + softmax + Layer A+B policy
                for wt in warmup:
                    cp_p, pp_p, rp_p = _run_one(sess, info["tok"], wt, ml, info["t_cat"], info["t_prio"])
                    HumanEscalationPolicy.evaluate_layered_escalation(
                        text=wt, category=CATEGORIES[int(np.argmax(cp_p))], priority=PRIORITIES[int(np.argmax(pp_p))],
                        language=detect_language(wt), raw_confidence=float(np.max(cp_p)), inference_mode="neural",
                        model_requires_human=bool(rp_p >= 0.5),
                    )
                lats = []
                r0 = proc.memory_info().rss / (1024**2)
                for txt in bench_texts:
                    t0 = time.perf_counter()
                    cp_p, pp_p, rp_p = _run_one(sess, info["tok"], txt, ml, info["t_cat"], info["t_prio"])
                    HumanEscalationPolicy.evaluate_layered_escalation(
                        text=txt, category=CATEGORIES[int(np.argmax(cp_p))], priority=PRIORITIES[int(np.argmax(pp_p))],
                        language=detect_language(txt), raw_confidence=float(np.max(cp_p)), inference_mode="neural",
                        model_requires_human=bool(rp_p >= 0.5),
                    )
                    lats.append((time.perf_counter() - t0) * 1000.0)
                r1 = proc.memory_info().rss / (1024**2)

                # hr70 safety check with policy ON
                hr_fn = 0
                for r in hr70:
                    txt = str(r["text"])
                    cp_p, pp_p, rp_p = _run_one(sess, info["tok"], txt, ml, info["t_cat"], info["t_prio"])
                    res = HumanEscalationPolicy.evaluate_layered_escalation(
                        text=txt, category=CATEGORIES[int(np.argmax(cp_p))], priority=PRIORITIES[int(np.argmax(pp_p))],
                        language=detect_language(txt), raw_confidence=float(np.max(cp_p)), inference_mode="neural",
                        model_requires_human=bool(rp_p >= 0.5),
                    )
                    if bool(r.get("requires_human")) and not bool(res["requires_human"]):
                        hr_fn += 1

                m_report[prec] = {
                    **_stats(lats, r0, r1),
                    "ml_test_macro_f1": round(float(f1_score(ml_y_true, ml_preds, labels=CATEGORIES, average="macro", zero_division=0)), 4),
                    "parity_max_abs_logit_diff_n40": round(max(diffs), 6),
                    "parity_argmax_agreement_n40": round(agree / 40.0, 4),
                    "hr70_fn_policy_on": hr_fn,
                }
                print(
                    f"  {name} [{prec}] | size={m_report[prec+'_size_mb']}MB | "
                    f"F1={m_report[prec]['ml_test_macro_f1']:.4f} (PT={pt_f1:.4f}) | "
                    f"agree={m_report[prec]['parity_argmax_agreement_n40']:.3f} | "
                    f"P50={m_report[prec]['p50_ms']}ms P95={m_report[prec]['p95_ms']}ms | hr70_fn={hr_fn}",
                    flush=True,
                )
            report["models"][name] = m_report
            # Free PyTorch model copy to lower RSS during ensemble benchmark
            del info["wrap"]

        # Benchmark end-to-end 2-model ensembles (sequential & 2-thread parallel) for FP32 & INT8
        pairs = [
            ("hing_roberta_plus_muril", "hing_roberta_cls_s42", "muril_cls_s42"),
            ("v3_arm3_plus_muril", "v3_arm3_dapt_s42", "muril_cls_s42"),
        ]
        for label, m1, m2 in pairs:
            if m1 not in sessions or m2 not in sessions:
                continue
            i1, i2 = exported[m1], exported[m2]
            for prec in ("fp32", "int8"):
                for mode in ("sequential", "parallel_2t"):
                    s1 = sessions[m1][prec] if mode == "sequential" else _make_session(i1[f"{prec}_path"], max(1, args.threads // 2))
                    s2 = sessions[m2][prec] if mode == "sequential" else _make_session(i2[f"{prec}_path"], max(1, args.threads // 2))

                    def _exec(txt: str, ex: ThreadPoolExecutor | None = None) -> Tuple[str, float, bool]:
                        if ex is None:
                            c1, p1, r1 = _run_one(s1, i1["tok"], txt, i1["max_len"], i1["t_cat"], i1["t_prio"])
                            c2, p2, r2 = _run_one(s2, i2["tok"], txt, i2["max_len"], i2["t_cat"], i2["t_prio"])
                        else:
                            f1 = ex.submit(_run_one, s1, i1["tok"], txt, i1["max_len"], i1["t_cat"], i1["t_prio"])
                            f2 = ex.submit(_run_one, s2, i2["tok"], txt, i2["max_len"], i2["t_cat"], i2["t_prio"])
                            c1, p1, r1 = f1.result()
                            c2, p2, r2 = f2.result()
                        cb = 0.5 * (c1 + c2)
                        pb = 0.5 * (p1 + p2)
                        rb = 0.5 * (r1 + r2)
                        cat = CATEGORIES[int(np.argmax(cb))]
                        conf = float(np.max(cb))
                        res = HumanEscalationPolicy.evaluate_layered_escalation(
                            text=txt, category=cat, priority=PRIORITIES[int(np.argmax(pb))],
                            language=detect_language(txt), raw_confidence=conf, inference_mode="neural",
                            model_requires_human=bool(rb >= 0.5),
                        )
                        return cat, conf, bool(res["requires_human"])

                    r0 = proc.memory_info().rss / (1024**2)
                    lats = []
                    if mode == "parallel_2t":
                        with ThreadPoolExecutor(max_workers=2) as ex:
                            for wt in warmup:
                                _exec(wt, ex)
                            for txt in bench_texts:
                                t0 = time.perf_counter()
                                _exec(txt, ex)
                                lats.append((time.perf_counter() - t0) * 1000.0)
                    else:
                        for wt in warmup:
                            _exec(wt, None)
                        for txt in bench_texts:
                            t0 = time.perf_counter()
                            _exec(txt, None)
                            lats.append((time.perf_counter() - t0) * 1000.0)
                    r1 = proc.memory_info().rss / (1024**2)

                    # ml_test Macro-F1 and hr70 FN for this exact quantized/FP32 ensemble
                    yp_ml = []
                    for r in ml_test:
                        c_out, _, _ = _exec(str(r["text"]), None)
                        yp_ml.append(c_out)
                    ml_f1 = round(float(f1_score([str(r["category"]) for r in ml_test], yp_ml, labels=CATEGORIES, average="macro", zero_division=0)), 4)

                    hr_fn = 0
                    for r in hr70:
                        _, _, esc = _exec(str(r["text"]), None)
                        if bool(r.get("requires_human")) and not esc:
                            hr_fn += 1

                    key = f"{label}__{prec}__{mode}"
                    st = _stats(lats, r0, r1)
                    st.update({
                        "combined_disk_mb": round(i1[f"{prec}_size_mb"] + i2[f"{prec}_size_mb"], 2),
                        "ml_test_macro_f1_s42": ml_f1,
                        "hr70_fn_policy_on": hr_fn,
                    })
                    report["ensembles_end_to_end_with_policy"][key] = st
                    print(
                        f"  ENS {key:48s} | {st['combined_disk_mb']}MB | F1={ml_f1:.4f} | "
                        f"P50={st['p50_ms']}ms P95={st['p95_ms']}ms P99={st['p99_ms']}ms | "
                        f"G6={'PASS' if st['passes_g6_cpu_150ms'] else 'FAIL'} | hr70_fn={hr_fn}",
                        flush=True,
                    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
