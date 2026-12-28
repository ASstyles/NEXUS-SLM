#!/usr/bin/env python3
"""Profile, optimize, and benchmark the EXACT 3-component ensemble (`v3_arm3 + muril + tfidf_norm_lr`).

Key improvements over v4 benchmark:
  1. Stage-by-stage latency breakdown (norm, TF-IDF, tokenization, ONNX A, ONNX B, blend/cal,
     Layer A, Layer B, JSON serialization).
  2. Eliminates duplicate ~1 GB ORT sessions (fixes 4.35 GB RSS bloat).
  3. Tunes ORT SessionOptions (`ORT_ENABLE_ALL`, `ORT_SEQUENTIAL`, `allow_spinning=0`, thread sweep).
  4. Evaluates exact 3-way ensemble under:
     - FP32 + FP32 (tuned ORT, fast sparse-dot TF-IDF)
     - Mixed precision: `v3_arm3` INT8 (`per_channel=True`) + `muril` FP32 (avoids MuRIL INT8 collapse)
     - Selective / per-channel INT8 on `muril` (tested honestly with F1, ECE, parity & HR70 checks)
     - Sequential AND parallel 2-thread execution
  5. Benchmarks winning config on `n=1000` warm requests (3 repeats) + concurrency (1/4/8 workers).

Exports strictly to a temp directory; never commits binary weights to Git.
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort
import psutil
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from scipy.optimize import minimize_scalar
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import FeatureUnion

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.benchmark.run_onnx_ensemble_latency import (  # noqa: E402
    CKPT_ROOT,
    V3_CKPT_ROOT,
    _export_and_quantize,
    _softmax_1d,
)
from scripts.research.run_multilingual_classical_and_norm_ablations import (  # noqa: E402
    norm_unicode_and_hinglish,
)
from src.inference.policy import HumanEscalationPolicy  # noqa: E402
from src.inference.rules import detect_language  # noqa: E402
from src.inference.semantic_risk import get_semantic_risk_detector  # noqa: E402
from src.utils.constants import CATEGORIES, PRIORITIES  # noqa: E402

OUT_JSON = ROOT / "evidence" / "performance" / "onnx_3way_optimization_v5.json"
CAT_TO_IDX = {c: i for i, c in enumerate(CATEGORIES)}
PRIO_TO_IDX = {p: i for i, p in enumerate(PRIORITIES)}


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _make_tuned_session(onnx_path: Path, threads: int, *, allow_spinning: bool = False) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, int(threads))
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.add_session_config_entry("session.intra_op.allow_spinning", "1" if allow_spinning else "0")
    opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])


def _quantize_per_channel(fp32_path: Path, out_path: Path, *, op_types: Optional[List[str]] = None) -> Path:
    kwargs: Dict[str, Any] = {
        "model_input": str(fp32_path),
        "model_output": str(out_path),
        "weight_type": QuantType.QInt8,
        "per_channel": True,
    }
    if op_types is not None:
        kwargs["op_types_to_quantize"] = op_types
    quantize_dynamic(**kwargs)
    return out_path


def _fit_fast_tfidf() -> Dict[str, Any]:
    """Fit TF-IDF Word+Char LR & expose direct CSR linear weights for low-overhead single-row inference."""
    nat_tr = _load_jsonl(ROOT / "data" / "v5" / "natural" / "train.jsonl")
    ml_tr = _load_jsonl(ROOT / "data" / "v5" / "multilingual" / "train.jsonl")
    tr = list(nat_tr) + list(ml_tr) * 3
    x_tr = [norm_unicode_and_hinglish(str(r["text"])) for r in tr]
    y_cat = [str(r["category"]) for r in tr]
    y_prio = [str(r["priority"]) for r in tr]

    t0 = time.perf_counter()
    fu = FeatureUnion([
        ("w", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1, max_features=45000)),
        ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=1, max_features=75000)),
    ])
    x_mat = fu.fit_transform(x_tr)
    clf_c = LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced", random_state=42).fit(x_mat, y_cat)
    clf_p = LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced", random_state=42).fit(x_mat, y_prio)
    fit_s = time.perf_counter() - t0

    w_vec = fu.transformer_list[0][1]
    c_vec = fu.transformer_list[1][1]
    w_dim = len(w_vec.vocabulary_)
    cat_cols = np.asarray([CAT_TO_IDX[str(c)] for c in clf_c.classes_], dtype=np.int64)
    prio_cols = np.asarray([PRIO_TO_IDX[str(p)] for p in clf_p.classes_], dtype=np.int64)
    # Split linear weights into word & char blocks so we avoid scipy.sparse.hstack per single ticket!
    wc_t = np.ascontiguousarray(clf_c.coef_[:, :w_dim].T, dtype=np.float64)
    cc_t = np.ascontiguousarray(clf_c.coef_[:, w_dim:].T, dtype=np.float64)
    bc = np.ascontiguousarray(clf_c.intercept_, dtype=np.float64)
    wp_t = np.ascontiguousarray(clf_p.coef_[:, :w_dim].T, dtype=np.float64)
    cp_t = np.ascontiguousarray(clf_p.coef_[:, w_dim:].T, dtype=np.float64)
    bp = np.ascontiguousarray(clf_p.intercept_, dtype=np.float64)

    def _predict_fast(norm_text: str) -> Tuple[np.ndarray, np.ndarray]:
        xw = w_vec.transform([norm_text])
        xc = c_vec.transform([norm_text])
        zc = np.asarray(xw.dot(wc_t) + xc.dot(cc_t) + bc, dtype=np.float64).reshape(-1)
        zp = np.asarray(xw.dot(wp_t) + xc.dot(cp_t) + bp, dtype=np.float64).reshape(-1)
        zc -= np.max(zc)
        zp -= np.max(zp)
        ec = np.exp(zc)
        ep = np.exp(zp)
        cp_out = np.zeros(len(CATEGORIES), dtype=np.float64)
        pp_out = np.zeros(len(PRIORITIES), dtype=np.float64)
        cp_out[cat_cols] = ec / np.sum(ec)
        pp_out[prio_cols] = ep / np.sum(ep)
        return cp_out, pp_out

    return {"fu": fu, "clf_c": clf_c, "clf_p": clf_p, "predict_fast": _predict_fast, "fit_sec": round(fit_s, 3)}


def _fit_temp(logits: np.ndarray, y: np.ndarray, *, l2_lambda: float = 0.0) -> float:
    def nll(t: float) -> float:
        z = logits / t
        z -= np.max(z, axis=1, keepdims=True)
        ex = np.exp(z)
        p = ex / np.sum(ex, axis=1, keepdims=True)
        return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0)))) + l2_lambda * (np.log(t) ** 2)

    res = minimize_scalar(nll, bounds=(0.25, 4.0), method="bounded")
    return float(res.x) if res.success else 1.0


def _collect_logits(sess: ort.InferenceSession, tok: Any, max_len: int, rows: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    cl, pl, rl = [], [], []
    for r in rows:
        enc = tok([str(r["text"])], padding=True, truncation=True, max_length=max_len, return_tensors="np")
        out = sess.run(None, {"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)})
        cl.append(out[0][0])
        pl.append(out[1][0])
        rl.append(float(out[2].reshape(-1)[0]))
    return np.asarray(cl, dtype=np.float64), np.asarray(pl, dtype=np.float64), np.asarray(rl, dtype=np.float64)


def _ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    confs = np.max(probs, axis=1)
    accs = (np.argmax(probs, axis=1) == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    v = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (confs >= lo) & (confs <= hi if i == n_bins - 1 else confs < hi)
        if np.any(m):
            v += (float(np.sum(m)) / len(y)) * abs(float(np.mean(accs[m])) - float(np.mean(confs[m])))
    return round(v, 4)


def _pct_stats(times_ms: List[float]) -> Dict[str, Any]:
    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
        "throughput_req_per_sec": round(float(1000.0 / np.mean(arr)), 2),
        "passes_g6_cpu_150ms": bool(float(np.percentile(arr, 95)) <= 150.0),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-sweep", type=int, default=120)
    ap.add_argument("--n-final", type=int, default=1000)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=20)
    args = ap.parse_args()

    proc = psutil.Process()
    nat_test = _load_jsonl(ROOT / "data" / "v5" / "natural" / "test.jsonl")
    ml_test = _load_jsonl(ROOT / "data" / "v5" / "multilingual" / "test.jsonl")
    ml_cal = _load_jsonl(ROOT / "data" / "v5" / "multilingual" / "cal.jsonl")
    nat_cal = _load_jsonl(ROOT / "data" / "v5" / "natural" / "cal.jsonl")
    hr70 = _load_jsonl(ROOT / "data" / "evaluation" / "high_risk_challenge_set.jsonl")

    # Build representative 1,000-ticket stream (~75% natural, ~25% multilingual EN/HI/HG)
    pool_texts = [str(r["text"]) for r in nat_test] + [str(r["text"]) for r in ml_test]
    stream_1000 = [pool_texts[i % len(pool_texts)] for i in range(args.n_final)]
    stream_sweep = stream_1000[: args.n_sweep]

    y_ml_cal = np.asarray([CAT_TO_IDX[str(r["category"])] for r in ml_cal], dtype=np.int64)
    y_nat_cal = np.asarray([CAT_TO_IDX[str(r["category"])] for r in nat_cal], dtype=np.int64)
    y_ml_test = np.asarray([CAT_TO_IDX[str(r["category"])] for r in ml_test], dtype=np.int64)
    y_ml_str = [str(r["category"]) for r in ml_test]
    present_ml = sorted(set(y_ml_str))

    # Warm Layer B detector once (matches live FastAPI singleton)
    detector = get_semantic_risk_detector()
    _ = detector.score("warm up ticket")

    tfidf = _fit_fast_tfidf()
    print(f"Fitted fast split-block TF-IDF LR in {tfidf['fit_sec']}s")

    # Precompute TF-IDF probs for calibration & test quality
    tf_nc = np.log(np.clip([tfidf["predict_fast"](norm_unicode_and_hinglish(str(r["text"])))[0] for r in nat_cal], 1e-12, 1.0))
    tf_mc = np.log(np.clip([tfidf["predict_fast"](norm_unicode_and_hinglish(str(r["text"])))[0] for r in ml_cal], 1e-12, 1.0))
    tf_mt = np.log(np.clip([tfidf["predict_fast"](norm_unicode_and_hinglish(str(r["text"])))[0] for r in ml_test], 1e-12, 1.0))
    tf_hr = [tfidf["predict_fast"](norm_unicode_and_hinglish(str(r["text"]))) for r in hr70]
    t_tf_ml = _fit_temp(tf_mc, y_ml_cal, l2_lambda=0.05)

    with tempfile.TemporaryDirectory(prefix="nexus_onnx_v5_") as td:
        tmp = Path(td)
        v3 = _export_and_quantize("v3_arm3_dapt_s42", "hing_roberta", V3_CKPT_ROOT / "v3_arm3_dapt_mlm_cw035_s42.pt", "full_ft", 160, tmp)
        mu = _export_and_quantize("muril_cls_s42", "muril", CKPT_ROOT / "muril_cls_concat_encoder_only_lora_r16_len128_rw20_s42.pt", "lora", 128, tmp)
        v3_tok, mu_tok = v3["tok"], mu["tok"]
        v3_fp32, mu_fp32 = v3["fp32_path"], mu["fp32_path"]
        # Remove default non-per-channel dynamic int8 immediately; test per-channel QInt8 cleanly
        v3["int8_path"].unlink(missing_ok=True)
        mu["int8_path"].unlink(missing_ok=True)
        del v3["wrap"], mu["wrap"]
        gc.collect()

        v3_int8_pc = _quantize_per_channel(v3_fp32, tmp / "v3_int8_pc.onnx", op_types=["MatMul", "Gemm"])
        mu_int8_pc = _quantize_per_channel(mu_fp32, tmp / "mu_int8_pc.onnx", op_types=["MatMul", "Gemm"])

        disk_mb = {
            "v3_fp32": round(v3_fp32.stat().st_size / (1024**2), 2),
            "v3_int8_pc_matmul": round(v3_int8_pc.stat().st_size / (1024**2), 2),
            "mu_fp32": round(mu_fp32.stat().st_size / (1024**2), 2),
            "mu_int8_pc_matmul": round(mu_int8_pc.stat().st_size / (1024**2), 2),
        }
        print("Artifact sizes (MB):", disk_mb)

        def _eval_3way_quality(v3_path: Path, mu_path: Path, name: str) -> Dict[str, Any]:
            sv = _make_tuned_session(v3_path, 4)
            sm = _make_tuned_session(mu_path, 4)
            v3_mc, _, _ = _collect_logits(sv, v3_tok, 160, ml_cal)
            v3_nc, _, _ = _collect_logits(sv, v3_tok, 160, nat_cal)
            v3_mt, _, _ = _collect_logits(sv, v3_tok, 160, ml_test)
            v3_hr_c, v3_hr_p, v3_hr_r = _collect_logits(sv, v3_tok, 160, hr70)

            mu_mc, _, _ = _collect_logits(sm, mu_tok, 128, ml_cal)
            mu_nc, _, _ = _collect_logits(sm, mu_tok, 128, nat_cal)
            mu_mt, _, _ = _collect_logits(sm, mu_tok, 128, ml_test)
            mu_hr_c, mu_hr_p, mu_hr_r = _collect_logits(sm, mu_tok, 128, hr70)
            del sv, sm
            gc.collect()

            tv = _fit_temp(v3_mc, y_ml_cal)
            tm = _fit_temp(mu_mc, y_ml_cal)
            tv_n = _fit_temp(v3_nc, y_nat_cal)
            tm_n = _fit_temp(mu_nc, y_nat_cal)

            def _blend_mat(zv: np.ndarray, zm: np.ndarray, zt: np.ndarray, t1: float, t2: float, t3: float) -> np.ndarray:
                def _sm(z: np.ndarray, t: float) -> np.ndarray:
                    zs = z / t
                    zs -= np.max(zs, axis=1, keepdims=True)
                    ex = np.exp(zs)
                    return ex / np.sum(ex, axis=1, keepdims=True)

                p = 0.40 * _sm(zv, t1) + 0.40 * _sm(zm, t2) + 0.20 * _sm(zt, t3)
                return p / np.sum(p, axis=1, keepdims=True)

            p_cal_pool = np.vstack([
                _blend_mat(v3_nc, mu_nc, tf_nc, tv_n, tm_n, 1.0),
                _blend_mat(v3_mc, mu_mc, tf_mc, tv, tm, t_tf_ml),
            ])
            t_ens_pool = _fit_temp(np.log(np.clip(p_cal_pool, 1e-12, 1.0)), np.concatenate([y_nat_cal, y_ml_cal]))
            t_ens_ml = _fit_temp(np.log(np.clip(_blend_mat(v3_mc, mu_mc, tf_mc, tv, tm, t_tf_ml), 1e-12, 1.0)), y_ml_cal)

            p_mt_raw = _blend_mat(v3_mt, mu_mt, tf_mt, tv, tm, t_tf_ml)
            p_mt_pool = np.exp(np.log(np.clip(p_mt_raw, 1e-12, 1.0)) / t_ens_pool)
            p_mt_pool /= np.sum(p_mt_pool, axis=1, keepdims=True)
            p_mt_ml = np.exp(np.log(np.clip(p_mt_raw, 1e-12, 1.0)) / t_ens_ml)
            p_mt_ml /= np.sum(p_mt_ml, axis=1, keepdims=True)

            preds = [CATEGORIES[int(i)] for i in np.argmax(p_mt_pool, axis=1)]
            f1_ml = float(f1_score(y_ml_str, preds, labels=present_ml, average="macro", zero_division=0))

            # HR70 safety check
            fn_on = 0
            for i, r in enumerate(hr70):
                cp = 0.40 * _softmax_1d(v3_hr_c[i], tv) + 0.40 * _softmax_1d(mu_hr_c[i], tm) + 0.20 * tf_hr[i][0]
                pp = 0.40 * _softmax_1d(v3_hr_p[i], 1.0) + 0.40 * _softmax_1d(mu_hr_p[i], 1.0) + 0.20 * tf_hr[i][1]
                cp /= np.sum(cp)
                pp /= np.sum(pp)
                rp = 0.5 * (1.0 / (1.0 + np.exp(-float(np.clip(v3_hr_r[i], -30, 30))))) + 0.5 * (1.0 / (1.0 + np.exp(-float(np.clip(mu_hr_r[i], -30, 30)))))
                dec = HumanEscalationPolicy.evaluate_layered_escalation(
                    text=str(r["text"]),
                    category=CATEGORIES[int(np.argmax(cp))],
                    priority=PRIORITIES[int(np.argmax(pp))],
                    language=detect_language(str(r["text"])),
                    raw_confidence=float(np.max(cp)),
                    is_parse_error=False,
                    inference_mode="onnx_3way_ensemble",
                    model_requires_human=(rp >= 0.5),
                    enforce_devanagari_fallback=True,
                    semantic_detector=detector,
                )
                if bool(r.get("requires_human")) and not bool(dec["requires_human"]):
                    fn_on += 1

            out = {
                "ml_test_macro_f1_s42": round(f1_ml, 4),
                "ml_test_ece_raw_blend_s42": _ece(p_mt_raw, y_ml_test),
                "ml_test_ece_ens_ml_cal_s42": _ece(p_mt_ml, y_ml_test),
                "ml_test_ece_ens_pooled_cal_s42": _ece(p_mt_pool, y_ml_test),
                "t_v3_ml": round(tv, 4),
                "t_mu_ml": round(tm, 4),
                "t_tf_ml": round(t_tf_ml, 4),
                "t_ens_ml": round(t_ens_ml, 4),
                "t_ens_pooled": round(t_ens_pool, 4),
                "hr70_fn_policy_on": fn_on,
                "combined_disk_mb": round((v3_path.stat().st_size + mu_path.stat().st_size) / (1024**2), 2),
            }
            print(f"[quality] {name:30s} F1={out['ml_test_macro_f1_s42']} ECE_pool={out['ml_test_ece_ens_pooled_cal_s42']} ECE_ml={out['ml_test_ece_ens_ml_cal_s42']} HR70_FN={fn_on}")
            return out

        qual_fp32 = _eval_3way_quality(v3_fp32, mu_fp32, "fp32_fp32")
        qual_mixed = _eval_3way_quality(v3_int8_pc, mu_fp32, "v3_int8pc_mu_fp32")
        qual_both_int8 = _eval_3way_quality(v3_int8_pc, mu_int8_pc, "both_int8pc_matmul")

        def _bench_cfg(name: str, v3_path: Path, mu_path: Path, threads: int, mode: str, texts: List[str], *, qual: Dict[str, Any], profile: bool = False) -> Dict[str, Any]:
            sv = _make_tuned_session(v3_path, threads if mode == "sequential" else max(1, threads // 2), allow_spinning=False)
            sm = _make_tuned_session(mu_path, threads if mode == "sequential" else max(1, threads // 2), allow_spinning=False)
            t1, t2, te = qual["t_v3_ml"], qual["t_mu_ml"], qual["t_ens_pooled"]
            pool = ThreadPoolExecutor(max_workers=2) if mode == "parallel_2t" else None

            stage_times: Dict[str, List[float]] = {k: [] for k in ("norm", "tfidf", "tok_v3", "ort_v3", "tok_mu", "ort_mu", "blend_cal", "policy_ab", "json_ser")}

            def _run_one(txt: str, collect_stages: bool = False) -> str:
                if collect_stages:
                    s0 = time.perf_counter()
                    nt = norm_unicode_and_hinglish(txt)
                    s1 = time.perf_counter()
                    tf_c, tf_p = tfidf["predict_fast"](nt)
                    s2 = time.perf_counter()
                    e1 = v3_tok([txt], padding=True, truncation=True, max_length=160, return_tensors="np")
                    s3 = time.perf_counter()
                    o1 = sv.run(None, {"input_ids": e1["input_ids"].astype(np.int64), "attention_mask": e1["attention_mask"].astype(np.int64)})
                    s4 = time.perf_counter()
                    e2 = mu_tok([txt], padding=True, truncation=True, max_length=128, return_tensors="np")
                    s5 = time.perf_counter()
                    o2 = sm.run(None, {"input_ids": e2["input_ids"].astype(np.int64), "attention_mask": e2["attention_mask"].astype(np.int64)})
                    s6 = time.perf_counter()
                    cp = 0.40 * _softmax_1d(o1[0][0], t1) + 0.40 * _softmax_1d(o2[0][0], t2) + 0.20 * tf_c
                    cp = _softmax_1d(np.log(np.clip(cp, 1e-12, 1.0)), te)
                    pp = 0.40 * _softmax_1d(o1[1][0], 1.0) + 0.40 * _softmax_1d(o2[1][0], 1.0) + 0.20 * tf_p
                    pp /= np.sum(pp)
                    rp = 0.5 * (1.0 / (1.0 + np.exp(-float(np.clip(o1[2].reshape(-1)[0], -30, 30))))) + 0.5 * (1.0 / (1.0 + np.exp(-float(np.clip(o2[2].reshape(-1)[0], -30, 30)))))
                    s7 = time.perf_counter()
                    lang = detect_language(txt)
                    dec = HumanEscalationPolicy.evaluate_layered_escalation(
                        text=txt, category=CATEGORIES[int(np.argmax(cp))], priority=PRIORITIES[int(np.argmax(pp))],
                        language=lang, raw_confidence=float(np.max(cp)), is_parse_error=False,
                        inference_mode="onnx_3way_ensemble", model_requires_human=(rp >= 0.5),
                        enforce_devanagari_fallback=True, semantic_detector=detector,
                    )
                    s8 = time.perf_counter()
                    payload = json.dumps({"category": CATEGORIES[int(np.argmax(cp))], "priority": PRIORITIES[int(np.argmax(pp))], "language": lang, "confidence": round(float(np.max(cp)), 4), "requires_human": bool(dec["requires_human"]), "reason_code": dec["escalation_reason"]})
                    s9 = time.perf_counter()
                    stage_times["norm"].append((s1 - s0) * 1000)
                    stage_times["tfidf"].append((s2 - s1) * 1000)
                    stage_times["tok_v3"].append((s3 - s2) * 1000)
                    stage_times["ort_v3"].append((s4 - s3) * 1000)
                    stage_times["tok_mu"].append((s5 - s4) * 1000)
                    stage_times["ort_mu"].append((s6 - s5) * 1000)
                    stage_times["blend_cal"].append((s7 - s6) * 1000)
                    stage_times["policy_ab"].append((s8 - s7) * 1000)
                    stage_times["json_ser"].append((s9 - s8) * 1000)
                    return payload

                if pool is not None:
                    def _call(sess: ort.InferenceSession, tk: Any, ml: int):
                        e = tk([txt], padding=True, truncation=True, max_length=ml, return_tensors="np")
                        return sess.run(None, {"input_ids": e["input_ids"].astype(np.int64), "attention_mask": e["attention_mask"].astype(np.int64)})

                    f1 = pool.submit(_call, sv, v3_tok, 160)
                    f2 = pool.submit(_call, sm, mu_tok, 128)
                    tf_c, tf_p = tfidf["predict_fast"](norm_unicode_and_hinglish(txt))
                    o1 = f1.result()
                    o2 = f2.result()
                else:
                    tf_c, tf_p = tfidf["predict_fast"](norm_unicode_and_hinglish(txt))
                    e1 = v3_tok([txt], padding=True, truncation=True, max_length=160, return_tensors="np")
                    o1 = sv.run(None, {"input_ids": e1["input_ids"].astype(np.int64), "attention_mask": e1["attention_mask"].astype(np.int64)})
                    e2 = mu_tok([txt], padding=True, truncation=True, max_length=128, return_tensors="np")
                    o2 = sm.run(None, {"input_ids": e2["input_ids"].astype(np.int64), "attention_mask": e2["attention_mask"].astype(np.int64)})
                cp = 0.40 * _softmax_1d(o1[0][0], t1) + 0.40 * _softmax_1d(o2[0][0], t2) + 0.20 * tf_c
                cp = _softmax_1d(np.log(np.clip(cp, 1e-12, 1.0)), te)
                pp = 0.40 * _softmax_1d(o1[1][0], 1.0) + 0.40 * _softmax_1d(o2[1][0], 1.0) + 0.20 * tf_p
                pp /= np.sum(pp)
                rp = 0.5 * (1.0 / (1.0 + np.exp(-float(np.clip(o1[2].reshape(-1)[0], -30, 30))))) + 0.5 * (1.0 / (1.0 + np.exp(-float(np.clip(o2[2].reshape(-1)[0], -30, 30)))))
                lang = detect_language(txt)
                dec = HumanEscalationPolicy.evaluate_layered_escalation(
                    text=txt, category=CATEGORIES[int(np.argmax(cp))], priority=PRIORITIES[int(np.argmax(pp))],
                    language=lang, raw_confidence=float(np.max(cp)), is_parse_error=False,
                    inference_mode="onnx_3way_ensemble", model_requires_human=(rp >= 0.5),
                    enforce_devanagari_fallback=True, semantic_detector=detector,
                )
                return json.dumps({"category": CATEGORIES[int(np.argmax(cp))], "priority": PRIORITIES[int(np.argmax(pp))], "language": lang, "confidence": round(float(np.max(cp)), 4), "requires_human": bool(dec["requires_human"]), "reason_code": dec["escalation_reason"]})

            try:
                for i in range(args.warmup):
                    _run_one(texts[i % len(texts)], False)
                rss_before = round(proc.memory_info().rss / (1024**2), 2)
                lat: List[float] = []
                for txt in texts:
                    t0 = time.perf_counter()
                    _run_one(txt, collect_stages=profile)
                    lat.append((time.perf_counter() - t0) * 1000.0)
                rss_after = round(proc.memory_info().rss / (1024**2), 2)
            finally:
                if pool is not None:
                    pool.shutdown(wait=True)
                gc.collect()

            res = {**_pct_stats(lat), "threads": threads, "mode": mode, "rss_before_mb": rss_before, "rss_after_mb": rss_after, **qual}
            if profile:
                res["stage_breakdown_ms"] = {
                    k: {"mean": round(float(np.mean(v)), 3), "p95": round(float(np.percentile(v, 95)), 3)}
                    for k, v in stage_times.items()
                }
            print(f"  [bench] {name:38s} P50={res['p50_ms']:6.2f} P95={res['p95_ms']:6.2f} P99={res['p99_ms']:6.2f} RSS={rss_after:.0f}MB G6={res['passes_g6_cpu_150ms']}")
            return res

        # 1. Sweep FP32 & mixed-precision & both-INT8 configurations (single session pair at a time -> low RSS!)
        sweep_results: Dict[str, Any] = {
            "fp32_fp32__seq__t4_profile": _bench_cfg("fp32_fp32__seq__t4", v3_fp32, mu_fp32, 4, "sequential", stream_sweep, qual=qual_fp32, profile=True),
            "fp32_fp32__seq__t6": _bench_cfg("fp32_fp32__seq__t6", v3_fp32, mu_fp32, 6, "sequential", stream_sweep, qual=qual_fp32),
            "fp32_fp32__par2t__t8": _bench_cfg("fp32_fp32__par2t__t8", v3_fp32, mu_fp32, 8, "parallel_2t", stream_sweep, qual=qual_fp32),
            "v3_int8pc_mu_fp32__seq__t4": _bench_cfg("v3_int8pc_mu_fp32__seq__t4", v3_int8_pc, mu_fp32, 4, "sequential", stream_sweep, qual=qual_mixed, profile=True),
            "v3_int8pc_mu_fp32__seq__t6": _bench_cfg("v3_int8pc_mu_fp32__seq__t6", v3_int8_pc, mu_fp32, 6, "sequential", stream_sweep, qual=qual_mixed),
            "v3_int8pc_mu_fp32__par2t__t8": _bench_cfg("v3_int8pc_mu_fp32__par2t__t8", v3_int8_pc, mu_fp32, 8, "parallel_2t", stream_sweep, qual=qual_mixed),
            "both_int8pc__seq__t4": _bench_cfg("both_int8pc__seq__t4", v3_int8_pc, mu_int8_pc, 4, "sequential", stream_sweep, qual=qual_both_int8),
        }

        # Pick best quality-preserving candidate (max F1 loss <= 0.015 vs FP32 & HR70_FN == 0)
        fp32_f1 = qual_fp32["ml_test_macro_f1_s42"]
        eligible = [
            (k, v) for k, v in sweep_results.items()
            if (v["ml_test_macro_f1_s42"] >= fp32_f1 - 0.015) and v["hr70_fn_policy_on"] == 0
        ]
        best_key, _ = min(eligible, key=lambda kv: kv[1]["p95_ms"])
        print(f"\nSelected quality-preserving champion for n={args.n_final} x {args.repeats}: {best_key}")

        # Resolve paths/mode/threads/qual for champion
        if best_key.startswith("both_int8pc"):
            bp_v3, bp_mu, bq = v3_int8_pc, mu_int8_pc, qual_both_int8
        elif best_key.startswith("v3_int8pc"):
            bp_v3, bp_mu, bq = v3_int8_pc, mu_fp32, qual_mixed
        else:
            bp_v3, bp_mu, bq = v3_fp32, mu_fp32, qual_fp32
        b_mode = "parallel_2t" if "par2t" in best_key else "sequential"
        b_thr = int(best_key.split("__t")[1].split("_")[0])

        # Full n=1000 x repeats end-to-end validation + concurrency test (1, 4, 8 workers)
        repeats_out = []
        for rep in range(args.repeats):
            repeats_out.append(_bench_cfg(f"{best_key}_rep{rep+1}", bp_v3, bp_mu, b_thr, b_mode, stream_1000, qual=bq, profile=(rep == 0)))

        # Concurrency stress (120 requests across 4 and 8 concurrent client threads sharing single tuned session pair)
        sv_conc = _make_tuned_session(bp_v3, 2 if b_mode == "parallel_2t" else b_thr, allow_spinning=False)
        sm_conc = _make_tuned_session(bp_mu, 2 if b_mode == "parallel_2t" else b_thr, allow_spinning=False)
        conc_out: Dict[str, Any] = {}
        t1, t2, te = bq["t_v3_ml"], bq["t_mu_ml"], bq["t_ens_pooled"]

        def _single_conc(txt: str) -> float:
            t0 = time.perf_counter()
            tf_c, tf_p = tfidf["predict_fast"](norm_unicode_and_hinglish(txt))
            e1 = v3_tok([txt], padding=True, truncation=True, max_length=160, return_tensors="np")
            o1 = sv_conc.run(None, {"input_ids": e1["input_ids"].astype(np.int64), "attention_mask": e1["attention_mask"].astype(np.int64)})
            e2 = mu_tok([txt], padding=True, truncation=True, max_length=128, return_tensors="np")
            o2 = sm_conc.run(None, {"input_ids": e2["input_ids"].astype(np.int64), "attention_mask": e2["attention_mask"].astype(np.int64)})
            cp = 0.40 * _softmax_1d(o1[0][0], t1) + 0.40 * _softmax_1d(o2[0][0], t2) + 0.20 * tf_c
            cp = _softmax_1d(np.log(np.clip(cp, 1e-12, 1.0)), te)
            pp = 0.40 * _softmax_1d(o1[1][0], 1.0) + 0.40 * _softmax_1d(o2[1][0], 1.0) + 0.20 * tf_p
            pp /= np.sum(pp)
            rp = 0.5 * (1.0 / (1.0 + np.exp(-float(np.clip(o1[2].reshape(-1)[0], -30, 30))))) + 0.5 * (1.0 / (1.0 + np.exp(-float(np.clip(o2[2].reshape(-1)[0], -30, 30)))))
            HumanEscalationPolicy.evaluate_layered_escalation(
                text=txt, category=CATEGORIES[int(np.argmax(cp))], priority=PRIORITIES[int(np.argmax(pp))],
                language=detect_language(txt), raw_confidence=float(np.max(cp)), is_parse_error=False,
                inference_mode="onnx_3way_ensemble", model_requires_human=(rp >= 0.5),
                enforce_devanagari_fallback=True, semantic_detector=detector,
            )
            return (time.perf_counter() - t0) * 1000.0

        for nw in (4, 8):
            w0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=nw) as cp_exec:
                lats = list(cp_exec.map(_single_conc, stream_sweep))
            wall_s = time.perf_counter() - w0
            conc_out[f"workers_{nw}"] = {
                **_pct_stats(lats),
                "total_wall_sec": round(wall_s, 3),
                "aggregate_throughput_req_per_sec": round(len(stream_sweep) / max(1e-6, wall_s), 2),
            }
            print(f"  [concurrency] workers={nw}: P50={conc_out[f'workers_{nw}']['p50_ms']} P95={conc_out[f'workers_{nw}']['p95_ms']} agg_rps={conc_out[f'workers_{nw}']['aggregate_throughput_req_per_sec']}")
        gc.collect()

    report = {
        "schema_version": "onnx_3way_optimization_v5",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count_logical": psutil.cpu_count(logical=True),
            "ram_total_gb": round(psutil.virtual_memory().total / (1024**3), 2),
            "torch_version": torch.__version__,
            "onnxruntime_version": ort.__version__,
        },
        "artifact_sizes_mb": disk_mb,
        "quality_comparison_s42": {
            "fp32_fp32": qual_fp32,
            "v3_int8pc_mu_fp32": qual_mixed,
            "both_int8pc_matmul": qual_both_int8,
        },
        "sweep_results": sweep_results,
        "selected_champion": best_key,
        "champion_1000req_repeats": repeats_out,
        "champion_concurrency": conc_out,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
