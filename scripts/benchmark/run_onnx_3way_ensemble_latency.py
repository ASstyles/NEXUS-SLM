#!/usr/bin/env python3
"""End-to-end ONNX FP32 3-component ensemble CPU latency benchmark (`v3_arm3 + muril + TF-IDF`).

Directly satisfies the rule that a latency pass for a 2-model ensemble CANNOT be reused
as proof for a 3-component ensemble (`ens_v3_40_muril_40_tfidf_20`).

Measures ACTUAL end-to-end single-ticket latency including:
  1. Unicode + Hinglish normalization & TF-IDF Word+Char LR probabilities
  2. Tokenization for both transformers
  3. ONNX Runtime FP32 forward passes (sequential & 2-thread parallel + TF-IDF overlap)
  4. Calibrated softmax + exact weighted blend (0.40 / 0.40 / 0.20)
  5. Layer A + Layer B HumanEscalationPolicy V3.1 execution
  6. JSON response serialization overhead (`json.dumps`)

Exports strictly to a temp directory (never commits weights to Git).
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import onnxruntime as ort
import psutil
import torch
from scipy.optimize import minimize_scalar
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import FeatureUnion, Pipeline

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.benchmark.run_onnx_ensemble_latency import (  # noqa: E402
    CKPT_ROOT,
    V3_CKPT_ROOT,
    _export_and_quantize,
    _make_session,
    _softmax_1d,
)
from scripts.research.run_multilingual_classical_and_norm_ablations import (  # noqa: E402
    norm_unicode_and_hinglish,
)
from src.inference.policy import HumanEscalationPolicy  # noqa: E402
from src.inference.rules import detect_language  # noqa: E402
from src.utils.constants import CATEGORIES, PRIORITIES  # noqa: E402

OUT_JSON = ROOT / "evidence" / "performance" / "onnx_3way_ensemble_latency_v4.json"
CAT_TO_IDX = {c: i for i, c in enumerate(CATEGORIES)}
PRIO_TO_IDX = {p: i for i, p in enumerate(PRIORITIES)}


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _fit_tfidf_norm_lr() -> Dict[str, Any]:
    nat_tr = _load_jsonl(ROOT / "data" / "v5" / "natural" / "train.jsonl")
    ml_tr = _load_jsonl(ROOT / "data" / "v5" / "multilingual" / "train.jsonl")
    tr = list(nat_tr) + list(ml_tr) * 3
    x_tr = [norm_unicode_and_hinglish(str(r["text"])) for r in tr]
    y_cat = [str(r["category"]) for r in tr]
    y_prio = [str(r["priority"]) for r in tr]

    def _pipe() -> Pipeline:
        return Pipeline([
            ("f", FeatureUnion([
                ("w", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1, max_features=45000)),
                ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=1, max_features=75000)),
            ])),
            ("clf", LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced", random_state=42)),
        ])

    t0 = time.perf_counter()
    cat_p = _pipe().fit(x_tr, y_cat)
    prio_p = _pipe().fit(x_tr, y_prio)
    fit_s = time.perf_counter() - t0
    cat_cols = [CAT_TO_IDX[str(c)] for c in cat_p.named_steps["clf"].classes_]
    prio_cols = [PRIO_TO_IDX[str(p)] for p in prio_p.named_steps["clf"].classes_]
    return {"cat_p": cat_p, "prio_p": prio_p, "cat_cols": cat_cols, "prio_cols": prio_cols, "fit_sec": round(fit_s, 3)}


def _fit_cal_temp(sess: ort.InferenceSession, tok: Any, max_len: int, cal_rows: List[Dict[str, Any]]) -> float:
    logits = []
    y_idx = []
    for r in cal_rows:
        enc = tok([str(r["text"])], padding=True, truncation=True, max_length=max_len, return_tensors="np")
        out = sess.run(None, {"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)})
        logits.append(out[0][0])
        y_idx.append(CAT_TO_IDX[str(r["category"])])
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y_idx, dtype=np.int64)

    def nll(t: float) -> float:
        zs = z / t
        zs = zs - np.max(zs, axis=1, keepdims=True)
        ex = np.exp(zs)
        p = ex / np.sum(ex, axis=1, keepdims=True)
        return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0))))

    res = minimize_scalar(nll, bounds=(0.25, 4.0), method="bounded")
    return float(res.x) if res.success else 1.0


def _stats(times_ms: List[float], rss_before: float, rss_after: float) -> Dict[str, Any]:
    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "n_measured": int(len(arr)),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
        "throughput_req_per_sec": round(float(1000.0 / np.mean(arr)), 2),
        "rss_before_mb": round(rss_before, 2),
        "rss_after_mb": round(rss_after, 2),
        "passes_g6_cpu_150ms": bool(float(np.percentile(arr, 95)) <= 150.0),
    }


def _ece(probs: np.ndarray, y_idx: np.ndarray, n_bins: int = 15) -> float:
    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    accs = (preds == y_idx).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    v = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (confs >= lo) & (confs <= hi if i == n_bins - 1 else confs < hi)
        if np.any(m):
            v += (float(np.sum(m)) / len(y_idx)) * abs(float(np.mean(accs[m])) - float(np.mean(confs[m])))
    return round(v, 4)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--n-measure", type=int, default=120)
    args = ap.parse_args()

    proc = psutil.Process()
    nat_test = _load_jsonl(ROOT / "data" / "v5" / "natural" / "test.jsonl")
    ml_test = _load_jsonl(ROOT / "data" / "v5" / "multilingual" / "test.jsonl")
    ml_cal = _load_jsonl(ROOT / "data" / "v5" / "multilingual" / "cal.jsonl")
    hr70 = _load_jsonl(ROOT / "data" / "evaluation" / "high_risk_challenge_set.jsonl")
    texts = ([str(r["text"]) for r in nat_test[:80]] + [str(r["text"]) for r in ml_test[:40]])[: args.n_measure]
    y_true = [str(r["category"]) for r in ml_test]
    y_idx = np.asarray([CAT_TO_IDX[c] for c in y_true], dtype=np.int64)

    tfidf = _fit_tfidf_norm_lr()
    print(f"Fitted TF-IDF Word+Char LR (ml 3x) in {tfidf['fit_sec']}s")

    def _run_tfidf(text: str) -> Dict[str, np.ndarray]:
        nt = [norm_unicode_and_hinglish(text)]
        cp_raw = tfidf["cat_p"].predict_proba(nt)[0]
        pp_raw = tfidf["prio_p"].predict_proba(nt)[0]
        cp = np.zeros(len(CATEGORIES), dtype=np.float64)
        pp = np.zeros(len(PRIORITIES), dtype=np.float64)
        cp[tfidf["cat_cols"]] = cp_raw
        pp[tfidf["prio_cols"]] = pp_raw
        return {"cat_p": cp, "prio_p": pp}

    with tempfile.TemporaryDirectory(prefix="nexus_onnx3way_") as td:
        tmp = Path(td)
        v3 = _export_and_quantize(
            "v3_arm3_dapt_s42",
            "hing_roberta",
            V3_CKPT_ROOT / "v3_arm3_dapt_mlm_cw035_s42.pt",
            "full_ft",
            160,
            tmp,
        )
        mu = _export_and_quantize(
            "muril_cls_s42",
            "muril",
            CKPT_ROOT / "muril_cls_concat_encoder_only_lora_r16_len128_rw20_s42.pt",
            "lora",
            128,
            tmp,
        )
        # Drop INT8 temp files immediately — we know MuRIL INT8 collapses; keep FP32 only
        v3["int8_path"].unlink(missing_ok=True)
        mu["int8_path"].unlink(missing_ok=True)
        del v3["wrap"], mu["wrap"]

        v3_sess = _make_session(v3["fp32_path"], args.threads)
        mu_sess = _make_session(mu["fp32_path"], args.threads)
        v3_sess_par = _make_session(v3["fp32_path"], max(1, args.threads // 2))
        mu_sess_par = _make_session(mu["fp32_path"], max(1, args.threads // 2))
        t_v3 = _fit_cal_temp(v3_sess, v3["tok"], v3["max_len"], ml_cal)
        t_mu = _fit_cal_temp(mu_sess, mu["tok"], mu["max_len"], ml_cal)
        print(f"Calibrated ml_cal temperatures: v3={t_v3:.4f}, muril={t_mu:.4f}")

        def _run_onnx(sess: ort.InferenceSession, tok: Any, max_len: int, t_cat: float, text: str) -> Dict[str, Any]:
            enc = tok([text], padding=True, truncation=True, max_length=max_len, return_tensors="np")
            out = sess.run(
                None,
                {"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)},
            )
            return {
                "cat_p": _softmax_1d(out[0][0], t_cat),
                "prio_p": _softmax_1d(out[1][0], 1.0),
                "risk_p": float(1.0 / (1.0 + np.exp(-float(np.clip(out[2].reshape(-1)[0], -30.0, 30.0))))),
            }

        def _eval_quality(weights: tuple[float, float, float]) -> Dict[str, Any]:
            wv, wm, wt = weights
            all_probs = []
            preds = []
            for r in ml_test:
                txt = str(r["text"])
                o_v3 = _run_onnx(v3_sess, v3["tok"], v3["max_len"], t_v3, txt)
                o_mu = _run_onnx(mu_sess, mu["tok"], mu["max_len"], t_mu, txt)
                p = wv * o_v3["cat_p"] + wm * o_mu["cat_p"]
                if wt > 0:
                    p = p + wt * _run_tfidf(txt)["cat_p"]
                p = p / np.sum(p)
                all_probs.append(p)
                preds.append(CATEGORIES[int(np.argmax(p))])
            probs_arr = np.asarray(all_probs, dtype=np.float64)
            present = sorted(set(y_true))
            f1 = float(f1_score(y_true, preds, labels=present, average="macro", zero_division=0))

            fn_on = 0
            for r in hr70:
                txt = str(r["text"])
                o_v3 = _run_onnx(v3_sess, v3["tok"], v3["max_len"], t_v3, txt)
                o_mu = _run_onnx(mu_sess, mu["tok"], mu["max_len"], t_mu, txt)
                cp = wv * o_v3["cat_p"] + wm * o_mu["cat_p"]
                pp = wv * o_v3["prio_p"] + wm * o_mu["prio_p"]
                if wt > 0:
                    tf = _run_tfidf(txt)
                    cp = cp + wt * tf["cat_p"]
                    pp = pp + wt * tf["prio_p"]
                cp /= np.sum(cp)
                pp /= np.sum(pp)
                lang = detect_language(txt)
                dec = HumanEscalationPolicy.evaluate_layered_escalation(
                    text=txt,
                    category=CATEGORIES[int(np.argmax(cp))],
                    priority=PRIORITIES[int(np.argmax(pp))],
                    language=lang,
                    raw_confidence=float(np.max(cp)),
                    is_parse_error=False,
                    inference_mode="onnx_fp32_ensemble",
                    model_requires_human=(max(o_v3["risk_p"], o_mu["risk_p"]) >= 0.5),
                    enforce_devanagari_fallback=True,
                )
                if bool(r.get("requires_human")) and not bool(dec["requires_human"]):
                    fn_on += 1
            return {"ml_test_macro_f1_s42": round(f1, 4), "ml_test_ece_s42": _ece(probs_arr, y_idx), "hr70_fn_policy_on": fn_on}

        def _bench(name: str, mode: str, weights: tuple[float, float, float]) -> Dict[str, Any]:
            wv, wm, wt = weights
            pool = ThreadPoolExecutor(max_workers=2) if mode == "parallel_2t" else None

            def _once(txt: str) -> str:
                if pool is not None:
                    f1 = pool.submit(_run_onnx, v3_sess_par, v3["tok"], v3["max_len"], t_v3, txt)
                    f2 = pool.submit(_run_onnx, mu_sess_par, mu["tok"], mu["max_len"], t_mu, txt)
                    tf = _run_tfidf(txt) if wt > 0 else None
                    o_v3 = f1.result()
                    o_mu = f2.result()
                else:
                    o_v3 = _run_onnx(v3_sess, v3["tok"], v3["max_len"], t_v3, txt)
                    o_mu = _run_onnx(mu_sess, mu["tok"], mu["max_len"], t_mu, txt)
                    tf = _run_tfidf(txt) if wt > 0 else None
                cp = wv * o_v3["cat_p"] + wm * o_mu["cat_p"]
                pp = wv * o_v3["prio_p"] + wm * o_mu["prio_p"]
                if tf is not None:
                    cp = cp + wt * tf["cat_p"]
                    pp = pp + wt * tf["prio_p"]
                cp /= np.sum(cp)
                pp /= np.sum(pp)
                lang = detect_language(txt)
                dec = HumanEscalationPolicy.evaluate_layered_escalation(
                    text=txt,
                    category=CATEGORIES[int(np.argmax(cp))],
                    priority=PRIORITIES[int(np.argmax(pp))],
                    language=lang,
                    raw_confidence=float(np.max(cp)),
                    is_parse_error=False,
                    inference_mode="onnx_fp32_ensemble",
                    model_requires_human=(max(o_v3["risk_p"], o_mu["risk_p"]) >= 0.5),
                    enforce_devanagari_fallback=True,
                )
                return json.dumps({
                    "category": CATEGORIES[int(np.argmax(cp))],
                    "priority": PRIORITIES[int(np.argmax(pp))],
                    "language": lang,
                    "confidence": round(float(np.max(cp)), 4),
                    "requires_human": bool(dec["requires_human"]),
                    "reason_code": dec["escalation_reason"],
                })

            try:
                for i in range(args.warmup):
                    _once(texts[i % len(texts)])
                rss_before = proc.memory_info().rss / (1024**2)
                lat = []
                for txt in texts:
                    t0 = time.perf_counter()
                    _once(txt)
                    lat.append((time.perf_counter() - t0) * 1000.0)
                rss_after = proc.memory_info().rss / (1024**2)
            finally:
                if pool is not None:
                    pool.shutdown(wait=True)

            st = _stats(lat, rss_before, rss_after)
            st["combined_onnx_disk_mb"] = round(v3["fp32_size_mb"] + mu["fp32_size_mb"], 2)
            st["weights"] = {"v3_arm3": wv, "muril": wm, "tfidf_norm_lr": wt}
            st["mode"] = mode
            st["includes_json_serialization"] = True
            st["includes_layer_a_and_b_policy"] = True
            print(f"  {name}: P50={st['p50_ms']} P95={st['p95_ms']} P99={st['p99_ms']} G6={st['passes_g6_cpu_150ms']}")
            return st

        q_2way = _eval_quality((0.5, 0.5, 0.0))
        q_3way = _eval_quality((0.4, 0.4, 0.2))
        results = {
            "v3_40_muril_40_tfidf_20__fp32__sequential": {**_bench("3way_seq", "sequential", (0.4, 0.4, 0.2)), **q_3way},
            "v3_40_muril_40_tfidf_20__fp32__parallel_2t": {**_bench("3way_par2t", "parallel_2t", (0.4, 0.4, 0.2)), **q_3way},
            "v3_50_muril_50__fp32__sequential": {**_bench("2way_seq", "sequential", (0.5, 0.5, 0.0)), **q_2way},
            "v3_50_muril_50__fp32__parallel_2t": {**_bench("2way_par2t", "parallel_2t", (0.5, 0.5, 0.0)), **q_2way},
        }

    report = {
        "schema_version": "onnx_3way_ensemble_latency_v4",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count_logical": psutil.cpu_count(logical=True),
            "torch_version": torch.__version__,
            "onnxruntime_version": ort.__version__,
            "threads_per_session": args.threads,
        },
        "calibration_temperatures_ml_cal": {"v3_arm3_dapt_s42": round(t_v3, 4), "muril_cls_s42": round(t_mu, 4)},
        "tfidf_fit_seconds": tfidf["fit_sec"],
        "ensembles_end_to_end_with_policy_and_json": results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
