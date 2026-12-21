"""Canonical single-source-of-truth evaluation pipeline for NEXUS-SLM."""

from __future__ import annotations

import json
import math
import os
import platform
import subprocess
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

from src.evaluation.metrics import EvaluationMetrics
from src.inference.policy import HumanEscalationPolicy
from src.inference.rules import get_fallback_prediction
from src.utils.constants import CATEGORIES, LANGUAGES, PRIORITIES
from src.utils.hashing import (
    compute_all_hashes,
    extract_template_skeleton,
    normalize_text_for_dedup,
)

ROOT = Path(__file__).resolve().parents[1]
CANONICAL_DIR = ROOT / "experiments/results/canonical"

DATASET_REGISTRY: Dict[str, Dict[str, str]] = {
    "synthetic-test": {
        "path": "data/v2_clean_template_grouped/test_clean.jsonl",
        "version": "v2_clean_template_grouped",
        "split": "test",
    },
    "synthetic-val": {
        "path": "data/v2_clean_template_grouped/val_clean.jsonl",
        "version": "v2_clean_template_grouped",
        "split": "val",
    },
    "human-development": {
        "path": "data/human_eval/annotation_template.jsonl",
        "version": "human_eval_v1_dev_exposed",
        "split": "dev_exposed_184",
    },
    "v3-test": {
        "path": "data/v3/test.jsonl",
        "version": "v3.0.0",
        "split": "test",
    },
    "v3-val": {
        "path": "data/v3/val.jsonl",
        "version": "v3.0.0",
        "split": "val",
    },
    "v3-cal": {
        "path": "data/v3/cal.jsonl",
        "version": "v3.0.0",
        "split": "cal",
    },
    "v3-diverse-audit": {
        "path": "data/v3_diverse/dev_audit_v3.jsonl",
        "version": "v3_diverse",
        "split": "dev_audit",
    },
    "v4-test": {
        "path": "data/v4/test.jsonl",
        "version": "v4.0.0",
        "split": "test",
    },
    "v4-val": {
        "path": "data/v4/val.jsonl",
        "version": "v4.0.0",
        "split": "val",
    },
    "v4-cal": {
        "path": "data/v4/cal.jsonl",
        "version": "v4.0.0",
        "split": "cal",
    },
}

PRIO_TO_IDX = {p: i for i, p in enumerate(PRIORITIES)}


def wilson_ci(successes: int, total: int, z: float = 1.96) -> List[float]:
    if total <= 0:
        return [0.0, 0.0]
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def cluster_bootstrap_ci(
    group_ids: List[str],
    y_true: List[str],
    y_pred: List[str],
    metric_fn: Callable[[List[str], List[str]], float],
    n_boot: int = 1000,
    seed: int = 42,
    metric_kind: Optional[str] = None,
    labels: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Compute non-parametric cluster-level bootstrap 95% CI by resampling template/scenario groups."""
    groups: Dict[str, List[int]] = defaultdict(list)
    for idx, gid in enumerate(group_ids):
        groups[gid].append(idx)
    cluster_keys = sorted(groups.keys())
    n_clusters = len(cluster_keys)
    point = metric_fn(y_true, y_pred)
    if n_clusters < 2:
        return {
            "point_estimate": round(float(point), 4),
            "ci_95_low": round(float(point), 4),
            "ci_95_high": round(float(point), 4),
            "n_clusters": n_clusters,
            "n_boot": n_boot,
        }

    rng = np.random.default_rng(seed)
    if metric_kind == "accuracy":
        hits = np.array([sum(1 for idx in groups[k] if y_true[idx] == y_pred[idx]) for k in cluster_keys], dtype=np.float64)
        cnts = np.array([len(groups[k]) for k in cluster_keys], dtype=np.float64)
        vals = []
        for _ in range(n_boot):
            idxs = rng.integers(0, n_clusters, size=n_clusters)
            tot = float(cnts[idxs].sum())
            vals.append(float(hits[idxs].sum() / tot) if tot else 0.0)
    elif metric_kind == "macro_f1" and labels:
        lbl2id = {lbl: i for i, lbl in enumerate(labels)}
        k_cls = len(labels)
        c_mats = np.zeros((n_clusters, k_cls, k_cls), dtype=np.float64)
        for ci_k, k in enumerate(cluster_keys):
            for idx in groups[k]:
                ti = lbl2id.get(y_true[idx])
                pi = lbl2id.get(y_pred[idx])
                if ti is not None and pi is not None:
                    c_mats[ci_k, ti, pi] += 1.0
        vals = []
        for _ in range(n_boot):
            idxs = rng.integers(0, n_clusters, size=n_clusters)
            m = c_mats[idxs].sum(axis=0)
            tp = np.diag(m)
            fp = m.sum(axis=0) - tp
            fn = m.sum(axis=1) - tp
            denom = 2.0 * tp + fp + fn
            f1_cls = np.where(denom > 0.0, (2.0 * tp) / np.maximum(denom, 1.0), 0.0)
            vals.append(float(f1_cls.mean()))
    else:
        vals = []
        for _ in range(n_boot):
            sampled_keys = rng.choice(cluster_keys, size=n_clusters, replace=True)
            yt_b, yp_b = [], []
            for k in sampled_keys:
                for idx in groups[str(k)]:
                    yt_b.append(y_true[idx])
                    yp_b.append(y_pred[idx])
            vals.append(metric_fn(yt_b, yp_b))

    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {
        "point_estimate": round(float(point), 4),
        "ci_95_low": round(float(lo), 4),
        "ci_95_high": round(float(hi), 4),
        "n_clusters": n_clusters,
        "n_boot": n_boot,
    }


def _git_commit_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def load_eval_dataset(dataset_name: str) -> Tuple[List[Dict[str, Any]], Dict[str, str], Path]:
    if dataset_name not in DATASET_REGISTRY:
        raise ValueError(f"Unknown dataset '{dataset_name}'. Valid choices: {sorted(DATASET_REGISTRY)}")
    spec = DATASET_REGISTRY[dataset_name]
    path = ROOT / spec["path"]
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if "adjudication" in r:
            adj = r["adjudication"]
            if adj.get("status") == "PENDING" or adj.get("final_category") not in CATEGORIES:
                continue
            txt = r.get("redacted_text") or r.get("text") or ""
            records.append({
                "id": r.get("ticket_id", ""),
                "text": txt,
                "category": adj["final_category"],
                "priority": adj["final_priority"],
                "language": r["language"],
                "requires_human": bool(adj["final_requires_human"]),
                "is_safety_risk": None,
                "group_id": r.get("group_id") or extract_template_skeleton(txt),
            })
        else:
            txt = r["text"]
            records.append({
                "id": r.get("id") or r.get("ticket_id") or "",
                "text": txt,
                "category": r["category"],
                "priority": r["priority"],
                "language": "hinglish" if r["language"] == "roman_hindi" else r["language"],
                "requires_human": bool(r["requires_human"]),
                "is_safety_risk": r.get("is_safety_risk"),
                "group_id": r.get("group_id") or extract_template_skeleton(txt),
            })
    return records, spec, path


def _compute_priority_extras(y_true: List[str], y_pred: List[str]) -> Dict[str, Any]:
    adj_ok = sum(
        1
        for yt, yp in zip(y_true, y_pred)
        if abs(PRIO_TO_IDX.get(yt, 1) - PRIO_TO_IDX.get(yp, 1)) <= 1
    )
    crit_tot = sum(1 for yt in y_true if yt == "critical")
    crit_tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == "critical" and yp == "critical")
    return {
        "adjacent_class_accuracy": round(adj_ok / len(y_true), 4) if y_true else 0.0,
        "critical_recall": round(crit_tp / crit_tot, 4) if crit_tot else 1.0,
        "critical_support": crit_tot,
    }


def _run_heuristic_engine(records: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[float], str, str, str]:
    preds = []
    lats = []
    for r in records:
        t0 = time.perf_counter()
        fb = get_fallback_prediction(r["text"])
        req_h, esc_reason, _, fc, fp = HumanEscalationPolicy.evaluate_escalation(
            text=r["text"],
            category=fb["category"],
            priority=fb["priority"],
            language=fb["language"],
            raw_confidence=None,
            is_parse_error=False,
            inference_mode="heuristic_fallback",
            model_requires_human=fb.get("requires_human"),
        )
        risk = HumanEscalationPolicy.assess_safety_risk(r["text"], fc)
        lats.append((time.perf_counter() - t0) * 1000.0)
        preds.append({
            "category": fc,
            "priority": fp,
            "language": fb["language"],
            "requires_human": bool(req_h),
            "is_safety_risk": bool(risk["is_safety_risk"]),
            "safety_risk_tier": risk["risk_tier"],
            "json_valid": True,
            "confidence": None,
            "escalation_reason": esc_reason,
        })
    return preds, lats, "heuristic_fallback_v3_hardened", "hardened_policy_v3_1", "deterministic_python_rules_no_weights"


def _run_qwen_true_base(records: List[Dict[str, Any]], dataset_name: str, live: bool = False) -> Tuple[List[Dict[str, Any]], List[float], str, str, str]:
    adapter_dir = ROOT / "experiments/artifacts/training_runs/qwen25_05b_clean_v2_lora_run_20261030_190017/adapter"
    manifest_p = ROOT / "models/artifact_manifest.json"
    adapter_hash = "unknown"
    if manifest_p.exists():
        man = json.loads(manifest_p.read_text(encoding="utf-8"))
        for item in man.get("local_weight_artifacts", []):
            if item.get("key") == "qwen25_05b_clean_v2_lora":
                adapter_hash = item.get("sha256") or "unknown"

    pred_cache_p = ROOT / "experiments/artifacts/qwen25_05b_clean_v2_true_base_predictions.json"
    if (not live) and dataset_name == "synthetic-test" and pred_cache_p.exists():
        raw_cache = json.loads(pred_cache_p.read_text(encoding="utf-8"))["predictions"]
        preds, lats = [], []
        for r, c in zip(records, raw_cache):
            req_h, esc_reason, _, fc, fp = HumanEscalationPolicy.evaluate_escalation(
                text=r["text"],
                category=c["raw_category"],
                priority=c["raw_priority"],
                language=c["raw_language"],
                raw_confidence=None,
                is_parse_error=(not c["json_valid"]),
                inference_mode="neural",
                model_requires_human=c["raw_requires_human"],
            )
            risk = HumanEscalationPolicy.assess_safety_risk(r["text"], fc)
            preds.append({
                "category": c["raw_category"],
                "priority": c["raw_priority"],
                "language": c["raw_language"],
                "policy_category": fc,
                "policy_priority": fp,
                "requires_human": bool(req_h),
                "is_safety_risk": bool(risk["is_safety_risk"]),
                "safety_risk_tier": risk["risk_tier"],
                "json_valid": bool(c["json_valid"]),
                "confidence": None,
                "escalation_reason": esc_reason,
            })
            lats.append(float(c.get("batch_amortized_ms", 0.0)))
        return preds, lats, "qwen25_05b_clean_v2_lora_true_base", "hardened_policy_v3_1", adapter_hash

    if not adapter_dir.exists():
        raise FileNotFoundError(
            f"Qwen Clean V2 adapter not found at {adapter_dir}. Run `python -m nexus fetch-models` first."
        )

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.inference.parser import OutputParser
    from src.models.loader import resolve_hf_revision
    from src.models.prompt_formatter import PromptFormatter

    hf_snaps = sorted(
        (Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots").glob("*")
    )
    base_target = str(hf_snaps[-1]) if hf_snaps else "Qwen/Qwen2.5-0.5B-Instruct"
    tok_rev = resolve_hf_revision(str(adapter_dir))
    base_rev = resolve_hf_revision(base_target)
    tok = AutoTokenizer.from_pretrained(str(adapter_dir), revision=tok_rev, trust_remote_code=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(
        base_target, revision=base_rev, dtype=torch.float32, low_cpu_mem_usage=True, trust_remote_code=False
    )
    model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    model.eval()
    parser = OutputParser()
    eos_ids = [tok.eos_token_id, 151645, 151643]

    preds, lats = [], []
    for r in records:
        prompt = PromptFormatter.format_prompt(r["text"], tokenizer=tok)
        inp = tok(prompt, return_tensors="pt")
        plen = inp["input_ids"].shape[1]
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=50, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=eos_ids)
        lats.append((time.perf_counter() - t0) * 1000.0)
        raw = tok.decode(out[0][plen:], skip_special_tokens=True).strip()
        ok, parsed, _ = parser.parse_and_validate(raw)
        cat = parsed["category"] if (ok and parsed) else "general_query"
        prio = parsed["priority"] if (ok and parsed) else "medium"
        lang = parsed["language"] if (ok and parsed) else "english"
        m_hum = parsed["requires_human"] if (ok and parsed) else True
        req_h, esc_reason, _, fc, fp = HumanEscalationPolicy.evaluate_escalation(
            text=r["text"], category=cat, priority=prio, language=lang,
            raw_confidence=None, is_parse_error=(not ok), inference_mode="neural", model_requires_human=m_hum,
        )
        risk = HumanEscalationPolicy.assess_safety_risk(r["text"], fc)
        preds.append({
            "category": cat,
            "priority": prio,
            "language": lang,
            "policy_category": fc,
            "policy_priority": fp,
            "requires_human": bool(req_h),
            "is_safety_risk": bool(risk["is_safety_risk"]),
            "safety_risk_tier": risk["risk_tier"],
            "json_valid": bool(ok),
            "confidence": None,
            "escalation_reason": esc_reason,
        })
    return preds, lats, "qwen25_05b_clean_v2_lora_true_base", "hardened_policy_v3_1", adapter_hash


def _run_qwen_hybrid_v2(records: List[Dict[str, Any]], tag: str) -> Tuple[List[Dict[str, Any]], List[float], str, str, str]:
    import joblib
    import torch.nn.functional as F
    from src.models.multitask_v2 import (
        MultilingualTextPreprocessor,
        NexusMultitaskNeuralHead,
        ordinal_probs_from_cum_logits,
    )
    from scripts.experiments_v2.run_v2_architecture_experiments import extract_qwen_embeddings_cached

    weights_p = ROOT / "experiments/artifacts/v2_models/nexus_v2_hybrid_multitask_head.pt"
    feat_p = ROOT / "experiments/artifacts/v2_models/nexus_v2_lexical_featurizer.joblib"
    cal_p = ROOT / "experiments/artifacts/v2_multiclass_calibration_report.json"
    if not (weights_p.exists() and feat_p.exists()):
        raise FileNotFoundError("Hybrid V2 weights not found in experiments/artifacts/v2_models/")

    feats = joblib.load(feat_p)
    vec, svd = feats["vectorizer"], feats["svd"]
    temp = 1.0
    if cal_p.exists():
        temp = float(json.loads(cal_p.read_text(encoding="utf-8")).get("fitted_scalar_temperature", 1.0))

    model = NexusMultitaskNeuralHead(input_dim=1792 + svd.n_components + 8, hidden_dim=512)
    model.load_state_dict(torch.load(weights_p, map_location="cpu", weights_only=True))
    model.eval()

    texts = [r["text"] for r in records]
    t0 = time.perf_counter()
    normed = [MultilingualTextPreprocessor.normalize(t) for t in texts]
    x_svd = svd.transform(vec.transform(normed)).astype(np.float32)
    x_scr = np.array([MultilingualTextPreprocessor.extract_script_indicators(t) for t in texts], dtype=np.float32)
    x_qw = extract_qwen_embeddings_cached(texts, cache_key=f"canon_{tag}", cache_dir=ROOT / "scratch/emb_cache")
    x_all = torch.tensor(np.hstack([x_qw, x_svd, x_scr]), dtype=torch.float32)
    with torch.no_grad():
        out = model(x_all)
        c_probs = F.softmax(out["category_logits"] / max(temp, 1e-4), dim=-1).numpy()
        p_probs = ordinal_probs_from_cum_logits(out["priority_cum_logits"]).numpy()
        l_idx = out["language_logits"].argmax(dim=-1).numpy()
        r_prob = torch.sigmoid(out["risk_logit"]).numpy()
    batch_ms = (time.perf_counter() - t0) * 1000.0 / max(len(records), 1)

    preds = []
    for i, r in enumerate(records):
        ci = int(np.argmax(c_probs[i]))
        pi = int(np.argmax(p_probs[i]))
        li = int(l_idx[i])
        conf = round(float(c_probs[i, ci]), 4)
        cat = CATEGORIES[ci]
        prio = PRIORITIES[pi]
        lang = LANGUAGES[li]
        req_h, esc_reason, _, fc, fp = HumanEscalationPolicy.evaluate_escalation(
            text=r["text"], category=cat, priority=prio, language=lang,
            raw_confidence=conf, is_parse_error=False, inference_mode="neural",
            model_requires_human=bool(r_prob[i] >= 0.5),
        )
        risk = HumanEscalationPolicy.assess_safety_risk(r["text"], fc)
        preds.append({
            "category": cat,
            "priority": prio,
            "language": lang,
            "policy_category": fc,
            "policy_priority": fp,
            "requires_human": bool(req_h),
            "is_safety_risk": bool(risk["is_safety_risk"]),
            "safety_risk_tier": risk["risk_tier"],
            "json_valid": True,
            "confidence": conf,
            "escalation_reason": esc_reason,
        })
    w_hash = compute_all_hashes(weights_p)["raw_sha256"]
    return preds, [round(batch_ms, 2)] * len(records), "exp_v2_5_hybrid_qwen_lexical_fusion", "hardened_policy_v3_1", w_hash


def run_canonical_evaluation(
    dataset_name: str,
    engine: str,
    seed: int = 42,
    live: bool = False,
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run canonical evaluation and persist standardized 25-field JSON artifact."""
    records, spec, path = load_eval_dataset(dataset_name)
    if engine in ("heuristic", "heuristic-v3"):
        preds, lats, model_id, policy_ver, art_hash = _run_heuristic_engine(records)
    elif engine == "qwen":
        preds, lats, model_id, policy_ver, art_hash = _run_qwen_true_base(records, dataset_name, live=live)
    elif engine == "qwen-hybrid":
        preds, lats, model_id, policy_ver, art_hash = _run_qwen_hybrid_v2(records, dataset_name)
    else:
        raise ValueError(f"Unsupported engine '{engine}'. Choose from: heuristic, qwen, qwen-hybrid")

    gt_cats = [r["category"] for r in records]
    gt_prios = [r["priority"] for r in records]
    gt_langs = [r["language"] for r in records]
    gt_hums = [bool(r["requires_human"]) for r in records]
    group_ids = [r["group_id"] for r in records]

    pr_cats = [p["category"] for p in preds]
    pr_prios = [p["priority"] for p in preds]
    pol_cats = [p.get("policy_category", p["category"]) for p in preds]
    pol_prios = [p.get("policy_priority", p["priority"]) for p in preds]
    pr_langs = [p["language"] for p in preds]
    pr_hums = [bool(p["requires_human"]) for p in preds]
    pr_risks = [bool(p["is_safety_risk"]) for p in preds]

    cat_m = EvaluationMetrics.calculate_classification_metrics(gt_cats, pr_cats, labels=CATEGORIES)
    for c in CATEGORIES:
        supp = int(cat_m["per_class"][c]["support"])
        corr = sum(1 for yt, yp in zip(gt_cats, pr_cats) if yt == c and yp == c)
        cat_m["per_class"][c]["recall_wilson_95ci"] = wilson_ci(corr, supp)
        cat_m["per_class"][c]["is_sparse"] = supp <= 10

    pol_cat_m = EvaluationMetrics.calculate_classification_metrics(gt_cats, pol_cats, labels=CATEGORIES)
    pol_prio_m = EvaluationMetrics.calculate_classification_metrics(gt_prios, pol_prios, labels=PRIORITIES)
    pol_prio_m.update(_compute_priority_extras(gt_prios, pol_prios))
    prio_m = EvaluationMetrics.calculate_classification_metrics(gt_prios, pr_prios, labels=PRIORITIES)
    prio_m.update(_compute_priority_extras(gt_prios, pr_prios))

    lang_m = EvaluationMetrics.calculate_classification_metrics(gt_langs, pr_langs, labels=LANGUAGES)
    lang_breakdown = {}
    for lang in LANGUAGES:
        idxs = [i for i, r in enumerate(records) if r["language"] == lang]
        if idxs:
            sub_c = EvaluationMetrics.calculate_classification_metrics([gt_cats[i] for i in idxs], [pr_cats[i] for i in idxs], labels=CATEGORIES)
            sub_p = EvaluationMetrics.calculate_classification_metrics([gt_prios[i] for i in idxs], [pr_prios[i] for i in idxs], labels=PRIORITIES)
            lang_breakdown[lang] = {
                "support": len(idxs),
                "language_id_accuracy": lang_m["per_class"][lang]["recall"],
                "category_accuracy": sub_c["accuracy"],
                "category_macro_f1": sub_c["macro_f1"],
                "priority_accuracy": sub_p["accuracy"],
                "priority_macro_f1": sub_p["macro_f1"],
            }

    tp = sum(1 for y, p in zip(gt_hums, pr_hums) if y and p)
    fn = sum(1 for y, p in zip(gt_hums, pr_hums) if y and not p)
    fp = sum(1 for y, p in zip(gt_hums, pr_hums) if not y and p)
    tn = sum(1 for y, p in zip(gt_hums, pr_hums) if not y and not p)
    crit_tot = sum(1 for pr in gt_prios if pr == "critical")
    crit_tp = sum(1 for p, pr in zip(pr_hums, gt_prios) if pr == "critical" and p)

    # Separated Safety Risk vs Operational Urgency evaluation
    gt_risks = [
        bool(r["is_safety_risk"]) if r["is_safety_risk"] is not None else HumanEscalationPolicy.assess_safety_risk(r["text"], r["category"])["is_safety_risk"]
        for r in records
    ]
    r_tp = sum(1 for y, p in zip(gt_risks, pr_risks) if y and p)
    r_fn = sum(1 for y, p in zip(gt_risks, pr_risks) if y and not p)
    r_fp = sum(1 for y, p in zip(gt_risks, pr_risks) if not y and p)

    lat_arr = np.array(lats, dtype=np.float64) if lats else np.array([0.0])
    mean_lat = float(np.mean(lat_arr))

    raw_texts = [r["text"] for r in records]
    norm_texts = [normalize_text_for_dedup(t) for t in raw_texts]
    tmpl_texts = [extract_template_skeleton(t) for t in raw_texts]

    # Uncertainty: Row-level Wilson + Template-Cluster Bootstrap
    cat_hits = sum(1 for y, p in zip(gt_cats, pr_cats) if y == p)
    prio_hits = sum(1 for y, p in zip(gt_prios, pr_prios) if y == p)

    def _acc_fn(yt: List[str], yp: List[str]) -> float:
        return sum(1 for a, b in zip(yt, yp) if a == b) / len(yt) if yt else 0.0

    def _f1_cat(yt: List[str], yp: List[str]) -> float:
        return EvaluationMetrics.calculate_classification_metrics(yt, yp, labels=CATEGORIES)["macro_f1"]

    def _f1_prio(yt: List[str], yp: List[str]) -> float:
        return EvaluationMetrics.calculate_classification_metrics(yt, yp, labels=PRIORITIES)["macro_f1"]

    ds_hashes = compute_all_hashes(path)
    training_cfg: Dict[str, Any] = {
        "engine": engine,
        "inference_mode": "deterministic_rules" if engine in ("heuristic", "heuristic-v3") else "neural_frozen_encoder_or_lora",
        "trained_on_dataset": (
            "none_deterministic_rules"
            if engine in ("heuristic", "heuristic-v3")
            else "data/v2_clean_template_grouped/train_clean.jsonl"
        ),
        "live_inference": bool(live),
    }
    if dataset_name.startswith("v4-") and engine in ("qwen", "qwen-hybrid"):
        training_cfg["pool_overlap_disclosure"] = "WARNING: V2 weights trained on train_clean before V4 group split; use baselines_v4/exp_v4_* for strict train/test isolation."

    exp_id = f"canon_{dataset_name.replace('-', '_')}_{engine.replace('-', '_')}"
    result = {
        "experiment_id": exp_id,
        "dataset_id": dataset_name,
        "dataset_version": spec["version"],
        "dataset_sha256": ds_hashes,
        "dataset_split": spec["split"],
        "record_count": len(records),
        "unique_texts": len(set(raw_texts)),
        "unique_normalized_texts": len(set(norm_texts)),
        "unique_templates": len(set(tmpl_texts)),
        "effective_sample_size": {
            "rows": len(records),
            "unique_raw_texts": len(set(raw_texts)),
            "unique_normalized_texts": len(set(norm_texts)),
            "independent_template_groups": len(set(group_ids)),
            "compression_ratio": round(len(records) / max(len(set(group_ids)), 1), 2),
        },
        "model_id": model_id,
        "model_version": model_id,
        "policy_version": policy_ver,
        "model_artifact_hash": art_hash,
        "artifact_checksums": {
            "dataset_raw_sha256": ds_hashes.get("raw_sha256"),
            "dataset_canonical_lf_sha256": ds_hashes.get("canonical_lf_sha256"),
            "dataset_canonical_logical_sha256": ds_hashes.get("canonical_logical_sha256"),
            "model_artifact_hash": art_hash,
        },
        "training_configuration": training_cfg,
        "source_commit_sha": _git_commit_sha(),
        "random_seed": seed,
        "hardware_information": {
            "cpu_model": platform.processor() or "unknown",
            "cpu_count": os.cpu_count(),
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "os": platform.platform(),
        },
        "environment": {
            "python_version": platform.python_version(),
            "os": platform.platform(),
            "torch_version": torch.__version__,
            "cpu_count": os.cpu_count(),
        },
        "metric_definitions": {
            "category_accuracy": "exact match proportion across 14 categories",
            "category_macro_f1": "unweighted arithmetic mean of F1 across 14 category labels",
            "balanced_accuracy": "unweighted mean recall across active classes",
            "high_risk_recall": "TP / (TP + FN) for requires_human=True tickets",
            "critical_recall": "TP / total for ground-truth critical priority tickets escalated to human",
            "cluster_bootstrap_95ci": "1000-resample cluster bootstrap at template/group_id level (2.5th, 97.5th percentiles)",
        },
        "evaluation_timestamp": datetime.now(timezone.utc).isoformat(),
        "evaluation_script": "nexus/evaluate.py",
        "category_metrics": {
            "accuracy": cat_m["accuracy"],
            "balanced_accuracy": cat_m["macro_recall"],
            "macro_precision": cat_m["macro_precision"],
            "macro_recall": cat_m["macro_recall"],
            "macro_f1": cat_m["macro_f1"],
            "weighted_f1": cat_m["weighted_f1"],
            "per_class": cat_m["per_class"],
            "confusion_matrix": cat_m["confusion_matrix"],
        },
        "priority_metrics": {
            "accuracy": prio_m["accuracy"],
            "balanced_accuracy": prio_m["macro_recall"],
            "macro_f1": prio_m["macro_f1"],
            "weighted_f1": prio_m["weighted_f1"],
            "adjacent_class_accuracy": prio_m["adjacent_class_accuracy"],
            "critical_recall": prio_m["critical_recall"],
            "per_class": prio_m["per_class"],
            "confusion_matrix": prio_m["confusion_matrix"],
        },
        "language_metrics": {
            "overall_accuracy": lang_m["accuracy"],
            "macro_f1": lang_m["macro_f1"],
            "breakdown": lang_breakdown,
        },
        "escalation_metrics": {
            "overall_escalation_rate": round((tp + fp) / len(records), 4),
            "high_risk_recall": round(tp / (tp + fn), 4) if (tp + fn) else 1.0,
            "high_risk_precision": round(tp / (tp + fp), 4) if (tp + fp) else 1.0,
            "high_risk_false_negatives": fn,
            "high_risk_false_positives": fp,
            "unnecessary_escalation_rate": round(fp / (fp + tn), 4) if (fp + tn) else 0.0,
            "critical_recall": round(crit_tp / crit_tot, 4) if crit_tot else 1.0,
            "critical_false_negatives": crit_tot - crit_tp,
            "safety_risk_separation": {
                "safety_risk_support": sum(gt_risks),
                "safety_risk_recall": round(r_tp / (r_tp + r_fn), 4) if (r_tp + r_fn) else 1.0,
                "safety_risk_precision": round(r_tp / (r_tp + r_fp), 4) if (r_tp + r_fp) else 1.0,
                "safety_risk_fn": r_fn,
                "safety_risk_fp": r_fp,
                "operational_urgency_accuracy": prio_m["accuracy"],
            },
            "json_validity_rate": round(sum(1 for p in preds if p["json_valid"]) / len(records), 4),
        },
        "latency_ms": {
            "p50": round(float(np.percentile(lat_arr, 50)), 4),
            "p95": round(float(np.percentile(lat_arr, 95)), 4),
            "p99": round(float(np.percentile(lat_arr, 99)), 4),
            "mean": round(mean_lat, 4),
            "throughput_req_per_sec": round(1000.0 / max(mean_lat, 1e-6), 2),
            "measurement_mode": (
                "cached_embedding_head_amortized"
                if engine == "qwen-hybrid"
                else ("live_end_to_end" if (live or engine in ("heuristic", "heuristic-v3")) else "replay_cached_or_artifact")
            ),
            **(
                {"end_to_end_cpu_reference_p95_ms": 288.78}
                if engine == "qwen-hybrid"
                else {}
            ),
        },
        "policy_adjusted_metrics": {
            "note": "Category/priority after deterministic HumanEscalationPolicy keyword & safety overrides (contrasted with raw model head predictions above).",
            "category_accuracy": pol_cat_m["accuracy"],
            "category_macro_f1": pol_cat_m["macro_f1"],
            "priority_accuracy": pol_prio_m["accuracy"],
            "priority_macro_f1": pol_prio_m["macro_f1"],
            "priority_critical_recall": pol_prio_m["critical_recall"],
        },
        "statistical_uncertainty": {
            "row_level_wilson_95ci": {
                "category_accuracy": wilson_ci(cat_hits, len(records)),
                "priority_accuracy": wilson_ci(prio_hits, len(records)),
                "assumptions": "Assumes IID row sampling; overstates precision when rows repeat templates.",
            },
            "cluster_level_bootstrap_95ci": {
                "category_accuracy": cluster_bootstrap_ci(group_ids, gt_cats, pr_cats, _acc_fn, n_boot=1000, seed=seed, metric_kind="accuracy"),
                "category_macro_f1": cluster_bootstrap_ci(group_ids, gt_cats, pr_cats, _f1_cat, n_boot=1000, seed=seed, metric_kind="macro_f1", labels=CATEGORIES),
                "priority_accuracy": cluster_bootstrap_ci(group_ids, gt_prios, pr_prios, _acc_fn, n_boot=1000, seed=seed, metric_kind="accuracy"),
                "priority_macro_f1": cluster_bootstrap_ci(group_ids, gt_prios, pr_prios, _f1_prio, n_boot=1000, seed=seed, metric_kind="macro_f1", labels=PRIORITIES),
                "assumptions": "Non-parametric cluster bootstrap resampling independent template/scenario groups with replacement; accounts for intra-template correlation.",
            },
        },
        "known_limitations": [
            "Synthetic V2 clean splits exhibit template redundancy (7.31x compression on test_clean) and stochastic priority label noise (41/291 conflicting unique test texts).",
            "Human-development split (N=184) was exposed during rule & policy refinement; independent virgin human validation (N>=300) remains PENDING.",
            "Heuristic mode emits confidence=null (confidence_status='unavailable'); generative Qwen token likelihood is not a calibrated class probability.",
        ],
    }

    out_dir = output_dir or CANONICAL_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{exp_id}.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return result


def run_all_canonical_evaluations(seed: int = 42, live: bool = False) -> Dict[str, Any]:
    """Run all authoritative canonical dataset/engine evaluations."""
    pairs = [
        ("synthetic-test", "heuristic"),
        ("synthetic-test", "qwen"),
        ("human-development", "heuristic"),
        ("v3-test", "heuristic"),
        ("v4-test", "heuristic"),
    ]
    hyb_weights = ROOT / "experiments/artifacts/v2_models/nexus_v2_hybrid_multitask_head.pt"
    if hyb_weights.exists():
        pairs.append(("v3-test", "qwen-hybrid"))
        pairs.append(("v4-test", "qwen-hybrid"))

    summaries: Dict[str, Any] = {}
    for ds, eng in pairs:
        res = run_canonical_evaluation(ds, eng, seed=seed, live=live)
        summaries[res["experiment_id"]] = {
            "dataset_id": ds,
            "engine": eng,
            "record_count": res["record_count"],
            "category_accuracy": res["category_metrics"]["accuracy"],
            "category_macro_f1": res["category_metrics"]["macro_f1"],
            "priority_accuracy": res["priority_metrics"]["accuracy"],
            "priority_macro_f1": res["priority_metrics"]["macro_f1"],
            "high_risk_recall": res["escalation_metrics"]["high_risk_recall"],
            "critical_recall": res["escalation_metrics"]["critical_recall"],
        }
    return summaries
