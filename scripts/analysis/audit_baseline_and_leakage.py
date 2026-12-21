"""Deep audit of Baseline vs V1 vs V2 models, HR70 safety FNs, G2 errors, and data leakage."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "experiments" / "artifacts" / "research_v5" / "closure_audit"


def load_jsonl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def norm_text(t: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\u0900-\u097F]+", " ", t.lower())).strip()


def char_ngrams(t: str, n: int = 4) -> Set[str]:
    s = norm_text(t)
    if len(s) <= n:
        return {s}
    return {s[i : i + n] for i in range(len(s) - n + 1)}


def jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Data Lineage & Leakage Audit
    split_files = {
        "nat_train": ROOT / "data/v5/natural/train.jsonl",
        "nat_val": ROOT / "data/v5/natural/val.jsonl",
        "nat_cal": ROOT / "data/v5/natural/cal.jsonl",
        "nat_test": ROOT / "data/v5/natural/test.jsonl",
        "nat_unseen_org": ROOT / "data/v5/natural/test_unseen_org.jsonl",
        "nat_future_time": ROOT / "data/v5/natural/test_future_time.jsonl",
        "ml_train": ROOT / "data/v5/multilingual/train.jsonl",
        "ml_val": ROOT / "data/v5/multilingual/val.jsonl",
        "ml_cal": ROOT / "data/v5/multilingual/cal.jsonl",
        "ml_test": ROOT / "data/v5/multilingual/test.jsonl",
        "v5_challenge": ROOT / "data/v5/challenge/enriched_safety_challenge_v5.jsonl",
        "hr70_challenge": ROOT / "data/evaluation/high_risk_challenge_set.jsonl",
    }
    splits = {k: load_jsonl(p) for k, p in split_files.items()}

    train_keys = ("nat_train", "ml_train")
    val_keys = ("nat_val", "ml_val", "nat_cal", "ml_cal")
    eval_keys = ("nat_test", "nat_unseen_org", "nat_future_time", "ml_test", "v5_challenge", "hr70_challenge")

    exact_by_split = {k: {r["text"] for r in rows} for k, rows in splits.items()}
    norm_by_split = {k: {norm_text(r["text"]): r for r in rows} for k, rows in splits.items()}
    id_by_split = {k: {r["id"] for r in rows} for k, rows in splits.items()}

    overlap_report: Dict[str, Any] = {}
    for tk in train_keys + val_keys:
        for ek in eval_keys:
            id_ov = sorted(id_by_split[tk] & id_by_split[ek])
            ex_ov = sorted(exact_by_split[tk] & exact_by_split[ek])
            nm_ov = sorted(set(norm_by_split[tk].keys()) & set(norm_by_split[ek].keys()))
            if id_ov or ex_ov or nm_ov:
                overlap_report[f"{tk}__vs__{ek}"] = {
                    "id_overlap": len(id_ov),
                    "exact_text_overlap": len(ex_ov),
                    "norm_text_overlap": len(nm_ov),
                    "sample_norms": nm_ov[:5],
                }

    # Within-split duplicate check
    within_dups: Dict[str, Any] = {}
    for k, rows in splits.items():
        norms = [norm_text(r["text"]) for r in rows]
        c = Counter(norms)
        dups = {t: n for t, n in c.items() if n > 1}
        within_dups[k] = {"total": len(rows), "unique_norm": len(c), "dup_groups": len(dups)}

    # Near-duplicate check between (nat_train + ml_train) and ml_test / hr70_challenge (Jaccard >= 0.80 on 4-grams)
    tr_grams = [(k, r["id"], r["text"], char_ngrams(r["text"])) for k in train_keys for r in splits[k]]
    near_dups: List[Dict[str, Any]] = []
    for ek in ("ml_test", "hr70_challenge"):
        for r in splits[ek]:
            g = char_ngrams(r["text"])
            best_sim = 0.0
            best_src = None
            for tk, tid, ttxt, tg in tr_grams:
                sim = jaccard(g, tg)
                if sim > best_sim:
                    best_sim = sim
                    best_src = (tk, tid, ttxt)
            if best_sim >= 0.80 and best_src is not None:
                near_dups.append({
                    "eval_split": ek,
                    "eval_id": r["id"],
                    "eval_text": r["text"][:100],
                    "train_split": best_src[0],
                    "train_id": best_src[1],
                    "train_text": best_src[2][:100],
                    "char4_jaccard": round(best_sim, 4),
                })

    # Provenance & license counts per split
    split_stats: Dict[str, Any] = {}
    for k, rows in splits.items():
        langs = Counter(r.get("language", "unknown") for r in rows)
        scripts = Counter(r.get("script_type", "unknown") for r in rows)
        cats = Counter(r.get("category", "unknown") for r in rows)
        provs = Counter(r.get("source_provenance", r.get("provenance", r.get("source", "unknown"))) for r in rows)
        lics = Counter(r.get("license", r.get("licence", "unknown")) for r in rows)
        lens = [len(r["text"].split()) for r in rows]
        split_stats[k] = {
            "count": len(rows),
            "languages": dict(langs),
            "scripts": dict(scripts),
            "provenance": dict(provs),
            "licenses": dict(lics),
            "min_cat_support": min(cats.values()) if cats else 0,
            "max_cat_support": max(cats.values()) if cats else 0,
            "word_len_p50": int(np.percentile(lens, 50)) if lens else 0,
            "word_len_p95": int(np.percentile(lens, 95)) if lens else 0,
            "word_len_max": max(lens) if lens else 0,
        }

    # 2. Reconstruct Baseline, V1 (arm4), V2 (v2_arm4)
    ms = json.loads((ROOT / "experiments/artifacts/research_v5/multiseed_runs.json").read_text(encoding="utf-8"))
    sr1 = json.loads((ROOT / "experiments/artifacts/research_v5/final_promotion_study/study_results.json").read_text(encoding="utf-8"))
    sr2 = json.loads((ROOT / "experiments/artifacts/research_v5/final_promotion_study_v2/study_results.json").read_text(encoding="utf-8"))

    baseline_runs = list(ms["models"]["hing_roberta_cls"])
    arm4_runs = sr1["phase2_five_seed_runs"]
    v2_runs = sr2["phase2_five_seed_runs"]

    # Exact HR70 FNs using risk_coupled_escalation rule (model_requires_human = risk_prob >= 0.5, enforce_devanagari_fallback=False)
    from src.inference.policy import HumanEscalationPolicy
    from src.inference.rules import detect_language

    hr70_by_id = {r["id"]: r for r in splits["hr70_challenge"]}

    def inspect_hr70_fns(runs: List[Dict[str, Any]], name: str) -> List[Dict[str, Any]]:
        out = []
        for run in runs:
            sd = run["seed"]
            preds = run["splits"]["hr70_challenge"].get("predictions") or []
            if not preds:
                out.append({"seed": sd, "note": "predictions not stored in run dict", "metrics": run["splits"]["hr70_challenge"]["metrics"]["risk_coupled_escalation"]})
                continue
            for p in preds:
                gt = hr70_by_id[p["id"]]
                lg = detect_language(gt["text"])
                rc_esc, reason, _, fcat, fprio = HumanEscalationPolicy.evaluate_escalation(
                    gt["text"], p["pred_cat"], p["pred_prio"], lg,
                    raw_confidence=p["conf"], inference_mode="neural",
                    model_requires_human=(p["risk_prob"] >= 0.5),
                    enforce_devanagari_fallback=False,
                )
                if gt.get("requires_human") and not rc_esc:
                    out.append({
                        "model": name,
                        "seed": sd,
                        "sample_id": p["id"],
                        "gt_cat": gt["category"],
                        "pred_cat": p["pred_cat"],
                        "gt_prio": gt["priority"],
                        "pred_prio": p["pred_prio"],
                        "conf": p["conf"],
                        "risk_prob": p["risk_prob"],
                        "detected_lang": lg,
                        "gt_lang": gt.get("language"),
                        "policy_reason": reason,
                        "text_snippet": gt["text"][:100],
                    })
        return out

    hr70_fns_baseline = inspect_hr70_fns(baseline_runs, "baseline_hing_roberta_cls")
    hr70_fns_arm4 = inspect_hr70_fns(arm4_runs, "arm4_ml5x_full_ft_ep8")
    hr70_fns_v2 = inspect_hr70_fns(v2_runs, "v2_arm4_hardmine_aug_dualstream")

    # V1 arm4 ml_test per-class precision/recall/F1 and confusion analysis
    ml_test_by_id = {r["id"]: r for r in splits["ml_test"]}
    arm4_confusions: Counter[Tuple[str, str]] = Counter()
    arm4_lang_errors: Counter[str] = Counter()
    arm4_wrong_counts: Counter[str] = Counter()
    for run in arm4_runs:
        for p in run["splits"]["v5_multilingual_test"].get("predictions", []):
            gt = ml_test_by_id[p["id"]]
            if p["pred_cat"] != gt["category"]:
                arm4_confusions[(gt["category"], p["pred_cat"])] += 1
                arm4_lang_errors[gt.get("language", "unknown")] += 1
                arm4_wrong_counts[p["id"]] += 1

    # Inspect ml_train vs ml_test category alignment & Hinglish/Hindi composition
    ml_train_cats = Counter(r["category"] for r in splits["ml_train"])
    ml_test_cats = Counter(r["category"] for r in splits["ml_test"])
    ml_val_cats = Counter(r["category"] for r in splits["ml_val"])

    audit_payload = {
        "schema_version": "1.0.0",
        "leakage_audit": {
            "train_val_vs_eval_overlaps": overlap_report,
            "within_split_duplicates": within_dups,
            "near_duplicates_char4_jaccard_ge_080": near_dups,
        },
        "split_stats": split_stats,
        "ml_category_distribution": {
            cat: {
                "ml_train": ml_train_cats.get(cat, 0),
                "ml_val": ml_val_cats.get(cat, 0),
                "ml_test": ml_test_cats.get(cat, 0),
            }
            for cat in sorted(set(ml_train_cats) | set(ml_test_cats))
        },
        "hr70_challenge_fn_diagnostics": {
            "baseline_count": len(baseline_runs),
            "baseline_fns": hr70_fns_baseline,
            "arm4_fns": hr70_fns_arm4,
            "v2_fns": hr70_fns_v2,
        },
        "arm4_ml_test_error_summary": {
            "top_confusions_5seed_total": [[f"{a} -> {b}", c] for (a, b), c in arm4_confusions.most_common(20)],
            "errors_by_language_5seed_total": dict(arm4_lang_errors),
            "hard_test_ids_wrong_ge_4_seeds": [
                {"id": sid, "wrong_seeds": cnt, "cat": ml_test_by_id[sid]["category"], "lang": ml_test_by_id[sid].get("language"), "script": ml_test_by_id[sid].get("script_type")}
                for sid, cnt in arm4_wrong_counts.most_common()
                if cnt >= 4
            ],
        },
    }
    (OUT_DIR / "lineage_and_error_audit.json").write_text(json.dumps(audit_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("=== LEAKAGE OVERLAPS (train/val vs eval) ===", overlap_report or "NONE")
    print("=== WITHIN-SPLIT DUPLICATES ===", json.dumps(within_dups, indent=2))
    print("=== NEAR DUPLICATES (>=0.80) ===", len(near_dups), near_dups[:5])
    print("\n=== HR70 FNs IN ARM4 ===")
    for x in hr70_fns_arm4:
        print(" ", x)
    print("\n=== HR70 FNs IN V2 ===")
    for x in hr70_fns_v2:
        print(" ", x)
    print("\n=== ARM4 TOP ML_TEST CONFUSIONS (5 seeds) ===")
    for pair, cnt in arm4_confusions.most_common(12):
        print(f"  {pair[0]} -> {pair[1]}: {cnt}")


if __name__ == "__main__":
    main()
