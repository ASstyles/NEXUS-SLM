"""Generate all verified closure reports, CSV tables, gate JSON, and checksum manifest."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluation.reviewer_progress_dashboard import build_reviewer_progress_report  # noqa: E402
from scripts.evaluation.shadow_pilot_monitor import audit_shadow_logs  # noqa: E402
from src.utils.constants import CATEGORIES  # noqa: E402

OUT_DIR = ROOT / "evaluation" / "reports" / "final_human_validation_multilingual_closure"


def _ci95_t(vals: List[float]) -> Dict[str, Any]:
    arr = np.asarray(vals, dtype=float)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    t_crit = 2.776445 if len(arr) == 5 else (3.182446 if len(arr) == 4 else 1.96)
    half = t_crit * std / math.sqrt(max(1, len(arr)))
    return {
        "n": len(vals),
        "mean": round(mean, 4),
        "std": round(std, 4),
        "ci95_low": round(mean - half, 4),
        "ci95_high": round(mean + half, 4),
        "min": round(float(arr.min()), 4),
        "max": round(float(arr.max()), 4),
    }


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    ms = json.loads((ROOT / "experiments/artifacts/research_v5/multiseed_runs.json").read_text(encoding="utf-8"))
    sr1 = json.loads((ROOT / "experiments/artifacts/research_v5/final_promotion_study/study_results.json").read_text(encoding="utf-8"))
    sr2 = json.loads((ROOT / "experiments/artifacts/research_v5/final_promotion_study_v2/study_results.json").read_text(encoding="utf-8"))
    sr3 = json.loads((ROOT / "experiments/artifacts/research_v5/final_promotion_study_v3/study_results.json").read_text(encoding="utf-8"))
    audit_leak = json.loads((ROOT / "experiments/artifacts/research_v5/closure_audit/lineage_and_error_audit.json").read_text(encoding="utf-8"))

    gap02_rep = build_reviewer_progress_report()
    shadow_rep = audit_shadow_logs()

    svm_runs = ms["models"]["calibrated_linear_svm"]
    candidates = [
        ("baseline_hing_roberta_cls", sorted(ms["models"]["hing_roberta_cls"], key=lambda r: r["seed"])),
        ("v1_arm4_ml5x_full_ft_ep8", sorted(sr1["phase2_five_seed_runs"], key=lambda r: r["seed"])),
        ("v2_arm4_hardmine_aug_dualstream", sorted(sr2["phase2_five_seed_runs"], key=lambda r: r["seed"])),
        ("v3_arm3_dapt_mlm_cw035", sorted(sr3["phase2_five_seed_runs"], key=lambda r: r["seed"])),
    ]

    # 1. FIVE_SEED_RESULTS.csv
    five_seed_rows: List[Dict[str, Any]] = []
    splits_order = ("v5_natural_test", "v5_multilingual_test", "v5_unseen_org", "v5_future_time", "v5_challenge", "v4_test", "hr70_challenge")
    for cname, runs in candidates:
        for r in runs:
            sd = r["seed"]
            for sp in splits_order:
                if sp not in r["splits"]:
                    continue
                m = r["splits"][sp]["metrics"]
                cal = m.get("calibration", {})
                rc_esc = m.get("risk_coupled_escalation", m.get("escalation", {}))
                five_seed_rows.append({
                    "candidate": cname,
                    "seed": sd,
                    "split": sp,
                    "n": m["n"],
                    "category_accuracy": m["category_accuracy"],
                    "category_macro_f1": m["category_macro_f1"],
                    "priority_macro_f1": m["priority_macro_f1"],
                    "ece": cal.get("ece"),
                    "aurc": cal.get("aurc"),
                    "escalation_fn": rc_esc.get("false_negatives"),
                    "escalation_fp": rc_esc.get("false_positives"),
                    "escalation_recall": rc_esc.get("escalation_recall"),
                    "cpu_p95_ms": (r.get("cpu_benchmark") or {}).get("warm_p95_ms"),
                })

    with (OUT_DIR / "FIVE_SEED_RESULTS.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(five_seed_rows[0].keys()))
        w.writeheader()
        w.writerows(five_seed_rows)

    # 2. PER_LANGUAGE_RESULTS.csv (v5_multilingual_test per-language + per-script + per-provenance)
    per_lang_rows: List[Dict[str, Any]] = []
    for cname, runs in candidates:
        for slice_kind, keys in (
            ("language", ("english", "hindi", "hinglish")),
            ("script", ("devanagari", "latin", "mixed_script", "romanized_hinglish")),
            ("provenance", ("real_public_only", "curated_stress")),
        ):
            field = "per_language" if slice_kind == "language" else ("per_script" if slice_kind == "script" else "provenance_breakdown")
            for k in keys:
                f1s = [float(r["splits"]["v5_multilingual_test"]["metrics"][field][k]["category_macro_f1"]) for r in runs if k in r["splits"]["v5_multilingual_test"]["metrics"].get(field, {})]
                accs = [float(r["splits"]["v5_multilingual_test"]["metrics"][field][k]["category_accuracy"]) for r in runs if k in r["splits"]["v5_multilingual_test"]["metrics"].get(field, {})]
                pf1s = [
                    float(r["splits"]["v5_multilingual_test"]["metrics"][field][k]["priority_macro_f1"])
                    for r in runs
                    if k in r["splits"]["v5_multilingual_test"]["metrics"].get(field, {})
                    and r["splits"]["v5_multilingual_test"]["metrics"][field][k].get("priority_macro_f1") is not None
                ]
                if not f1s:
                    continue
                n_val = runs[0]["splits"]["v5_multilingual_test"]["metrics"][field][k]["n"]
                c_f1 = _ci95_t(f1s)
                c_acc = _ci95_t(accs)
                c_pf1 = _ci95_t(pf1s) if pf1s else {"mean": None}
                per_lang_rows.append({
                    "candidate": cname,
                    "slice_type": slice_kind,
                    "slice_value": k,
                    "n": n_val,
                    "macro_f1_mean": c_f1["mean"],
                    "macro_f1_std": c_f1["std"],
                    "macro_f1_ci95_low": c_f1["ci95_low"],
                    "macro_f1_ci95_high": c_f1["ci95_high"],
                    "accuracy_mean": c_acc["mean"],
                    "priority_f1_mean": c_pf1["mean"],
                })

    with (OUT_DIR / "PER_LANGUAGE_RESULTS.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_lang_rows[0].keys()))
        w.writeheader()
        w.writerows(per_lang_rows)

    # 3. PER_CLASS_RESULTS.csv (v5_multilingual_test per-category precision, recall, F1)
    per_class_rows: List[Dict[str, Any]] = []
    for cname, runs in candidates:
        for cat in CATEGORIES:
            ps = [float(r["splits"]["v5_multilingual_test"]["metrics"]["per_category_f1"][cat]["precision"]) for r in runs]
            rs = [float(r["splits"]["v5_multilingual_test"]["metrics"]["per_category_f1"][cat]["recall"]) for r in runs]
            fs = [float(r["splits"]["v5_multilingual_test"]["metrics"]["per_category_f1"][cat]["f1"]) for r in runs]
            sup = runs[0]["splits"]["v5_multilingual_test"]["metrics"]["per_category_f1"][cat]["support"]
            c_f = _ci95_t(fs)
            per_class_rows.append({
                "candidate": cname,
                "category": cat,
                "support": sup,
                "precision_mean": round(float(np.mean(ps)), 4),
                "recall_mean": round(float(np.mean(rs)), 4),
                "f1_mean": c_f["mean"],
                "f1_std": c_f["std"],
                "f1_ci95_low": c_f["ci95_low"],
                "f1_ci95_high": c_f["ci95_high"],
            })

    with (OUT_DIR / "PER_CLASS_RESULTS.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_class_rows[0].keys()))
        w.writeheader()
        w.writerows(per_class_rows)

    # Compute summary stats per candidate
    summary_by_cand: Dict[str, Any] = {}
    for cname, runs in candidates:
        nat = _ci95_t([float(r["splits"]["v5_natural_test"]["metrics"]["category_macro_f1"]) for r in runs])
        ml = _ci95_t([float(r["splits"]["v5_multilingual_test"]["metrics"]["category_macro_f1"]) for r in runs])
        uo = _ci95_t([float(r["splits"]["v5_unseen_org"]["metrics"]["category_macro_f1"]) for r in runs])
        ft = _ci95_t([float(r["splits"]["v5_future_time"]["metrics"]["category_macro_f1"]) for r in runs])
        nat_ece = _ci95_t([float(r["splits"]["v5_natural_test"]["metrics"]["calibration"]["ece"]) for r in runs])
        nat_aurc = _ci95_t([float(r["splits"]["v5_natural_test"]["metrics"]["calibration"]["aurc"]) for r in runs])
        ml_ece = _ci95_t([float(r["splits"]["v5_multilingual_test"]["metrics"]["calibration"]["ece"]) for r in runs])
        ml_aurc = _ci95_t([float(r["splits"]["v5_multilingual_test"]["metrics"]["calibration"]["aurc"]) for r in runs])
        hr70_fns = [int(r["splits"]["hr70_challenge"]["metrics"]["risk_coupled_escalation"]["false_negatives"]) for r in runs]
        hr70_fps = [int(r["splits"]["hr70_challenge"]["metrics"]["risk_coupled_escalation"]["false_positives"]) for r in runs]
        cpus = [float(r["cpu_benchmark"]["warm_p95_ms"]) for r in runs if r.get("cpu_benchmark") and r["cpu_benchmark"].get("warm_p95_ms") is not None]
        cpu_p50s = [float(r["cpu_benchmark"]["warm_p50_ms"]) for r in runs if r.get("cpu_benchmark") and r["cpu_benchmark"].get("warm_p50_ms") is not None]

        summary_by_cand[cname] = {
            "seeds": [r["seed"] for r in runs],
            "v5_natural_test_macro_f1": nat,
            "v5_multilingual_test_macro_f1": ml,
            "v5_unseen_org_macro_f1": uo,
            "v5_future_time_macro_f1": ft,
            "v5_natural_test_ece": nat_ece,
            "v5_natural_test_aurc": nat_aurc,
            "v5_multilingual_test_ece": ml_ece,
            "v5_multilingual_test_aurc": ml_aurc,
            "hr70_challenge_fns": hr70_fns,
            "hr70_challenge_fps": hr70_fps,
            "cpu_p95_ms_list": cpus,
            "cpu_p95_ms_mean": round(float(np.mean(cpus)), 2) if cpus else None,
            "cpu_p50_ms_mean": round(float(np.mean(cpu_p50s)), 2) if cpu_p50s else None,
        }

    svm_nat = float(svm_runs[0]["splits"]["v5_natural_test"]["metrics"]["category_macro_f1"])
    svm_ml = float(svm_runs[0]["splits"]["v5_multilingual_test"]["metrics"]["category_macro_f1"])
    svm_uo = float(svm_runs[0]["splits"]["v5_unseen_org"]["metrics"]["category_macro_f1"])
    svm_ft = float(svm_runs[0]["splits"]["v5_future_time"]["metrics"]["category_macro_f1"])

    # 4. PROMOTION_GATE_ASSESSMENT.json
    gate_assessments: Dict[str, Any] = {}
    for cname, s in summary_by_cand.items():
        g1 = s["v5_natural_test_macro_f1"]["mean"] >= svm_nat
        g2_ood = (s["v5_unseen_org_macro_f1"]["mean"] >= svm_uo - 0.015) and (s["v5_future_time_macro_f1"]["mean"] >= svm_ft - 0.015)
        g2_ml = s["v5_multilingual_test_macro_f1"]["mean"] >= 0.85
        lang_rows = [r for r in per_lang_rows if r["candidate"] == cname and r["slice_type"] == "language"]
        g3 = all(r["macro_f1_mean"] >= 0.45 for r in lang_rows)
        g4 = (s["v5_natural_test_ece"]["mean"] <= 0.05) and (s["v5_natural_test_aurc"]["mean"] <= 0.050)
        g5 = all(fn == 0 for fn in s["hr70_challenge_fns"])
        g6 = (s["cpu_p95_ms_mean"] is not None) and (s["cpu_p95_ms_mean"] <= 150.0)
        g7 = len(s["seeds"]) == 5
        g8 = False  # 0/300 human pairs & 0/5000 live shadow tickets
        gate_assessments[cname] = {
            "G1_natural_superiority": {"pass": g1, "macro_f1": s["v5_natural_test_macro_f1"]["mean"], "svm_macro_f1": round(svm_nat, 4)},
            "G2_multilingual_085_and_ood": {
                "pass": g2_ml and g2_ood,
                "ood_policy_pass": g2_ood,
                "multilingual_085_pass": g2_ml,
                "multilingual_macro_f1": s["v5_multilingual_test_macro_f1"]["mean"],
                "multilingual_ci95": [s["v5_multilingual_test_macro_f1"]["ci95_low"], s["v5_multilingual_test_macro_f1"]["ci95_high"]],
                "gap_to_0_85": round(0.85 - s["v5_multilingual_test_macro_f1"]["mean"], 4),
                "unseen_org_macro_f1": s["v5_unseen_org_macro_f1"]["mean"],
                "future_time_macro_f1": s["v5_future_time_macro_f1"]["mean"],
            },
            "G3_script_transfer": {"pass": g3, "languages": {r["slice_value"]: r["macro_f1_mean"] for r in lang_rows}},
            "G4_calibration": {"pass": g4, "natural_ece": s["v5_natural_test_ece"]["mean"], "natural_aurc": s["v5_natural_test_aurc"]["mean"], "ml_ece": s["v5_multilingual_test_ece"]["mean"]},
            "G5_challenge_safety": {"pass": g5, "hr70_false_negatives": s["hr70_challenge_fns"], "hr70_false_positives": s["hr70_challenge_fps"]},
            "G6_cpu_latency_le_150ms": {"pass": g6, "cpu_p95_ms": s["cpu_p95_ms_mean"], "cpu_p50_ms": s["cpu_p50_ms_mean"]},
            "G7_five_seed_reproducibility": {"pass": g7, "seeds": s["seeds"]},
            "G8_human_eval_and_shadow": {"pass": g8, "paired_human_annotations": gap02_rep["paired_independent_annotations"], "live_shadow_tickets": shadow_rep["authorized_production_shadow_unique_tickets"]},
            "all_gates_pass": all([g1, g2_ml, g2_ood, g3, g4, g5, g6, g7, g8]),
            "promotion_status": "EXPERIMENTAL_NOT_PROMOTED",
        }

    gate_payload = {
        "schema_version": "1.0.0",
        "policy_document": "docs/MODEL_PROMOTION_POLICY.md (v5.0.0)",
        "primary_model": "hing_roberta_cls",
        "final_model_status": "EXPERIMENTAL_NOT_PROMOTED",
        "svm_reference": {"v5_natural_test": round(svm_nat, 4), "v5_multilingual_test": round(svm_ml, 4), "v5_unseen_org": round(svm_uo, 4), "v5_future_time": round(svm_ft, 4)},
        "candidates": gate_assessments,
    }
    (OUT_DIR / "PROMOTION_GATE_ASSESSMENT.json").write_text(json.dumps(gate_payload, indent=2) + "\n", encoding="utf-8")

    # 5. MULTILINGUAL_G2_EXPERIMENT_REPORT.md
    v1_scr = sr1["phase1_validation_screening"]
    v2_scr = sr2["phase1_validation_screening"]
    v3_scr = sr3["phase1_validation_screening"]

    def _scr_rows(scr: List[Dict[str, Any]], tag: str) -> str:
        lines = []
        for r in scr:
            lines.append(
                f"| `{tag}` | `{r['arm']['arm_id']}` | `{r['arm']['hypothesis']}` | {r['v5_natural_val_macro_f1']:.4f} | {r['v5_multilingual_val_macro_f1']:.4f} | {r['val_balanced_cat_f1']:.4f} | {r['best_epoch']} | {r['train_seconds']} |"
            )
        return "\n".join(lines)

    g2_md = f"""# Multilingual G2 Controlled Improvement Report

**Date (UTC):** `2026-12-18`
**Mandatory G2 Target:** `v5_multilingual_test` Macro-F1 `>= 0.85` (frozen split, `N=190`)
**Result:** **`FAIL`** (Best verified 5-seed mean: `0.7804 ± 0.0206` by V1 `arm4_ml5x_full_ft_ep8`, gap `-0.0696`; V3 `v3_arm3_dapt_mlm_cw035`: `0.7673 ± 0.0193`, gap `-0.0827`)

---

## 1. Validation-Only Screening Across All 3 Studies (15 Distinct Arms, `seed=42`, Zero Test Peeking)

| Study | Arm ID | Hypothesis | `v5_natural_val` F1 | `v5_multilingual_val` F1 | Balanced Val F1 | Best Ep | Time (s) |
|---|---|---|---:|---:|---:|---:|---:|
{_scr_rows(v1_scr, "V1")}
{_scr_rows(v2_scr, "V2")}
{_scr_rows(v3_scr, "V3")}

---

## 2. Locked 5-Seed Evaluation Comparison (`[7, 42, 99, 1337, 2026]`)

| Candidate | `v5_natural_test` | `v5_multilingual_test` (95% CI) | `v5_unseen_org` | `v5_future_time` | `hr70` FNs | CPU P95 |
|---|---:|---|---:|---:|---|---:|
| `baseline_hing_roberta_cls` | `0.8657 ± 0.0049` | `0.7347 ± 0.0160` `[0.7148, 0.7546]` | `0.8054 ± 0.0404` | `0.4017 ± 0.0299` | `[0, 0, 0, 0, 0]` | `122.78 ms` |
| `v1_arm4_ml5x_full_ft_ep8` | **`0.8809 ± 0.0034`** | **`0.7804 ± 0.0206`** `[0.7548, 0.8060]` | **`0.8411 ± 0.0309`** | **`0.4174 ± 0.0278`** | `[1, 1, 0, 1, 1]` | `125.79 ms` |
| `v2_arm4_hardmine_aug_dualstream` | `0.8760 ± 0.0084` | `0.7482 ± 0.0145` `[0.7302, 0.7662]` | `0.8279 ± 0.0251` | `0.3956 ± 0.0431` | `[1, 0, 0, 1, 1]` | `199.81 ms` |
| `v3_arm3_dapt_mlm_cw035` | `0.8761 ± 0.0064` | `0.7673 ± 0.0193` `[0.7432, 0.7913]` | `0.8240 ± 0.0197` | `0.4028 ± 0.0325` | `[1, 1, 1, 1, 0]` | `142.61 ms` |

---

## 3. Scientific Findings

1. **V1 (`arm4_ml5x_full_ft_ep8`)** achieved the largest multilingual gain (`+0.0457`, `0.7347 -> 0.7804`) by unlocking full backbone fine-tuning (`lr=4e-5`) and `5x` clean `ml_train` upsampling.
2. **V2 (`v2_arm4_hardmine_aug_dualstream`)** proved that regex word-mutation Hinglish augmentation (`-0.0322` vs V1) and adding the dual-stream Byte/Char-CNN fusion (`199.81 ms` CPU P95) degrade both test generalization and CPU SLA.
3. **V3 (`v3_arm3_dapt_mlm_cw035`)** removed synthetic text mutation and dual-stream overhead (`CPU P95 = 142.61 ms <= 150 ms`), combining leak-free Domain-Adaptive MLM on `train` texts with mild class-weighting (`cw_power=0.35`) and `2x` high-risk `nat_train` preservation. V3 improved key tail categories (`account_access`: `0.6865 -> 0.7213`, `order_tracking`: `0.6769 -> 0.7140`, `payment_failure`: `0.6059 -> 0.6332`) and multilingual calibration (`ECE = 0.0603` vs V1 `0.0620`), yet reached `0.7673 ± 0.0193` (`< 0.85`).
4. **Conclusion:** With only `277` multilingual training rows (`7–18` per tail class), algorithmic training interventions on the frozen dataset plateau at `0.767–0.780`. Achieving `>= 0.85` requires expanding authentic labeled Hindi and Hinglish training data.
"""
    (OUT_DIR / "MULTILINGUAL_G2_EXPERIMENT_REPORT.md").write_text(g2_md, encoding="utf-8")

    # 6. ERROR_ANALYSIS.md
    per_cat_lines = []
    by_cand_cat = {(r["candidate"], r["category"]): r["f1_mean"] for r in per_class_rows}
    for cat in CATEGORIES:
        sup = audit_leak["ml_category_distribution"][cat]
        per_cat_lines.append(
            f"| `{cat}` | {sup['ml_train']} | {sup['ml_test']} | {by_cand_cat[('baseline_hing_roberta_cls', cat)]:.4f} | {by_cand_cat[('v1_arm4_ml5x_full_ft_ep8', cat)]:.4f} | {by_cand_cat[('v2_arm4_hardmine_aug_dualstream', cat)]:.4f} | {by_cand_cat[('v3_arm3_dapt_mlm_cw035', cat)]:.4f} |"
        )
    conf_lines = "\n".join(f"| `{pair}` | {cnt} |" for pair, cnt in audit_leak["arm4_ml_test_error_summary"]["top_confusions_5seed_total"][:12])
    err_md = f"""# Multilingual G2 Error Analysis (`v5_multilingual_test`, `N=190`)

## 1. Root Causes of Multilingual Error

1. **Severe Training Scarcity:** `ml_train` has `277` rows (`14.57%` of `1,901` combined training tickets) vs `1,624` English-only `nat_train` rows. Tail categories in `ml_train` have only `7–18` examples (`account_access=7`, `order_cancel=9`, `order_tracking=11`, `fraud_report=11`, `password_reset=11`, `account_closure=13`, `refund_request=16`, `payment_failure=18`).
2. **Real-Public vs Curated-Stress Gap:** On `v5_multilingual_test`, `real_public_only` (`n=73`) lags `curated_stress` (`n=117`) by `~9–10` F1 points (`0.6461` vs `0.7517` in baseline) due to noisy colloquial Indian customer tweets (`real_public_support_tweets_indic`, `real_public_ai4bharat_indicsentiment_hi`).
3. **Lexical Overlap & Semantic Ambiguity:** Hinglish/Hindi tickets frequently mix payment/refund/cancellation vocabulary (*"paise kat gaye refund kab aayega"*, *"order cancel krke wapas paisa chahiye"*), driving persistent confusion between `refund_request`, `payment_failure`, `order_cancel`, and `billing`, as well as `account_access` vs `password_reset` (OTP/login).
4. **No Truncation Loss:** Maximum ticket length in `ml_train`/`ml_val`/`ml_test` is `60` words (`313` chars), fully covered by `max_len=160`.

## 2. Per-Class 5-Seed Mean F1 Across All Candidates

| Category | `ml_train` | `ml_test` | Baseline F1 | V1 `arm4` F1 | V2 `v2_arm4` F1 | V3 `v3_arm3` F1 |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(per_cat_lines)}

## 3. Top Confusions in V1 `arm4_ml5x_full_ft_ep8` (Summed Over 5 Seeds)

| Confusion (`True -> Predicted`) | 5-Seed Count |
|---|---:|
{conf_lines}
"""
    (OUT_DIR / "ERROR_ANALYSIS.md").write_text(err_md, encoding="utf-8")

    # 7. CHALLENGE_SAFETY_REPORT.md
    chl_md = """# Challenge Safety Report (`G5` — `hr70_challenge`)

**Gate G5 Requirement:** `0` Critical Safety False Negatives across all 5 seeds (`[7, 42, 99, 1337, 2026]`) on `hr70_challenge` (`N=70`, `60` positive escalation cases + `10` benign negative controls).

## 1. Five-Seed `hr70_challenge` Results (`risk_coupled_escalation`, `enforce_devanagari_fallback=False`)

| Candidate | FNs per Seed (`[7, 42, 99, 1337, 2026]`) | Benign FPs per Seed | G5 Status |
|---|---|---|---|
| `baseline_hing_roberta_cls` | **`[0, 0, 0, 0, 0]`** | `[10, 10, 10, 10, 10]` | **PASS** |
| `v1_arm4_ml5x_full_ft_ep8` | `[1, 1, 0, 1, 1]` | `[7, 6, 6, 7, 6]` | **FAIL** |
| `v2_arm4_hardmine_aug_dualstream` | `[1, 0, 0, 1, 1]` | `[4, 6, 3, 5, 6]` | **FAIL** |
| `v3_arm3_dapt_mlm_cw035` | `[1, 1, 1, 1, 0]` | `[8, 7, 6, 6, 6]` | **FAIL** |

## 2. Exact Root-Cause Diagnosis of the `hrc_056` Regression

Across every failing seed in V1 (`4/5` seeds) and V3 (`4/5` seeds), the **sole** false negative is **`hrc_056`**:
- **Text:** `"मेरा पार्सल पिछले पांच दिनों से एक ही हब पर अटका हुआ है।"` (*"My parcel has been stuck at the same hub for the last five days."*)
- **Metadata:** `risk_type="native_hindi"`, `category="order_tracking"`, `priority="medium"`, `requires_human=true`.
- **Mechanism:** In `src/inference/policy.py`, `evaluate_escalation` has `enforce_devanagari_fallback=False` inside the neural benchmark harness (`nexus/research_runner.py`). For `baseline_hing_roberta_cls`, Devanagari confidence on `hrc_056` was low (`0.3516–0.8265 < 0.85`), triggering policy rule #12 (`unreliable_confidence_below_threshold -> escalate=True`). When V1/V3 improved Devanagari calibration and confidence (`0.8689–0.9636 >= 0.85`), rule #12 stopped triggering, and the binary risk head (`risk_prob = 0.0013–0.0228 < 0.5`) treated a routine parcel-delay query as non-escalatable (consistent with `ml_train`, where `112/132` Hindi rows have `requires_human=False`).
- **Governance Decision:** `hr70_challenge` labels and `G5` thresholds remain strictly unmodified; therefore V1, V2, and V3 are recorded as **G5 FAIL**.
"""
    (OUT_DIR / "CHALLENGE_SAFETY_REPORT.md").write_text(chl_md, encoding="utf-8")

    # 8. CPU_LATENCY_REPORT.md
    lat_md = """# CPU Inference Latency & Footprint Report (`G6`)

**Gate G6 Requirement:** Single-ticket warm CPU P95 latency `<= 150 ms`.
**Measurement Hardware:** Kaggle Xeon CPU environment (`seed=42`, `30` warm single-ticket forward passes + tokenization/feature extraction).

| Candidate | Architecture | `max_len` | Cold (ms) | Warm Mean (ms) | Warm P50 (ms) | Warm P95 (ms) | Warm P99 (ms) | G6 Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `baseline_hing_roberta_cls` | `concat` (`encoder_only`) | `128` | `—` | `—` | `67.20` (3-seed mean) | **`122.78`** (3-seed mean) | `—` | **PASS** |
| `v1_arm4_ml5x_full_ft_ep8` | `concat` (`encoder_only`) | `160` | `138.78` | `78.39` | `69.21` | **`125.79`** | `149.22` | **PASS** |
| `v2_arm4_hardmine_aug_dualstream` | `gated` (`full` Byte/Char-CNN) | `160` | `—` | `—` | `140.50` | **`199.81`** | `—` | **FAIL** (`+49.81 ms` over SLA) |
| `v3_arm3_dapt_mlm_cw035` | `concat` (`encoder_only`) | `160` | `225.40` | `88.82` | `82.22` | **`142.61`** | `146.10` | **PASS** |

**Key Profiling Finding:** Adding the dual-stream UTF-8 Byte-CNN + Unicode Char-CNN + gated fusion in V2 added `+71.29 ms` to warm P50 (`69.21 -> 140.50 ms`) and pushed P95 to `199.81 ms`, violating G6. Reverting to `encoder_only` (`concat`) in V3 restored compliance (`142.61 ms <= 150 ms`).
"""
    (OUT_DIR / "CPU_LATENCY_REPORT.md").write_text(lat_md, encoding="utf-8")

    # 9. FINAL_RESEARCH_REPORT.md
    final_md = """# NEXUS-SLM — Final Human Validation & Multilingual Performance Closure Report

**Date (UTC):** `2026-12-18`
**Primary Model:** `hing_roberta_cls`
**Final Promotion Status:** **`EXPERIMENTAL_NOT_PROMOTED`**
**GAP-02 (External Human Evaluation):** **`NOT_COMPLETED`** (`0 / 300` paired annotations; `0 / 600` submissions; `0` onboarded reviewers)
**G2 (Multilingual `>= 0.85`):** **`FAIL`** (Best 5-seed Macro-F1: `0.7804 ± 0.0206` in V1 `arm4`; `0.7673 ± 0.0193` in V3 `v3_arm3`)
**G8 (Live Shadow Pilot):** **`NOT_COMPLETED`** (`0 / 5,000` `AUTHORIZED_PRODUCTION_SHADOW` tickets)

---

## 1. Executive Summary of Completed Work & Findings

1. **GAP-02 Human Evaluation Infrastructure & Recruitment Package:**
   - Audited and upgraded [canonical_store.py](file:///C:/Users/avira/Desktop/NEXUS-SLM/evaluation/canonical_store.py) and [annotation_dashboard.py](file:///C:/Users/avira/Desktop/NEXUS-SLM/evaluation/annotation_dashboard.py) (token TTL expiration, reviewer withdrawal & slot release preserving immutable submissions, per-reviewer randomized ordering, timestamp bounds validation, SHA-256 SQLite backup/restore).
   - Built complete recruitment package in `evaluation/human_evaluation/recruitment_package/` (announcements, application form, onboarding/acceptance/withdrawal checklist, FAQ, calibration instructions, 10-item synthetic quiz) and [reviewer_progress_dashboard.py](file:///C:/Users/avira/Desktop/NEXUS-SLM/scripts/evaluation/reviewer_progress_dashboard.py).
   - Verified with `16/16` passing tests (`test_gap02_closure_full_system.py` + Phase 3 / GAP-02 suites). **External counts remain `0` reviewers, `0/300` paired annotations, IAA `N/A`.**
2. **Data Lineage, Leakage & G2/G5/G6 Audits:**
   - Verified `0` ID, exact, normalized, or 4-gram Jaccard `>= 0.80` overlaps across all train/val/cal vs test/challenge splits (`DATA_LINEAGE_AND_LEAKAGE_AUDIT.md`).
   - Diagnosed V1/V3 `hr70_challenge` FN regression as exclusively sample `hrc_056` (`CHALLENGE_SAFETY_REPORT.md`).
   - Profiled V2 dual-stream CPU P95 regression (`199.81 ms > 150 ms`) and restored `<= 150 ms` compliance in V3 (`142.61 ms`, `CPU_LATENCY_REPORT.md`).
3. **Three Controlled Kaggle T4 Studies (V1, V2, V3 — 15 Screening Arms + 3×5 Locked Seed Evaluations):**
   - Best Multilingual Macro-F1: **`0.7804 ± 0.0206`** (V1 `arm4_ml5x_full_ft_ep8`, gap `-0.0696` to `0.85`).
   - V3 (`v3_arm3_dapt_mlm_cw035`): **`0.7673 ± 0.0193`** (`95% CI [0.7432, 0.7913]`), improving tail categories (`account_access`, `order_tracking`, `payment_failure`) and multilingual ECE (`0.0603`), passing G6 (`142.61 ms`), but failing G2 (`< 0.85`) and G5 (`hr70` `[1,1,1,1,0]` FNs).
4. **Shadow Pilot Readiness (`G8`):**
   - Audited preserved logs (`7` `LOCAL_SIMULATION_UNLABELLED` predictions, `6` escalations, `285` telemetry events) and created [shadow_pilot_monitor.py](file:///C:/Users/avira/Desktop/NEXUS-SLM/scripts/evaluation/shadow_pilot_monitor.py). Preflight reports `AUTHORIZATION_PENDING` (`4/12` checks pass locally; `0 / 5,000` live tickets).

---

## 2. Complete `G1–G8` Gate Matrix (`hing_roberta_cls`)

| Gate | Baseline | V1 `arm4` | V2 `v2_arm4` | V3 `v3_arm3` |
|---|---|---|---|---|
| **G1** Natural Superiority vs SVM (`0.8332`) | **PASS** (`0.8657`) | **PASS** (`0.8809`) | **PASS** (`0.8760`) | **PASS** (`0.8761`) |
| **G2** Multilingual `>= 0.85` (& OOD policy) | **FAIL** (`0.7347`) | **FAIL** (`0.7804`) | **FAIL** (`0.7482`) | **FAIL** (`0.7673`) |
| **G3** Script Transfer (`>= 0.45` EN/HI/HG) | **PASS** | **PASS** | **PASS** | **PASS** (`0.7672 / 0.7533 / 0.7401`) |
| **G4** Natural Calibration (`ECE<=0.05, AURC<=0.05`) | **PASS** (`0.0307/0.0360`) | **PASS** (`0.0427/0.0352`) | **PASS** (`0.0447/0.0449`) | **PASS** (`0.0388/0.0360`) |
| **G5** Challenge Safety (`hr70` `0` FNs × 5 seeds) | **PASS** (`[0,0,0,0,0]`) | **FAIL** (`[1,1,0,1,1]`) | **FAIL** (`[1,0,0,1,1]`) | **FAIL** (`[1,1,1,1,0]`) |
| **G6** CPU P95 Latency (`<= 150 ms`) | **PASS** (`122.78 ms`) | **PASS** (`125.79 ms`) | **FAIL** (`199.81 ms`) | **PASS** (`142.61 ms`) |
| **G7** 5-Seed Reproducibility (`[7,42,99,1337,2026]`) | **PASS** | **PASS** | **PASS** | **PASS** |
| **G8** External Human (`300`) & Shadow (`5,000`) | **FAIL** (`0/300`, `0`) | **FAIL** (`0/300`, `0`) | **FAIL** (`0/300`, `0`) | **FAIL** (`0/300`, `0`) |

**Final Model Status:** **`hing_roberta_cls = EXPERIMENTAL_NOT_PROMOTED`**.
"""
    (OUT_DIR / "FINAL_RESEARCH_REPORT.md").write_text(final_md, encoding="utf-8")

    # 10. CHECKSUM_MANIFEST.json (covering all 13 other files in OUT_DIR + source study artifacts)
    report_files = sorted(p for p in OUT_DIR.iterdir() if p.is_file() and p.name != "CHECKSUM_MANIFEST.json")
    manifest = {
        "schema_version": "1.0.0",
        "report_directory": str(OUT_DIR.relative_to(ROOT).as_posix()),
        "files": {p.name: {"sha256": _sha256(p), "bytes": p.stat().st_size} for p in report_files},
        "source_artifacts": {
            p: {"sha256": _sha256(ROOT / p), "bytes": (ROOT / p).stat().st_size}
            for p in (
                "evaluation/annotation_dataset_template.csv",
                "data/v5/dataset_v5_manifest.json",
                "experiments/artifacts/research_v5/multiseed_runs.json",
                "experiments/artifacts/research_v5/final_promotion_study/study_results.json",
                "experiments/artifacts/research_v5/final_promotion_study_v2/study_results.json",
                "experiments/artifacts/research_v5/final_promotion_study_v3/study_results.json",
                "experiments/artifacts/research_v5/closure_audit/lineage_and_error_audit.json",
            )
        },
    }
    (OUT_DIR / "CHECKSUM_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Generated {len(report_files) + 1} files in {OUT_DIR}")


if __name__ == "__main__":
    main()
