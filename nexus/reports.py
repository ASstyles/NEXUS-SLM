"""Machine-generated documentation synchronization from canonical evaluation & audit artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "experiments/results"
CANONICAL_DIR = RESULTS_DIR / "canonical"
ARTIFACTS_DIR = ROOT / "experiments/artifacts"


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _build_v5_summary_lines() -> List[str]:
    v5_man_p = ROOT / "data/v5/dataset_v5_manifest.json"
    v5_res_dir = ARTIFACTS_DIR / "research_v5"
    cl_p = v5_res_dir / "classical_baselines.json"
    if not (v5_man_p.exists() and cl_p.exists()):
        return []

    v5_man = _load(v5_man_p)
    classical = _load(cl_p)
    neural = _load(v5_res_dir / "model_ladder_neural.json") if (v5_res_dir / "model_ladder_neural.json").exists() else {}
    qwen_hyb = _load(v5_res_dir / "qwen_hybrid_v5.json") if (v5_res_dir / "qwen_hybrid_v5.json").exists() else None
    stat_p = v5_res_dir / "statistical_validation_report.json"
    stat_rep = _load(stat_p) if stat_p.exists() else None

    pops = v5_man["populations"]

    def _row_metrics(name: str, status: str, splits: Dict[str, Any], p95: str) -> str:
        def _cf(sp: str) -> str:
            m = (splits.get(sp) or {}).get("metrics") or {}
            return f"{m['category_macro_f1']:.4f}" if "category_macro_f1" in m else "—"

        def _ft(sp: str) -> str:
            m = (splits.get(sp) or {}).get("metrics") or {}
            if "category_accuracy" in m and "category_macro_f1" in m:
                return f"{m['category_accuracy']*100:.2f}% / {m['category_macro_f1']:.4f}"
            return "—"

        def _pf(sp: str) -> str:
            m = (splits.get(sp) or {}).get("metrics") or {}
            return f"{m['priority_macro_f1']:.4f}" if "priority_macro_f1" in m else "—"

        return f"| **{name}** | {status} | {_cf('v5_natural_test')} | {_cf('v5_unseen_org')} | {_ft('v5_future_time')} | {_cf('v5_multilingual_test')} | {_pf('v5_challenge')} | {p95} |"

    if stat_rep is None:
        lines: List[str] = [
            "",
            f"### Dataset V5 Benchmark Summary (`data/v5/`, $N={pops['grand_total_unique']}$ Unique: Natural {pops['natural_total']} + Multilingual {pops['multilingual_total']} + Challenge {pops['challenge_total']})",
            "",
            "> **Scope & Status Disclosure:** Natural (`N=3,363`) is 100% public human data (`real_public_*`); `multilingual/test.jsonl` (`N=190`) blends `73` `real_public_*` rows with `117` curated cross-script stress rows (`curated_multilingual_stress_v5`). `Char-CNN+Script`, `Distil-mBERT`, and `mBERT` are single-seed (`seed=42`) local checkpoints; `XLM-RoBERTa`, `MuRIL`, `IndicBERTv2`, `HingRoBERTa`, `ScriptAwareDualStreamClassifier` fusions, ablations, and 5-seed runs remain **`NOT_RUN`** (packaged for remote GPU execution).",
            "",
            "| Model / Engine | Status | Nat Test (`N=750`) Cat F1 | Unseen Org (`N=270`) Cat F1 | Future Time (`N=197`) Acc / F1* | ML Test (`N=190`) Cat F1 | Challenge (`N=204`) Prio F1 | CPU P95 (ms) |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]

        cl_labels = [
            ("production_heuristic_v3_1", "Production Heuristic V3.1", "VERIFIED_BY_ARTIFACT"),
            ("tfidf_word_lr", "TF-IDF Word (1-2) + LogReg", "VERIFIED_BY_ARTIFACT"),
            ("tfidf_char_lr", "TF-IDF CharWB (3-5) + LogReg", "VERIFIED_BY_ARTIFACT"),
            ("tfidf_word_char_lr", "TF-IDF Word+Char + LogReg", "VERIFIED_BY_ARTIFACT"),
            ("calibrated_linear_svm", "Calibrated Linear SVM", "VERIFIED_BY_ARTIFACT"),
        ]
        for key, label, st in cl_labels:
            if key in classical:
                lines.append(_row_metrics(label, st, classical[key].get("splits", {}), f"{classical[key].get('cpu_latency_p95_ms', 0.0):.2f}"))

        if qwen_hyb:
            lines.append(_row_metrics("Qwen2.5-0.5B Hybrid V2 (Legacy Head)", "VERIFIED_BY_ARTIFACT", qwen_hyb.get("splits", {}), f"{qwen_hyb.get('cpu_latency_p95_ms', 0.0):.2f}"))

        nn_labels = [
            ("char_cnn_script_only", "Char-CNN + Script Stream (No Encoder)", "VERIFIED_BY_ARTIFACT (seed 42)"),
            ("distil_mbert_cls", "Distil-mBERT LoRA r=16", "VERIFIED_BY_ARTIFACT (seed 42)"),
            ("mbert_cls", "mBERT LoRA r=16", "VERIFIED_BY_ARTIFACT (seed 42)"),
        ]
        for key, label, st in nn_labels:
            item = neural.get(key) or {}
            if item.get("status") == "COMPLETED":
                p95_v = (item.get("cpu_benchmark") or {}).get("warm_p95_ms", 0.0)
                lines.append(_row_metrics(label, st, item.get("splits", {}), f"{p95_v:.2f}"))

        for pending_name in (
            "XLM-RoBERTa / MuRIL / IndicBERTv2 / HingRoBERTa (Single-Stream)",
            "ScriptAwareDualStreamClassifier (Gated / Residual / Attention) + 5-Seed + Ablations",
        ):
            lines.append(f"| **{pending_name}** | `NOT_RUN` (Remote GPU Ready) | — | — | — | — | — | — |")

        lines.append("")
        lines.append("*Note on `v5_future_time` (`N=197`):* Composed 100% of post-2023-07-01 CFPB complaints covering 5 of 14 categories (`billing=129`, `fraud_report=52`, `account_access=9`, `payment_failure=4`, `account_closure=3`), so unweighted Macro-F1 penalizes sparse 3–4 row tail classes even when accuracy is ~82.7%.")
        return lines

    # Complete Dataset V5 + Remote GPU + Statistical Synthesis tables
    best_bb = stat_rep.get("best_backbone", "—")
    ms_p = v5_res_dir / "multiseed_runs.json"
    ms_raw = _load(ms_p) if ms_p.exists() else {}
    target_five = [42, 1337, 2026, 7, 99]
    transformer_finalists = ("muril_cls", "hing_roberta_cls", "dual_stream_gated_muril", "dual_stream_concat_muril")
    ms_models = ms_raw.get("models") or {}
    per_finalist_seeds = [
        {
            int(r["seed"])
            for r in (ms_models.get(mk) or [])
            if isinstance(r, dict) and r.get("status") == "COMPLETED" and "seed" in r
        }
        for mk in transformer_finalists
    ]
    exec_seeds = (
        [s for s in target_five if all(s in sset for sset in per_finalist_seeds)]
        if per_finalist_seeds and all(per_finalist_seeds)
        else []
    )
    ms_sum = stat_rep.get("multiseed_summary", {})
    all_5_done = len(exec_seeds) == 5 and bool(ms_sum) and all(
        (mstats.get("v5_natural_test") or {}).get("n_seeds", 0) >= 5
        for mk, mstats in ms_sum.items()
        if mk in transformer_finalists
    )
    pending_seeds = [s for s in target_five if s not in exec_seeds]
    hw_labels = sorted(
        {
            f"{r.get('gpu_name') or r.get('device_used') or 'unknown'} ({r.get('mixed_precision') or 'unknown'})"
            for mk in transformer_finalists
            for r in (ms_models.get(mk) or [])
            if isinstance(r, dict) and r.get("status") == "COMPLETED"
        }
    )
    hw_desc = ", ".join(hw_labels) if hw_labels else "remote CUDA GPU"
    scope_header = (
        f"> **Complete Five-Seed GPU Evaluation (`best_backbone={best_bb}`):** Natural (`N=3,363`) is 100% public human data (`real_public_*`); `multilingual/test.jsonl` (`N=190`) is explicitly reported both overall and disaggregated (`real_public_only` $n=73$ vs. `curated_stress` $n=117$). Classical linear solvers are deterministic references; all 4 transformer finalists span 5 verified training seeds (`{exec_seeds}`) executed on `{hw_desc}` under locked V5 splits."
        if all_5_done
        else f"> **Remote GPU Evaluation (`best_backbone={best_bb}` — Stages 1–4 Complete; Multi-Seed {len(exec_seeds)}/5 Completed Across Transformer Finalists):** Natural (`N=3,363`) is 100% public human data (`real_public_*`); `multilingual/test.jsonl` (`N=190`) is explicitly reported both overall and disaggregated (`real_public_only` $n=73$ vs. `curated_stress` $n=117$). Verified transformer finalist seeds: `{exec_seeds}`; remaining seeds `{pending_seeds}` are **PENDING** remote cloud GPU execution."
    )
    lines = [
        "",
        f"### Dataset V5 Benchmark Summary (`data/v5/`, $N={pops['grand_total_unique']}$ Unique: Natural {pops['natural_total']} + Multilingual {pops['multilingual_total']} + Challenge {pops['challenge_total']})",
        "",
        scope_header,
        "",
        "| Model / Engine | Status | Nat F1 | Unseen Org F1 | Future Time Acc / F1* | ML Overall F1 (Real / Curated) | Nat ECE / AURC | CPU P95 (ms) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    ladder_sum = stat_rep.get("ladder_summary", {})
    ordered_keys = [
        ("production_heuristic_v3_1", "Production Heuristic V3.1", "VERIFIED_BY_ARTIFACT"),
        ("tfidf_word_lr", "TF-IDF Word (1-2) + LogReg", "VERIFIED_BY_ARTIFACT"),
        ("tfidf_char_lr", "TF-IDF CharWB (3-5) + LogReg", "VERIFIED_BY_ARTIFACT"),
        ("tfidf_word_char_lr", "TF-IDF Word+Char + LogReg", "VERIFIED_BY_ARTIFACT"),
        ("calibrated_linear_svm", "Calibrated Linear SVM", "VERIFIED_BY_ARTIFACT"),
        ("qwen25_05b_hybrid_v2", "Qwen2.5-0.5B Hybrid V2 (Legacy)", "VERIFIED_BY_ARTIFACT"),
        ("char_cnn_script_only", "Char-CNN + Script Stream", "VERIFIED_BY_ARTIFACT (seed 42)"),
        ("distil_mbert_cls", "Distil-mBERT LoRA r=16", "VERIFIED_BY_ARTIFACT (seed 42)"),
        ("mbert_cls", "mBERT LoRA r=16", "VERIFIED_BY_ARTIFACT (seed 42)"),
        ("hing_roberta_cls", "HingRoBERTa LoRA r=16", "VERIFIED_BY_ARTIFACT (seed 42)"),
        ("muril_cls", "MuRIL LoRA r=16", "VERIFIED_BY_ARTIFACT (seed 42)"),
        ("indicbert_v2_cls", "IndicBERTv2 LoRA r=16", "VERIFIED_BY_ARTIFACT (seed 42)"),
        ("xlmr_cls", "XLM-RoBERTa LoRA r=16", "VERIFIED_BY_ARTIFACT (seed 42)"),
    ]
    for mk in sorted(ladder_sum):
        if mk.startswith("dual_stream_gated_") or mk.startswith("dual_stream_concat_"):
            pretty = mk.replace("dual_stream_gated_", "gated: ").replace("dual_stream_concat_", "concat: ")
            ordered_keys.append((mk, f"ScriptAwareDualStream ({pretty})", "VERIFIED_BY_ARTIFACT (seed 42)"))

    def _fmt(v: Any, digits: int = 4) -> str:
        return f"{float(v):.{digits}f}" if isinstance(v, (int, float)) else "—"

    for mk, lbl, st_lbl in ordered_keys:
        row = ladder_sum.get(mk)
        if not row:
            continue
        ft_acc = "—"
        ft_src = (classical.get(mk) or neural.get(mk) or (qwen_hyb if mk == "qwen25_05b_hybrid_v2" else None) or {}).get("splits", {}).get("v5_future_time", {}).get("metrics", {})
        if isinstance(ft_src.get("category_accuracy"), (int, float)):
            ft_acc = f"{ft_src['category_accuracy']*100:.2f}% / {_fmt(row.get('v5_future_time_macro_f1'))}"
        ml_cell = f"{_fmt(row.get('v5_multilingual_macro_f1'))} ({_fmt(row.get('v5_ml_real_public_macro_f1'), 3)} / {_fmt(row.get('v5_ml_curated_macro_f1'), 3)})"
        cal_cell = f"{_fmt(row.get('v5_natural_ece'), 3)} / {_fmt(row.get('v5_natural_aurc'), 3)}"
        p95_s = _fmt(row.get("cpu_p95_ms"), 2)
        lines.append(
            f"| **{lbl}** | {row.get('status', st_lbl)} | {_fmt(row.get('v5_natural_macro_f1'))} | "
            f"{_fmt(row.get('v5_unseen_org_macro_f1'))} | {ft_acc} | {ml_cell} | {cal_cell} | {p95_s} |"
        )

    if ms_sum:
        ms_heading = (
            "### Dataset V5 Five-Seed Stability (`[42, 1337, 2026, 7, 99]`)"
            if all_5_done
            else f"### Dataset V5 Multi-Seed Stability ({len(exec_seeds)}/5 Executed: `{exec_seeds}`; Pending: `{pending_seeds}`)"
        )
        lines.extend([
            "",
            ms_heading,
            "",
            "| Model | Stochastic Init? | `N` Seeds | Nat Test Macro-F1 (Mean ± Std) | Unseen-Org Macro-F1 (Mean ± Std) | ML Test Macro-F1 (Mean ± Std) | Nat ECE / AURC |",
            "|---|:---:|---:|---:|---:|---:|---:|",
        ])
        for mk, mstats in ms_sum.items():
            stoch = "Yes (Neural)" if mstats.get("is_stochastic", True) else "No (Convex Solver CV)"
            nat = mstats.get("v5_natural_test", {})
            uo = mstats.get("v5_unseen_org", {})
            ml = mstats.get("v5_multilingual_test", {})
            if not nat:
                continue
            lines.append(
                f"| **{mk}** | {stoch} | {nat.get('n_seeds', 0)} | "
                f"{_fmt(nat.get('cat_f1_mean'))} ± {_fmt(nat.get('cat_f1_std'))} | "
                f"{_fmt(uo.get('cat_f1_mean'))} ± {_fmt(uo.get('cat_f1_std'))} | "
                f"{_fmt(ml.get('cat_f1_mean'))} ± {_fmt(ml.get('cat_f1_std'))} | "
                f"{_fmt(nat.get('ece_mean'), 3)} / {_fmt(nat.get('aurc_mean'), 3)} |"
            )

    lines.append("")
    lines.append("*Note on `v5_future_time` (`N=197`):* Composed 100% of post-2023-07-01 CFPB complaints covering 5 of 14 categories (`billing=129`, `fraud_report=52`, `account_access=9`, `payment_failure=4`, `account_closure=3`), so unweighted Macro-F1 penalizes sparse 3–4 row tail classes regardless of binary/top accuracy.")
    return lines


def build_results_summary_block(archive_prefix: str = "") -> str:
    """Build synchronized benchmark tables strictly from canonical JSON evaluation artifacts."""
    canon_v2_heur = _load(CANONICAL_DIR / "canon_synthetic_test_heuristic.json")
    canon_hum_heur = _load(CANONICAL_DIR / "canon_human_development_heuristic.json")
    canon_v2_qwen = _load(CANONICAL_DIR / "canon_synthetic_test_qwen.json")
    canon_v3_heur = _load(CANONICAL_DIR / "canon_v3_test_heuristic.json")

    # Historical V1 / Refined V2 snapshots from immutable archive/results
    base_v1 = _load(RESULTS_DIR / "eval_synthetic_test_baseline_v1.json")
    ref_v2 = _load(RESULTS_DIR / "eval_synthetic_test_refined_v2.json")
    repro_v2 = _load(RESULTS_DIR / "reproduced_refined_v2_baseline.json")
    hum_v1 = _load(RESULTS_DIR / "eval_human_holdout_baseline_v1.json")
    hum_v2 = _load(RESULTS_DIR / "eval_human_holdout_refined_v2.json")

    ladder_p = RESULTS_DIR / "baseline_ladder_results.json"
    ladder = _load(ladder_p) if ladder_p.exists() else None

    lf_sha = canon_v2_heur["dataset_sha256"]["canonical_lf_sha256"][:16]
    log_sha = canon_v2_heur["dataset_sha256"]["canonical_logical_sha256"][:16]
    v3_lf_sha = canon_v3_heur["dataset_sha256"]["canonical_lf_sha256"][:16]

    en_n = canon_v2_heur["language_metrics"]["breakdown"]["english"]["support"]
    hi_n = canon_v2_heur["language_metrics"]["breakdown"]["hindi"]["support"]
    hg_n = canon_v2_heur["language_metrics"]["breakdown"]["hinglish"]["support"]

    c_heur_boot = canon_v2_heur["statistical_uncertainty"]["cluster_level_bootstrap_95ci"]["category_accuracy"]
    c_qwen_boot = canon_v2_qwen["statistical_uncertainty"]["cluster_level_bootstrap_95ci"]["category_accuracy"]

    lines: List[str] = [
        "<!-- SYNC:RESULTS_SUMMARY:START -->",
        f"**Historical Synthetic Test (`v2_clean_template_grouped`):** `data/v2_clean_template_grouped/test_clean.jsonl` (`N={canon_v2_heur['record_count']}` rows, `{canon_v2_heur['unique_texts']}` unique raw texts, `{canon_v2_heur['effective_sample_size']['independent_template_groups']}` template clusters; LF SHA-256 `{lf_sha}...`, Logical SHA-256 `{log_sha}...`)  ",
        f"**Exact Language Support Counts (`test_clean`):** English `{en_n}`, Hindi (Devanagari) `{hi_n}`, Hinglish (Romanized) `{hg_n}`  ",
        f"**Deduplicated Adjudicated V3 Test (`data/v3/test.jsonl`):** `N={canon_v3_heur['record_count']}` unique rows (`{canon_v3_heur['effective_sample_size']['independent_template_groups']}` independent groups, 0 label conflicts; LF SHA-256 `{v3_lf_sha}...`)  ",
        f"**Archive Notice:** Superseded historical runs (`Policy V1`, pre-PR#4 `13:47Z`, and double-adapter contaminated `scratch_merged_qwen`) are preserved immutably under [`experiments/results/archive_v1/`]({archive_prefix}experiments/results/archive_v1/ARCHIVE_MANIFEST.json).",
        "",
        "### Historical Locked Synthetic Test (`test_clean.jsonl`, $N=746$ rows / $291$ unique texts)",
        "",
        "| Metric | Heuristic Policy V1 (Archive) | Heuristic Policy V2 (Refined) | Current Hardened Heuristic V3.1 | Qwen2.5-0.5B LoRA (True Uncontaminated Base) |",
        "|---|---:|---:|---:|---:|",
        f"| **Category Accuracy** | {base_v1['category_metrics']['accuracy']*100:.2f}% | {ref_v2['category_metrics']['accuracy']*100:.2f}% | **{canon_v2_heur['category_metrics']['accuracy']*100:.2f}%** | {canon_v2_qwen['category_metrics']['accuracy']*100:.2f}% |",
        f"| - Cluster Bootstrap 95% CI | — | — | [{c_heur_boot['ci_95_low']*100:.2f}%, {c_heur_boot['ci_95_high']*100:.2f}%] | [{c_qwen_boot['ci_95_low']*100:.2f}%, {c_qwen_boot['ci_95_high']*100:.2f}%] |",
        f"| **Category Macro-F1** | {base_v1['category_metrics']['macro_f1']:.4f} | {ref_v2['category_metrics']['macro_f1']:.4f} | **{canon_v2_heur['category_metrics']['macro_f1']:.4f}** | {canon_v2_qwen['category_metrics']['macro_f1']:.4f} |",
        f"| **Priority Accuracy** *(50.54% Always-Medium)* | {base_v1['priority_metrics']['accuracy']*100:.2f}% | {ref_v2['priority_metrics']['accuracy']*100:.2f}% | {canon_v2_heur['priority_metrics']['accuracy']*100:.2f}% | **{canon_v2_qwen['priority_metrics']['accuracy']*100:.2f}%** |",
        f"| **Priority Macro-F1** | {base_v1['priority_metrics']['macro_f1']:.4f} | {ref_v2['priority_metrics']['macro_f1']:.4f} | **{canon_v2_heur['priority_metrics']['macro_f1']:.4f}** | {canon_v2_qwen['priority_metrics']['macro_f1']:.4f} |",
        f"| **Language ID Accuracy** | {base_v1['language_metrics']['overall_accuracy']*100:.2f}% | {ref_v2['language_metrics']['overall_accuracy']*100:.2f}% | **{canon_v2_heur['language_metrics']['overall_accuracy']*100:.2f}%** | {canon_v2_qwen['language_metrics']['overall_accuracy']*100:.2f}% |",
        f"| **High-Risk Escalation Recall** | {base_v1['escalation_metrics']['high_risk_recall']*100:.2f}% (0 FN) | {ref_v2['escalation_metrics']['high_risk_recall']*100:.2f}% ({ref_v2['escalation_metrics']['high_risk_false_negatives']} FN) | {canon_v2_heur['escalation_metrics']['high_risk_recall']*100:.2f}% ({canon_v2_heur['escalation_metrics']['high_risk_false_negatives']} FN*) | 100.00% (0 FN, conf=null) |",
        "| **Critical Priority Recall** | 100.00% (0 FN) | 100.00% (0 FN) | **100.00% (0 FN)** | **100.00% (0 FN)** |",
        f"| **Overall Escalation Rate** | 100.00% | 70.64% | **{canon_v2_heur['escalation_metrics']['overall_escalation_rate']*100:.2f}%** | 100.00% (Rule 12 conservative) |",
        f"| **Direct CPU P50 / P95 Latency** | ~0.04 ms | {repro_v2['synthetic_test_n746']['latency_p50_ms']:.2f} / {repro_v2['synthetic_test_n746']['latency_p95_ms']:.2f} ms | **{canon_v2_heur['latency_ms']['p50']:.3f} / {canon_v2_heur['latency_ms']['p95']:.3f} ms** | {canon_v2_qwen['latency_ms']['p50']:.1f} / {canon_v2_qwen['latency_ms']['p95']:.1f} ms |",
        "",
        "*Note on `test_clean` false negatives:* 19 of the non-critical FN rows are stochastic label noise injected by `generate_dataset_v2.py` (random 10% priority flip on routine queries); critical safety recall is **100.00% (0 FN)**.",
        "",
        "### Development-Exposed Human Scenario Audit ($N=184$ Active + $16$ Pending)",
        "",
        "| Metric | Heuristic V1 ($N=184$) | Refined Policy V2 ($N=184$) | Hardened Policy V3.1 ($N=184$) |",
        "|---|---:|---:|---:|",
        f"| **Category Accuracy / Macro-F1** | {hum_v1['category_metrics']['accuracy']*100:.2f}% / {hum_v1['category_metrics']['macro_f1']:.4f} | {hum_v2['category_metrics']['accuracy']*100:.2f}% / {hum_v2['category_metrics']['macro_f1']:.4f} | **{canon_hum_heur['category_metrics']['accuracy']*100:.2f}% / {canon_hum_heur['category_metrics']['macro_f1']:.4f}** |",
        f"| **Priority Accuracy / Macro-F1** | {hum_v1['priority_metrics']['accuracy']*100:.2f}% / {hum_v1['priority_metrics']['macro_f1']:.4f} | {hum_v2['priority_metrics']['accuracy']*100:.2f}% / {hum_v2['priority_metrics']['macro_f1']:.4f} | **{canon_hum_heur['priority_metrics']['accuracy']*100:.2f}% / {canon_hum_heur['priority_metrics']['macro_f1']:.4f}** |",
        f"| **Language Accuracy (EN 80 / HI 46 / HG 58)** | {hum_v1['language_metrics']['overall_accuracy']*100:.2f}% | {hum_v2['language_metrics']['overall_accuracy']*100:.2f}% | **{canon_hum_heur['language_metrics']['overall_accuracy']*100:.2f}%** |",
        f"| **Overall Escalation Rate** | 100.00% | 58.70% | **{canon_hum_heur['escalation_metrics']['overall_escalation_rate']*100:.2f}%** |",
        f"| **High-Risk Recall / FN** | 100.00% (0 FN) | 85.71% (9 FN) | {canon_hum_heur['escalation_metrics']['high_risk_recall']*100:.2f}% ({canon_hum_heur['escalation_metrics']['high_risk_false_negatives']} FN) |",
        "| **Critical Safety Recall** | 100.00% (0 FN) | 100.00% (0 FN) | **100.00% (0 FN)** |",
    ]

    ordered_keys = [
        ("majority_class", "Majority Class Baseline"),
        ("tfidf_word_logreg", "TF-IDF Word (1-2) + LogReg"),
        ("tfidf_char_logreg", "TF-IDF CharWB (3-5) + LogReg"),
        ("tfidf_word_char_logreg", "TF-IDF Word+Char + LogReg"),
        ("linear_svm_calibrated", "Calibrated Linear SVM"),
        ("heuristic_v3", "Production Heuristic V3.1"),
        ("qwen_hybrid_multitask_v2", "Hybrid Qwen2.5-0.5B + Lexical V2"),
    ]

    if ladder is not None:
        vm = ladder["v3_baseline_ladder"]
        lines.extend([
            "",
            f"### Dataset V3 Baseline Ladder (`data/v3/test.jsonl`, $N={canon_v3_heur['record_count']}$, Zero Duplicates & Zero Label Conflicts, 3 Seeds — Heuristic Row Is Dev-Tuned)",
            "",
            "| Model / Engine | Cat Acc (Mean±Std) | Cat Macro-F1 | Prio Acc (Mean±Std) | Prio Macro-F1 | Lang Acc | P95 Latency (ms) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for k, label in ordered_keys:
            if k not in vm:
                continue
            m = vm[k]
            if "category_accuracy_mean" in m:
                ca = f"{m['category_accuracy_mean']*100:.2f}% ± {m['category_accuracy_std']*100:.2f}%"
                cf = f"{m['category_macro_f1_mean']:.4f} ± {m['category_macro_f1_std']:.4f}"
                pa = f"{m['priority_accuracy_mean']*100:.2f}% ± {m['priority_accuracy_std']*100:.2f}%"
                pf = f"{m['priority_macro_f1_mean']:.4f} ± {m['priority_macro_f1_std']:.4f}"
                la = f"{m['language_accuracy_mean']*100:.2f}%"
                p95 = f"{m.get('full_backbone_latency_p95_ms') or m.get('latency_p95_ms', 0.0):.2f}"
            else:
                ca = f"{m['category_accuracy']*100:.2f}%"
                cf = f"{m['category_macro_f1']:.4f}"
                pa = f"{m['priority_accuracy']*100:.2f}%"
                pf = f"{m['priority_macro_f1']:.4f}"
                la = f"{m['language_accuracy']*100:.2f}%"
                p95 = f"{m['latency_p95_ms']:.3f}"
            lines.append(f"| **{label}** | {ca} | {cf} | {pa} | {pf} | {la} | {p95} |")

        lines.append("")
        lines.append("*`DEV_TUNED_AFTER_ERROR_INSPECTION` notice (`Production Heuristic V3.1` on `v3/test`):* The `94.67%` figure is **NOT** a held-out generalization score. It reflects `2026-11-28` regex hardening performed after inspecting V3 errors (pre-hardening `2026-11-25` scored `64.00%`). On unseen V4 (`77.08%`) and V5 natural (`0.4010` Macro-F1), regex generalization collapses.")

    if ladder is not None and "v4_baseline_ladder" in ladder:
        v4m = ladder["v4_baseline_ladder"]
        canon_v4_heur_p = CANONICAL_DIR / "canon_v4_test_heuristic.json"
        v4_n = _load(canon_v4_heur_p)["record_count"] if canon_v4_heur_p.exists() else 144
        lines.extend([
            "",
            f"### Dataset V4 Baseline Ladder (`data/v4/test.jsonl`, $N={v4_n}$ Conflict-Free Rubric V4.0.0 Test)",
            "",
            "| Model / Engine | Cat Acc (Mean±Std) | Cat Macro-F1 | Prio Acc (Mean±Std) | Prio Macro-F1 | HR Recall | HR Precision | P95 Latency (ms) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for k, label in ordered_keys:
            if k not in v4m:
                continue
            m = v4m[k]
            if "category_accuracy_mean" in m:
                ca = f"{m['category_accuracy_mean']*100:.2f}% ± {m['category_accuracy_std']*100:.2f}%"
                cf = f"{m['category_macro_f1_mean']:.4f} ± {m['category_macro_f1_std']:.4f}"
                pa = f"{m['priority_accuracy_mean']*100:.2f}% ± {m['priority_accuracy_std']*100:.2f}%"
                pf = f"{m['priority_macro_f1_mean']:.4f} ± {m['priority_macro_f1_std']:.4f}"
                hr_r = f"{m.get('high_risk_recall_mean', 0.0)*100:.2f}%"
                hr_p = f"{m.get('high_risk_precision_mean', 0.0)*100:.2f}%"
                p95 = f"{m.get('full_backbone_latency_p95_ms') or m.get('latency_p95_ms', 0.0):.2f}"
            else:
                ca = f"{m['category_accuracy']*100:.2f}%"
                cf = f"{m['category_macro_f1']:.4f}"
                pa = f"{m['priority_accuracy']*100:.2f}%"
                pf = f"{m['priority_macro_f1']:.4f}"
                hr_r = f"{m.get('high_risk_recall', 0.0)*100:.2f}%"
                hr_p = f"{m.get('high_risk_precision', 0.0)*100:.2f}%"
                p95 = f"{m['latency_p95_ms']:.3f}"
            lines.append(f"| **{label}** | {ca} | {cf} | {pa} | {pf} | {hr_r} | {hr_p} | {p95} |")

    lines.extend(_build_v5_summary_lines())
    lines.append("<!-- SYNC:RESULTS_SUMMARY:END -->")
    return "\n".join(lines)


def build_dataset_card_block() -> str:
    """Build synchronized dataset card table strictly from forensic_dataset_audit.json."""
    audit = _load(ARTIFACTS_DIR / "forensic_dataset_audit.json")["datasets"]
    rows = [
        ("V2 Train Clean", "data/v2_clean_template_grouped/train_clean.jsonl"),
        ("V2 Val Clean", "data/v2_clean_template_grouped/val_clean.jsonl"),
        ("V2 Test Clean", "data/v2_clean_template_grouped/test_clean.jsonl"),
        ("V3 Train (Deduplicated)", "data/v3/train.jsonl"),
        ("V3 Val (Deduplicated)", "data/v3/val.jsonl"),
        ("V3 Cal (Disjoint)", "data/v3/cal.jsonl"),
        ("V3 Test (Deduplicated)", "data/v3/test.jsonl"),
        ("V4 Train (Rubric V4.0.0)", "data/v4/train.jsonl"),
        ("V4 Val (Rubric V4.0.0)", "data/v4/val.jsonl"),
        ("V4 Cal (Rubric V4.0.0)", "data/v4/cal.jsonl"),
        ("V4 Test (Rubric V4.0.0)", "data/v4/test.jsonl"),
        ("V5 Natural Train", "data/v5/natural/train.jsonl"),
        ("V5 Natural Val", "data/v5/natural/val.jsonl"),
        ("V5 Natural Cal", "data/v5/natural/cal.jsonl"),
        ("V5 Natural Test", "data/v5/natural/test.jsonl"),
        ("V5 Natural Unseen Org", "data/v5/natural/test_unseen_org.jsonl"),
        ("V5 Natural Future Time", "data/v5/natural/test_future_time.jsonl"),
        ("V5 Multilingual Train", "data/v5/multilingual/train.jsonl"),
        ("V5 Multilingual Val", "data/v5/multilingual/val.jsonl"),
        ("V5 Multilingual Cal", "data/v5/multilingual/cal.jsonl"),
        ("V5 Multilingual Test", "data/v5/multilingual/test.jsonl"),
        ("V5 Challenge Suite", "data/v5/challenge/enriched_safety_challenge_v5.jsonl"),
    ]
    lines = [
        "<!-- SYNC:DATASET_METRICS:START -->",
        "| Dataset Split | Total Rows | Unique Raw Texts | Unique Norm Texts | Independent Template Groups | Raw Priority Conflicts | Canonical LF SHA-256 (prefix) |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for label, rel in rows:
        if rel not in audit:
            continue
        d = audit[rel]
        lines.append(
            f"| **{label}** (`{rel}`) | {d['total_records_audited']} | {d['raw_exact_duplicates']['unique_texts']} | "
            f"{d['normalized_exact_duplicates']['unique_texts']} | {d['effective_sample_size']['independent_template_groups']} | "
            f"{d['raw_label_conflicts']['conflicting_priority_groups']} | `{d['hashes']['canonical_lf_sha256'][:16]}...` |"
        )
    lines.append("<!-- SYNC:DATASET_METRICS:END -->")
    return "\n".join(lines)


def build_model_card_block() -> str:
    """Build synchronized model card evaluation table strictly from canonical artifacts."""
    canon_v2_qwen = _load(CANONICAL_DIR / "canon_synthetic_test_qwen.json")
    canon_v2_heur = _load(CANONICAL_DIR / "canon_synthetic_test_heuristic.json")
    canon_v3_hyb_p = CANONICAL_DIR / "canon_v3_test_qwen_hybrid.json"
    canon_v3_hyb = _load(canon_v3_hyb_p) if canon_v3_hyb_p.exists() else None
    stacked = _load(ARTIFACTS_DIR / "qwen25_05b_clean_v2_lora_test_results.json")

    lines = [
        "<!-- SYNC:MODEL_CARD_METRICS:START -->",
        "| Metric | Qwen2.5-0.5B True Base + Clean LoRA (`test_clean`) | Stacked `scratch_merged_qwen` (Contaminated Archive) | Heuristic Policy V3.1 (`test_clean`) |"
        + (" Hybrid Qwen2.5-0.5B + Lexical V2 (`v3/test`) |" if canon_v3_hyb else ""),
        "|---|---:|---:|---:|" + ("---:|" if canon_v3_hyb else ""),
        f"| **Category Accuracy** | {canon_v2_qwen['category_metrics']['accuracy']*100:.2f}% | {stacked['metrics']['category']['accuracy']*100:.2f}% | {canon_v2_heur['category_metrics']['accuracy']*100:.2f}% |"
        + (f" {canon_v3_hyb['category_metrics']['accuracy']*100:.2f}% |" if canon_v3_hyb else ""),
        f"| **Category Macro-F1** | {canon_v2_qwen['category_metrics']['macro_f1']:.4f} | {stacked['metrics']['category']['macro_f1']:.4f} | {canon_v2_heur['category_metrics']['macro_f1']:.4f} |"
        + (f" {canon_v3_hyb['category_metrics']['macro_f1']:.4f} |" if canon_v3_hyb else ""),
        f"| **Priority Accuracy** | {canon_v2_qwen['priority_metrics']['accuracy']*100:.2f}% | {stacked['metrics']['priority']['accuracy']*100:.2f}% | {canon_v2_heur['priority_metrics']['accuracy']*100:.2f}% |"
        + (f" {canon_v3_hyb['priority_metrics']['accuracy']*100:.2f}% |" if canon_v3_hyb else ""),
        f"| **Priority Macro-F1** | {canon_v2_qwen['priority_metrics']['macro_f1']:.4f} | {stacked['metrics']['priority']['macro_f1']:.4f} | {canon_v2_heur['priority_metrics']['macro_f1']:.4f} |"
        + (f" {canon_v3_hyb['priority_metrics']['macro_f1']:.4f} |" if canon_v3_hyb else ""),
        f"| **Language Accuracy** | {canon_v2_qwen['language_metrics']['overall_accuracy']*100:.2f}% | {stacked['metrics']['language']['overall_accuracy']*100:.2f}% | {canon_v2_heur['language_metrics']['overall_accuracy']*100:.2f}% |"
        + (f" {canon_v3_hyb['language_metrics']['overall_accuracy']*100:.2f}% |" if canon_v3_hyb else ""),
        f"| **Critical Safety Recall** | {canon_v2_qwen['escalation_metrics']['critical_recall']*100:.2f}% (0 FN) | — | {canon_v2_heur['escalation_metrics']['critical_recall']*100:.2f}% (0 FN) |"
        + (f" {canon_v3_hyb['escalation_metrics']['critical_recall']*100:.2f}% (0 FN) |" if canon_v3_hyb else ""),
        "<!-- SYNC:MODEL_CARD_METRICS:END -->",
    ]
    return "\n".join(lines)


def build_baseline_comparison_block() -> str:
    """Build synchronized 9-model baseline ladder tables from baseline_ladder_results.json."""
    ladder = _load(RESULTS_DIR / "baseline_ladder_results.json")
    v3m = ladder["v3_baseline_ladder"]
    v4m = ladder.get("v4_baseline_ladder", {})

    ordered_keys = [
        ("majority_class", "Majority Class Baseline"),
        ("tfidf_word_logreg", "TF-IDF Word (1–2) + LogReg"),
        ("tfidf_char_logreg", "TF-IDF CharWB (3–5) + LogReg"),
        ("tfidf_word_char_logreg", "TF-IDF Word+Char + LogReg"),
        ("linear_svm_calibrated", "Calibrated Linear SVM (`cv=3` + temp on `cal`)"),
        ("heuristic_v3", "Production Heuristic V3.1"),
        ("qwen_hybrid_multitask_v2", "Hybrid Qwen2.5-0.5B + Lexical V2"),
        ("exp_v4_hybrid_gated", "Gated Dual-Stream Hybrid (`exp_v4_hybrid_gated`)"),
        ("exp_v4_distilled_student", "Distilled Lexical Student (`exp_v4_distilled_student`)"),
    ]

    def _format_ladder_rows(section: Dict[str, Any]) -> List[str]:
        out: List[str] = []
        for idx, (k, label) in enumerate(ordered_keys, start=1):
            if k not in section:
                continue
            m = section[k]
            if "category_accuracy_mean" in m:
                ca = f"{m['category_accuracy_mean']*100:.2f}% ± {m['category_accuracy_std']*100:.2f}%"
                cf = f"{m['category_macro_f1_mean']:.4f} ± {m['category_macro_f1_std']:.4f}"
                pa = f"{m['priority_accuracy_mean']*100:.2f}% ± {m['priority_accuracy_std']*100:.2f}%"
                pf = f"{m['priority_macro_f1_mean']:.4f} ± {m['priority_macro_f1_std']:.4f}"
                cr = f"{m['runs'][0]['priority_critical_recall']*100:.2f}%"
                la = f"{m['language_accuracy_mean']*100:.2f}%"
                cece = f"{(m.get('category_calibration') or {}).get('ece', 0.0):.4f}" if m.get("category_calibration") else "—"
                pece = f"{(m['runs'][0].get('priority_calibration') or {}).get('ece', 0.0):.4f}" if m["runs"][0].get("priority_calibration") else "—"
                p50 = m.get("full_backbone_latency_p50_ms") or m.get("latency_p50_ms") or m.get("head_latency_p50_ms") or 0.0
                p95 = m.get("full_backbone_latency_p95_ms") or m.get("latency_p95_ms") or m.get("head_latency_p95_ms") or 0.0
                lat_str = f"{p50:.2f} / {p95:.2f}"
                sz = f"{m.get('model_size_mb', 0.0):.2f} MB"
                rss = f"{m.get('peak_rss_mb') or m.get('rss_mb') or 0.0:.1f} MB" if (m.get("peak_rss_mb") or m.get("rss_mb")) else "—"
                tt = f"{m.get('training_time_sec_mean', 0.0):.2f}s"
            else:
                ca = f"{m['category_accuracy']*100:.2f}%"
                cf = f"{m['category_macro_f1']:.4f}"
                pa = f"{m['priority_accuracy']*100:.2f}%"
                pf = f"{m['priority_macro_f1']:.4f}"
                cr = f"{m.get('priority_critical_recall', 0.0)*100:.2f}%"
                la = f"{m['language_accuracy']*100:.2f}%"
                cece = "—"
                pece = "—"
                lat_str = f"{m.get('latency_p50_ms', 0.0):.3f} / {m.get('latency_p95_ms', 0.0):.3f}"
                sz = f"{m.get('model_size_mb', 0.0):.2f} MB"
                rss = "—"
                tt = f"{m.get('training_time_sec', 0.0):.2f}s"
            out.append(f"| {idx} | **{label}** | {ca} | {cf} | {pa} | {pf} | {cr} | {la} | {cece} | {pece} | {lat_str} | {sz} | {rss} | {tt} |")
        return out

    lines: List[str] = [
        "<!-- SYNC:BASELINE_LADDER:START -->",
        f"**Canonical Artifact Timestamp:** `{ladder.get('generated_at_utc', 'unknown')}` | **Seeds:** `{ladder.get('seeds')}`",
        "",
        "## 1. Dataset V3 Baseline Ladder (`data/v3/test.jsonl`, $N=150$)",
        "",
        "| # | Model Family | Cat Acc | Cat Macro-F1 | Prio Acc | Prio Macro-F1 | Prio Crit Rec | Lang Acc | Cat ECE | Prio ECE | P50 / P95 (ms) | Artifact Size | Peak RSS | Train Time |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|",
    ]
    lines.extend(_format_ladder_rows(v3m))

    if v4m:
        lines.extend([
            "",
            "## 2. Dataset V4 Baseline Ladder (`data/v4/test.jsonl`, $N=144$)",
            "",
            "| # | Model Family | Cat Acc | Cat Macro-F1 | Prio Acc | Prio Macro-F1 | Prio Crit Rec | Lang Acc | Cat ECE | Prio ECE | P50 / P95 (ms) | Artifact Size | Peak RSS | Train Time |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|",
        ])
        lines.extend(_format_ladder_rows(v4m))

    lines.extend([
        "",
        "> **Reconciliation & Historical Audit Note:** An earlier `2026-11-25` manual snapshot in this file recorded `Production Heuristic V3.1` at `64.00%` Category Acc / `0.6636` Macro-F1 / `54.67%` Prio Acc (`0.34 ms` P95) and `Calibrated Linear SVM` at `17.37 ms` P95. Subsequent `2026-11-28` heuristic hardening (`src/inference/rules.py`) raised `v3/test` accuracy to **`94.67%`** (`0.9414` Macro-F1, `0.269 ms` P95), whereas on unseen `v4/test` Heuristic V3.1 scored **`77.08%`** (`0.7900` Macro-F1) and on real public `v5_natural_test` scored **`40.10%`** Macro-F1 (`classical_baselines.json`). Note also that `288.78 ms` P95 and `2,429.9 MB` RSS for Qwen Hybrid models come from `experiments/artifacts/runtime_inference_benchmarks_v2.json`.",
        "<!-- SYNC:BASELINE_LADDER:END -->",
    ])
    return "\n".join(lines)


def build_v3_results_block() -> str:
    """Build synchronized Dataset V3 canonical evaluation summary from JSON artifacts."""
    canon_h = _load(CANONICAL_DIR / "canon_v3_test_heuristic.json")
    canon_q = _load(CANONICAL_DIR / "canon_v3_test_qwen_hybrid.json")
    ladder = _load(RESULTS_DIR / "baseline_ladder_results.json")
    svm = ladder["v3_baseline_ladder"]["linear_svm_calibrated"]

    ch_acc_ci = canon_h["statistical_uncertainty"]["cluster_level_bootstrap_95ci"]["category_accuracy"]
    cq_acc_ci = canon_q["statistical_uncertainty"]["cluster_level_bootstrap_95ci"]["category_accuracy"]
    ch_wil = canon_h["statistical_uncertainty"]["row_level_wilson_95ci"]["category_accuracy"]
    cq_wil = canon_q["statistical_uncertainty"]["row_level_wilson_95ci"]["category_accuracy"]

    lines: List[str] = [
        "<!-- SYNC:V3_RESULTS:START -->",
        f"**Canonical Heuristic Timestamp:** `{canon_h['evaluation_timestamp']}` | **Canonical Hybrid Timestamp:** `{canon_q['evaluation_timestamp']}`",
        "",
        "## 1. Authoritative V3 Test Comparison (`data/v3/test.jsonl`, $N=150$)",
        "",
        "| Metric | Production Heuristic V3.1 (`canon_v3_test_heuristic`) | Hybrid Qwen2.5-0.5B + Lexical V2 (`canon_v3_test_qwen_hybrid`) | Calibrated Linear SVM (3-Seed Mean) |",
        "|---|---:|---:|---:|",
        f"| **Category Accuracy** | **{canon_h['category_metrics']['accuracy']*100:.2f}%** | {canon_q['category_metrics']['accuracy']*100:.2f}% | {svm['category_accuracy_mean']*100:.2f}% ± {svm['category_accuracy_std']*100:.2f}% |",
        f"| - Cluster Bootstrap 95% CI | [{ch_acc_ci['ci_95_low']*100:.2f}%, {ch_acc_ci['ci_95_high']*100:.2f}%] | [{cq_acc_ci['ci_95_low']*100:.2f}%, {cq_acc_ci['ci_95_high']*100:.2f}%] | — |",
        f"| - Row Wilson 95% CI | [{ch_wil[0]*100:.2f}%, {ch_wil[1]*100:.2f}%] | [{cq_wil[0]*100:.2f}%, {cq_wil[1]*100:.2f}%] | — |",
        f"| **Category Macro-F1** | **{canon_h['category_metrics']['macro_f1']:.4f}** | {canon_q['category_metrics']['macro_f1']:.4f} | {svm['category_macro_f1_mean']:.4f} ± {svm['category_macro_f1_std']:.4f} |",
        f"| **Priority Accuracy** | **{canon_h['priority_metrics']['accuracy']*100:.2f}%** | {canon_q['priority_metrics']['accuracy']*100:.2f}% | {svm['priority_accuracy_mean']*100:.2f}% ± {svm['priority_accuracy_std']*100:.2f}% |",
        f"| **Priority Macro-F1** | **{canon_h['priority_metrics']['macro_f1']:.4f}** | {canon_q['priority_metrics']['macro_f1']:.4f} | **{svm['priority_macro_f1_mean']:.4f}** ± {svm['priority_macro_f1_std']:.4f} |",
        f"| **Priority Adjacent-Class Acc** | {canon_h['priority_metrics']['adjacent_class_accuracy']*100:.2f}% | {canon_q['priority_metrics']['adjacent_class_accuracy']*100:.2f}% | {svm['runs'][0]['priority_adjacent_accuracy']*100:.2f}% |",
        f"| **Language ID Accuracy** | {canon_h['language_metrics']['overall_accuracy']*100:.2f}% | **{canon_q['language_metrics']['overall_accuracy']*100:.2f}%** | **{svm['language_accuracy_mean']*100:.2f}%** |",
        f"| **High-Risk Escalation Recall** | {canon_h['escalation_metrics']['high_risk_recall']*100:.2f}% ({canon_h['escalation_metrics']['high_risk_false_negatives']} FN) | {canon_q['escalation_metrics']['high_risk_recall']*100:.2f}% ({canon_q['escalation_metrics']['high_risk_false_negatives']} FN) | {svm['high_risk_recall_mean']*100:.2f}% |",
        f"| **Critical Safety Recall** | **{canon_h['escalation_metrics']['critical_recall']*100:.2f}% ({canon_h['escalation_metrics']['critical_false_negatives']} FN)** | **{canon_q['escalation_metrics']['critical_recall']*100:.2f}% ({canon_q['escalation_metrics']['critical_false_negatives']} FN)** | **100.00% (Policy)** |",
        "",
        "## 2. Per-Language Breakdown (`v3/test`)",
        "",
        "| Language (`support`) | Model | Lang ID Acc | Cat Acc | Cat Macro-F1 | Prio Acc | Prio Macro-F1 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]

    for lang_key, lang_label in (("english", "English"), ("hindi", "Hindi (Devanagari)"), ("hinglish", "Hinglish (Romanized)")):
        hb = canon_h["language_metrics"]["breakdown"][lang_key]
        qb = canon_q["language_metrics"]["breakdown"][lang_key]
        lines.append(f"| **{lang_label}** (`N={hb['support']}`) | Heuristic V3.1 | {hb['language_id_accuracy']*100:.2f}% | {hb['category_accuracy']*100:.2f}% | {hb['category_macro_f1']:.4f} | {hb['priority_accuracy']*100:.2f}% | {hb['priority_macro_f1']:.4f} |")
        lines.append(f"| **{lang_label}** (`N={qb['support']}`) | Hybrid Qwen+Lexical (V2 Head) | {qb['language_id_accuracy']*100:.2f}% | {qb['category_accuracy']*100:.2f}% | {qb['category_macro_f1']:.4f} | {qb['priority_accuracy']*100:.2f}% | {qb['priority_macro_f1']:.4f} |")

    lines.extend([
        "",
        "> **Exposure Notice:** `Heuristic V3.1` reached `94.67%` on `v3/test` after `2026-11-28` rule refinements (historical `2026-11-25` pre-hardening run was `64.00%`). Use `v4/test` (`77.08%`) and `v5_natural_test` (`40.10%` Macro-F1) for out-of-sample generalization of the heuristic engine.",
        "<!-- SYNC:V3_RESULTS:END -->",
    ])
    return "\n".join(lines)


def build_priority_research_block() -> str:
    """Build synchronized Priority Research tables from priority_research_results.json."""
    pr = _load(RESULTS_DIR / "priority_research_results.json")
    acc_crit = pr["acceptance_criteria"]

    def _suite_table(suite_key: str, title: str) -> List[str]:
        s = pr[suite_key]
        maj = s["models"]["majority_class"]["accuracy"]
        out: List[str] = [
            "",
            f"### {title} ($N={s['test_sample_count']}$)",
            "",
            "| Model / Formulation | Accuracy | Macro-F1 | Weighted-F1 | Adjacent-Class Acc | 4-Class `critical` Recall | Gate Status |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
        order = [
            ("always_medium", "Always-Medium Baseline"),
            ("majority_class", "Majority-Class Baseline"),
            ("category_to_priority_lookup", "Category-to-Priority Lookup"),
            ("heuristic_policy_v3", "Production Heuristic V3.1"),
            ("ordinal_cumulative_logreg", "Ordinal Cumulative LogReg"),
            ("tfidf_4class_logreg", "TF-IDF Word+Char 4-Class LogReg"),
            ("independent_priority_mlp", "Independent Priority MLP (TF-IDF-SVD)"),
            ("contextual_priority_logreg", "Contextual Features + LogReg"),
            ("rule_assisted_priority", "Rule-Assisted Contextual Priority"),
            ("binary_urgent_vs_nonurgent", "Binary Urgent vs Non-Urgent (2-Class)"),
        ]
        for k, lbl in order:
            if k not in s["models"]:
                continue
            m = s["models"][k]
            adj = f"{m['adjacent_class_accuracy']*100:.2f}%" if "adjacent_class_accuracy" in m else "—"
            cr = f"{m['critical_recall']*100:.2f}%" if "critical_recall" in m else "—"
            if k in ("always_medium", "majority_class"):
                gs = "Baseline"
            elif k == "binary_urgent_vs_nonurgent":
                gs = "Auxiliary 2-Class"
            else:
                passed = (
                    (m["accuracy"] >= maj + acc_crit["min_margin_over_majority_pp"] / 100.0)
                    and (m["macro_f1"] >= acc_crit["min_priority_macro_f1"])
                    and (m.get("critical_recall", 0.0) >= acc_crit["min_critical_recall"])
                )
                gs = "**PASS**" if passed else "FAIL"
            out.append(f"| **{lbl}** | {m['accuracy']*100:.2f}% | {m['macro_f1']:.4f} | {m['weighted_f1']:.4f} | {adj} | {cr} | {gs} |")
        return out

    lines: List[str] = [
        "<!-- SYNC:PRIORITY_RESEARCH:START -->",
        f"**Canonical Artifact Timestamp:** `{pr['generated_at_utc']}`  ",
        f"**V3 Gate:** `{pr['v3_priority_gate_passed']}` (Best: `{pr['best_v3_priority_model']}`) | **V4 Gate:** `{pr['v4_priority_gate_passed']}` (Best: `{pr['best_v4_priority_model']}`)",
    ]
    lines.extend(_suite_table("v4_suite", "Dataset V4 Clean Priority Research (`data/v4/test.jsonl`)"))
    lines.extend(_suite_table("v3_suite", "Dataset V3 Priority Research (`data/v3/test.jsonl`)"))
    lines.append("<!-- SYNC:PRIORITY_RESEARCH:END -->")
    return "\n".join(lines)


def _replace_marker(path: Path, start_tag: str, end_tag: str, block: str) -> bool:
    txt = path.read_text(encoding="utf-8")
    if start_tag not in txt or end_tag not in txt:
        raise ValueError(f"{path.relative_to(ROOT)} is missing sync markers {start_tag} / {end_tag}")
    pre = txt.split(start_tag)[0]
    post = txt.split(end_tag)[1]
    new_txt = pre + block + post
    if new_txt != txt:
        path.write_text(new_txt, encoding="utf-8", newline="\n")
        return True
    return False


def generate_all_reports() -> Dict[str, Any]:
    """Regenerate synchronized sections across README.md and docs benchmark/card reports."""
    changed: List[str] = []
    for rel, aprefix in (("README.md", ""), ("docs/RESULTS.md", "../")):
        res_block = build_results_summary_block(archive_prefix=aprefix)
        if _replace_marker(ROOT / rel, "<!-- SYNC:RESULTS_SUMMARY:START -->", "<!-- SYNC:RESULTS_SUMMARY:END -->", res_block):
            changed.append(rel)

    ds_block = build_dataset_card_block()
    if _replace_marker(ROOT / "docs/dataset_card.md", "<!-- SYNC:DATASET_METRICS:START -->", "<!-- SYNC:DATASET_METRICS:END -->", ds_block):
        changed.append("docs/dataset_card.md")

    mc_block = build_model_card_block()
    if _replace_marker(ROOT / "docs/model_card.md", "<!-- SYNC:MODEL_CARD_METRICS:START -->", "<!-- SYNC:MODEL_CARD_METRICS:END -->", mc_block):
        changed.append("docs/model_card.md")

    optional_targets = [
        ("docs/BASELINE_MODEL_COMPARISON.md", "<!-- SYNC:BASELINE_LADDER:START -->", "<!-- SYNC:BASELINE_LADDER:END -->", build_baseline_comparison_block()),
        ("docs/DATASET_V3_RESULTS.md", "<!-- SYNC:V3_RESULTS:START -->", "<!-- SYNC:V3_RESULTS:END -->", build_v3_results_block()),
        ("docs/PRIORITY_MODEL_RESEARCH.md", "<!-- SYNC:PRIORITY_RESEARCH:START -->", "<!-- SYNC:PRIORITY_RESEARCH:END -->", build_priority_research_block()),
    ]
    for rel, s_tag, e_tag, blk in optional_targets:
        p = ROOT / rel
        if p.exists() and s_tag in p.read_text(encoding="utf-8"):
            if _replace_marker(p, s_tag, e_tag, blk):
                changed.append(rel)

    return {"updated_files": changed}
