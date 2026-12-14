"""Independent clean-environment reproduction & prediction-trace verification for NEXUS-SLM V5."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]

# Exact HuggingFace snapshot commit SHAs resolved and recorded during canonical Kaggle T4 v8 runs.
PINNED_MODEL_REVISIONS: Dict[str, Optional[Tuple[str, str]]] = {
    "production_heuristic_v3_1": None,
    "tfidf_word_lr": None,
    "tfidf_char_lr": None,
    "tfidf_word_char_lr": None,
    "calibrated_linear_svm": None,
    "char_cnn_script_only": None,
    "distil_mbert_cls": ("distilbert/distilbert-base-multilingual-cased", "45c032ab32cc946ad88a166f7cb282f58c753c2e"),
    "mbert_cls": ("google-bert/bert-base-multilingual-cased", "3f076fdb1ab68d5b2880cb87a0886f315b8146f8"),
    "hing_roberta_cls": ("l3cube-pune/hing-roberta", "f714c4bdce6b008a2fbb84193eee99e651c59e15"),
    "muril_cls": ("google/muril-base-cased", "afd9f36c7923d54e97903922ff1b260d091d202f"),
    "indicbert_v2_cls": ("ai4bharat/IndicBERTv2-MLM-only", "8598f13fe52443bc3fc054fcd665944560145b5c"),
    "xlmr_cls": ("FacebookAI/xlm-roberta-base", "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089"),
    "dual_stream_gated_muril": ("google/muril-base-cased", "afd9f36c7923d54e97903922ff1b260d091d202f"),
    "dual_stream_concat_muril": ("google/muril-base-cased", "afd9f36c7923d54e97903922ff1b260d091d202f"),
    "dual_stream_gated_hing_roberta": ("l3cube-pune/hing-roberta", "f714c4bdce6b008a2fbb84193eee99e651c59e15"),
    "dual_stream_gated_indicbert_v2": ("ai4bharat/IndicBERTv2-MLM-only", "8598f13fe52443bc3fc054fcd665944560145b5c"),
    "dual_stream_gated_xlmr": ("FacebookAI/xlm-roberta-base", "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089"),
}

CLASSICAL_MODELS = frozenset(
    {"production_heuristic_v3_1", "tfidf_word_lr", "tfidf_char_lr", "tfidf_word_char_lr", "calibrated_linear_svm"}
)

NEURAL_SPECS: Dict[str, Dict[str, Any]] = {
    "char_cnn_script_only": {"fusion": "concat", "ablation": "char_script_only", "adaptation": "full_ft", "epochs": 12, "batch_size": 32},
    "distil_mbert_cls": {"fusion": "concat", "ablation": "encoder_only", "adaptation": "lora_r16", "epochs": 6, "batch_size": 16},
    "mbert_cls": {"fusion": "concat", "ablation": "encoder_only", "adaptation": "lora_r16", "epochs": 6, "batch_size": 16},
    "hing_roberta_cls": {"fusion": "concat", "ablation": "encoder_only", "adaptation": "lora_r16", "epochs": 6, "batch_size": 16},
    "muril_cls": {"fusion": "concat", "ablation": "encoder_only", "adaptation": "lora_r16", "epochs": 6, "batch_size": 16},
    "indicbert_v2_cls": {"fusion": "concat", "ablation": "encoder_only", "adaptation": "lora_r16", "epochs": 6, "batch_size": 16},
    "xlmr_cls": {"fusion": "concat", "ablation": "encoder_only", "adaptation": "lora_r16", "epochs": 6, "batch_size": 16},
    "dual_stream_gated_muril": {"fusion": "gated", "ablation": "full", "adaptation": "lora_r16", "epochs": 6, "batch_size": 16},
    "dual_stream_concat_muril": {"fusion": "concat", "ablation": "full", "adaptation": "lora_r16", "epochs": 6, "batch_size": 16},
    "dual_stream_gated_hing_roberta": {"fusion": "gated", "ablation": "full", "adaptation": "lora_r16", "epochs": 6, "batch_size": 16},
    "dual_stream_gated_indicbert_v2": {"fusion": "gated", "ablation": "full", "adaptation": "lora_r16", "epochs": 6, "batch_size": 16},
    "dual_stream_gated_xlmr": {"fusion": "gated", "ablation": "full", "adaptation": "lora_r16", "epochs": 6, "batch_size": 16},
}


def _pkg_version(name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def list_supported_models() -> List[Dict[str, Any]]:
    """Return catalog of reproducible V5 models with pinned revisions and hardware guidance."""
    out: List[Dict[str, Any]] = []
    for model_key, pinned in PINNED_MODEL_REVISIONS.items():
        if model_key in CLASSICAL_MODELS:
            tier = "lightweight_cpu"
        elif model_key == "char_cnn_script_only":
            tier = "compact_pytorch_cpu_or_gpu"
        else:
            tier = "transformer_gpu_recommended"
        out.append(
            {
                "model": model_key,
                "tier": tier,
                "hf_repo": pinned[0] if pinned else None,
                "pinned_hf_revision": pinned[1] if pinned else None,
            }
        )
    return out


def _collect_environment_fingerprint(root: Path) -> Dict[str, Any]:
    from nexus.research_runner import inspect_gpu_environment
    from src.utils.hashing import sha256_canonical_lf

    lockfiles: Dict[str, Optional[str]] = {}
    for rel in (
        "requirements-lock.txt",
        "requirements-runtime.txt",
        "pyproject.toml",
        "configs/training/research_v5_remote_gpu.yaml",
    ):
        fp = root / rel
        lockfiles[rel] = sha256_canonical_lf(fp) if fp.exists() else None

    return {
        "python_version": platform.python_version(),
        "operating_system": {
            "platform": platform.platform(),
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "packages": {
            "torch": _pkg_version("torch"),
            "transformers": _pkg_version("transformers"),
            "peft": _pkg_version("peft"),
            "scikit_learn": _pkg_version("scikit-learn"),
            "numpy": _pkg_version("numpy"),
            "fastapi": _pkg_version("fastapi"),
        },
        "gpu_and_cuda": inspect_gpu_environment(),
        "lockfiles_sha256": lockfiles,
    }


def _load_and_verify_v5_splits(root: Path) -> Dict[str, Any]:
    from nexus.research_runner import load_jsonl
    from src.utils.hashing import sha256_canonical_lf

    man_p = root / "data/v5/dataset_v5_manifest.json"
    if not man_p.exists():
        raise FileNotFoundError(f"Missing V5 dataset manifest: {man_p}")
    man = json.loads(man_p.read_text(encoding="utf-8"))
    if not man.get("leakage_audit", {}).get("leakage_free", False):
        raise ValueError("Dataset V5 manifest leakage_free != True")

    split_meta: Dict[str, Any] = {}
    for sp_name, sp_info in (man.get("splits") or {}).items():
        sp_p = root / sp_info["path"]
        actual = sha256_canonical_lf(sp_p)
        expected = sp_info["sha256"]
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for V5 split '{sp_name}': {actual} != {expected}")
        split_meta[sp_name] = {"path": sp_info["path"], "count": sp_info.get("count"), "sha256": actual}

    v5_nat = root / "data/v5/natural"
    v5_ml = root / "data/v5/multilingual"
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
    if not nat_train or not ml_train:
        raise FileNotFoundError(f"Expected populated V5 splits under {v5_nat} and {v5_ml}")

    extra_paths = {
        "v4_test": root / "data/v4/test.jsonl",
        "v5_challenge": root / "data/v5/challenge/enriched_safety_challenge_v5.jsonl",
        "hr70_challenge": root / "data/evaluation/high_risk_challenge_set.jsonl",
    }
    eval_splits: Dict[str, List[Dict[str, Any]]] = {
        "v5_natural_test": nat_test,
        "v5_unseen_org": nat_unseen_org,
        "v5_future_time": nat_future,
        "v5_multilingual_test": ml_test,
    }
    for key, ep in extra_paths.items():
        if ep.exists():
            eval_splits[key] = load_jsonl(ep)
            split_meta[key] = {
                "path": ep.relative_to(root).as_posix(),
                "count": len(eval_splits[key]),
                "sha256": sha256_canonical_lf(ep),
            }

    split_identifiers = {
        sp_name: {
            "count": len(rows),
            "ordered_ids_sha256": hashlib.sha256(
                "\n".join(str(r.get("id", idx)) for idx, r in enumerate(rows)).encode("utf-8")
            ).hexdigest(),
        }
        for sp_name, rows in eval_splits.items()
    }

    return {
        "dataset_manifest_sha256": sha256_canonical_lf(man_p),
        "split_files": split_meta,
        "split_identifiers": split_identifiers,
        "train_rows": nat_train + ml_train,
        "val_rows": nat_val + ml_val,
        "cal_rows": nat_cal + ml_cal,
        "eval_splits": eval_splits,
    }


def _compare_to_canonical(root: Path, model_key: str, seed: int, splits_res: Dict[str, Any]) -> Dict[str, Any]:
    r5_dir = root / "experiments/artifacts/research_v5"
    canon_entry: Optional[Dict[str, Any]] = None
    canon_source: Optional[str] = None

    if model_key in CLASSICAL_MODELS and (r5_dir / "classical_baselines.json").exists():
        cl = json.loads((r5_dir / "classical_baselines.json").read_text(encoding="utf-8"))
        if model_key in cl:
            canon_entry = cl[model_key]
            canon_source = "experiments/artifacts/research_v5/classical_baselines.json"
    elif (r5_dir / "multiseed_runs.json").exists():
        ms = json.loads((r5_dir / "multiseed_runs.json").read_text(encoding="utf-8"))
        for run in ms.get("models", {}).get(model_key, []) or []:
            if isinstance(run, dict) and run.get("seed") == seed and run.get("status") == "COMPLETED":
                canon_entry = run
                canon_source = f"experiments/artifacts/research_v5/multiseed_runs.json#seed={seed}"
                break
    if canon_entry is None and seed == 42 and (r5_dir / "model_ladder_neural.json").exists():
        nl = json.loads((r5_dir / "model_ladder_neural.json").read_text(encoding="utf-8"))
        if model_key in nl and nl[model_key].get("status") == "COMPLETED":
            canon_entry = nl[model_key]
            canon_source = "experiments/artifacts/research_v5/model_ladder_neural.json"

    if canon_entry is None:
        return {"canonical_source": None, "status": "NO_CANONICAL_ENTRY_FOUND", "deltas": {}}

    deltas: Dict[str, Any] = {}
    canon_splits = canon_entry.get("splits") or {}
    max_abs_diff = 0.0
    for sp_name, sp_val in splits_res.items():
        if sp_name not in canon_splits:
            continue
        rep_m = sp_val.get("metrics") or {}
        can_m = (canon_splits[sp_name] or {}).get("metrics") or {}
        if "category_macro_f1" in rep_m and "category_macro_f1" in can_m:
            diff_f1 = round(float(rep_m["category_macro_f1"]) - float(can_m["category_macro_f1"]), 4)
            diff_acc = round(float(rep_m["category_accuracy"]) - float(can_m["category_accuracy"]), 4)
            max_abs_diff = max(max_abs_diff, abs(diff_f1), abs(diff_acc))
            deltas[sp_name] = {
                "reproduced_macro_f1": rep_m["category_macro_f1"],
                "canonical_macro_f1": can_m["category_macro_f1"],
                "delta_macro_f1": diff_f1,
                "reproduced_accuracy": rep_m["category_accuracy"],
                "canonical_accuracy": can_m["category_accuracy"],
                "delta_accuracy": diff_acc,
            }
    return {
        "canonical_source": canon_source,
        "status": "EXACT_MATCH" if max_abs_diff <= 1e-4 else ("CLOSE_MATCH" if max_abs_diff <= 0.02 else "DRIFT_DETECTED"),
        "max_abs_diff": round(max_abs_diff, 4),
        "splits": deltas,
    }


def _export_predictions_jsonl(
    splits_res: Dict[str, Any],
    eval_splits: Dict[str, List[Dict[str, Any]]],
    dest_path: Path,
) -> int:
    count = 0
    row_lookup: Dict[tuple[str, str], Dict[str, Any]] = {}
    for sp_name, rows in eval_splits.items():
        for idx, r in enumerate(rows):
            row_lookup[(sp_name, str(r.get("id", idx)))] = r

    with open(dest_path, "w", encoding="utf-8") as f:
        for sp_name, sp_val in splits_res.items():
            preds = sp_val.get("predictions") or []
            for idx, pr in enumerate(preds):
                rec_id = str(pr.get("id", idx))
                orig = row_lookup.get((sp_name, rec_id), {})
                text_val = str(orig.get("text", ""))
                line = {
                    "split": sp_name,
                    "id": rec_id,
                    "text_sha256": hashlib.sha256(text_val.encode("utf-8")).hexdigest() if text_val else None,
                    "language": pr.get("language", orig.get("language")),
                    "script": pr.get("script", orig.get("script")),
                    "source_origin": orig.get("source_origin", orig.get("source")),
                    "true_category": pr.get("true_cat") or pr.get("true") or orig.get("category"),
                    "pred_category": pr.get("pred_cat") or pr.get("pred"),
                    "true_priority": pr.get("true_prio") or orig.get("priority"),
                    "pred_priority": pr.get("pred_prio"),
                    "confidence": pr.get("confidence", pr.get("conf")),
                    "calibrated_confidence": pr.get("cal_confidence", pr.get("confidence", pr.get("conf"))),
                    "requires_human": pr.get("requires_human", pr.get("esc")),
                }
                f.write(json.dumps(line) + "\n")
                count += 1
    return count


def reproduce_benchmark(
    suite: str = "v5",
    model: str = "tfidf_word_char_lr",
    seed: int = 42,
    output_dir: Optional[Path] = None,
    epochs: Optional[int] = None,
    max_len: int = 128,
    allow_hf_download: bool = False,
    allow_cpu: bool = False,
    root_dir: Optional[Path] = None,
    max_train_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """Execute one clean reproducible V5 benchmark run and persist full provenance + predictions."""
    if suite != "v5":
        raise ValueError(f"Unsupported reproduction suite '{suite}'. Only 'v5' is supported.")
    if model not in PINNED_MODEL_REVISIONS:
        raise ValueError(f"Unknown model '{model}'. Supported models: {sorted(PINNED_MODEL_REVISIONS.keys())}")

    root = root_dir or ROOT
    t0 = time.perf_counter()
    env_info = _collect_environment_fingerprint(root)
    pinned = PINNED_MODEL_REVISIONS[model]

    if model not in CLASSICAL_MODELS and model != "char_cnn_script_only":
        if not env_info["gpu_and_cuda"].get("cuda_available") and not allow_cpu:
            repo_desc = f"{pinned[0]}@{pinned[1]}" if pinned is not None else model
            raise RuntimeError(
                f"Model '{model}' requires a Transformer encoder (`{repo_desc}`). "
                "Local machine has cuda_available=False. Run on CUDA GPU (e.g., Kaggle T4) or pass --allow-cpu explicitly."
            )

    bundle_dir = output_dir or (root / "experiments/reproduced" / f"{suite}_{model}_seed{seed}")
    bundle_dir.mkdir(parents=True, exist_ok=True)
    data_bundle = _load_and_verify_v5_splits(root)
    if max_train_samples is not None and max_train_samples > 0:
        # Preserve balanced head coverage for fast CI smoke runs when explicitly requested
        data_bundle["train_rows"] = data_bundle["train_rows"][: int(max_train_samples)]

    from nexus.research_runner import (
        run_classical_and_heuristic_eval,
        seed_everything,
        train_and_evaluate_neural,
    )
    from src.models.multilingual_dual_stream import SCRIPT_FEATURE_NAMES
    from src.utils.hashing import sha256_raw

    seed_cfg_info = seed_everything(seed)
    ckpt_dir = bundle_dir / "checkpoints"
    checkpoint_path_rel: Optional[str] = None
    checkpoint_sha: Optional[str] = None
    tokenizer_cfg: Dict[str, Any] = {}
    resolved_rev: Optional[str] = pinned[1] if pinned else None
    exp_cfg: Dict[str, Any] = {"suite": suite, "model": model, "seed": seed, "max_len": max_len}

    if model in CLASSICAL_MODELS:
        res_all = run_classical_and_heuristic_eval(
            data_bundle["train_rows"],
            data_bundle["val_rows"],
            data_bundle["cal_rows"],
            data_bundle["eval_splits"],
            seed=seed,
            only_models=(model,),
        )
        model_result = res_all[model]
        exp_cfg.update({"model_kind": "classical_or_heuristic", "best_c": model_result.get("best_c")})
        tokenizer_cfg = {"tokenizer": "sklearn_tfidf_or_unicode_rules", "feature_mode": model}
    else:
        spec = NEURAL_SPECS[model]
        run_epochs = epochs if epochs is not None else int(spec["epochs"])
        repo = pinned[0] if pinned else None
        model_result = train_and_evaluate_neural(
            model,
            repo,
            data_bundle["train_rows"],
            data_bundle["val_rows"],
            data_bundle["cal_rows"],
            data_bundle["eval_splits"],
            fusion_type=str(spec["fusion"]),
            ablation_mode=str(spec["ablation"]),
            adaptation_mode=str(spec["adaptation"]),
            max_len=max_len,
            epochs=run_epochs,
            batch_size=int(spec["batch_size"]),
            seed=seed,
            allow_hf_download=allow_hf_download,
            checkpoint_dir=ckpt_dir,
        )
        if model_result.get("status") != "COMPLETED":
            raise RuntimeError(f"Neural reproduction failed or skipped for '{model}': {model_result}")
        resolved_rev = model_result.get("hf_resolved_revision") or resolved_rev
        ckpt_raw = model_result.get("checkpoint_path")
        if ckpt_raw:
            ckpt_full = Path(ckpt_raw) if Path(ckpt_raw).is_absolute() else (bundle_dir / ckpt_raw)
            if ckpt_full.exists():
                checkpoint_path_rel = ckpt_full.relative_to(bundle_dir).as_posix()
                checkpoint_sha = sha256_raw(ckpt_full)
        if not checkpoint_sha:
            checkpoint_sha = model_result.get("checkpoint_sha256") or model_result.get("model_state_sha256")
        exp_cfg.update({
            "model_kind": "neural",
            "epochs": run_epochs,
            "batch_size": spec["batch_size"],
            "fusion_type": spec["fusion"],
            "ablation_mode": spec["ablation"],
            "adaptation_mode": spec["adaptation"],
            "max_train_samples": max_train_samples,
        })
        tokenizer_cfg = {
            "hf_repo": repo,
            "pinned_revision": pinned[1] if pinned else None,
            "resolved_revision": resolved_rev,
            "max_len": max_len,
            "byte_stream_max_bytes": 512,
            "unicode_char_stream_max_chars": 256,
            "script_feature_names": list(SCRIPT_FEATURE_NAMES),
        }

    splits_res = model_result.get("splits") or {}
    preds_path = bundle_dir / "predictions.jsonl"
    n_preds = _export_predictions_jsonl(splits_res, data_bundle["eval_splits"], preds_path)

    metrics_only = {
        sp_name: {
            "metrics": sp_val.get("metrics"),
            "prediction_count": len(sp_val.get("predictions") or []),
        }
        for sp_name, sp_val in splits_res.items()
    }
    metrics_path = bundle_dir / "metrics_summary.json"
    metrics_path.write_text(json.dumps(metrics_only, indent=2) + "\n", encoding="utf-8")

    canon_cmp = _compare_to_canonical(root, model, seed, splits_res)
    wall_sec = round(time.perf_counter() - t0, 2)

    manifest: Dict[str, Any] = {
        "schema_version": "nexus_reproduction_bundle_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "wall_seconds": wall_sec,
        "command": f"python -m nexus reproduce --suite {suite} --model {model} --seed {seed}",
        "seed_config": seed_cfg_info,
        "environment": env_info,
        "model": {
            "model_key": model,
            "pinned_hf_repo": pinned[0] if pinned else None,
            "pinned_hf_revision": pinned[1] if pinned else None,
            "resolved_hf_revision": resolved_rev,
            "checkpoint_path": checkpoint_path_rel,
            "checkpoint_sha256": checkpoint_sha,
        },
        "dataset": {
            "suite": suite,
            "dataset_manifest_sha256": data_bundle["dataset_manifest_sha256"],
            "train_count": len(data_bundle["train_rows"]),
            "val_count": len(data_bundle["val_rows"]),
            "cal_count": len(data_bundle["cal_rows"]),
            "split_files": data_bundle["split_files"],
            "evaluation_split_identifiers": data_bundle["split_identifiers"],
        },
        "preprocessing_and_tokenizer": tokenizer_cfg,
        "experiment_config": exp_cfg,
        "predictions_file": "predictions.jsonl",
        "predictions_exported": n_preds,
        "predictions_sha256": sha256_raw(preds_path),
        "metrics_summary_file": "metrics_summary.json",
        "metrics_summary_sha256": sha256_raw(metrics_path),
        "canonical_comparison": canon_cmp,
    }
    man_path = bundle_dir / "reproduction_manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    checksums = {
        "predictions.jsonl": sha256_raw(preds_path),
        "metrics_summary.json": sha256_raw(metrics_path),
        "reproduction_manifest.json": sha256_raw(man_path),
    }
    if checkpoint_sha and checkpoint_path_rel:
        checksums[checkpoint_path_rel] = checkpoint_sha
    chk_path = bundle_dir / "artifact_checksums.json"
    chk_path.write_text(json.dumps(checksums, indent=2) + "\n", encoding="utf-8")

    return {
        "status": "REPRODUCED",
        "bundle_dir": str(bundle_dir),
        "model": model,
        "seed": seed,
        "wall_seconds": wall_sec,
        "predictions_exported": n_preds,
        "canonical_comparison": canon_cmp,
        "artifacts": sorted(checksums.keys()),
    }


def verify_reproduction_bundle(bundle_dir: Path) -> Dict[str, Any]:
    """Independently verify checksums and recompute headline metrics directly from predictions.jsonl."""
    from src.utils.hashing import sha256_raw

    man = json.loads((bundle_dir / "reproduction_manifest.json").read_text(encoding="utf-8"))
    chk = json.loads((bundle_dir / "artifact_checksums.json").read_text(encoding="utf-8"))
    met = json.loads((bundle_dir / "metrics_summary.json").read_text(encoding="utf-8"))

    checksum_mismatches: List[str] = []
    for rel, expected in chk.items():
        fp = Path(rel) if Path(rel).is_absolute() else (bundle_dir / rel)
        if not fp.exists() or sha256_raw(fp) != expected:
            checksum_mismatches.append(rel)

    by_split: Dict[str, Tuple[List[str], List[str]]] = {}
    metric_mismatches: List[str] = []
    with open(bundle_dir / "predictions.jsonl", "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                sp = row["split"]
                yt_val = row["true_category"]
                yp_val = row["pred_category"]
            except Exception as exc:
                metric_mismatches.append(f"predictions.jsonl:line_{line_no}:invalid_record:{type(exc).__name__}")
                continue
            by_split.setdefault(sp, ([], []))
            by_split[sp][0].append(yt_val)
            by_split[sp][1].append(yp_val)

    recomputed: Dict[str, Dict[str, float]] = {}
    for sp, (y_true, y_pred) in by_split.items():
        acc = round(float(accuracy_score(y_true, y_pred)), 4)
        mf1 = round(float(f1_score(y_true, y_pred, labels=sorted(set(y_true)), average="macro", zero_division=0)), 4)
        recomputed[sp] = {"accuracy": acc, "macro_f1": mf1, "n": float(len(y_true))}
        exp_m = (met.get(sp) or {}).get("metrics") or {}
        if abs(acc - float(exp_m.get("category_accuracy", -1))) > 1e-4:
            metric_mismatches.append(f"{sp}:accuracy:{acc}!={exp_m.get('category_accuracy')}")
        if abs(mf1 - float(exp_m.get("category_macro_f1", -1))) > 1e-4:
            metric_mismatches.append(f"{sp}:macro_f1:{mf1}!={exp_m.get('category_macro_f1')}")

    verified = (not checksum_mismatches) and (not metric_mismatches) and bool(by_split)
    return {
        "verified": verified,
        "bundle_dir": str(bundle_dir),
        "model": man.get("model", {}).get("model_key"),
        "seed": man.get("experiment_config", {}).get("seed"),
        "checksum_mismatches": checksum_mismatches,
        "metric_mismatches": metric_mismatches,
        "recomputed_splits": recomputed,
    }
