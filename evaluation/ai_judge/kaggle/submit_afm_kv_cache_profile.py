"""Synthetic-only Kaggle GPU KV-cache benchmark for arcee-ai/AFM-4.5B (Phase D).

Strict governance & privacy guarantees:
- Sets NEXUS_AI_JUDGE_EXTERNAL_PROCESSING_APPROVED=false inside the Kaggle runtime.
- Bundles zero real datasets, zero secrets, and zero historical records.
- Runs ONLY the 9 synthetic TEST_FIXTURE prompts through `judge_b` (`arcee-ai/AFM-4.5B`
  at pinned SHA `e84d19711eca5817c1608cb344d931bf05c966dd`) with `use_cache=True`.
- Compares output JSON fields and wall time against the preserved v5 baseline
  (`evaluation/ai_judge/kaggle/results/synthetic_qualification_v5/synthetic_predictions.jsonl`)
  where `use_cache` defaulted to `false`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.ai_judge.kaggle.submit_synthetic_qualification import (  # noqa: E402
    _get_kernel_meta,
    _parse_version,
    build_approved_source_tar_b64,
    get_authenticated_username,
    run_kaggle_cli,
)

DEFAULT_KERNEL_SLUG = "nexus-gap02a-afm-kv-profile"
DEFAULT_SUBMISSION_DIR = PROJECT_ROOT / "evaluation" / "ai_judge" / "kaggle" / "afm_kv_profile_submission"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "evaluation" / "ai_judge" / "kaggle" / "results" / "afm_kv_cache_profile_v1"
V5_BASELINE_PREDS = (
    PROJECT_ROOT
    / "evaluation"
    / "ai_judge"
    / "kaggle"
    / "results"
    / "synthetic_qualification_v5"
    / "synthetic_predictions.jsonl"
)
V5_BASELINE_RUNTIME = (
    PROJECT_ROOT
    / "evaluation"
    / "ai_judge"
    / "kaggle"
    / "results"
    / "synthetic_qualification_v5"
    / "runtime_gpu_report.json"
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _generate_kv_profile_cells(b64_payload: str) -> List[Dict[str, Any]]:
    cell_md = {
        "id": "gap02a-afm-kv-header",
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# NEXUS-SLM GAP-02A — Phase D AFM-4.5B KV-Cache Synthetic Profile\n",
            "\n",
            "- **Scope:** `SYNTHETIC_QUALIFICATION_ONLY` (`9` synthetic TEST_FIXTURE items × `judge_b` ONLY).\n",
            "- **Test Variable:** `use_cache=True` (`DynamicCache`) on `arcee-ai/AFM-4.5B@e84d19711eca` vs preserved v5 `use_cache=False` baseline.\n",
            "- **Privacy:** `NEXUS_AI_JUDGE_EXTERNAL_PROCESSING_APPROVED=false`; zero real ticket data.\n",
        ],
    }

    cell1_src = f'''import base64
import importlib.metadata
import io
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
import torch

os.environ["NEXUS_AI_JUDGE_EXTERNAL_PROCESSING_APPROVED"] = "false"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

print("Python:", sys.version)
print("PyTorch:", torch.__version__, "| CUDA available:", torch.cuda.is_available(), "| Device count:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(f"GPU {{i}}:", torch.cuda.get_device_name(i))

def _pkg_ver(name: str):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None

pkgs = []
if _pkg_ver("transformers") != "4.57.6":
    pkgs.append("transformers==4.57.6")
if _pkg_ver("bitsandbytes") is None:
    pkgs.append("bitsandbytes>=0.45.0")
if _pkg_ver("accelerate") is None:
    pkgs.append("accelerate>=0.34.0")
if _pkg_ver("pydantic") is None:
    pkgs.append("pydantic>=2.8.0")
if _pkg_ver("pyyaml") is None:
    pkgs.append("pyyaml>=6.0.1")
if pkgs:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])

WORK_SRC = Path("/tmp/nexus_gap02a_kv")
if WORK_SRC.exists():
    shutil.rmtree(WORK_SRC)
WORK_SRC.mkdir(parents=True, exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(base64.b64decode("{b64_payload}")), mode="r:gz") as tf:
    tf.extractall(WORK_SRC)
assert not (WORK_SRC / "evaluation" / "annotation_dataset_template.csv").exists()
print("Extracted approved source to", WORK_SRC)
'''

    cell2_src = '''import subprocess
import sys
from pathlib import Path

WORK_SRC = Path("/tmp/nexus_gap02a_kv")
OUT_ROOT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("kv_profile_out")
script = WORK_SRC / "_run_afm_kv_profile.py"
script.write_text(f"""import json, os, sys
from pathlib import Path
sys.path.insert(0, {str(WORK_SRC)!r})
os.chdir({str(WORK_SRC)!r})
assert os.environ.get("NEXUS_AI_JUDGE_EXTERNAL_PROCESSING_APPROVED") == "false"

from evaluation.ai_judge.synthetic_qualification import run_synthetic_qualification

out_root = Path({str(OUT_ROOT)!r})
out_root.mkdir(parents=True, exist_ok=True)
rep = run_synthetic_qualification(
    config_path="evaluation/ai_judge/judge_config.kaggle.yaml",
    rubric_path="evaluation/ai_judge/rubric.yaml",
    output_dir=out_root,
    seed=42,
    cleanup_hf_cache_on_close=True,
    judge_ids=["judge_b"],
    use_cache_overrides={{"judge_b": True}},
)
print("KV Profile Status:", rep["status"])
print(json.dumps(rep["per_judge"]["judge_b"]["overall"], indent=2))
print(json.dumps(rep["per_judge"]["judge_b"]["runtime_and_vram"], indent=2))
if rep["status"] != "SYNTHETIC_QUALIFICATION_COMPLETE":
    raise RuntimeError(f"AFM KV-cache synthetic profile failed: {{rep['status']}}")
""", encoding="utf-8")
subprocess.check_call([sys.executable, "-u", str(script)])
'''
    return [
        cell_md,
        {"id": "gap02a-afm-kv-setup", "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [ln + "\n" for ln in cell1_src.splitlines()]},
        {"id": "gap02a-afm-kv-run", "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [ln + "\n" for ln in cell2_src.splitlines()]},
    ]


def prepare_submission_bundle(
    *,
    username: str,
    kernel_slug: str = DEFAULT_KERNEL_SLUG,
    submission_dir: Path = DEFAULT_SUBMISSION_DIR,
    machine_shape: str = "NvidiaTeslaT4",
) -> Tuple[Path, int, int]:
    b64, file_count, b64_len = build_approved_source_tar_b64()
    nb = {
        "cells": _generate_kv_profile_cells(b64),
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    if submission_dir.exists():
        shutil.rmtree(submission_dir)
    submission_dir.mkdir(parents=True, exist_ok=True)
    nb_path = submission_dir / "nexus_afm_kv_profile.ipynb"
    nb_path.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")
    meta = {
        "id": f"{username}/{kernel_slug}",
        "title": "NEXUS GAP02A AFM KV Profile",
        "code_file": "nexus_afm_kv_profile.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_tpu": "false",
        "enable_internet": "true",
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
        "machine_shape": machine_shape,
    }
    (submission_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return submission_dir, file_count, b64_len


def compare_against_v5_baseline(results_dir: Path) -> Dict[str, Any]:
    kv_preds_p = results_dir / "synthetic_predictions.jsonl"
    kv_rt_p = results_dir / "runtime_gpu_report.json"
    if not (kv_preds_p.exists() and kv_rt_p.exists() and V5_BASELINE_PREDS.exists() and V5_BASELINE_RUNTIME.exists()):
        return {"status": "MISSING_COMPARISON_FILES"}

    v5_preds = {
        obj["sample_id"]: obj
        for obj in (json.loads(line) for line in V5_BASELINE_PREDS.read_text(encoding="utf-8").splitlines() if line.strip())
        if obj.get("judge_id") == "judge_b"
    }
    kv_preds = {
        obj["sample_id"]: obj
        for obj in (json.loads(line) for line in kv_preds_p.read_text(encoding="utf-8").splitlines() if line.strip())
        if obj.get("judge_id") == "judge_b"
    }
    v5_rt = next(s for s in json.loads(V5_BASELINE_RUNTIME.read_text(encoding="utf-8"))["judge_sessions"] if s["judge_id"] == "judge_b")
    kv_rt = next(s for s in json.loads(kv_rt_p.read_text(encoding="utf-8"))["judge_sessions"] if s["judge_id"] == "judge_b")

    sample_diffs = []
    exact_label_matches = 0
    exact_raw_text_matches = 0
    for sid, base_obj in sorted(v5_preds.items()):
        new_obj = kv_preds.get(sid)
        if not new_obj:
            sample_diffs.append({"sample_id": sid, "reason": "MISSING_IN_KV_RUN"})
            continue
        labels_match = (
            base_obj.get("predicted_category") == new_obj.get("predicted_category")
            and base_obj.get("predicted_priority") == new_obj.get("predicted_priority")
            and base_obj.get("requires_human") == new_obj.get("requires_human")
            and base_obj.get("validation_status") == new_obj.get("validation_status")
        )
        raw_match = base_obj.get("raw_response_text") == new_obj.get("raw_response_text")
        if labels_match:
            exact_label_matches += 1
        if raw_match:
            exact_raw_text_matches += 1
        if not labels_match or not raw_match:
            sample_diffs.append(
                {
                    "sample_id": sid,
                    "labels_match": labels_match,
                    "raw_match": raw_match,
                    "v5": {
                        "cat": base_obj.get("predicted_category"),
                        "prio": base_obj.get("predicted_priority"),
                        "rh": base_obj.get("requires_human"),
                    },
                    "kv_true": {
                        "cat": new_obj.get("predicted_category"),
                        "prio": new_obj.get("predicted_priority"),
                        "rh": new_obj.get("requires_human"),
                    },
                }
            )

    t_v5 = float(v5_rt["inference_wall_time_s"])
    t_kv = float(kv_rt["inference_wall_time_s"])
    cmp_report = {
        "schema_version": "gap02a_afm_kv_comparison_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": "arcee-ai/AFM-4.5B",
        "pinned_revision": "e84d19711eca5817c1608cb344d931bf05c966dd",
        "baseline_v5_use_cache_default": False,
        "candidate_use_cache_override": True,
        "fixtures_compared": len(v5_preds),
        "exact_structured_label_matches": exact_label_matches,
        "exact_raw_text_matches": exact_raw_text_matches,
        "v5_inference_wall_time_s": t_v5,
        "kv_inference_wall_time_s": t_kv,
        "speedup_factor": round(t_v5 / t_kv, 2) if t_kv > 0 else None,
        "v5_tokens_per_s": v5_rt.get("output_tokens_per_second"),
        "kv_tokens_per_s": kv_rt.get("output_tokens_per_second"),
        "v5_peak_allocated_vram_gb": (v5_rt.get("vram_before_unload") or {}).get("peak_allocated_gb"),
        "kv_peak_allocated_vram_gb": (kv_rt.get("vram_before_unload") or {}).get("peak_allocated_gb"),
        "kv_memory_released_cleanly": kv_rt.get("memory_released_cleanly"),
        "differences": sample_diffs,
    }
    (results_dir / "kv_cache_comparison_report.json").write_text(json.dumps(cmp_report, indent=2) + "\n", encoding="utf-8")
    return cmp_report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run AFM-4.5B KV-cache synthetic profile on Kaggle T4")
    parser.add_argument("--kernel-slug", default=DEFAULT_KERNEL_SLUG)
    parser.add_argument("--machine-shape", default="NvidiaTeslaT4")
    parser.add_argument("--poll-sec", type=int, default=20)
    parser.add_argument("--max-wait-sec", type=int, default=2400)
    args = parser.parse_args()

    user = get_authenticated_username()
    kernel_id = f"{user}/{args.kernel_slug}"
    _, pre_status = run_kaggle_cli(["kernels", "status", kernel_id])
    if any(tok in pre_status.lower() for tok in ("queued", "running")):
        raise RuntimeError(f"Active execution already running on {kernel_id}: {pre_status}")

    pre_meta = _get_kernel_meta(kernel_id)
    prev_ver = pre_meta.get("current_version_number")
    sdir, fcnt, b64_len = prepare_submission_bundle(
        username=user, kernel_slug=args.kernel_slug, machine_shape=args.machine_shape
    )
    print(f"Prepared KV profile bundle: {sdir} ({fcnt} files, b64={b64_len} bytes)", flush=True)

    rc, push_out = run_kaggle_cli(["kernels", "push", "-p", str(sdir), "--accelerator", args.machine_shape])
    print(push_out, flush=True)
    if rc != 0:
        return rc

    ver = _parse_version(push_out)
    if ver is None:
        for _ in range(10):
            post_meta = _get_kernel_meta(kernel_id)
            cur_v = post_meta.get("current_version_number")
            if cur_v is not None and (prev_ver is None or cur_v > prev_ver):
                ver = cur_v
                break
            time.sleep(2)

    target = f"{kernel_id}/{ver}" if ver is not None else kernel_id
    print(f"Monitoring Kaggle execution: {target}", flush=True)
    t0 = time.time()
    terminal_status = "UNKNOWN"
    while time.time() - t0 < args.max_wait_sec:
        _, st_out = run_kaggle_cli(["kernels", "status", target])
        print(f"[{int(time.time() - t0)}s] {st_out}", flush=True)
        low = st_out.lower()
        if "complete" in low:
            terminal_status = "COMPLETE"
            break
        if "error" in low or "cancel" in low or "failed" in low:
            terminal_status = st_out
            break
        time.sleep(max(10, args.poll_sec))

    DEFAULT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rc_out, out_msg = run_kaggle_cli(["kernels", "output", target, "-p", str(DEFAULT_RESULTS_DIR)])
    print(out_msg, flush=True)
    cmp_rep = compare_against_v5_baseline(DEFAULT_RESULTS_DIR)
    print("KV comparison:", json.dumps(cmp_rep, indent=2), flush=True)

    files_for_chk = sorted(
        f.name for f in DEFAULT_RESULTS_DIR.iterdir() if f.is_file() and f.name != "checksums.sha256"
    )
    (DEFAULT_RESULTS_DIR / "checksums.sha256").write_text(
        "\n".join(f"{_sha256_file(DEFAULT_RESULTS_DIR / fn)}  {fn}" for fn in files_for_chk) + "\n",
        encoding="utf-8",
    )
    return 0 if terminal_status == "COMPLETE" and rc_out == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
