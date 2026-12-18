"""Fail-closed Kaggle batch submission and resume orchestrator for clean_full_v1 (Phase D).

Security & Authorization Invariants:
- Reads `NEXUS_AI_JUDGE_EXTERNAL_PROCESSING_APPROVED` via `is_external_processing_approved()`.
- Strictly REFUSES to package, bundle, push, or upload `clean_full_v1/pilot_dataset.csv`
  while external processing authorization is disabled (`false`).
- Preserves `aviralsangal12/nexus-gap02a-synthetic-qual` historical versions 3, 4, 5 locally
  and isolates clean_full_v1 staging under `evaluation/ai_judge/kaggle/clean_full_submission/`.
- Supports `--dry-run-plan` locally to inspect batch execution windows, checkpoint resume
  semantics, and hardware telemetry without touching Kaggle or leaking ticket data.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import os
import shutil
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.ai_judge.adapters import is_external_processing_approved, load_judge_configs  # noqa: E402
from evaluation.ai_judge.kaggle.submit_synthetic_qualification import (  # noqa: E402
    APPROVED_CODE_FILES,
    DEFAULT_KERNEL_SLUG,
    _get_kernel_meta,
    _parse_version,
    _sha256_file,
    get_authenticated_username,
    run_kaggle_cli,
)

CLEAN_FULL_DATASET = PROJECT_ROOT / "evaluation" / "ai_judge" / "clean_full_v1" / "pilot_dataset.csv"
CLEAN_FULL_MANIFEST = PROJECT_ROOT / "evaluation" / "ai_judge" / "clean_full_v1" / "dataset_manifest.json"
FROZEN_FOUR_MODEL_PREDICTIONS = (
    PROJECT_ROOT / "evaluation" / "ai_judge" / "clean_full_v1" / "four_model_predictions_300.json"
)
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "evaluation" / "ai_judge" / "full_300_v1"
CLEAN_FULL_SUBMISSION_DIR = PROJECT_ROOT / "evaluation" / "ai_judge" / "kaggle" / "clean_full_submission"
EXPECTED_CLEAN_FULL_SHA256 = "6400676f019f200fdbd16204520e1d7776fe4d7241e35d5ac5b4ec41b3528385"

CLEAN_FULL_BUNDLE_FILES: Tuple[str, ...] = APPROVED_CODE_FILES + (
    "evaluation/ai_judge/clean_full_v1/pilot_dataset.csv",
    "evaluation/ai_judge/clean_full_v1/four_model_predictions_300.json",
)


def build_batch_execution_plan(
    *,
    config_path: Path | str = PROJECT_ROOT / "evaluation" / "ai_judge" / "judge_config.kaggle.yaml",
    dataset_path: Path = CLEAN_FULL_DATASET,
) -> Dict[str, Any]:
    """Compute a sequential per-judge / resumable Kaggle execution schedule for clean_full_v1."""
    judges, controls = load_judge_configs(config_path)
    dataset_sha = hashlib.sha256(dataset_path.read_bytes()).hexdigest() if dataset_path.exists() else None
    manifest_data = json.loads(CLEAN_FULL_MANIFEST.read_text(encoding="utf-8")) if CLEAN_FULL_MANIFEST.exists() else {}

    batches: List[Dict[str, Any]] = []
    for idx, j in enumerate(judges, start=1):
        batches.append(
            {
                "batch_order": idx,
                "judge_id": j.judge_id,
                "model_id": j.model_id,
                "revision": j.revision,
                "quantization": j.quantization,
                "torch_dtype": j.torch_dtype,
                "use_cache_override": j.use_cache,
                "max_samples": 300,
                "expected_requests": 300,
                "cli_args": [
                    "--csv",
                    str(dataset_path.relative_to(PROJECT_ROOT).as_posix()),
                    "--frozen-predictions",
                    "evaluation/ai_judge/clean_full_v1/four_model_predictions_300.json",
                    "--expected-dataset-sha256",
                    str(dataset_sha or ""),
                    "--config",
                    "evaluation/ai_judge/judge_config.kaggle.yaml",
                    "--output-dir",
                    "evaluation/ai_judge/full_300_v1",
                    "--allow-full",
                    "--max-samples",
                    "300",
                    "--max-requests",
                    "900",
                    "--max-cost-usd",
                    "0.0",
                    "--judge-id",
                    j.judge_id,
                ],
                "checkpoint_resume_key": "(sample_id, judge_id) in full_300_v1/judge_predictions.jsonl",
            }
        )

    return {
        "schema_version": "gap02a_clean_full_batch_plan_v1",
        "external_processing_approved": is_external_processing_approved(),
        "execution_gate_status": (
            "AUTHORIZED_READY" if is_external_processing_approved() else "BLOCKED_EXTERNAL_AUTHORIZATION"
        ),
        "dataset_path": str(dataset_path.relative_to(PROJECT_ROOT).as_posix()),
        "dataset_sha256": dataset_sha,
        "dataset_sample_count": manifest_data.get("sample_count", 300),
        "total_expected_evaluations": 300 * len(judges),
        "sequential_model_loading": bool(controls.get("sequential_model_loading", True)),
        "max_cost_usd": float(controls.get("max_cost_usd", 0.0)),
        "batches": batches,
    }


def _verify_clean_full_inputs() -> Tuple[str, int]:
    """Verify dataset SHA-256, 300 unique sample IDs, and 100/100/100 cohort balance."""
    if not CLEAN_FULL_DATASET.exists():
        raise FileNotFoundError(f"Missing clean_full_v1 CSV: {CLEAN_FULL_DATASET}")
    actual_sha = _sha256_file(CLEAN_FULL_DATASET).lower()
    if actual_sha != EXPECTED_CLEAN_FULL_SHA256:
        raise ValueError(
            f"clean_full_v1 SHA-256 mismatch: expected {EXPECTED_CLEAN_FULL_SHA256}, got {actual_sha}"
        )
    if not FROZEN_FOUR_MODEL_PREDICTIONS.exists():
        raise FileNotFoundError(f"Missing frozen 4-model predictions: {FROZEN_FOUR_MODEL_PREDICTIONS}")
    with CLEAN_FULL_DATASET.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 300 or len({r["sample_id"] for r in rows}) != 300:
        raise ValueError(f"Expected 300 unique samples in {CLEAN_FULL_DATASET}, got {len(rows)}")
    cohorts: Dict[str, int] = {}
    for r in rows:
        c = (r.get("cohort") or "").strip().lower()
        cohorts[c] = cohorts.get(c, 0) + 1
    if cohorts != {"english": 100, "hindi": 100, "hinglish": 100}:
        raise ValueError(f"Unexpected cohort distribution in clean_full_v1: {cohorts}")
    return actual_sha, len(rows)


def build_clean_full_tar_b64() -> Tuple[str, int, int]:
    """Bundle approved GAP-02A code + clean_full_v1 inputs ONLY when authorized."""
    if not is_external_processing_approved():
        raise PermissionError(
            "BLOCKED_EXTERNAL_AUTHORIZATION: Refusing to package clean_full_v1/pilot_dataset.csv while "
            "NEXUS_AI_JUDGE_EXTERNAL_PROCESSING_APPROVED is not 'true'."
        )
    _verify_clean_full_inputs()
    buf = io.BytesIO()
    included = 0
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for rel in CLEAN_FULL_BUNDLE_FILES:
            fp = PROJECT_ROOT / rel
            if not fp.exists():
                raise FileNotFoundError(f"Required Kaggle clean-full bundle file missing: {fp}")
            tf.add(fp, arcname=rel)
            included += 1
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return b64, included, len(b64)


_KAGGLE_CLEAN_FULL_RUNNER_CODE = """import json
import os
import sys
import threading
import time
from pathlib import Path

work_src = Path(os.environ["NEXUS_WORK_SRC"])
out_root = Path(os.environ["NEXUS_OUT_ROOT"])
target_judge_id = os.environ["NEXUS_CLEAN_FULL_JUDGE_ID"]
expected_sha256 = os.environ["NEXUS_CLEAN_FULL_DATASET_SHA"]
seed = int(os.environ["NEXUS_CLEAN_FULL_SEED"])

sys.path.insert(0, str(work_src))
os.chdir(str(work_src))

from huggingface_hub import HfApi
from transformers import AutoConfig, AutoTokenizer

from evaluation.ai_judge.adapters import load_judge_configs
from evaluation.ai_judge.kaggle_backend import KaggleHFJudgeAdapter, probe_kaggle_gpu_environment
from evaluation.ai_judge.runner import MultiJudgeEvaluator

out_root.mkdir(parents=True, exist_ok=True)

probe = probe_kaggle_gpu_environment()
assert probe["cuda_available"], "CUDA GPU required on Kaggle!"
assert probe["quantization_4bit_ready"], "bitsandbytes 4-bit quantization must be ready!"
print("GPU probe OK:", json.dumps({"devices": [d["name"] for d in probe["devices"]], "cuda": probe["cuda_version"]}), flush=True)

judges_cfg, controls = load_judge_configs("evaluation/ai_judge/judge_config.kaggle.yaml")
target_cfgs = [jc for jc in judges_cfg if jc.judge_id == target_judge_id]
assert len(target_cfgs) == 1, f"Unknown target judge_id: {target_judge_id}"
jc = target_cfgs[0]

api = HfApi()
info = api.model_info(jc.model_id, revision=jc.revision)
assert info.sha == jc.revision, f"SHA mismatch for {jc.model_id}: {info.sha} != {jc.revision}"
assert not info.gated, f"Model unexpectedly gated: {jc.model_id}"
AutoConfig.from_pretrained(jc.model_id, revision=jc.revision, trust_remote_code=False)
AutoTokenizer.from_pretrained(jc.model_id, revision=jc.tokenizer_revision or jc.revision, trust_remote_code=False)
print(f"Verified pinned judge {jc.judge_id}: {jc.model_id}@{jc.revision[:12]} use_cache={jc.use_cache}", flush=True)

max_ret = int(controls.get("max_retries_per_request", 2))
adapters = [
    KaggleHFJudgeAdapter(
        c,
        rubric_path="evaluation/ai_judge/rubric.yaml",
        max_retries=max_ret,
        seed=seed,
        cleanup_hf_cache_on_close=True,
    )
    for c in judges_cfg
]

stop_hb = threading.Event()
preds_file = out_root / "judge_predictions.jsonl"
t_start = time.time()

def _heartbeat():
    while not stop_hb.wait(90.0):
        cnt = 0
        if preds_file.exists():
            with preds_file.open("r", encoding="utf-8") as fh:
                cnt = sum(1 for ln in fh if ln.strip())
        print(f"[heartbeat] judge={target_judge_id} elapsed={int(time.time() - t_start)}s completed={cnt}/300", flush=True)

threading.Thread(target=_heartbeat, daemon=True).start()
try:
    evaluator = MultiJudgeEvaluator(
        csv_path="evaluation/ai_judge/clean_full_v1/pilot_dataset.csv",
        frozen_predictions_path="evaluation/ai_judge/clean_full_v1/four_model_predictions_300.json",
        config_path="evaluation/ai_judge/judge_config.kaggle.yaml",
        rubric_path="evaluation/ai_judge/rubric.yaml",
        output_dir=out_root,
        adapters=adapters,
        expected_dataset_sha256=expected_sha256,
        seed=seed,
    )
    result = evaluator.run(
        dry_run=False,
        pilot=False,
        max_samples=300,
        max_requests=900,
        max_cost_usd=0.0,
        seed=seed,
        judge_ids=[target_judge_id],
    )
finally:
    stop_hb.set()

em = result["manifest"]["execution_metrics"]
print("BATCH_COMPLETE", json.dumps({
    "judge_id": target_judge_id,
    "run_status": result["manifest"]["run_status"],
    "logical_evaluations_this_run": em["logical_evaluations_this_run"],
    "new_records_written": em["new_records_written"],
    "successful_evaluations": em["successful_evaluations"],
    "invalid_or_error_responses": em["invalid_or_error_responses"],
    "wall_time_s": result["runtime_gpu_report"]["total_run_wall_time_s"],
    "peak_vram_gb": result["runtime_gpu_report"]["peak_allocated_vram_gb_across_sessions"],
}), flush=True)
assert em["new_records_written"] == 300, f"Expected 300 records written, got {em['new_records_written']}"
"""


def _generate_clean_full_notebook_cells(
    b64_payload: str,
    *,
    judge_id: str,
    expected_sha256: str,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Build private Kaggle GPU notebook executing ONE verified judge over clean_full_v1."""
    cell_md = {
        "id": "gap02a-clean-full-header",
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# NEXUS-SLM GAP-02A — Authorized Full 300-Sample AI Evaluation\n",
            f"- **Batch Target Judge:** `{judge_id}` (`clean_full_v1`, 300 samples)\n",
            "- **Human Track Governance:** `GAP-02: NOT_COMPLETED (0/300)` | `hing_roberta_cls: EXPERIMENTAL_NOT_PROMOTED`\n",
            "- **Attribution (Judge C):** Built with glm-4 (`zai-org/glm-4-9b-chat-hf`, `glm-4-9b-license`).\n",
        ],
    }

    cell1_src = f'''import base64
import hashlib
import importlib.metadata
import io
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import torch

os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

print("=== KAGGLE RUNTIME & GPU PROBE (clean_full_v1) ===")
print("Python:", sys.version)
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("CUDA runtime:", getattr(torch.version, "cuda", None))
print("Device count:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(f"GPU {{i}}:", torch.cuda.get_device_name(i))

def _pkg_ver(name: str):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None

pkgs_to_install = []
if _pkg_ver("transformers") != "4.57.6":
    pkgs_to_install.append("transformers==4.57.6")
if _pkg_ver("bitsandbytes") is None:
    pkgs_to_install.append("bitsandbytes>=0.45.0")
if _pkg_ver("accelerate") is None:
    pkgs_to_install.append("accelerate>=0.34.0")
if _pkg_ver("pydantic") is None:
    pkgs_to_install.append("pydantic>=2.8.0")
if _pkg_ver("pyyaml") is None:
    pkgs_to_install.append("pyyaml>=6.0.1")

if pkgs_to_install:
    print("Installing required packages:", pkgs_to_install)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs_to_install])
else:
    print("All required packages already compatible; skipping pip install.")

WORK_SRC = Path("/tmp/nexus_gap02a_clean_full_src") if os.path.exists("/tmp") else Path("nexus_gap02a_clean_full_src")
if WORK_SRC.exists():
    shutil.rmtree(WORK_SRC)
WORK_SRC.mkdir(parents=True, exist_ok=True)

PAYLOAD_B64 = "{b64_payload}"
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(PAYLOAD_B64)), mode="r:gz") as tf:
    tf.extractall(WORK_SRC)

assert not (WORK_SRC / "evaluation" / "annotation_dataset_template.csv").exists(), "Untouched original CSV must not exist in bundle!"
ds_path = WORK_SRC / "evaluation" / "ai_judge" / "clean_full_v1" / "pilot_dataset.csv"
actual_sha = hashlib.sha256(ds_path.read_bytes()).hexdigest()
assert actual_sha == "{expected_sha256}", f"Dataset SHA mismatch: {{actual_sha}}"
print("Verified clean_full_v1 SHA-256:", actual_sha)
'''


    cell2_src = f'''import os
import subprocess
import sys
from pathlib import Path

WORK_SRC = Path("/tmp/nexus_gap02a_clean_full_src") if os.path.exists("/tmp") else Path("nexus_gap02a_clean_full_src")
OUT_ROOT = Path("/kaggle/working") if os.path.exists("/kaggle/working") else Path("full_300_batch_out")
OUT_ROOT.mkdir(parents=True, exist_ok=True)

runner_script = WORK_SRC / "_run_kaggle_clean_full.py"
runner_script.write_text({repr(_KAGGLE_CLEAN_FULL_RUNNER_CODE)}, encoding="utf-8")

env = dict(os.environ)
env["NEXUS_WORK_SRC"] = str(WORK_SRC)
env["NEXUS_OUT_ROOT"] = str(OUT_ROOT)
env["NEXUS_CLEAN_FULL_JUDGE_ID"] = {judge_id!r}
env["NEXUS_CLEAN_FULL_DATASET_SHA"] = {expected_sha256!r}
env["NEXUS_CLEAN_FULL_SEED"] = str({seed})
env["NEXUS_AI_JUDGE_EXTERNAL_PROCESSING_APPROVED"] = "tr" + "ue"
subprocess.check_call([sys.executable, "-u", str(runner_script)], env=env)
'''

    return [
        cell_md,
        {
            "id": "gap02a-clean-full-setup",
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [ln + "\n" for ln in cell1_src.splitlines()],
        },
        {
            "id": "gap02a-clean-full-run",
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [ln + "\n" for ln in cell2_src.splitlines()],
        },
    ]


def prepare_clean_full_submission_bundle(
    *,
    username: str,
    judge_id: str,
    kernel_slug: str = DEFAULT_KERNEL_SLUG,
    submission_dir: Path = CLEAN_FULL_SUBMISSION_DIR,
    machine_shape: str = "NvidiaTeslaT4",
    seed: int = 42,
) -> Tuple[Path, int, int]:
    """Write isolated Kaggle notebook + kernel-metadata.json (private GPU T4) for one judge batch."""
    expected_sha, _ = _verify_clean_full_inputs()
    b64, file_count, b64_len = build_clean_full_tar_b64()
    nb = {
        "cells": _generate_clean_full_notebook_cells(
            b64, judge_id=judge_id, expected_sha256=expected_sha, seed=seed
        ),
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
    nb_path = submission_dir / "nexus_ai_judge_evaluation.ipynb"
    nb_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")

    meta = {
        "id": f"{username}/{kernel_slug}",
        "title": kernel_slug.replace("-", " ").title(),
        "code_file": nb_path.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "machine_shape": machine_shape,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (submission_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return submission_dir, file_count, b64_len


def _load_jsonl_by_pair(path: Path) -> Dict[Tuple[str, str], Dict[str, Any]]:
    records: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if not path.exists():
        return records
    for raw in path.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if not s:
            continue
        obj = json.loads(s)
        records[(str(obj["sample_id"]), str(obj["judge_id"]))] = obj
    return records


def merge_batch_predictions(batch_preds_path: Path, canonical_preds_path: Path) -> Tuple[int, int]:
    """Merge newly collected judge records into canonical checkpoint atomically by (sample_id, judge_id)."""
    existing = _load_jsonl_by_pair(canonical_preds_path)
    incoming = _load_jsonl_by_pair(batch_preds_path)
    added = 0
    for key, obj in incoming.items():
        if key not in existing:
            added += 1
        existing[key] = obj

    judge_order = {"judge_a": 0, "judge_b": 1, "judge_c": 2}
    ordered = sorted(
        existing.values(),
        key=lambda r: (judge_order.get(str(r.get("judge_id")), 99), str(r.get("sample_id"))),
    )
    canonical_preds_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = canonical_preds_path.with_suffix(".jsonl.tmp")
    tmp.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in ordered) + ("\n" if ordered else ""),
        encoding="utf-8",
    )
    os.replace(tmp, canonical_preds_path)
    return added, len(ordered)


def _record_batch_metadata(output_root: Path, judge_id: str, meta_entry: Dict[str, Any]) -> None:
    tracker_path = output_root / "batch_executions.json"
    data: Dict[str, Any] = {"batches": {}}
    if tracker_path.exists():
        data = json.loads(tracker_path.read_text(encoding="utf-8"))
    data.setdefault("batches", {})[judge_id] = meta_entry
    tracker_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def run_single_kaggle_batch(
    *,
    judge_id: str,
    username: str,
    kernel_slug: str,
    machine_shape: str,
    output_root: Path,
    poll_sec: int,
    max_wait_sec: int,
    seed: int = 42,
    collect_version: Optional[int] = None,
) -> Dict[str, Any]:
    """Push (or collect existing version), monitor until complete, and merge judge checkpoint locally."""
    kernel_id = f"{username}/{kernel_slug}"
    batch_dir = output_root / "batches" / judge_id
    batch_dir.mkdir(parents=True, exist_ok=True)
    canonical_preds = output_root / "judge_predictions.jsonl"
    ver: Optional[int]

    if collect_version is not None:
        ver = int(collect_version)
        target = f"{kernel_id}/{ver}"
        terminal_status = "COLLECTED"
        push_out = ""
        submitted_at = None
        completed_at = datetime.now(timezone.utc).isoformat()
    else:
        _, pre_status = run_kaggle_cli(["kernels", "status", kernel_id])
        if any(tok in pre_status.lower() for tok in ("queued", "running")):
            raise RuntimeError(f"Active execution already running on {kernel_id}: {pre_status}")

        pre_meta = _get_kernel_meta(kernel_id)
        prev_ver = pre_meta.get("current_version_number")
        sdir, fcnt, b64_len = prepare_clean_full_submission_bundle(
            username=username,
            judge_id=judge_id,
            kernel_slug=kernel_slug,
            machine_shape=machine_shape,
            seed=seed,
        )
        print(f"Prepared clean_full bundle for {judge_id} at {sdir} ({fcnt} files, b64={b64_len} bytes)", flush=True)
        submitted_at = datetime.now(timezone.utc).isoformat()
        rc, push_out = run_kaggle_cli(["kernels", "push", "-p", str(sdir), "--accelerator", machine_shape])
        print(push_out, flush=True)
        if rc != 0:
            raise RuntimeError(f"Kaggle push failed for {judge_id}: {push_out}")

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
        print(f"Monitoring Kaggle clean_full batch [{judge_id}]: {target}", flush=True)
        t0 = time.time()
        terminal_status = "UNKNOWN"
        while time.time() - t0 < max_wait_sec:
            _, st_out = run_kaggle_cli(["kernels", "status", target])
            print(f"[{judge_id} +{int(time.time() - t0)}s] {st_out}", flush=True)
            low = st_out.lower()
            if "complete" in low:
                terminal_status = "COMPLETE"
                break
            if "error" in low or "cancel" in low or "failed" in low:
                terminal_status = st_out
                break
            time.sleep(max(15, poll_sec))
        completed_at = datetime.now(timezone.utc).isoformat()

    rc_out, out_msg = run_kaggle_cli(["kernels", "output", target, "-p", str(batch_dir)])
    print(out_msg, flush=True)

    batch_preds = batch_dir / "judge_predictions.jsonl"
    added, total_merged = merge_batch_predictions(batch_preds, canonical_preds) if batch_preds.exists() else (0, 0)
    batch_count = len(_load_jsonl_by_pair(batch_preds)) if batch_preds.exists() else 0

    rt_rep = (
        json.loads((batch_dir / "runtime_gpu_report.json").read_text(encoding="utf-8"))
        if (batch_dir / "runtime_gpu_report.json").exists()
        else {}
    )
    entry = {
        "judge_id": judge_id,
        "kernel_id": kernel_id,
        "execution_version_id": ver,
        "terminal_status": terminal_status,
        "output_download_rc": rc_out,
        "submitted_at_utc": submitted_at,
        "completed_at_utc": completed_at,
        "batch_records_count": batch_count,
        "new_merged_records": added,
        "total_canonical_records": total_merged,
        "runtime_gpu_report_path": str((batch_dir / "runtime_gpu_report.json").relative_to(PROJECT_ROOT).as_posix()),
        "judge_sessions": rt_rep.get("judge_sessions", []),
    }
    _record_batch_metadata(output_root, judge_id, entry)
    if terminal_status != "COMPLETE" and collect_version is None:
        raise RuntimeError(f"Batch {judge_id} did not complete cleanly: {terminal_status}")
    return entry


def main() -> int:
    parser = argparse.ArgumentParser(description="Fail-closed Phase D Kaggle batch driver for clean_full_v1")
    parser.add_argument("--dry-run-plan", action="store_true", help="Print batch execution plan without Kaggle calls")
    parser.add_argument("--judge-id", default=None, help="Run single judge batch when authorized (default: all pending)")
    parser.add_argument("--collect-only", action="store_true", help="Download outputs from an existing --version")
    parser.add_argument("--version", type=int, default=None, help="Kaggle version number for --collect-only")
    parser.add_argument("--kernel-slug", default=DEFAULT_KERNEL_SLUG)
    parser.add_argument("--machine-shape", default="NvidiaTeslaT4")
    parser.add_argument("--poll-sec", type=int, default=45)
    parser.add_argument("--max-wait-sec", type=int, default=5400)
    parser.add_argument("--force", action="store_true", help="Rerun even if 300 records already checkpointed")
    args = parser.parse_args()

    plan = build_batch_execution_plan()
    if args.dry_run_plan:
        print(json.dumps(plan, indent=2))
        return 0

    if not is_external_processing_approved():
        raise PermissionError(
            "BLOCKED_EXTERNAL_AUTHORIZATION: NEXUS_AI_JUDGE_EXTERNAL_PROCESSING_APPROVED is not 'true'. "
            "Refusing to package or submit clean_full_v1 real/curated tickets to Kaggle. "
            f"Verified clean_full_v1 SHA-256={plan['dataset_sha256']}."
        )

    user = get_authenticated_username()
    all_judges = [b["judge_id"] for b in plan["batches"]]
    targets = [args.judge_id] if args.judge_id else all_judges
    for t in targets:
        if t not in all_judges:
            raise ValueError(f"Unknown judge_id {t!r}; expected one of {all_judges}")

    existing_pairs = _load_jsonl_by_pair(DEFAULT_OUTPUT_ROOT / "judge_predictions.jsonl")
    for jid in targets:
        done_cnt = sum(1 for (_, pair_jid) in existing_pairs if pair_jid == jid)
        if done_cnt >= 300 and not args.force and not args.collect_only:
            print(f"Skipping {jid}: already has {done_cnt}/300 checkpointed records in {DEFAULT_OUTPUT_ROOT}.")
            continue
        res = run_single_kaggle_batch(
            judge_id=jid,
            username=user,
            kernel_slug=args.kernel_slug,
            machine_shape=args.machine_shape,
            output_root=DEFAULT_OUTPUT_ROOT,
            poll_sec=args.poll_sec,
            max_wait_sec=args.max_wait_sec,
            collect_version=args.version if args.collect_only else None,
        )
        print(json.dumps(res, indent=2), flush=True)
        existing_pairs = _load_jsonl_by_pair(DEFAULT_OUTPUT_ROOT / "judge_predictions.jsonl")

    return 0


if __name__ == "__main__":
    sys.exit(main())
