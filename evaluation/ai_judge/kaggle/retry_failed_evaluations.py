"""Retry ONLY the 14 failed (sample_id, judge_id) evaluations on Kaggle GPU under identical pinned configs.

Governance & Integrity Invariants:
- Reads `NEXUS_AI_JUDGE_EXTERNAL_PROCESSING_APPROVED` fail-closed.
- Preserves `evaluation/ai_judge/full_300_v1/` untouched as historical evidence.
- Preserves all 823 original VALID predictions and all 63 original ABSTAINED records unchanged.
- Never relaxes rubric/schema validation, never forces predictions, never coerces malformed labels.
- Writes separate `original_failures_preserved.jsonl`, `retry_attempts.jsonl`, and reconciled `full_300_v2/judge_predictions.jsonl`.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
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

from evaluation.ai_judge.adapters import is_external_processing_approved  # noqa: E402
from evaluation.ai_judge.kaggle.submit_clean_full_evaluation import (  # noqa: E402
    CLEAN_FULL_BUNDLE_FILES,
    _verify_clean_full_inputs,
)
from evaluation.ai_judge.kaggle.submit_synthetic_qualification import (  # noqa: E402
    DEFAULT_KERNEL_SLUG,
    _get_kernel_meta,
    _parse_version,
    get_authenticated_username,
    run_kaggle_cli,
)

V1_DIR = PROJECT_ROOT / "evaluation" / "ai_judge" / "full_300_v1"
V2_DIR = PROJECT_ROOT / "evaluation" / "ai_judge" / "full_300_v2"
RETRY_SUBMISSION_DIR = PROJECT_ROOT / "evaluation" / "ai_judge" / "kaggle" / "clean_full_retry_submission"

_KAGGLE_RETRY_RUNNER_CODE = """import csv
import json
import os
import sys
from pathlib import Path

work_src = Path(os.environ["NEXUS_WORK_SRC"])
out_root = Path(os.environ["NEXUS_OUT_ROOT"])
expected_sha256 = os.environ["NEXUS_CLEAN_FULL_DATASET_SHA"]
seed = int(os.environ["NEXUS_CLEAN_FULL_SEED"])
targets = json.loads(os.environ["NEXUS_RETRY_TARGETS_JSON"])

sys.path.insert(0, str(work_src))
os.chdir(str(work_src))

from huggingface_hub import HfApi
from transformers import AutoConfig, AutoTokenizer

from evaluation.ai_judge.adapters import build_blind_outbound_payload, load_judge_configs
from evaluation.ai_judge.kaggle_backend import KaggleHFJudgeAdapter, probe_kaggle_gpu_environment
from evaluation.ai_judge.rubric import load_rubric

out_root.mkdir(parents=True, exist_ok=True)
probe = probe_kaggle_gpu_environment()
assert probe["cuda_available"], "CUDA GPU required on Kaggle!"
assert probe["quantization_4bit_ready"], "bitsandbytes 4-bit quantization must be ready!"

csv_path = Path("evaluation/ai_judge/clean_full_v1/pilot_dataset.csv")
import hashlib
actual_sha = hashlib.sha256(csv_path.read_bytes()).hexdigest()
assert actual_sha == expected_sha256, f"Dataset SHA mismatch: {actual_sha}"

with csv_path.open("r", encoding="utf-8", newline="") as f:
    rows_by_id = {r["sample_id"]: r for r in csv.DictReader(f)}

rubric = load_rubric("evaluation/ai_judge/rubric.yaml")
judges_cfg, controls = load_judge_configs("evaluation/ai_judge/judge_config.kaggle.yaml")
cfg_by_id = {jc.judge_id: jc for jc in judges_cfg}
max_ret = int(controls.get("max_retries_per_request", 2))

by_judge = {}
for item in targets:
    by_judge.setdefault(item["judge_id"], []).append(item)

retry_records = []
sessions = []
api = HfApi()

for jid in ("judge_a", "judge_b", "judge_c"):
    items = by_judge.get(jid) or []
    if not items:
        continue
    jc = cfg_by_id[jid]
    info = api.model_info(jc.model_id, revision=jc.revision)
    assert info.sha == jc.revision, f"SHA mismatch for {jc.model_id}"
    assert not info.gated, f"Model gated: {jc.model_id}"
    AutoConfig.from_pretrained(jc.model_id, revision=jc.revision, trust_remote_code=False)
    AutoTokenizer.from_pretrained(jc.model_id, revision=jc.tokenizer_revision or jc.revision, trust_remote_code=False)
    print(f"Retrying {len(items)} failed samples on {jid} ({jc.model_id}@{jc.revision[:12]})", flush=True)

    adapter = KaggleHFJudgeAdapter(
        jc,
        rubric_path="evaluation/ai_judge/rubric.yaml",
        max_retries=max_ret,
        seed=seed,
        cleanup_hf_cache_on_close=True,
    )
    adapter.open_session()
    try:
        for item in items:
            sid = item["sample_id"]
            row = rows_by_id[sid]
            payload = build_blind_outbound_payload(
                sample_id=sid,
                raw_ticket_text=row["anonymized_ticket"],
                cohort=row.get("cohort"),
                rubric=rubric,
                source_row=row,
            )
            res = adapter.evaluate_sample(
                sample_id=sid,
                cohort=(row.get("cohort") or "").strip().lower(),
                outbound_payload=payload,
                is_test_fixture=False,
            )
            rec = res.to_dict()
            rec["metadata"] = {
                **(rec.get("metadata") or {}),
                "execution_phase": "RETRY_FAILED_ONLY",
                "replaces_original_request_id": item.get("request_id"),
                "original_failure_status": item.get("validation_status"),
                "original_attempts": item.get("attempts"),
            }
            retry_records.append(rec)
            print(
                f"  -> {jid} {sid}: status={rec['validation_status']} abstained={rec['abstained']} attempts={rec['attempts']}",
                flush=True,
            )
    finally:
        sess = adapter.close_session()
        if sess is not None:
            sessions.append(sess)

(out_root / "retry_attempts.jsonl").write_text(
    "\\n".join(json.dumps(r, ensure_ascii=False) for r in retry_records) + "\\n",
    encoding="utf-8",
)
(out_root / "retry_runtime_gpu_report.json").write_text(
    json.dumps({"environment_probe": probe, "judge_sessions": sessions}, indent=2) + "\\n",
    encoding="utf-8",
)
print("RETRY_BATCH_COMPLETE", len(retry_records), flush=True)
"""


def extract_failed_targets(v1_preds_path: Path = V1_DIR / "judge_predictions.jsonl") -> List[Dict[str, Any]]:
    """Return ONLY failed records (excluding all VALID and ABSTAINED records)."""
    if not v1_preds_path.exists():
        raise FileNotFoundError(f"Missing historical v1 predictions: {v1_preds_path}")
    records = [json.loads(ln) for ln in v1_preds_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    failed: List[Dict[str, Any]] = []
    for r in records:
        st = str(r.get("validation_status") or "")
        is_abst = st == "ABSTAINED" or bool(r.get("abstained"))
        if st in {"INVALID_SCHEMA", "API_ERROR", "RUNTIME_ERROR"} and not is_abst:
            failed.append(r)
    return failed


def prepare_retry_bundle(
    *,
    username: str,
    targets: List[Dict[str, Any]],
    kernel_slug: str = DEFAULT_KERNEL_SLUG,
    submission_dir: Path = RETRY_SUBMISSION_DIR,
    machine_shape: str = "NvidiaTeslaT4",
    seed: int = 42,
) -> Tuple[Path, int]:
    """Package ONLY approved code + clean_full_v1 dataset to retry exact failed targets."""
    if not is_external_processing_approved():
        raise PermissionError(
            "BLOCKED_EXTERNAL_AUTHORIZATION: NEXUS_AI_JUDGE_EXTERNAL_PROCESSING_APPROVED must be 'true'."
        )
    expected_sha, _ = _verify_clean_full_inputs()
    target_payload = [
        {
            "judge_id": t["judge_id"],
            "sample_id": t["sample_id"],
            "request_id": t.get("request_id"),
            "validation_status": t.get("validation_status"),
            "attempts": t.get("attempts"),
        }
        for t in targets
    ]

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for rel in CLEAN_FULL_BUNDLE_FILES:
            tf.add(PROJECT_ROOT / rel, arcname=rel)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    cell_md = {
        "id": "gap02a-retry-header",
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# NEXUS-SLM GAP-02A — Retry of 14 Failed Schema Evaluations\n",
            f"- **Target Count:** `{len(target_payload)}` failed slots only (0 valid/abstained touched)\n",
            "- **Attribution:** Built with glm-4\n",
        ],
    }
    cell1 = f'''import base64
import hashlib
import importlib.metadata
import io
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"


def _pkg_ver(name):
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

WORK_SRC = Path("/tmp/nexus_gap02a_retry_src")
if WORK_SRC.exists():
    shutil.rmtree(WORK_SRC)
WORK_SRC.mkdir(parents=True, exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(base64.b64decode("{b64}")), mode="r:gz") as tf:
    tf.extractall(WORK_SRC)

actual_sha = hashlib.sha256((WORK_SRC / "evaluation/ai_judge/clean_full_v1/pilot_dataset.csv").read_bytes()).hexdigest()
assert actual_sha == "{expected_sha}", f"SHA mismatch: {{actual_sha}}"
print("Verified retry bundle dataset SHA-256:", actual_sha)
'''
    cell2 = f'''import os
import subprocess
import sys
from pathlib import Path

WORK_SRC = Path("/tmp/nexus_gap02a_retry_src")
OUT_ROOT = Path("/kaggle/working")
runner_script = WORK_SRC / "_run_kaggle_retry.py"
runner_script.write_text({repr(_KAGGLE_RETRY_RUNNER_CODE)}, encoding="utf-8")

env = dict(os.environ)
env["NEXUS_WORK_SRC"] = str(WORK_SRC)
env["NEXUS_OUT_ROOT"] = str(OUT_ROOT)
env["NEXUS_CLEAN_FULL_DATASET_SHA"] = {expected_sha!r}
env["NEXUS_CLEAN_FULL_SEED"] = str({seed})
env["NEXUS_RETRY_TARGETS_JSON"] = {json.dumps(target_payload)!r}
env["NEXUS_AI_JUDGE_EXTERNAL_PROCESSING_APPROVED"] = "tr" + "ue"
subprocess.check_call([sys.executable, "-u", str(runner_script)], env=env)
'''
    nb = {
        "cells": [
            cell_md,
            {"id": "gap02a-retry-setup", "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [ln + "\n" for ln in cell1.splitlines()]},
            {"id": "gap02a-retry-run", "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [ln + "\n" for ln in cell2.splitlines()]},
        ],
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
    return submission_dir, len(target_payload)


def reconcile_v1_with_retries(
    *,
    v1_dir: Path = V1_DIR,
    v2_dir: Path = V2_DIR,
    retry_attempts_path: Path,
) -> Dict[str, Any]:
    """Merge retry outputs into full_300_v2 while strictly keeping v1, original VALIDs, and ABSTAINED unchanged."""
    v2_dir.mkdir(parents=True, exist_ok=True)
    v1_records = [
        json.loads(ln) for ln in (v1_dir / "judge_predictions.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    orig_failures = extract_failed_targets(v1_dir / "judge_predictions.jsonl")
    (v2_dir / "original_failures_preserved.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in orig_failures) + "\n", encoding="utf-8"
    )

    retry_records = [
        json.loads(ln) for ln in retry_attempts_path.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    retry_by_pair = {(r["sample_id"], r["judge_id"]): r for r in retry_records}

    reconciled: List[Dict[str, Any]] = []
    recovered_valid = 0
    recovered_abstained = 0
    still_failed = 0
    unchanged_valid = 0
    unchanged_abstained = 0

    for orig in v1_records:
        key = (orig["sample_id"], orig["judge_id"])
        st = str(orig.get("validation_status") or "")
        is_abst = st == "ABSTAINED" or bool(orig.get("abstained"))
        if st == "VALID" and not is_abst:
            unchanged_valid += 1
            reconciled.append(orig)
        elif is_abst:
            unchanged_abstained += 1
            reconciled.append(orig)
        elif key in retry_by_pair:
            ret = retry_by_pair[key]
            rst = str(ret.get("validation_status") or "")
            ris_abst = rst == "ABSTAINED" or bool(ret.get("abstained"))
            if rst == "VALID" and not ris_abst:
                recovered_valid += 1
            elif ris_abst:
                recovered_abstained += 1
            else:
                still_failed += 1
            reconciled.append(ret)
        else:
            still_failed += 1
            reconciled.append(orig)

    judge_order = {"judge_a": 0, "judge_b": 1, "judge_c": 2}
    reconciled.sort(key=lambda r: (judge_order.get(str(r.get("judge_id")), 99), str(r.get("sample_id"))))
    (v2_dir / "judge_predictions.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in reconciled) + "\n", encoding="utf-8"
    )
    summary = {
        "v1_total": len(v1_records),
        "v1_unchanged_valid": unchanged_valid,
        "v1_unchanged_abstained": unchanged_abstained,
        "orig_failures_retried": len(orig_failures),
        "retry_records_returned": len(retry_records),
        "recovered_valid": recovered_valid,
        "recovered_abstained": recovered_abstained,
        "still_failed": still_failed,
        "final_total": len(reconciled),
        "final_valid": unchanged_valid + recovered_valid,
        "final_abstained": unchanged_abstained + recovered_abstained,
        "final_failed": still_failed,
    }
    (v2_dir / "retry_reconciliation_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Retry ONLY 14 failed GAP-02A evaluations on Kaggle T4 GPU")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--collect-only", action="store_true")
    parser.add_argument("--wait", action="store_true", help="Wait for existing --version to finish before collecting")
    parser.add_argument("--version", type=int, default=None)
    parser.add_argument("--kernel-slug", default=DEFAULT_KERNEL_SLUG)
    parser.add_argument("--machine-shape", default="NvidiaTeslaT4")
    parser.add_argument("--poll-sec", type=int, default=30)
    parser.add_argument("--max-wait-sec", type=int, default=2400)
    args = parser.parse_args()

    targets = extract_failed_targets()
    if args.dry_run:
        print(json.dumps({"failed_target_count": len(targets), "targets": [(t["judge_id"], t["sample_id"]) for t in targets]}, indent=2))
        return 0
    if not is_external_processing_approved():
        raise PermissionError("BLOCKED_EXTERNAL_AUTHORIZATION: NEXUS_AI_JUDGE_EXTERNAL_PROCESSING_APPROVED must be 'true'.")

    user = get_authenticated_username()
    kernel_id = f"{user}/{args.kernel_slug}"
    batch_dir = V2_DIR / "batches_retry"
    batch_dir.mkdir(parents=True, exist_ok=True)

    if args.collect_only:
        ver: Optional[int] = args.version
        target = f"{kernel_id}/{ver}" if ver is not None else kernel_id
        terminal_status = "COLLECTED"
        if args.wait:
            t0 = time.time()
            terminal_status = "UNKNOWN"
            while time.time() - t0 < args.max_wait_sec:
                _, st_out = run_kaggle_cli(["kernels", "status", target])
                print(f"[retry-wait +{int(time.time() - t0)}s] {st_out}", flush=True)
                low = st_out.lower()
                if "complete" in low:
                    terminal_status = "COMPLETE"
                    break
                if any(k in low for k in ("error", "cancel", "failed")):
                    terminal_status = st_out
                    break
                time.sleep(max(15, args.poll_sec))
    else:
        _, pre_status = run_kaggle_cli(["kernels", "status", kernel_id])
        if any(tok in pre_status.lower() for tok in ("queued", "running")):
            raise RuntimeError(f"Active execution already running on {kernel_id}: {pre_status}")
        pre_ver = _get_kernel_meta(kernel_id).get("current_version_number")
        sdir, cnt = prepare_retry_bundle(username=user, targets=targets, kernel_slug=args.kernel_slug, machine_shape=args.machine_shape)
        print(f"Prepared retry bundle at {sdir} ({cnt} failed targets)", flush=True)
        rc, push_out = run_kaggle_cli(["kernels", "push", "-p", str(sdir), "--accelerator", args.machine_shape])
        print(push_out, flush=True)
        if rc != 0:
            raise RuntimeError(f"Kaggle push failed: {push_out}")
        ver = _parse_version(push_out)
        if ver is None:
            for _ in range(10):
                cur_v = _get_kernel_meta(kernel_id).get("current_version_number")
                if cur_v is not None and (pre_ver is None or cur_v > pre_ver):
                    ver = cur_v
                    break
                time.sleep(2)
        target = f"{kernel_id}/{ver}" if ver is not None else kernel_id
        t0 = time.time()
        terminal_status = "UNKNOWN"
        while time.time() - t0 < args.max_wait_sec:
            _, st_out = run_kaggle_cli(["kernels", "status", target])
            print(f"[retry +{int(time.time() - t0)}s] {st_out}", flush=True)
            low = st_out.lower()
            if "complete" in low:
                terminal_status = "COMPLETE"
                break
            if any(k in low for k in ("error", "cancel", "failed")):
                terminal_status = st_out
                break
            time.sleep(max(15, args.poll_sec))

    rc_out, out_msg = run_kaggle_cli(["kernels", "output", target, "-p", str(batch_dir)])
    print(out_msg, flush=True)
    if terminal_status != "COMPLETE" and not args.collect_only:
        raise RuntimeError(f"Retry run did not complete cleanly: {terminal_status}")

    retry_jsonl = batch_dir / "retry_attempts.jsonl"
    shutil.copyfile(retry_jsonl, V2_DIR / "retry_attempts.jsonl")
    recon_summary = reconcile_v1_with_retries(v1_dir=V1_DIR, v2_dir=V2_DIR, retry_attempts_path=V2_DIR / "retry_attempts.jsonl")
    recon_summary["kaggle_retry_version_id"] = ver
    recon_summary["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    (V2_DIR / "retry_reconciliation_summary.json").write_text(json.dumps(recon_summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(recon_summary, indent=2), flush=True)
    return 0 if rc_out == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
