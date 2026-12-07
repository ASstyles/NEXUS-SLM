"""Automated remote Kaggle T4 GPU launcher & artifact retriever for Dataset V5 research suite.

Bundles strictly the minimal verified codebase (`nexus/`, `src/`, `configs/`, `data/v5/`,
`data/v4/test.jsonl`, `data/evaluation/high_risk_challenge_set.jsonl`, and
`scripts/training/run_remote_research_v5.py`) into a compact isolated notebook bundle and
submits it to Kaggle's free `NvidiaTeslaT4` GPU environment with internet enabled for
public HuggingFace encoder checkpoints.

Usage:
  1. Dry-run bundle creation locally (no network/GPU):
       python scripts/training/submit_kaggle_research_v5.py --prepare-only
  2. Push, monitor, and retrieve remote V5 results cleanly:
       python scripts/training/submit_kaggle_research_v5.py --stage all
  4. Check remote kernel status cleanly:
       python scripts/training/submit_kaggle_research_v5.py --status-only
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import shutil
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.training.submit_kaggle_gpu_job import (  # noqa: E402
    get_authenticated_username,
    run_kaggle_cli,
)

DEFAULT_KERNEL_SLUG = "nexus-slm-research-v5-remote-gpu"
DEFAULT_BUNDLE_DIR = Path(tempfile.gettempdir()) / "nexus_kaggle_research_v5_bundle"
DEFAULT_OUT_DIR = PROJECT_ROOT / "experiments" / "artifacts" / "research_v5"


def build_code_and_data_tar_b64() -> Tuple[str, int, int]:
    """Pack minimal V5 codebase + datasets into a compressed base64 tar.gz string."""
    patterns = [
        "nexus/*.py",
        "src/**/*.py",
        "configs/**/*.yaml",
        "scripts/training/run_remote_research_v5.py",
        "data/v5/**/*.jsonl",
        "data/v5/dataset_v5_manifest.json",
        "data/v4/test.jsonl",
        "data/evaluation/high_risk_challenge_set.jsonl",
        "pyproject.toml",
    ]
    files = set()
    for pat in patterns:
        for p in PROJECT_ROOT.glob(pat):
            if p.is_file() and "__pycache__" not in p.parts:
                files.add(p)

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for p in sorted(files):
            tf.add(p, arcname=p.relative_to(PROJECT_ROOT).as_posix())
    raw_bytes = buf.getvalue()
    b64_str = base64.b64encode(raw_bytes).decode("ascii")
    return b64_str, len(files), len(b64_str)


def generate_kaggle_runner_source(stage: str, max_dual_backbones: int, b64_payload: str) -> List[str]:
    """Generate clean self-contained Python cells for Kaggle GPU execution."""
    cell1 = f'''import base64
import importlib.util
import io
import json
import os
import platform
import subprocess
import sys
import tarfile
from pathlib import Path

WORK_ROOT = Path("/tmp/nexus_repo")
OUT_DIR = Path("/kaggle/working/research_v5")
WORK_ROOT.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

PAYLOAD_B64 = "{b64_payload}"
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(PAYLOAD_B64)), mode="r:gz") as tf:
    tf.extractall(WORK_ROOT)

os.chdir(WORK_ROOT)
sys.path.insert(0, str(WORK_ROOT))

import torch
import torch.nn as nn
import transformers
print("=" * 72)
print("NEXUS-SLM DATASET V5 REMOTE GPU ENVIRONMENT")
print("Python:", sys.version.split()[0], "| Platform:", platform.platform())
print("Torch:", torch.__version__, "| Transformers:", transformers.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0), "| VRAM GB:", round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2))
    print("BF16 supported:", torch.cuda.is_bf16_supported())

if importlib.util.find_spec("peft") is None:
    print("Installing peft cleanly...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "peft"])

# Pre-flight verify PEFT + torchao compatibility (Kaggle ships torchao 0.10.0 which breaks newer peft)
try:
    from peft import LoraConfig, TaskType, get_peft_model
    _probe = nn.Module()
    _probe.q_lin = nn.Linear(4, 4)
    _peft_probe = get_peft_model(
        _probe,
        LoraConfig(task_type=TaskType.FEATURE_EXTRACTION, r=4, target_modules=["q_lin"]),
    )
    del _peft_probe, _probe
    print("PEFT LoRA compatibility check: PASS")
except Exception as exc:
    if "torchao" in str(exc).lower():
        print("Detected incompatible container torchao; removing torchao and re-verifying PEFT...")
        subprocess.check_call([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])
        subprocess.check_call([
            sys.executable,
            "-c",
            "import torch.nn as nn; from peft import LoraConfig, TaskType, get_peft_model; "
            "m = nn.Module(); m.q_lin = nn.Linear(4, 4); "
            "get_peft_model(m, LoraConfig(task_type=TaskType.FEATURE_EXTRACTION, r=4, target_modules=['q_lin']))",
        ])
        print("PEFT LoRA post-cleanup check: PASS")
    else:
        raise

# Pre-flight verify HF .bin + MuRIL tokenizer compatibility (transformers 5.20.2 breaks MuRIL fast vocab_size=5)
try:
    from transformers import AutoModel, AutoTokenizer
    _muril_tok = AutoTokenizer.from_pretrained("google/muril-base-cased", trust_remote_code=False)
    if len(_muril_tok) < 100000:
        print(f"Detected degenerate MuRIL tokenizer vocab_size={{len(_muril_tok)}} on transformers=={{transformers.__version__}}; installing transformers==4.57.6...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "transformers==4.57.6"])
        import importlib
        import transformers as _tf_mod
        importlib.reload(_tf_mod)
    _m = AutoModel.from_pretrained("google/muril-base-cased", trust_remote_code=False)
    del _m
    print("HF pytorch_model.bin + MuRIL tokenizer compatibility check: PASS (muril vocab:", len(AutoTokenizer.from_pretrained("google/muril-base-cased", trust_remote_code=False)), ")")
except ValueError as exc:
    if "torch" in str(exc).lower() and "2.6" in str(exc):
        print("Installing compatible transformers==4.57.6 for container PyTorch...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "transformers==4.57.6"])
    else:
        raise
'''

    cell2 = f'''import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

os.chdir("/tmp/nexus_repo")
out_dir = Path("/kaggle/working/research_v5")

cmd = [
    sys.executable,
    "scripts/training/run_remote_research_v5.py",
    "--out-dir",
    str(out_dir),
    "--stage",
    "{stage}",
    "--allow-hf-download",
    "--max-dual-backbones",
    "{max_dual_backbones}",
    "--no-resume",
]
print("Executing:", " ".join(cmd), flush=True)
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
assert proc.stdout is not None
for line in proc.stdout:
    print(line, end="", flush=True)
rc = proc.wait()
if rc != 0:
    raise RuntimeError(f"run_remote_research_v5.py failed with exit code {{rc}}")

# Archive JSON artifacts into single /kaggle/working/research_v5_outputs.tar.gz for lossless download
bundle_tar = Path("/kaggle/working/research_v5_outputs.tar.gz")
with tarfile.open(bundle_tar, "w:gz") as tf:
    for jf in sorted(out_dir.glob("*.json")):
        tf.add(jf, arcname=jf.name)
        shutil.copy2(jf, Path("/kaggle/working") / jf.name)

print("COMPLETED KAGGLE V5 RESEARCH PIPELINE; outputs:", [p.name for p in sorted(out_dir.glob("*.json"))])
'''
    return [cell1, cell2]


def prepare_research_v5_bundle(
    username: str,
    kernel_slug: str,
    stage: str,
    max_dual_backbones: int,
    machine_shape: Optional[str] = "NvidiaTeslaT4",
    title: Optional[str] = None,
    bundle_dir: Path = DEFAULT_BUNDLE_DIR,
) -> Tuple[Path, int, int]:
    """Create isolated Kaggle notebook + kernel-metadata.json bundle."""
    b64_payload, file_count, b64_len = build_code_and_data_tar_b64()
    cells_src = generate_kaggle_runner_source(stage=stage, max_dual_backbones=max_dual_backbones, b64_payload=b64_payload)

    nb = {
        "cells": [
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [ln + "\n" for ln in src.splitlines()],
            }
            for src in cells_src
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }

    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    nb_path = bundle_dir / "nexus_research_v5_runner.ipynb"
    nb_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")

    resolved_title = title or kernel_slug.replace("-", " ").title()
    meta = {
        "id": f"{username}/{kernel_slug}",
        "title": resolved_title,
        "code_file": nb_path.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    if machine_shape:
        meta["machine_shape"] = machine_shape
    (bundle_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return bundle_dir, file_count, b64_len


def monitor_v5_kernel(kernel_id: str, poll_sec: int = 45, max_wait_sec: int = 14400) -> bool:
    """Poll Kaggle kernel status until COMPLETE or ERROR."""
    for _ in range(12):
        time.sleep(5)
        _, status_out = run_kaggle_cli(["kernels", "status", kernel_id])
        if any(k in status_out.lower() for k in ("queued", "running")):
            print(f"[Kaggle] Active: {status_out}", flush=True)
            break

    start = time.time()
    while time.time() - start < max_wait_sec:
        _, status_out = run_kaggle_cli(["kernels", "status", kernel_id])
        elapsed_m = round((time.time() - start) / 60.0, 1)
        print(f"[{elapsed_m}m] Status: {status_out}", flush=True)
        low = status_out.lower()
        if "complete" in low:
            return True
        if any(tok in low for tok in ("error", "cancel", "failed")):
            return False
        time.sleep(poll_sec)
    return False


def retrieve_v5_outputs(kernel_id: str, out_dir: Path = DEFAULT_OUT_DIR) -> List[str]:
    """Download Kaggle kernel outputs, extract JSONs cleanly, and preserve existing qwen_hybrid_v5.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        rc, cli_out = run_kaggle_cli(["kernels", "output", kernel_id, "-p", td])
        print(cli_out, flush=True)
        if rc != 0:
            raise RuntimeError(f"Failed downloading Kaggle outputs for {kernel_id}: {cli_out}")

        td_p = Path(td)
        extracted: List[str] = []
        tar_p = td_p / "research_v5_outputs.tar.gz"
        if tar_p.exists():
            with tarfile.open(tar_p, "r:gz") as tf:
                safe_members = [
                    m for m in tf.getmembers()
                    if m.isfile() and "/" not in m.name and "\\" not in m.name and ".." not in m.name and m.name.endswith(".json")
                ]
                for m in safe_members:
                    src_f = tf.extractfile(m)
                    if src_f is not None:
                        (out_dir / Path(m.name).name).write_bytes(src_f.read())
                        extracted.append(Path(m.name).name)
        else:
            for jf in sorted(td_p.glob("*.json")):
                if jf.name != "kernel-metadata.json":
                    shutil.copy2(jf, out_dir / jf.name)
                    extracted.append(jf.name)

        log_files = list(td_p.glob("*.log"))
        if log_files:
            dest_log = out_dir / "kaggle_execution.log"
            shutil.copy2(log_files[0], dest_log)
            extracted.append(dest_log.name)
        return sorted(set(extracted))


def main() -> None:
    ap = argparse.ArgumentParser(description="Submit and retrieve Dataset V5 experiments on Kaggle T4 GPU")
    ap.add_argument("--stage", default="all", choices=["all", "tokenizer", "classical", "neural", "ablations", "multiseed"])
    ap.add_argument("--max-dual-backbones", type=int, default=4)
    ap.add_argument("--kernel-slug", default=DEFAULT_KERNEL_SLUG)
    ap.add_argument("--machine-shape", default="NvidiaTeslaT4")
    ap.add_argument("--title", default=None)
    ap.add_argument("--max-wait-sec", type=int, default=14400)
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--status-only", action="store_true")
    ap.add_argument("--retrieve-only", action="store_true")
    ap.add_argument("--push-only", action="store_true")
    args = ap.parse_args()

    username = get_authenticated_username() or "dry_run_user"
    if not args.prepare_only and username == "dry_run_user":
        raise RuntimeError("Kaggle credentials not configured; cannot submit remote kernel.")
    kernel_id = f"{username}/{args.kernel_slug}"

    if args.status_only:
        rc, status_out = run_kaggle_cli(["kernels", "status", kernel_id])
        print(f"Kernel '{kernel_id}' status (rc={rc}): {status_out}")
        if rc != 0:
            raise RuntimeError(status_out)
        return

    if args.retrieve_only:
        files = retrieve_v5_outputs(kernel_id)
        print("Retrieved files:", files)
        return

    bdir, n_files, b64_len = prepare_research_v5_bundle(
        username=username,
        kernel_slug=args.kernel_slug,
        stage=args.stage,
        max_dual_backbones=args.max_dual_backbones,
        machine_shape=(None if args.machine_shape.lower() in ("none", "auto") else args.machine_shape),
        title=args.title,
    )
    print(f"Prepared Kaggle bundle in {bdir}: {n_files} files archived ({b64_len} base64 bytes)")
    if args.prepare_only:
        return

    rc, push_out = run_kaggle_cli(["kernels", "push", "-p", str(bdir)])
    print(push_out, flush=True)
    if rc != 0:
        raise RuntimeError(f"Kaggle push failed: {push_out}")

    if args.push_only:
        return

    ok = monitor_v5_kernel(kernel_id, poll_sec=45, max_wait_sec=args.max_wait_sec)
    files = retrieve_v5_outputs(kernel_id)
    print("Downloaded Kaggle outputs:", files)
    if not ok:
        raise RuntimeError(f"Kaggle kernel {kernel_id} failed; inspect {DEFAULT_OUT_DIR / 'kaggle_execution.log'}")


if __name__ == "__main__":
    main()
