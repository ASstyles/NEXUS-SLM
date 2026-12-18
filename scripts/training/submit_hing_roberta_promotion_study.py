#!/usr/bin/env python3
"""Bundle, push, monitor, and retrieve the hing_roberta_cls Kaggle T4 promotion study."""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
DEFAULT_BUNDLE_DIR = PROJECT_ROOT / "scripts" / "training" / "kaggle_study_submission"
DEFAULT_OUT_DIR = PROJECT_ROOT / "experiments" / "artifacts" / "research_v5" / "final_promotion_study"
DEFAULT_KERNEL_SLUG = "nexus-slm-hingroberta-promotion-study"


def _build_tar_b64() -> tuple[str, int, int]:
    patterns = [
        "nexus/*.py",
        "src/**/*.py",
        "configs/**/*.yaml",
        "scripts/training/run_hing_roberta_promotion_study.py",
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
    with tarfile.open(fileobj=buf, mode="w:xz", preset=9) as tf:
        for p in sorted(files):
            tf.add(p, arcname=p.relative_to(PROJECT_ROOT).as_posix())
    raw = buf.getvalue()
    return base64.b64encode(raw).decode("ascii"), len(files), len(raw)


def _generate_cells(b64_payload: str) -> List[str]:
    cell1 = '''import base64, importlib.util, io, os, subprocess, sys, tarfile
from pathlib import Path

WORK_ROOT = Path("/tmp/nexus_repo_study")
WORK_ROOT.mkdir(parents=True, exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(base64.b64decode("__PAYLOAD_B64__")), mode="r:xz") as tf:
    tf.extractall(WORK_ROOT, **({"filter": "data"} if sys.version_info >= (3, 12) else {}))

os.chdir(WORK_ROOT)
sys.path.insert(0, str(WORK_ROOT))

if importlib.util.find_spec("torchao") is not None:
    subprocess.check_call([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])
missing = [p for p in ("peft", "accelerate", "sentencepiece") if importlib.util.find_spec(p) is None]
if missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
import transformers as _tf
if tuple(int(x) for x in _tf.__version__.split(".")[:2])[0] >= 5:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "transformers==4.57.6"])
print("Environment ready cleanly on Kaggle T4.", flush=True)
'''.replace("__PAYLOAD_B64__", b64_payload)

    cell2 = '''import os, shutil, subprocess, sys, tarfile
from pathlib import Path

os.chdir("/tmp/nexus_repo_study")
out_dir = Path("/kaggle/working/final_promotion_study")
cmd = [sys.executable, "scripts/training/run_hing_roberta_promotion_study.py", "--out-dir", str(out_dir), "--allow-hf-download"]
rc = 1
try:
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
finally:
    bundle_tar = Path("/kaggle/working/study_outputs.tar.gz")
    with tarfile.open(bundle_tar, "w:gz") as tf:
        sp = out_dir / "study_results.json"
        if sp.exists():
            tf.add(sp, arcname="study_results.json")
            shutil.copy2(sp, Path("/kaggle/working/study_results.json"))
        for cf in sorted((out_dir / "checkpoints" / "winner_5seed").glob("*.pt")):
            tf.add(cf, arcname=f"checkpoints/winner_5seed/{cf.name}")
        for lf in sorted((out_dir / "logs").glob("*.log")):
            tf.add(lf, arcname=f"logs/{lf.name}")
if rc != 0:
    raise RuntimeError(f"Study runner exited with {rc}")
'''
    return [cell1, cell2]


def main() -> None:
    parser = argparse.ArgumentParser(description="Submit and retrieve Kaggle hing_roberta promotion study")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--retrieve-only", action="store_true", help="Poll and download existing running kernel without re-pushing")
    parser.add_argument("--poll-sec", type=int, default=20)
    parser.add_argument("--max-wait-sec", type=int, default=2400)
    args = parser.parse_args()

    from scripts.training.submit_kaggle_research_v5 import (
        _ensure_kaggle_token_env,
        get_authenticated_username,
        run_kaggle_cli,
    )

    if args.dry_run:
        username = "dry_run_user"
    else:
        _ensure_kaggle_token_env()
        resolved_user = get_authenticated_username()
        if not resolved_user:
            raise RuntimeError("Could not resolve authenticated Kaggle username")
        username = resolved_user
    kernel_id = f"{username}/{DEFAULT_KERNEL_SLUG}"
    b64, n_files, raw_len = _build_tar_b64()
    print(f"Packed {n_files} files ({raw_len / 1024:.1f} KB xz, b64={len(b64) / 1024:.1f} KB) for {kernel_id}")

    DEFAULT_BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
    nb_path = DEFAULT_BUNDLE_DIR / f"{DEFAULT_KERNEL_SLUG}.ipynb"
    nb = {
        "cells": [
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src.splitlines(True)}
            for src in _generate_cells(b64)
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    nb_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    meta = {
        "id": kernel_id,
        "title": "NEXUS-SLM HingRoBERTa Promotion Study",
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
        "machine_shape": "NvidiaTeslaT4",
    }
    (DEFAULT_BUNDLE_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if args.dry_run:
        print(f"[DRY-RUN] Prepared bundle at {DEFAULT_BUNDLE_DIR}")
        return

    ver = None
    if not args.retrieve_only:
        rc, out = run_kaggle_cli(["kernels", "push", "-p", str(DEFAULT_BUNDLE_DIR)])
        print(out, flush=True)
        if rc != 0:
            raise RuntimeError(f"kaggle kernels push failed: {out}")

        m = re.search(rf"{re.escape(kernel_id)}[^\n]*?\bversion\s+(\d+)", out, re.IGNORECASE)
        ver = int(m.group(1)) if m else None
    t0 = time.monotonic()
    while time.monotonic() - t0 < args.max_wait_sec:
        _, st = run_kaggle_cli(["kernels", "status", kernel_id])
        print(f"status ({int(time.monotonic() - t0)}s): {st.strip()}", flush=True)
        low = st.lower()
        if "complete" in low and "running" not in low:
            break
        if "error" in low or "cancel" in low or "failed" in low:
            raise RuntimeError(f"Kernel failed: {st}")
        time.sleep(args.poll_sec)

    DEFAULT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    target = f"{kernel_id}/{ver}" if ver else kernel_id
    with tempfile.TemporaryDirectory() as td:
        rc2, dl_out = run_kaggle_cli(["kernels", "output", target, "-p", td, "-o"])
        print(dl_out, flush=True)
        if rc2 != 0:
            raise RuntimeError(f"kaggle kernels output failed: {dl_out}")
        tar_p = Path(td) / "study_outputs.tar.gz"
        if tar_p.exists():
            with tarfile.open(tar_p, "r:gz") as tf:
                for member in tf.getmembers():
                    if member.isfile():
                        dest = DEFAULT_OUT_DIR / Path(member.name)
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        fobj = tf.extractfile(member)
                        assert fobj is not None
                        dest.write_bytes(fobj.read())
        elif (Path(td) / "study_results.json").exists():
            (DEFAULT_OUT_DIR / "study_results.json").write_bytes((Path(td) / "study_results.json").read_bytes())
    print("Downloaded study outputs cleanly into", DEFAULT_OUT_DIR)


if __name__ == "__main__":
    main()
