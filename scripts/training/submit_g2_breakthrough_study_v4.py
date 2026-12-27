#!/usr/bin/env python3
"""Bundle, submit, monitor, and retrieve the V4 Cross-Backbone + NLLB-200 MT Kaggle T4 study."""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BUNDLE_DIR = PROJECT_ROOT / "scripts" / "training" / "kaggle_study_v4_submission"
DEFAULT_OUT_DIR = PROJECT_ROOT / "experiments" / "artifacts" / "research_v5" / "final_promotion_study_v4"
DEFAULT_KERNEL_SLUG = "nexus-slm-g2-breakthrough-study-v4"
KAGGLE_EXE = PROJECT_ROOT / ".venv" / "Scripts" / "kaggle.exe"


def _load_kaggle_env() -> dict[str, str]:
    env = dict(os.environ)
    tok_path = Path.home() / ".kaggle" / "access_token"
    if not env.get("KAGGLE_API_TOKEN") and tok_path.exists():
        env["KAGGLE_API_TOKEN"] = tok_path.read_text(encoding="utf-8").strip()
    return env


def _run_kaggle(args: List[str], env: dict[str, str]) -> tuple[int, str]:
    exe = str(KAGGLE_EXE) if KAGGLE_EXE.exists() else "kaggle"
    r = subprocess.run([exe, *args], env=env, capture_output=True, text=True, timeout=180)
    return r.returncode, (r.stdout + "\n" + r.stderr).strip()


def _build_tar_b64() -> tuple[str, int, int]:
    patterns = [
        "nexus/*.py",
        "src/**/*.py",
        "configs/**/*.yaml",
        "scripts/training/run_g2_breakthrough_study_v4.py",
        "experiments/artifacts/research_v5/final_promotion_study_v4/mt_train_only_hi.jsonl",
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

WORK_ROOT = Path("/tmp/nexus_repo_study_v4")
WORK_ROOT.mkdir(parents=True, exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(base64.b64decode("__PAYLOAD_B64__")), mode="r:xz") as tf:
    tf.extractall(WORK_ROOT, **({"filter": "data"} if sys.version_info >= (3, 12) else {}))

os.chdir(WORK_ROOT)
sys.path.insert(0, str(WORK_ROOT))

if importlib.util.find_spec("torchao") is not None:
    subprocess.check_call([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])
missing = [p for p in ("peft", "accelerate", "sentencepiece", "protobuf") if importlib.util.find_spec(p) is None]
if missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
import transformers as _tf
if tuple(int(x) for x in _tf.__version__.split(".")[:2])[0] >= 5:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "transformers==4.57.6"])
print("V4 Study Environment ready on Kaggle GPU.", flush=True)
'''.replace("__PAYLOAD_B64__", b64_payload)

    cell2 = '''import os, shutil, subprocess, sys, tarfile
from pathlib import Path

os.chdir("/tmp/nexus_repo_study_v4")
out_dir = Path("/kaggle/working/final_promotion_study_v4")
cmd = [sys.executable, "scripts/training/run_g2_breakthrough_study_v4.py", "--out-dir", str(out_dir), "--allow-hf-download"]
rc = 1
try:
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
finally:
    bundle_tar = Path("/kaggle/working/study_outputs_v4.tar.gz")
    with tarfile.open(bundle_tar, "w:gz") as tf:
        for rel in ("study_results_v4.json", "mt_train_only_hi.jsonl"):
            sp = out_dir / rel
            if sp.exists():
                tf.add(sp, arcname=rel)
                shutil.copy2(sp, Path("/kaggle/working") / rel)
        for sub in ("logits", "checkpoints"):
            sd = out_dir / sub
            if sd.exists():
                for f in sorted(sd.rglob("*")):
                    if f.is_file():
                        tf.add(f, arcname=f"{sub}/{f.relative_to(sd).as_posix()}")
if rc != 0:
    raise RuntimeError(f"V4 Study runner exited with {rc}")
'''
    return [cell1, cell2]


def main() -> None:
    parser = argparse.ArgumentParser(description="Submit and retrieve Kaggle V4 G2 breakthrough study")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--push-only", action="store_true")
    parser.add_argument("--retrieve-only", action="store_true")
    parser.add_argument("--poll-sec", type=int, default=45)
    parser.add_argument("--max-wait-sec", type=int, default=14400)
    args = parser.parse_args()

    username = "aviralsangal12"
    env: dict[str, str] = {}
    if not args.dry_run:
        env = _load_kaggle_env()
        rc_c, out_c = _run_kaggle(["config", "view"], env)
        m_u = re.search(r"username:\s*(\S+)", out_c)
        if m_u:
            username = m_u.group(1)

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
        "title": "NEXUS-SLM G2 Breakthrough Study V4",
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
        print(f"[DRY-RUN] Prepared V4 bundle at {DEFAULT_BUNDLE_DIR}")
        return

    if not args.retrieve_only:
        rc, out = _run_kaggle(["kernels", "push", "-p", str(DEFAULT_BUNDLE_DIR)], env)
        print(out, flush=True)
        if rc != 0:
            raise RuntimeError(f"kaggle kernels push failed: {out}")
        if args.push_only:
            return

    t0 = time.monotonic()
    while time.monotonic() - t0 < args.max_wait_sec:
        _, st = _run_kaggle(["kernels", "status", kernel_id], env)
        print(f"status ({int(time.monotonic() - t0)}s): {st.strip()}", flush=True)
        low = st.lower()
        if "complete" in low and "running" not in low:
            break
        if "error" in low or "cancel" in low or "failed" in low:
            raise RuntimeError(f"Kernel failed: {st}")
        time.sleep(args.poll_sec)

    DEFAULT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        rc2, dl_out = _run_kaggle(["kernels", "output", kernel_id, "-p", td, "-o"], env)
        print(dl_out, flush=True)
        if rc2 != 0:
            raise RuntimeError(f"kaggle kernels output failed: {dl_out}")
        tar_p = Path(td) / "study_outputs_v4.tar.gz"
        if tar_p.exists():
            with tarfile.open(tar_p, "r:gz") as tf:
                for member in tf.getmembers():
                    if member.isfile():
                        dest = DEFAULT_OUT_DIR / Path(member.name)
                        if not dest.resolve().is_relative_to(DEFAULT_OUT_DIR.resolve()):
                            continue
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        fobj = tf.extractfile(member)
                        assert fobj is not None
                        dest.write_bytes(fobj.read())
        else:
            for fn in ("study_results_v4.json", "mt_train_only_hi.jsonl"):
                src_p = Path(td) / fn
                if src_p.exists():
                    (DEFAULT_OUT_DIR / fn).write_bytes(src_p.read_bytes())
    print("Downloaded V4 study outputs cleanly into", DEFAULT_OUT_DIR)


if __name__ == "__main__":
    main()
