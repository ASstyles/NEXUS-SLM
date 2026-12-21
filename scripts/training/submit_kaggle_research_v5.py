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
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.training.submit_kaggle_gpu_job import (  # noqa: E402
    get_authenticated_username,
)
from src.utils.hashing import sha256_raw  # noqa: E402

DEFAULT_KERNEL_SLUG = "nexus-slm-research-v5-remote-gpu"
DEFAULT_BUNDLE_DIR = Path(tempfile.gettempdir()) / "nexus_kaggle_research_v5_bundle"
DEFAULT_OUT_DIR = PROJECT_ROOT / "experiments" / "artifacts" / "research_v5"


def _ensure_kaggle_token_env() -> None:
    if not os.environ.get("KAGGLE_API_TOKEN"):
        token_file = Path.home() / ".kaggle" / "access_token"
        try:
            if token_file.exists():
                tok = token_file.read_text(encoding="utf-8").strip()
                if tok:
                    os.environ["KAGGLE_API_TOKEN"] = tok
        except Exception:
            pass


def resolve_kaggle_cli() -> str:
    """Prefer isolated upgraded Kaggle CLI (`~/.local/bin/kaggle`) over older venv binaries."""
    home_bin = Path.home() / ".local" / "bin"
    for cand_name in ("kaggle.exe", "kaggle"):
        cand = home_bin / cand_name
        if cand.exists():
            return str(cand)
    which_k = shutil.which("kaggle")
    if which_k:
        return which_k
    venv_k = PROJECT_ROOT / ".venv" / "Scripts" / "kaggle.exe"
    if venv_k.exists():
        return str(venv_k)
    return "kaggle"


def run_kaggle_cli(args: List[str]) -> Tuple[int, str]:
    """Execute official Kaggle CLI cleanly without ever calling cancellation or deletion APIs."""
    if any(tok in ("cancel", "delete") for tok in args):
        raise PermissionError(f"Forbidden Kaggle CLI operation under Permanent No-Cancellation Policy: {args}")
    _ensure_kaggle_token_env()
    cmd = [resolve_kaggle_cli()] + args
    res = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=str(PROJECT_ROOT),
    )
    return res.returncode, res.stdout.strip()


def get_kernel_metadata_info(kernel_id: str) -> Dict[str, Any]:
    """Fetch remote Kaggle kernel numeric ID, current version number, and machine shape safely."""
    _ensure_kaggle_token_env()
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest

        api = KaggleApi()
        api.authenticate()
        owner, slug = kernel_id.split("/", 1)
        with api.build_kaggle_client() as client:
            req = ApiGetKernelRequest()
            req.user_name = owner
            req.kernel_slug = slug
            resp = client.kernels.kernels_api_client.get_kernel(req)
            meta = resp.metadata
            return {
                "id": getattr(meta, "id", None),
                "ref": getattr(meta, "ref", kernel_id),
                "current_version_number": getattr(meta, "current_version_number", None),
                "machine_shape": getattr(meta, "machine_shape", None),
                "last_run_time": str(getattr(meta, "last_run_time", "")) or None,
            }
    except Exception:
        return {}


def get_gpu_quota_info() -> Dict[str, Any]:
    """Query Kaggle accelerator quota statistics if supported by installed kagglesdk."""
    _ensure_kaggle_token_env()
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        from kagglesdk.kernels.types.kernels_api_service import ApiGetAcceleratorQuotaStatisticsRequest

        api = KaggleApi()
        api.authenticate()
        with api.build_kaggle_client() as client:
            q = client.kernels.kernels_api_client.get_accelerator_quota_statistics(
                ApiGetAcceleratorQuotaStatisticsRequest()
            )
            gpu = q.gpu_quota
            return {
                "quota_refresh_time": str(getattr(q, "quota_refresh_time", "")) or None,
                "gpu_time_used": getattr(gpu, "time_used", None) if gpu else None,
                "gpu_time_reserved": getattr(gpu, "time_reserved", None) if gpu else None,
                "gpu_total_time_allowed": getattr(gpu, "total_time_allowed", None) if gpu else None,
            }
    except Exception:
        return {}


_RESUME_FILES_BY_STAGE: Dict[str, Tuple[str, ...]] = {
    "tokenizer": (),
    "classical": ("tokenizer_study.json", "classical_baselines.json"),
    "neural": ("tokenizer_study.json", "model_ladder_neural.json"),
    "classical_neural": ("tokenizer_study.json", "classical_baselines.json", "model_ladder_neural.json"),
    "ablations": ("tokenizer_study.json", "model_ladder_neural.json", "ablations_and_curves.json"),
    "multiseed": ("tokenizer_study.json", "model_ladder_neural.json", "multiseed_runs.json"),
    "multiseed_full": ("tokenizer_study.json", "model_ladder_neural.json", "multiseed_runs.json"),
    "all": ("tokenizer_study.json", "classical_baselines.json", "model_ladder_neural.json", "ablations_and_curves.json", "multiseed_runs.json", "research_index.json"),
}


def _compact_resume_json_bytes(rp: Path, fname: str, stage: Optional[str]) -> bytes:
    """Keep upstream resume JSONs compact (<1 MB Kaggle SaveKernel cap) while preserving needed fields."""
    raw = rp.read_bytes()
    if fname == "multiseed_runs.json":
        ms = json.loads(raw.decode("utf-8"))
        for runs in ms.get("models", {}).values():
            if not isinstance(runs, list):
                continue
            for run in runs:
                if not isinstance(run, dict):
                    continue
                for sp in run.get("splits", {}).values():
                    if isinstance(sp, dict):
                        sp.pop("predictions", None)
        return json.dumps(ms, separators=(",", ":")).encode("utf-8")
    if fname != "model_ladder_neural.json" or stage not in ("ablations", "multiseed", "multiseed_full"):
        return raw
    data = json.loads(raw.decode("utf-8"))
    if stage == "ablations":
        slim = {
            mk: {
                k: mv.get(k)
                for k in ("status", "val_combined_score", "best_epoch", "encoder_repo")
                if k in mv
            }
            for mk, mv in data.items()
            if isinstance(mv, dict)
        }
        return json.dumps(slim, separators=(",", ":")).encode("utf-8")

    # multiseed: preserve full entries (incl. predictions) for top dual/single seed-42 candidates; slim others
    best_ds = max(
        (
            (mv.get("val_combined_score", -1.0), mk.replace("dual_stream_gated_", ""))
            for mk, mv in data.items()
            if isinstance(mv, dict) and mk.startswith("dual_stream_gated_") and mv.get("status") == "COMPLETED"
        ),
        default=(-1.0, "xlmr"),
    )[1]
    runner_up = "hing_roberta" if best_ds != "hing_roberta" else "indicbert_v2"
    keep_full = {"char_cnn_script_only", f"{best_ds}_cls", f"{runner_up}_cls", f"dual_stream_gated_{best_ds}", f"dual_stream_concat_{best_ds}"}
    slim_ms: Dict[str, Any] = {}
    for mk, mv in data.items():
        if not isinstance(mv, dict):
            continue
        if stage == "multiseed_full" or mk in keep_full:
            slim_ms[mk] = mv
        else:
            slim_ms[mk] = {
                k: mv.get(k)
                for k in ("status", "val_combined_score", "best_epoch", "encoder_repo")
                if k in mv
            }
    return json.dumps(slim_ms, separators=(",", ":")).encode("utf-8")


def build_code_and_data_tar_b64(
    resume_artifacts_dir: Optional[Path] = None,
    stage: Optional[str] = None,
) -> Tuple[str, int, int]:
    """Pack minimal V5 codebase + datasets (+ stage-relevant resume JSONs) into tar.xz b64."""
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

    allowed_resume = _RESUME_FILES_BY_STAGE.get(stage or "all", _RESUME_FILES_BY_STAGE["all"])
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:xz", preset=9) as tf:
        for p in sorted(files):
            tf.add(p, arcname=p.relative_to(PROJECT_ROOT).as_posix())
        if resume_artifacts_dir and resume_artifacts_dir.exists():
            for fname in allowed_resume:
                rp = resume_artifacts_dir / fname
                if rp.is_file():
                    payload = _compact_resume_json_bytes(rp, fname, stage)
                    ti = tarfile.TarInfo(name=f"resume_research_v5/{fname}")
                    ti.size = len(payload)
                    tf.addfile(ti, io.BytesIO(payload))
    raw_bytes = buf.getvalue()
    b64_str = base64.b64encode(raw_bytes).decode("ascii")
    return b64_str, len(files), len(b64_str)


def generate_kaggle_runner_source(
    stage: str,
    max_dual_backbones: int,
    b64_payload: str,
    *,
    resume_remote: bool = False,
    seed_subset: Optional[str] = None,
    model_subset: Optional[str] = None,
    best_backbone: Optional[str] = None,
) -> List[str]:
    """Generate clean self-contained Python cells for Kaggle GPU execution with fresh-subprocess verification."""
    resume_flag_str = "" if resume_remote else '    "--no-resume",\n'
    seed_flag_str = f'    "--seed-subset",\n    "{seed_subset}",\n' if seed_subset else ""
    model_flag_str = f'    "--model-subset",\n    "{model_subset}",\n' if model_subset else ""
    bb_flag_str = f'    "--best-backbone",\n    "{best_backbone}",\n' if best_backbone else ""
    cell1_tmpl = '''import base64
import importlib.util
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

WORK_ROOT = Path("/tmp/nexus_repo")
OUT_DIR = Path("/kaggle/working/research_v5")
WORK_ROOT.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

PAYLOAD_B64 = "__PAYLOAD_B64__"
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(PAYLOAD_B64)), mode="r:xz") as tf:
    tf.extractall(WORK_ROOT, **({"filter": "data"} if sys.version_info >= (3, 12) else {}))

resume_src = WORK_ROOT / "resume_research_v5"
if resume_src.exists():
    for jf in sorted(resume_src.glob("*.json")):
        shutil.copy2(jf, OUT_DIR / jf.name)
    print("Seeded resume artifacts into OUT_DIR:", [p.name for p in sorted(OUT_DIR.glob("*.json"))], flush=True)

os.chdir(WORK_ROOT)
sys.path.insert(0, str(WORK_ROOT))

import torch
print("=" * 72)
print("NEXUS-SLM DATASET V5 REMOTE GPU ENVIRONMENT")
print("Python:", sys.version.split()[0], "| Platform:", platform.platform())
print("Torch:", torch.__version__, "| CUDA runtime:", torch.version.cuda, "| CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    for idx in range(torch.cuda.device_count()):
        cap = torch.cuda.get_device_capability(idx)
        free_b, tot_b = torch.cuda.mem_get_info(idx)
        print(f"GPU[{idx}]: {torch.cuda.get_device_name(idx)} | sm_{cap[0]}{cap[1]} | total={tot_b/(1024**3):.2f}GB | free={free_b/(1024**3):.2f}GB | native_bf16={cap[0] >= 8}")

# Align dependencies cleanly: remove incompatible torchao==0.10.0, ensure peft/accelerate/sentencepiece & transformers==4.57.6
if importlib.util.find_spec("torchao") is not None:
    print("Removing container torchao (not required by V5 LoRA FP16 experiments)...", flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])

missing_pkgs = [pkg for pkg in ("peft", "accelerate", "sentencepiece") if importlib.util.find_spec(pkg) is None]
if missing_pkgs:
    print("Installing missing packages:", missing_pkgs, flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing_pkgs])

import transformers as _tf_cur
_cur_ver = tuple(int(x) for x in _tf_cur.__version__.split(".")[:2])
if _cur_ver[0] >= 5:
    print(f"Pinning transformers==4.57.6 (was {_tf_cur.__version__}) for MuRIL tokenizer & HF compatibility...", flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "transformers==4.57.6"])

# Fresh Python subprocess dependency, AMP/GradScaler, and encoder/tokenizer verification
_verify_code = """
import importlib.util, json, torch, transformers, tokenizers, peft, accelerate, sentencepiece, sklearn, numpy, scipy
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoConfig, AutoModel, AutoTokenizer
from nexus.research_runner import ENCODER_REGISTRY, inspect_gpu_environment, _load_validated_tokenizer

print("Subprocess versions:", {
    "torch": torch.__version__,
    "torchvision_installed": importlib.util.find_spec("torchvision") is not None,
    "transformers": transformers.__version__,
    "tokenizers": tokenizers.__version__,
    "peft": peft.__version__,
    "accelerate": accelerate.__version__,
    "sentencepiece": getattr(sentencepiece, "__version__", "ok"),
    "sklearn": sklearn.__version__,
    "numpy": numpy.__version__,
    "scipy": scipy.__version__,
})
gpu_env = inspect_gpu_environment()
print("GPU inspection:", json.dumps(gpu_env))
assert gpu_env["cuda_available"], "CUDA must be available on Kaggle GPU runner"

dev = torch.device("cuda:0")
cap = torch.cuda.get_device_capability(dev)
use_bf16 = cap[0] >= 8 and torch.cuda.is_bf16_supported()
amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
scaler = torch.amp.GradScaler("cuda", init_scale=2**13, enabled=not use_bf16)
probe = torch.nn.Linear(16, 4).to(dev)
opt = torch.optim.AdamW(probe.parameters(), lr=1e-3)
x = torch.randn(4, 16, device=dev)
with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=True):
    loss = probe(x).square().mean()
scaler.scale(loss).backward()
scaler.unscale_(opt)
scaler.step(opt)
scaler.update()
del probe, opt, x, loss
print(f"AMP + GradScaler probe PASS on cuda:0 using {amp_dtype} (scaler_enabled={scaler.is_enabled()})")

m_probe = torch.nn.Module()
m_probe.q_lin = torch.nn.Linear(4, 4)
_ = get_peft_model(m_probe, LoraConfig(task_type=TaskType.FEATURE_EXTRACTION, r=4, target_modules=["q_lin"]))
del m_probe

for ek, meta in ENCODER_REGISTRY.items():
    tok = _load_validated_tokenizer(AutoTokenizer, meta["repo"], local_files_only=False)
    cfg = AutoConfig.from_pretrained(meta["repo"], trust_remote_code=False)
    print(f"Validated {ek} ({meta['repo']}): vocab={len(tok)} hidden={getattr(cfg, 'hidden_size', None)}")
    assert len(tok) >= 10000, f"Unexpectedly small vocab for {ek}: {len(tok)}"

muril_tok = AutoTokenizer.from_pretrained("google/muril-base-cased", trust_remote_code=False)
assert len(muril_tok) >= 100000, f"MuRIL vocab too small: {len(muril_tok)}"
muril_m = AutoModel.from_pretrained("google/muril-base-cased", trust_remote_code=False)
del muril_m
print("ALL SUBPROCESS DEPENDENCY & MODEL PREFLIGHT CHECKS PASSED")
"""
subprocess.check_call([sys.executable, "-c", _verify_code])
'''
    cell1 = cell1_tmpl.replace("__PAYLOAD_B64__", b64_payload)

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
{seed_flag_str}{model_flag_str}{bb_flag_str}{resume_flag_str}]
print("Executing:", " ".join(cmd), flush=True)
rc = 1
try:
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
finally:
    bundle_tar = Path("/kaggle/working/research_v5_outputs.tar.gz")
    with tarfile.open(bundle_tar, "w:gz") as tf:
        for jf in sorted(out_dir.glob("*.json")):
            tf.add(jf, arcname=jf.name)
            shutil.copy2(jf, Path("/kaggle/working") / jf.name)
        ckpt_dir = out_dir / "checkpoints"
        if ckpt_dir.exists():
            for cf in sorted(ckpt_dir.glob("*.pt")):
                tf.add(cf, arcname=f"checkpoints/{{cf.name}}")
        logs_dir = out_dir / "logs"
        if logs_dir.exists():
            for lf in sorted(logs_dir.glob("*.log")):
                tf.add(lf, arcname=f"logs/{{lf.name}}")
    print("Archived outputs into", bundle_tar, "files:", [p.name for p in sorted(out_dir.glob("*.json"))], flush=True)

if rc != 0:
    raise RuntimeError(f"run_remote_research_v5.py failed with exit code {{rc}}")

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
    resume_artifacts_dir: Optional[Path] = None,
    docker_pinning: Optional[str] = None,
    seed_subset: Optional[str] = None,
    model_subset: Optional[str] = None,
    best_backbone: Optional[str] = None,
) -> Tuple[Path, int, int]:
    """Create isolated Kaggle notebook + kernel-metadata.json bundle."""
    b64_payload, file_count, b64_len = build_code_and_data_tar_b64(
        resume_artifacts_dir=resume_artifacts_dir,
        stage=stage,
    )
    cells_src = generate_kaggle_runner_source(
        stage=stage,
        max_dual_backbones=max_dual_backbones,
        b64_payload=b64_payload,
        resume_remote=bool(resume_artifacts_dir),
        seed_subset=seed_subset,
        model_subset=model_subset,
        best_backbone=best_backbone,
    )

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
    if docker_pinning:
        meta["docker_image_pinning_type"] = docker_pinning
    (bundle_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return bundle_dir, file_count, b64_len


def _write_execution_manifest(out_dir: Path, payload: Dict[str, Any]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    man_path = out_dir / "execution_manifest.json"
    existing = json.loads(man_path.read_text(encoding="utf-8")) if man_path.exists() else {"submissions": []}
    existing["latest"] = payload
    subs = [s for s in existing.get("submissions", []) if s.get("version") != payload.get("version")]
    subs.append(payload)
    existing["submissions"] = subs
    man_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    return man_path


def _parse_pushed_version(push_out: str) -> Optional[int]:
    m = re.search(r"version\s+(\d+)", push_out, re.IGNORECASE)
    if m:
        return int(m.group(1))
    m2 = re.search(r"/versions?/(\d+)", push_out, re.IGNORECASE)
    return int(m2.group(1)) if m2 else None


def monitor_v5_kernel(
    kernel_id: str,
    *,
    expected_version: Optional[int] = None,
    poll_sec: int = 45,
    max_wait_sec: int = 14400,
    out_dir: Path = DEFAULT_OUT_DIR,
    manifest_entry: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Poll strictly the exact submitted Kaggle version; never confuse prior version states or cancel."""
    target = f"{kernel_id}/{expected_version}" if expected_version is not None else kernel_id
    for _ in range(12):
        time.sleep(5)
        _, status_out = run_kaggle_cli(["kernels", "status", target])
        low_init = status_out.lower()
        if any(k in low_init for k in ("queued", "running", "complete")):
            print(f"[Kaggle v{expected_version}] Active/Ready: {status_out}", flush=True)
            break

    start = time.time()
    last_status_out = ""
    while time.time() - start < max_wait_sec:
        _, status_out = run_kaggle_cli(["kernels", "status", target])
        last_status_out = status_out
        elapsed_m = round((time.time() - start) / 60.0, 1)
        print(f"[{elapsed_m}m] Status ({target}): {status_out}", flush=True)
        low = status_out.lower()

        if expected_version is not None:
            meta_now = get_kernel_metadata_info(kernel_id)
            cur_v = meta_now.get("current_version_number")
            if cur_v is not None and cur_v < expected_version:
                time.sleep(poll_sec)
                continue

        state: Optional[str] = None
        if "complete" in low:
            state = "COMPLETE"
        elif "error" in low or "failed" in low:
            state = "ERROR"
        elif "cancel" in low:
            state = "CANCELLED"

        if state is not None:
            result = {
                "terminal_state": state,
                "kernel_target": target,
                "version": expected_version,
                "status_text": status_out,
                "elapsed_minutes": elapsed_m,
                "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            if manifest_entry is not None:
                manifest_entry.update(result)
                _write_execution_manifest(out_dir, manifest_entry)
            return result
        time.sleep(poll_sec)

    timeout_res = {
        "terminal_state": "STILL_ACTIVE_POLL_TIMEOUT",
        "kernel_target": target,
        "version": expected_version,
        "status_text": last_status_out,
        "elapsed_minutes": round((time.time() - start) / 60.0, 1),
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    if manifest_entry is not None:
        manifest_entry.update(timeout_res)
        _write_execution_manifest(out_dir, manifest_entry)
    return timeout_res


def _merge_multiseed_payload(existing: Dict[str, Any], incoming: Dict[str, Any]) -> Dict[str, Any]:
    """Merge multi-seed batch outputs by (model_key, seed) while preserving full split predictions arrays."""
    canonical_order = [42, 1337, 2026, 7, 99]
    merged = dict(existing)
    for k, v in incoming.items():
        if k not in ("seeds", "models"):
            merged[k] = v

    all_seeds = set(existing.get("seeds") or []) | set(incoming.get("seeds") or [])
    ordered_seeds = [s for s in canonical_order if s in all_seeds]
    for s in sorted(all_seeds):
        if s not in ordered_seeds:
            ordered_seeds.append(s)
    merged["seeds"] = ordered_seeds

    existing_models = existing.get("models") or {}
    incoming_models = incoming.get("models") or {}
    all_keys = list(existing_models.keys()) + [k for k in incoming_models.keys() if k not in existing_models]
    merged_models: Dict[str, List[Dict[str, Any]]] = {}

    for mkey in all_keys:
        by_seed: Dict[int, Dict[str, Any]] = {}
        for run in existing_models.get(mkey, []) or []:
            if isinstance(run, dict) and "seed" in run:
                by_seed[int(run["seed"])] = run
        for inc_run in incoming_models.get(mkey, []) or []:
            if not isinstance(inc_run, dict) or "seed" not in inc_run:
                continue
            sd = int(inc_run["seed"])
            prev_run = by_seed.get(sd)
            if prev_run is None:
                by_seed[sd] = inc_run
                continue
            if prev_run.get("status") == "COMPLETED" and inc_run.get("status") != "COMPLETED":
                continue
            merged_run = dict(inc_run)
            prev_splits = prev_run.get("splits") or {}
            inc_splits = merged_run.get("splits") or {}
            reconciled_splits = {}
            for sp_name in list(prev_splits.keys()) + [k for k in inc_splits.keys() if k not in prev_splits]:
                p_sp = prev_splits.get(sp_name)
                i_sp = inc_splits.get(sp_name)
                if isinstance(i_sp, dict):
                    new_sp = dict(i_sp)
                    if not new_sp.get("predictions") and isinstance(p_sp, dict) and p_sp.get("predictions"):
                        new_sp["predictions"] = p_sp["predictions"]
                    reconciled_splits[sp_name] = new_sp
                elif p_sp is not None:
                    reconciled_splits[sp_name] = p_sp
            merged_run["splits"] = reconciled_splits
            by_seed[sd] = merged_run

        seed_order = ordered_seeds + [s for s in sorted(by_seed.keys()) if s not in ordered_seeds]
        merged_models[mkey] = [by_seed[s] for s in seed_order if s in by_seed]

    merged["models"] = merged_models
    return merged


def retrieve_v5_outputs(
    kernel_id: str,
    out_dir: Path = DEFAULT_OUT_DIR,
    version: Optional[int] = None,
) -> List[str]:
    """Download version-specific Kaggle outputs cleanly into versioned storage and canonical out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    target = f"{kernel_id}/{version}" if version is not None else kernel_id
    version_dir = (out_dir / "versions" / f"v{version}") if version is not None else None
    if version_dir is not None:
        version_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as td:
        rc, cli_out = run_kaggle_cli(["kernels", "output", target, "-p", td, "-o"])
        print(cli_out, flush=True)
        if rc != 0:
            raise RuntimeError(f"Failed downloading Kaggle outputs for {target}: {cli_out}")

        td_p = Path(td)
        extracted: List[str] = []

        def _store_file(src_bytes: bytes, rel_name: str) -> None:
            clean_rel = Path(rel_name)
            if clean_rel.is_absolute() or ".." in clean_rel.parts:
                raise ValueError(f"Unsafe archive member rejected: {rel_name}")
            if version_dir is not None:
                v_dest = version_dir / clean_rel
                v_dest.parent.mkdir(parents=True, exist_ok=True)
                v_dest.write_bytes(src_bytes)
            c_dest = out_dir / clean_rel
            c_dest.parent.mkdir(parents=True, exist_ok=True)
            if clean_rel.as_posix() == "multiseed_runs.json" and c_dest.exists():
                existing_obj = json.loads(c_dest.read_text(encoding="utf-8"))
                incoming_obj = json.loads(src_bytes.decode("utf-8"))
                merged_obj = _merge_multiseed_payload(existing_obj, incoming_obj)
                tmp_dest = c_dest.with_suffix(".json.tmp")
                tmp_dest.write_text(json.dumps(merged_obj, indent=2) + "\n", encoding="utf-8")
                os.replace(tmp_dest, c_dest)
            elif (
                clean_rel.parent == Path(".")
                and clean_rel.suffix == ".json"
                and clean_rel.name != "multiseed_runs.json"
                and c_dest.exists()
            ):
                # Preserve existing complete canonical summary JSONs when retrieving partial single-seed batches
                pass
            else:
                c_dest.write_bytes(src_bytes)
            extracted.append(clean_rel.as_posix())

        tar_p = td_p / "research_v5_outputs.tar.gz"
        if tar_p.exists():
            with tarfile.open(tar_p, "r:gz") as tf:
                safe_members = [
                    m for m in tf.getmembers()
                    if m.isfile()
                    and not m.name.startswith(("/", "\\"))
                    and ".." not in Path(m.name).parts
                    and (m.name.endswith(".json") or m.name.endswith(".pt") or m.name.endswith(".log"))
                ]
                for m in safe_members:
                    src_f = tf.extractfile(m)
                    if src_f is not None:
                        _store_file(src_f.read(), m.name)
        else:
            for jf in sorted(td_p.rglob("*.json")):
                if jf.name != "kernel-metadata.json":
                    _store_file(jf.read_bytes(), jf.name)

        log_files = list(td_p.glob("*.log"))
        if log_files:
            log_bytes = log_files[0].read_bytes()
            if version_dir is not None:
                (version_dir / "kaggle_execution.log").write_bytes(log_bytes)
            dest_log = out_dir / "kaggle_execution.log"
            dest_log.write_bytes(log_bytes)
            extracted.append(dest_log.name)

        if version_dir is not None:
            checksums = {
                rel: sha256_raw(version_dir / rel)
                for rel in sorted(set(extracted))
                if (version_dir / rel).is_file()
            }
            (version_dir / "artifact_checksums.json").write_text(
                json.dumps(checksums, indent=2), encoding="utf-8"
            )
        return sorted(set(extracted))


def main() -> None:
    ap = argparse.ArgumentParser(description="Submit and retrieve Dataset V5 experiments on Kaggle T4 GPU")
    ap.add_argument(
        "--stage",
        default="all",
        choices=["all", "tokenizer", "classical", "neural", "classical_neural", "ablations", "multiseed", "multiseed_full"],
    )
    ap.add_argument("--max-dual-backbones", type=int, default=4)
    ap.add_argument("--kernel-slug", default=DEFAULT_KERNEL_SLUG)
    ap.add_argument("--machine-shape", default="NvidiaTeslaT4")
    ap.add_argument("--title", default=None)
    ap.add_argument("--version", type=int, default=None, help="Explicit Kaggle kernel version for --status-only / --retrieve-only")
    ap.add_argument("--resume-artifacts-dir", type=Path, default=None, help="Optional dir with validated remote JSONs to resume from")
    ap.add_argument("--timeout-sec", type=int, default=None, help="Optional Kaggle batch timeout seconds (omitted unless > 0)")
    ap.add_argument("--docker-pinning", default=None, choices=["original", "latest"], help="Optional Kaggle docker_image_pinning_type")
    ap.add_argument("--seed-subset", default=None, help="Optional comma-separated subset of [42,1337,2026,7,99] for multiseed batches")
    ap.add_argument("--model-subset", default=None, help="Optional comma-separated model keys for single-model multiseed execution")
    ap.add_argument("--best-backbone", default=None, help="Optional backbone override (e.g. muril)")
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
        target = f"{kernel_id}/{args.version}" if args.version is not None else kernel_id
        rc, status_out = run_kaggle_cli(["kernels", "status", target])
        meta = get_kernel_metadata_info(kernel_id)
        quota = get_gpu_quota_info()
        print(json.dumps({"target": target, "rc": rc, "status": status_out, "kernel_meta": meta, "quota": quota}, indent=2))
        if rc != 0:
            raise RuntimeError(status_out)
        return

    if args.retrieve_only:
        files = retrieve_v5_outputs(kernel_id, version=args.version)
        print("Retrieved files:", files)
        return

    bdir, n_files, b64_len = prepare_research_v5_bundle(
        username=username,
        kernel_slug=args.kernel_slug,
        stage=args.stage,
        max_dual_backbones=args.max_dual_backbones,
        machine_shape=(None if args.machine_shape.lower() in ("none", "auto") else args.machine_shape),
        title=args.title,
        resume_artifacts_dir=args.resume_artifacts_dir,
        docker_pinning=args.docker_pinning,
        seed_subset=args.seed_subset,
        model_subset=args.model_subset,
        best_backbone=args.best_backbone,
    )
    print(f"Prepared Kaggle bundle in {bdir}: {n_files} files archived ({b64_len} base64 bytes)")
    if args.prepare_only:
        return

    # Permanent No-Cancellation & No-Duplicate Guard
    _, cur_status = run_kaggle_cli(["kernels", "status", kernel_id])
    if any(tok in cur_status.lower() for tok in ("queued", "running")):
        raise RuntimeError(f"Active execution already exists on {kernel_id}: {cur_status}. Refusing duplicate push.")

    pre_meta = get_kernel_metadata_info(kernel_id)
    pre_quota = get_gpu_quota_info()
    prev_ver = pre_meta.get("current_version_number")
    push_cmd = ["kernels", "push", "-p", str(bdir)]
    if args.timeout_sec is not None and args.timeout_sec > 0:
        push_cmd.extend(["-t", str(args.timeout_sec)])
    if args.machine_shape and args.machine_shape.lower() not in ("none", "auto"):
        _, help_out = run_kaggle_cli(["kernels", "push", "--help"])
        if "--accelerator" in help_out:
            push_cmd.extend(["--accelerator", args.machine_shape])
        else:
            raise RuntimeError(f"Installed Kaggle CLI ({resolve_kaggle_cli()}) does not support --accelerator flag.")

    rc, push_out = run_kaggle_cli(push_cmd)
    print(push_out, flush=True)
    if rc != 0:
        raise RuntimeError(f"Kaggle push failed: {push_out}")

    submitted_ver = _parse_pushed_version(push_out)
    if submitted_ver is None:
        for _ in range(10):
            post_meta = get_kernel_metadata_info(kernel_id)
            cur_v = post_meta.get("current_version_number")
            if cur_v is not None and (prev_ver is None or cur_v > prev_ver):
                submitted_ver = cur_v
                break
            time.sleep(2)

    manifest_entry: Dict[str, Any] = {
        "kernel_id": kernel_id,
        "kernel_numeric_id": pre_meta.get("id"),
        "previous_version": prev_ver,
        "version": submitted_ver,
        "stage": args.stage,
        "seed_subset": args.seed_subset,
        "accelerator": args.machine_shape,
        "docker_pinning": args.docker_pinning,
        "timeout_sec": args.timeout_sec,
        "pre_gpu_quota": pre_quota,
        "submission_utc": datetime.now(timezone.utc).isoformat(),
        "push_output": push_out,
        "terminal_state": "SUBMITTED",
    }
    _write_execution_manifest(DEFAULT_OUT_DIR, manifest_entry)
    print(f"Captured submission: version={submitted_ver}, manifest written to {DEFAULT_OUT_DIR / 'execution_manifest.json'}", flush=True)

    if args.push_only:
        return

    mon_res = monitor_v5_kernel(
        kernel_id,
        expected_version=submitted_ver,
        poll_sec=45,
        max_wait_sec=args.max_wait_sec,
        out_dir=DEFAULT_OUT_DIR,
        manifest_entry=manifest_entry,
    )
    if mon_res["terminal_state"] == "STILL_ACTIVE_POLL_TIMEOUT":
        print(f"Polling deadline reached; Kaggle execution v{submitted_ver} preserved active: {mon_res}")
        return

    files = retrieve_v5_outputs(kernel_id, version=submitted_ver)
    print("Downloaded Kaggle outputs:", files)
    if mon_res["terminal_state"] != "COMPLETE":
        raise RuntimeError(f"Kaggle kernel {kernel_id}/{submitted_ver} ended with {mon_res['terminal_state']}; inspect {DEFAULT_OUT_DIR / 'kaggle_execution.log'}")


if __name__ == "__main__":
    main()
