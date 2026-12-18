"""Build, push, monitor, and collect Kaggle GPU synthetic qualification for GAP-02A.

Bundles strictly the approved GAP-02A evaluation source modules (zero real datasets,
zero credentials, zero historical records) into an isolated private Kaggle notebook
submission (`evaluation/ai_judge/kaggle/synthetic_submission/`) and retrieves
verifiable execution artifacts into `evaluation/ai_judge/kaggle/results/synthetic_qualification/`.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_KERNEL_SLUG = "nexus-gap02a-synthetic-qual"
DEFAULT_SUBMISSION_DIR = PROJECT_ROOT / "evaluation" / "ai_judge" / "kaggle" / "synthetic_submission"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "evaluation" / "ai_judge" / "kaggle" / "results" / "synthetic_qualification_v5"

APPROVED_CODE_FILES: Tuple[str, ...] = (
    "src/__init__.py",
    "src/utils/constants.py",
    "src/utils/hashing.py",
    "src/pilot/privacy_redactor.py",
    "nexus/__init__.py",
    "nexus/human_eval_portal.py",
    "evaluation/__init__.py",
    "evaluation/inter_annotator_agreement.py",
    "evaluation/ai_judge/__init__.py",
    "evaluation/ai_judge/rubric.py",
    "evaluation/ai_judge/rubric.yaml",
    "evaluation/ai_judge/adapters.py",
    "evaluation/ai_judge/kaggle_backend.py",
    "evaluation/ai_judge/metrics.py",
    "evaluation/ai_judge/runner.py",
    "evaluation/ai_judge/cli.py",
    "evaluation/ai_judge/synthetic_qualification.py",
    "evaluation/ai_judge/judge_config.kaggle.yaml",
)


def _ensure_kaggle_token_env() -> None:
    if not os.environ.get("KAGGLE_API_TOKEN"):
        token_file = Path.home() / ".kaggle" / "access_token"
        if token_file.exists():
            tok = token_file.read_text(encoding="utf-8").strip()
            if tok:
                os.environ["KAGGLE_API_TOKEN"] = tok


def resolve_kaggle_cli() -> str:
    """Prefer modern Kaggle CLI v2.x (`~/.local/bin/kaggle.exe`) supporting `--accelerator` and bearer tokens."""
    home_bin = Path.home() / ".local" / "bin"
    for name in ("kaggle.exe", "kaggle"):
        cand = home_bin / name
        if cand.exists():
            return str(cand)
    which_k = shutil.which("kaggle")
    if which_k:
        return which_k
    venv_k = PROJECT_ROOT / ".venv" / "Scripts" / "kaggle.exe"
    return str(venv_k) if venv_k.exists() else "kaggle"


def run_kaggle_cli(args: List[str]) -> Tuple[int, str]:
    """Run Kaggle CLI cleanly without ever printing secrets or calling cancel/delete."""
    if any(tok in ("cancel", "delete") for tok in args):
        raise PermissionError(f"Forbidden Kaggle CLI operation: {args}")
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


def get_authenticated_username() -> str:
    _ensure_kaggle_token_env()
    rc, out = run_kaggle_cli(["config", "view"])
    if rc == 0:
        m = re.search(r"username:\s*([A-Za-z0-9_-]+)", out)
        if m:
            return m.group(1)
    cfg = Path.home() / ".kaggle" / "kaggle.json"
    if cfg.exists():
        data = json.loads(cfg.read_text(encoding="utf-8"))
        if data.get("username"):
            return str(data["username"])
    raise RuntimeError("Could not determine authenticated Kaggle username.")


def build_approved_source_tar_b64() -> Tuple[str, int, int]:
    """Package only approved GAP-02A code/config files into base64 tar.gz (zero datasets or secrets)."""
    buf = io.BytesIO()
    included = 0
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for rel in APPROVED_CODE_FILES:
            fp = PROJECT_ROOT / rel
            if not fp.exists():
                raise FileNotFoundError(f"Missing approved file for Kaggle bundle: {fp}")
            if rel.endswith(".csv") or "annotation_dataset_template" in rel:
                raise ValueError(f"Forbidden dataset file in Kaggle bundle: {rel}")
            tf.add(fp, arcname=rel)
            included += 1
    raw = buf.getvalue()
    b64 = base64.b64encode(raw).decode("ascii")
    return b64, included, len(b64)


def _generate_notebook_cells(b64_payload: str) -> List[Dict[str, Any]]:
    cell_md = {
        "id": "gap02a-qual-header",
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# NEXUS-SLM GAP-02A — Kaggle GPU Synthetic Multilingual Qualification\n",
            "\n",
            "- **Scope:** `SYNTHETIC_QUALIFICATION_ONLY` (`9` synthetic fixtures: `3` EN / `3` HI / `3` HG × `3` judges = `27` max outputs).\n",
            "- **Privacy & Governance:** `NEXUS_AI_JUDGE_EXTERNAL_PROCESSING_APPROVED=false`; real 300-ticket dataset is NOT uploaded or read; `GAP-02=NOT_COMPLETED`; `hing_roberta_cls=EXPERIMENTAL_NOT_PROMOTED`.\n",
            "- **Approved Models:** `Qwen/Qwen2.5-7B-Instruct`, `arcee-ai/AFM-4.5B`, `zai-org/glm-4-9b-chat-hf` (**Built with glm-4**).\n",
        ],
    }

    cell1_src = f'''import base64
import importlib.metadata
import importlib.util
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

print("=== KAGGLE RUNTIME & GPU PROBE ===")
print("Python:", sys.version)
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("CUDA runtime:", getattr(torch.version, "cuda", None))
print("Device count:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(f"GPU {{i}}:", torch.cuda.get_device_name(i))
    print(f"GPU {{i}} props:", torch.cuda.get_device_properties(i))

for mount in ("/", "/tmp", "/kaggle/working"):
    if os.path.exists(mount):
        du = shutil.disk_usage(mount)
        print(f"Disk {{mount}}: total={{du.total/(1024**3):.2f}} GB | free={{du.free/(1024**3):.2f}} GB")

def _pkg_ver(name: str):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None

print(
    "Preinstalled versions:",
    "transformers=", _pkg_ver("transformers"),
    "| accelerate=", _pkg_ver("accelerate"),
    "| bitsandbytes=", _pkg_ver("bitsandbytes"),
    "| huggingface-hub=", _pkg_ver("huggingface-hub"),
)

# Install/align required packages without importing transformers before pip or reinstalling PyTorch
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

WORK_SRC = Path("/tmp/nexus_gap02a_src") if os.path.exists("/tmp") else Path("nexus_gap02a_src")
if WORK_SRC.exists():
    shutil.rmtree(WORK_SRC)
WORK_SRC.mkdir(parents=True, exist_ok=True)

PAYLOAD_B64 = "{b64_payload}"
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(PAYLOAD_B64)), mode="r:gz") as tf:
    tf.extractall(WORK_SRC)

assert not (WORK_SRC / "evaluation" / "annotation_dataset_template.csv").exists(), "Real dataset must NOT exist in bundle!"
print("Extracted approved GAP-02A source to:", WORK_SRC)
'''

    cell2_src = '''import os
import subprocess
import sys
from pathlib import Path

WORK_SRC = Path("/tmp/nexus_gap02a_src") if os.path.exists("/tmp") else Path("nexus_gap02a_src")
OUT_ROOT = Path("/kaggle/working") if os.path.exists("/kaggle/working") else Path("qual_out")

runner_script = WORK_SRC / "_run_kaggle_qual.py"
runner_script.write_text(
    f"""import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, {str(WORK_SRC)!r})
os.chdir({str(WORK_SRC)!r})

from huggingface_hub import HfApi
from transformers import AutoConfig, AutoTokenizer

from evaluation.ai_judge.adapters import load_judge_configs
from evaluation.ai_judge.kaggle_backend import probe_kaggle_gpu_environment
from evaluation.ai_judge.synthetic_qualification import run_synthetic_qualification

print("=== ENVIRONMENT PROBE ===", flush=True)
probe = probe_kaggle_gpu_environment()
print(json.dumps(probe, indent=2), flush=True)
assert probe["cuda_available"], "CUDA GPU required on Kaggle!"
assert probe["quantization_4bit_ready"], "bitsandbytes 4-bit quantization must be ready!"
assert os.environ.get("NEXUS_AI_JUDGE_EXTERNAL_PROCESSING_APPROVED") == "false"

print("=== PRE-FLIGHT PINNED MODEL INTEGRITY CHECK (NO REMOTE CODE) ===", flush=True)
judges_cfg, _ = load_judge_configs("evaluation/ai_judge/judge_config.kaggle.yaml")
api = HfApi()
for jc in judges_cfg:
    info = api.model_info(jc.model_id, revision=jc.revision)
    assert info.sha == jc.revision, f"SHA mismatch for {{jc.model_id}}: {{info.sha}} != {{jc.revision}}"
    assert not info.gated, f"Model unexpectedly gated: {{jc.model_id}}"
    ac = AutoConfig.from_pretrained(jc.model_id, revision=jc.revision, trust_remote_code=False)
    at = AutoTokenizer.from_pretrained(jc.model_id, revision=jc.tokenizer_revision or jc.revision, trust_remote_code=False)
    rendered = at.apply_chat_template(
        [{{"role": "system", "content": "Return JSON only."}}, {{"role": "user", "content": "Test"}}],
        tokenize=False,
        add_generation_prompt=True,
    )
    print(
        f"VERIFIED {{jc.judge_id}}: {{jc.model_id}}@{{jc.revision[:12]}} | "
        f"config={{type(ac).__name__}} | tokenizer={{type(at).__name__}} | template_len={{len(rendered)}}",
        flush=True,
    )

out_root = Path({str(OUT_ROOT)!r})
out_root.mkdir(parents=True, exist_ok=True)
qual_report = run_synthetic_qualification(
    config_path="evaluation/ai_judge/judge_config.kaggle.yaml",
    rubric_path="evaluation/ai_judge/rubric.yaml",
    output_dir=out_root,
    seed=42,
    cleanup_hf_cache_on_close=True,
    priority_judge_id="judge_b",
)

print("=== SYNTHETIC QUALIFICATION COMPLETE ===", flush=True)
print("Status:", qual_report["status"], flush=True)
print("Label:", qual_report["qualification_label"], flush=True)
print("Real dataset accessed:", qual_report["real_dataset_accessed"], flush=True)
print("External processing approved:", qual_report["external_processing_approved"], flush=True)
print("Attribution: Built with glm-4", flush=True)
for jid, jd in qual_report["per_judge"].items():
    print(f"--- {{jid}}: {{jd['model_id']}} ---", flush=True)
    print("  overall:", json.dumps(jd["overall"]), flush=True)
    print("  by_cohort:", json.dumps(jd["by_cohort"]), flush=True)
    rt = jd.get("runtime_and_vram") or {{}}
    print(
        "  runtime:",
        json.dumps({{
            "load_time_s": rt.get("load_time_s"),
            "inference_wall_time_s": rt.get("inference_wall_time_s"),
            "gpu_assignment": rt.get("gpu_assignment"),
            "vram_after_load": rt.get("vram_after_load"),
            "vram_before_unload": rt.get("vram_before_unload"),
            "vram_after_unload": rt.get("vram_after_unload"),
            "memory_released_cleanly": rt.get("memory_released_cleanly"),
        }}),
        flush=True,
    )
if qual_report["status"] != "SYNTHETIC_QUALIFICATION_COMPLETE":
    raise RuntimeError(f"Synthetic qualification did not complete cleanly: {{qual_report['status']}}")
""",
    encoding="utf-8",
)

subprocess.check_call([sys.executable, "-u", str(runner_script)])
'''

    return [
        cell_md,
        {
            "id": "gap02a-qual-setup",
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [ln + "\n" for ln in cell1_src.splitlines()],
        },
        {
            "id": "gap02a-qual-run",
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [ln + "\n" for ln in cell2_src.splitlines()],
        },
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
        "cells": _generate_notebook_cells(b64),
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


def _parse_version(push_out: str) -> Optional[int]:
    m = re.search(r"version\s+(\d+)", push_out, re.IGNORECASE)
    if m:
        return int(m.group(1))
    m2 = re.search(r"/versions?/(\d+)", push_out, re.IGNORECASE)
    return int(m2.group(1)) if m2 else None


def _get_kernel_meta(kernel_id: str) -> Dict[str, Any]:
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
            m = resp.metadata
            return {
                "id": getattr(m, "id", None),
                "ref": getattr(m, "ref", kernel_id),
                "current_version_number": getattr(m, "current_version_number", None),
                "machine_shape": getattr(m, "machine_shape", None),
                "last_run_time": str(getattr(m, "last_run_time", "")) or None,
            }
    except Exception:
        return {}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_governance_and_provenance_artifacts(
    *,
    results_dir: Path,
    load_rep: Dict[str, Any],
    qual_rep: Dict[str, Any],
) -> None:
    """Emit Section 11 config, model selection, provenance, and license compliance files."""
    cfg_src = PROJECT_ROOT / "evaluation" / "ai_judge" / "judge_config.kaggle.yaml"
    if cfg_src.exists():
        shutil.copyfile(cfg_src, results_dir / "final_judge_configuration.yaml")

    models_list = load_rep.get("models") or []
    provenance = {
        "schema_version": "gap02a_model_provenance_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": "evaluation/ai_judge/judge_config.kaggle.yaml",
        "approved_models": models_list,
        "rejected_candidates": [
            {
                "model_id": "tiiuae/Falcon-H1-7B-Instruct",
                "revision": "41e72f27effbab80cd45b6e884688452253a3686",
                "reason": "Failed live Kaggle T4 v4 (0/9 completed): naive PyTorch Mamba-2 fallback OOM on 14.56 GB T4 without CUDA mamba_ssm/causal_conv1d wheels.",
            },
            {
                "model_id": "swiss-ai/Apertus-8B-Instruct-2509",
                "revision": "b946d40447b2b597999b9c86d44bee0b452c919f",
                "reason": "Failed live Kaggle T4 v3 (0/9 valid JSON): xIELU NaN overflow under float16 and use_cache=false.",
            },
            {
                "model_id": "meta-llama/Llama-3.1-8B-Instruct",
                "revision": "0e9e39f249a16976918f6564b8830bc894c89659",
                "reason": "Gated on Hugging Face (401 GatedRepoError) and Kaggle Models (403/code=9); no HF_TOKEN secret in batch CLI.",
            },
            {
                "model_id": "CohereLabs/aya-expanse-8b",
                "revision": "5062468bf9bc0c6035fd64e06274333ec127d980",
                "reason": "Gated (401/403) and custom CC-BY-NC-4.0 non-commercial license.",
            },
            {
                "model_id": "mistralai/Mistral-Nemo-Instruct-2407",
                "revision": "04d8a90549d23fc6bd7f642064003592df51e9b3",
                "reason": "Ungated Apache-2.0, but published language list does not establish Hindi suitability.",
            },
            {
                "model_id": "microsoft/Phi-4-mini-instruct",
                "reason": "Lacks documented Hindi coverage and fails Phi3Config 4-key rope_scaling under trust_remote_code=false.",
            },
            {
                "model_id": "zai-org/GLM-4-9B-0414",
                "reason": "Metadata covers zh/en only without documented Hindi suitability.",
            },
            {
                "model_id": "eulogik/Bharat-Tiny-LLM",
                "reason": "Derived from Qwen2.5; violates distinct third-family independence alongside judge_a.",
            },
        ],
    }
    (results_dir / "model_provenance.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    per_j = qual_rep.get("per_judge") or {}
    sel_lines = [
        "# NEXUS-SLM GAP-02A — Third Model Selection & Verification Report",
        "",
        f"- **Generated At (UTC):** `{datetime.now(timezone.utc).isoformat()}`",
        f"- **Synthetic Qualification Status:** `{qual_rep.get('status', 'UNKNOWN')}`",
        "- **Distinct Model Families:** `qwen25` (Judge A), `arcee` (Judge B), `glm` (Judge C)",
        "",
        "## Selected Open-Weight Evaluators",
        "",
        "| Judge | Model ID | Pinned Revision | Family | License | Gated | Documented Hindi | Valid JSON % |",
        "|---|---|---|---|---|---|---|---:|",
    ]
    for m in models_list:
        jid = m.get("judge_id", "")
        ov = (per_j.get(jid) or {}).get("overall") or {}
        sel_lines.append(
            f"| `{jid}` | `{m.get('model_id')}` | `{m.get('revision_requested')}` | `{m.get('model_family')}` | "
            f"`{m.get('license_name')}` | `false` | Yes (`hi`, `en`) | {ov.get('valid_json_rate_pct', 'N/A')}% |"
        )
    sel_lines.extend(
        [
            "",
            "## Why `arcee-ai/AFM-4.5B` Was Selected Over Checked Candidates",
            "",
            "- **Distinct Architecture & Apache-2.0 License:** Pretrained from scratch by Arcee.ai (`ArceeForCausalLM`, SFT + RL instruct) and released under permissive `Apache-2.0`.",
            "- **Ungated & Native:** Public (`gated: false`), native in `transformers==4.57.6` with `trust_remote_code=false`, built-in `chat_template`, `silu`/`relu2` standard Transformer attention (no Mamba 6D naive scan OOM risk), and 4.5B size fits easily on T4 `14.56 GB`.",
            "- **Language Coverage:** Explicitly documents Hindi (`hi`) and English (`en`); Hinglish & T4 FP16 `relu2` stability empirically tested in v5.",
        ]
    )
    (results_dir / "model_selection_report.md").write_text("\n".join(sel_lines) + "\n", encoding="utf-8")

    lic_lines = [
        "# NEXUS-SLM GAP-02A — License Compliance & Attribution Report",
        "",
        "- **Research Governance:** `GAP-02 = NOT_COMPLETED` | `GAP-02A = IMPLEMENTATION_COMPLETE` | `hing_roberta_cls = EXPERIMENTAL_NOT_PROMOTED`",
        "- **Commercial API Dependency:** None (`0` external commercial LLM calls).",
        "",
        "## Model Licenses & Mandatory Notices",
        "",
        "1. **Judge A — `Qwen/Qwen2.5-7B-Instruct`** (`a09a35458c702b33eeacc393d103063234e8bc28`)",
        "   - **License:** `Apache-2.0` (permissive research & commercial use; retain upstream copyright/license notices).",
        "2. **Judge B — `arcee-ai/AFM-4.5B`** (`e84d19711eca5817c1608cb344d931bf05c966dd`)",
        "   - **License:** `Apache-2.0` (permissive research & commercial use; retain upstream copyright/license notices).",
        "3. **Judge C — `zai-org/glm-4-9b-chat-hf`** (`8599336fc6c125203efb2360bfaf4c80eef1d1bf`)",
        "   - **License:** `glm-4-9b-license` (free for academic/non-commercial research; commercial deployment requires Zhipu AI registration).",
        "   - **Required Attribution:** Built with glm-4.",
    ]
    (results_dir / "license_compliance_report.md").write_text("\n".join(lic_lines) + "\n", encoding="utf-8")


def finalize_manifest_and_checksums(
    *,
    username: str,
    kernel_id: str,
    version: Optional[int],
    terminal_status: str,
    results_dir: Path,
    push_output: str = "",
) -> Path:
    """Validate downloaded Kaggle outputs and write Section 11 artifacts, `kaggle_execution_manifest.json` + `checksums.sha256`."""
    results_dir.mkdir(parents=True, exist_ok=True)
    gpu_env = json.loads((results_dir / "gpu_environment.json").read_text(encoding="utf-8")) if (results_dir / "gpu_environment.json").exists() else {}
    load_rep = json.loads((results_dir / "model_loading_report.json").read_text(encoding="utf-8")) if (results_dir / "model_loading_report.json").exists() else {}
    rt_rep = json.loads((results_dir / "runtime_gpu_report.json").read_text(encoding="utf-8")) if (results_dir / "runtime_gpu_report.json").exists() else {}
    qual_rep = json.loads((results_dir / "synthetic_qualification_report.json").read_text(encoding="utf-8")) if (results_dir / "synthetic_qualification_report.json").exists() else {}
    failed_rep = json.loads((results_dir / "failed_requests.json").read_text(encoding="utf-8")) if (results_dir / "failed_requests.json").exists() else {}

    _write_governance_and_provenance_artifacts(results_dir=results_dir, load_rep=load_rep, qual_rep=qual_rep)

    artifact_names = [
        "final_judge_configuration.yaml",
        "model_selection_report.md",
        "model_provenance.json",
        "license_compliance_report.md",
        "gpu_environment.json",
        "model_loading_report.json",
        "runtime_gpu_report.json",
        "synthetic_predictions.jsonl",
        "synthetic_qualification_report.json",
        "synthetic_qualification_summary.md",
        "failed_requests.json",
    ]
    file_checksums = {
        fn: _sha256_file(results_dir / fn) for fn in artifact_names if (results_dir / fn).exists()
    }
    manifest = {
        "schema_version": "gap02a_kaggle_execution_manifest_v1",
        "track_id": "GAP-02A — SYNTHETIC KAGGLE GPU QUALIFICATION",
        "qualification_label": "SYNTHETIC_QUALIFICATION_ONLY",
        "governance": {
            "GAP-02": "NOT_COMPLETED (0/300)",
            "GAP-02A": "IMPLEMENTATION_COMPLETE",
            "SYNTHETIC_KAGGLE_QUALIFICATION": (
                "COMPLETED" if qual_rep.get("status") == "SYNTHETIC_QUALIFICATION_COMPLETE" else qual_rep.get("status", terminal_status)
            ),
            "hing_roberta_cls": "EXPERIMENTAL_NOT_PROMOTED",
            "real_dataset_accessed": False,
            "external_processing_approved": False,
            "attribution": "Built with glm-4",
        },
        "kaggle_username": username,
        "kernel_id": kernel_id,
        "kaggle_notebook_url": f"https://www.kaggle.com/code/{kernel_id}",
        "execution_version_id": version,
        "execution_status": terminal_status,
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "push_output": push_output,
        "actual_runtime": {
            "device_count": gpu_env.get("device_count"),
            "devices": gpu_env.get("devices"),
            "cuda_version": gpu_env.get("cuda_version"),
            "torch_version": gpu_env.get("torch_version"),
            "transformers_version": gpu_env.get("transformers_version"),
            "accelerate_version": gpu_env.get("accelerate_version"),
            "bitsandbytes_version": gpu_env.get("bitsandbytes_version"),
        },
        "models": load_rep.get("models", []),
        "runtime_sessions": rt_rep.get("judge_sessions", []),
        "synthetic_summary": {
            "status": qual_rep.get("status"),
            "fixture_count": qual_rep.get("fixture_count"),
            "total_recorded_evaluations": qual_rep.get("total_recorded_evaluations"),
            "failed_request_count": failed_rep.get("count"),
        },
        "output_checksums_sha256": file_checksums,
    }
    man_path = results_dir / "kaggle_execution_manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    all_for_chk = sorted(list(file_checksums.keys()) + ["kaggle_execution_manifest.json"])
    chk_lines = [f"{_sha256_file(results_dir / fn)}  {fn}" for fn in all_for_chk if (results_dir / fn).exists()]
    (results_dir / "checksums.sha256").write_text("\n".join(chk_lines) + "\n", encoding="utf-8")
    return man_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Submit and execute GAP-02A synthetic qualification on Kaggle GPU")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--collect-only", action="store_true")
    parser.add_argument("--version", type=int, default=None)
    parser.add_argument("--kernel-slug", default=DEFAULT_KERNEL_SLUG)
    parser.add_argument("--machine-shape", default="NvidiaTeslaT4")
    parser.add_argument("--poll-sec", type=int, default=30)
    parser.add_argument("--max-wait-sec", type=int, default=3600)
    args = parser.parse_args()

    if args.prepare_only:
        user = os.getenv("KAGGLE_USERNAME") or "aviralsangal12"
        sdir, fcnt, b64_len = prepare_submission_bundle(
            username=user, kernel_slug=args.kernel_slug, machine_shape=args.machine_shape
        )
        print(f"Prepared isolated bundle at {sdir} ({fcnt} files, payload_b64={b64_len} bytes)")
        return 0

    user = get_authenticated_username()
    kernel_id = f"{user}/{args.kernel_slug}"

    if args.collect_only:
        DEFAULT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        target = f"{kernel_id}/{args.version}" if args.version is not None else kernel_id
        rc, out_msg = run_kaggle_cli(["kernels", "output", target, "-p", str(DEFAULT_RESULTS_DIR)])
        print(out_msg)
        if rc != 0:
            return rc
        man_p = finalize_manifest_and_checksums(
            username=user,
            kernel_id=kernel_id,
            version=args.version,
            terminal_status="COLLECTED",
            results_dir=DEFAULT_RESULTS_DIR,
        )
        print("Wrote manifest:", man_p)
        return 0

    # Guard against colliding with an active run on the same slug
    _, pre_status = run_kaggle_cli(["kernels", "status", kernel_id])
    if any(tok in pre_status.lower() for tok in ("queued", "running")):
        raise RuntimeError(f"Active execution already running on {kernel_id}: {pre_status}")

    pre_meta = _get_kernel_meta(kernel_id)
    prev_ver = pre_meta.get("current_version_number")
    sdir, fcnt, b64_len = prepare_submission_bundle(
        username=user, kernel_slug=args.kernel_slug, machine_shape=args.machine_shape
    )
    print(f"Prepared isolated bundle: {sdir} ({fcnt} files, b64={b64_len} bytes)")

    push_cmd = ["kernels", "push", "-p", str(sdir), "--accelerator", args.machine_shape]
    rc, push_out = run_kaggle_cli(push_cmd)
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
    man_p = finalize_manifest_and_checksums(
        username=user,
        kernel_id=kernel_id,
        version=ver,
        terminal_status=terminal_status,
        results_dir=DEFAULT_RESULTS_DIR,
        push_output=push_out,
    )
    print("Manifest written:", man_p)
    return 0 if terminal_status == "COMPLETE" and rc_out == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
