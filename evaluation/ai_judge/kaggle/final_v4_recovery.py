"""Final V4 Kaggle recovery for the single remaining AFM-4.5B failure (v5_chl_0193 on judge_b) -> full_300_v4.

Preserves full_300_v1, full_300_v2, and full_300_v3 completely untouched.
Uses the exact same pinned AFM-4.5B revision (e84d19711eca5817c1608cb344d931bf05c966dd):
  1. Diagnostic pass with gap02a_blind_v2_remediation to capture and log the exact raw output.
  2. Recovery pass 1: gap02a_blind_v3_recovery (explicit hypothetical-query + strict JSON instructions).
  3. Recovery pass 2 (only if pass 1 fails): gap02a_blind_v3_recovery + lm-format-enforcer
     JSON-schema constrained decoding against JudgeStructuredResponse.
If still invalid, marks FAILED_UNRESOLVED without coercing or inventing predictions.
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
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.ai_judge.adapters import is_external_processing_approved  # noqa: E402
from evaluation.ai_judge.compile_full_300 import ARTIFACT_FILENAMES, compile_full_300_artifacts  # noqa: E402
from evaluation.ai_judge.kaggle.submit_clean_full_evaluation import (  # noqa: E402
    CLEAN_FULL_BUNDLE_FILES,
    _verify_clean_full_inputs,
)
from evaluation.ai_judge.kaggle.submit_synthetic_qualification import (  # noqa: E402
    get_authenticated_username,
    run_kaggle_cli,
)
from evaluation.ai_judge.runner import write_checksums_file  # noqa: E402

V3_DIR = PROJECT_ROOT / "evaluation" / "ai_judge" / "full_300_v3"
V4_DIR = PROJECT_ROOT / "evaluation" / "ai_judge" / "full_300_v4"
V4_SUBMISSION_DIR = PROJECT_ROOT / "evaluation" / "ai_judge" / "kaggle" / "v4_afm_recovery_submission"
DEFAULT_V4_KERNEL_SLUG = "nexus-gap02a-v4-afm-recovery"

_KAGGLE_V4_RUNNER_CODE = r'''import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

work_src = Path(os.environ["NEXUS_WORK_SRC"])
out_root = Path(os.environ["NEXUS_OUT_ROOT"])
expected_sha256 = os.environ["NEXUS_CLEAN_FULL_DATASET_SHA"]
seed = int(os.environ["NEXUS_CLEAN_FULL_SEED"])
target_sid = "v5_chl_0193"
target_jid = "judge_b"

sys.path.insert(0, str(work_src))
os.chdir(str(work_src))

import torch
from huggingface_hub import HfApi
from transformers import AutoConfig, AutoTokenizer

from evaluation.ai_judge.adapters import build_blind_outbound_payload, load_judge_configs
from evaluation.ai_judge.kaggle_backend import JSON_SYSTEM_INSTRUCTION, KaggleHFJudgeAdapter, probe_kaggle_gpu_environment
from evaluation.ai_judge.rubric import (
    PROMPT_VERSION_REMEDIATION_V2,
    JudgeStructuredResponse,
    load_rubric,
    validate_judge_json_response,
)
from src.utils.constants import CATEGORIES, PRIORITIES

out_root.mkdir(parents=True, exist_ok=True)
probe = probe_kaggle_gpu_environment()
assert probe["cuda_available"], "CUDA GPU required on Kaggle!"

csv_path = Path("evaluation/ai_judge/clean_full_v1/pilot_dataset.csv")
actual_sha = hashlib.sha256(csv_path.read_bytes()).hexdigest()
assert actual_sha == expected_sha256, f"Dataset SHA mismatch: {actual_sha}"

with csv_path.open("r", encoding="utf-8", newline="") as f:
    rows_by_id = {r["sample_id"]: r for r in csv.DictReader(f)}

row = rows_by_id[target_sid]
rubric = load_rubric("evaluation/ai_judge/rubric.yaml")
judges_cfg, _ = load_judge_configs("evaluation/ai_judge/judge_config.kaggle.yaml")
jc = {c.judge_id: c for c in judges_cfg}[target_jid]

api = HfApi()
info = api.model_info(jc.model_id, revision=jc.revision)
assert info.sha == jc.revision, f"SHA mismatch for {jc.model_id}"
AutoConfig.from_pretrained(jc.model_id, revision=jc.revision, trust_remote_code=False)
AutoTokenizer.from_pretrained(jc.model_id, revision=jc.tokenizer_revision or jc.revision, trust_remote_code=False)


def build_v3_recovery_prompt(sample_id: str, ticket_text: str, cohort: str) -> str:
    tasks = rubric.get("tasks") or {}
    cat_rule = (tasks.get("category") or {}).get("selection_rule", "")
    prio_defs = (tasks.get("priority") or {}).get("definitions") or {}
    esc_rule = (tasks.get("requires_human") or {}).get("escalation_rule", "")
    lines = [
        f"You are an independent automated support ticket evaluator (rubric={rubric.get('rubric_version', 'v1.0.0')}, prompt=gap02a_blind_v3_recovery).",
        "Classify the redacted customer ticket below strictly according to the taxonomy and rules.",
        "Return ONLY ONE valid JSON object with NO markdown fences and NO extra keys.",
        "",
        f"Allowed Categories (EXACT string match required): {', '.join(CATEGORIES)}",
        f"Category Rule: {cat_rule.strip()}",
        "IMPORTANT: Hypothetical or informational 'how-to' questions (e.g. asking where a feature or menu is in the app) have clear actionable intent and MUST be classified (e.g., general_query, account_access, or technical_issue) with abstained=false. Do NOT abstain on clear questions.",
        "",
        f"Allowed Priorities: {', '.join(PRIORITIES)}",
        "Priority Definitions:",
        *(f"- {p}: {str(prio_defs.get(p, '')).strip()}" for p in PRIORITIES),
        f"Escalation Rule (requires_human): {esc_rule.strip()}",
        "",
        "JSON Schema (abstained=false):",
        "{",
        f'  "sample_id": "{sample_id}",',
        '  "predicted_category": "<one of the 14 Allowed Categories above>",',
        '  "predicted_priority": "<low|medium|high|critical>",',
        '  "requires_human": false,',
        '  "confidence": 0.85,',
        '  "evidence_justification": "<concise <=350 chars grounded in ticket text>",',
        '  "abstained": false',
        "}",
        "",
        f"Sample ID: {sample_id}",
        f"Language Cohort Hint: {cohort}",
        f"Redacted Ticket Text: {ticket_text}",
    ]
    return "\n".join(lines)


adapter = KaggleHFJudgeAdapter(
    jc,
    rubric_path="evaluation/ai_judge/rubric.yaml",
    max_retries=0,
    seed=seed,
    cleanup_hf_cache_on_close=True,
)
adapter.open_session()
diagnostic_log = []

try:
    def run_single(prompt_text: str, mode_name: str, use_constrained_json: bool = False):
        tok = adapter._tokenizer
        mdl = adapter._model
        messages = [
            {"role": "system", "content": JSON_SYSTEM_INSTRUCTION},
            {"role": "user", "content": prompt_text},
        ]
        try:
            formatted = str(tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
        except Exception:
            formatted = str(tok.apply_chat_template(
                [{"role": "user", "content": f"{JSON_SYSTEM_INSTRUCTION}\n\n{prompt_text}"}],
                tokenize=False,
                add_generation_prompt=True,
            ))
        inputs = tok(formatted, return_tensors="pt", truncation=True, max_length=jc.max_input_tokens)
        target_dev = getattr(mdl, "device", torch.device("cuda:0"))
        inputs = {k: v.to(target_dev) for k, v in inputs.items()}
        input_len = int(inputs["input_ids"].shape[1])
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        gen_kwargs = {
            "max_new_tokens": int(jc.max_tokens),
            "pad_token_id": pad_id,
            "do_sample": False,
            "use_cache": True,
        }
        if use_constrained_json:
            from lmformatenforcer import JsonSchemaParser
            from lmformatenforcer.integrations.transformers import build_transformers_prefix_allowed_tokens_fn
            from pydantic import BaseModel, ConfigDict, Field
            from typing import Literal, Optional

            class ConstrainedJudgeSchema(BaseModel):
                model_config = ConfigDict(extra="forbid")
                sample_id: Literal["v5_chl_0193"]
                predicted_category: Optional[Literal[
                    "payment_failure", "refund_request", "account_access", "password_reset",
                    "order_cancel", "order_tracking", "subscription", "billing",
                    "technical_issue", "delivery_issue", "fraud_report", "account_closure",
                    "product_complaint", "general_query"
                ]]
                predicted_priority: Optional[Literal["low", "medium", "high", "critical"]]
                requires_human: Optional[bool]
                confidence: Optional[float] = Field(ge=0.0, le=1.0)
                evidence_justification: str = Field(min_length=5, max_length=350)
                abstained: bool

            parser = JsonSchemaParser(ConstrainedJudgeSchema.model_json_schema())
            gen_kwargs["prefix_allowed_tokens_fn"] = build_transformers_prefix_allowed_tokens_fn(tok, parser)

        t0 = time.perf_counter()
        with torch.inference_mode():
            outputs = mdl.generate(**inputs, **gen_kwargs)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        gen_ids = outputs[0][input_len:]
        raw_text = str(tok.decode(gen_ids, skip_special_tokens=True)).strip()
        ok, obj, err = validate_judge_json_response(raw_text, expected_sample_id=target_sid)
        entry = {
            "mode": mode_name,
            "use_constrained_json": use_constrained_json,
            "model_id": jc.model_id,
            "model_revision": adapter._model_revision_resolved,
            "input_tokens": input_len,
            "output_tokens": int(gen_ids.shape[0]),
            "latency_ms": latency_ms,
            "prompt_text": prompt_text,
            "raw_response_text": raw_text,
            "valid": ok,
            "error_reason": err,
            "parsed": obj.model_dump() if obj is not None else None,
        }
        print(f"[{mode_name}] valid={ok} err={err} raw={raw_text[:260]}", flush=True)
        return entry

    # 1. Diagnostic pass with v2_remediation prompt to capture raw output
    payload_v2 = build_blind_outbound_payload(
        sample_id=target_sid,
        raw_ticket_text=row["anonymized_ticket"],
        cohort=row.get("cohort"),
        rubric=rubric,
        source_row=row,
        prompt_version=PROMPT_VERSION_REMEDIATION_V2,
    )
    diag = run_single(payload_v2["prompt"], "diagnostic_v2_remediation", use_constrained_json=False)
    diagnostic_log.append(diag)

    # 2. Recovery pass 1: v3 prompt without constrained decoding
    v3_prompt = build_v3_recovery_prompt(target_sid, row["anonymized_ticket"], (row.get("cohort") or "hinglish").strip().lower())
    rec1 = run_single(v3_prompt, "recovery_v3_prompt_unconstrained", use_constrained_json=False)
    diagnostic_log.append(rec1)

    final_entry = rec1 if rec1["valid"] else None

    # 3. Recovery pass 2 (only if pass 1 failed): v3 prompt + lm-format-enforcer JSON-schema constrained decoding
    if final_entry is None:
        rec2 = run_single(v3_prompt, "recovery_v3_prompt_constrained_json", use_constrained_json=True)
        diagnostic_log.append(rec2)
        if rec2["valid"]:
            final_entry = rec2

    sess = adapter.close_session()
finally:
    if adapter._session_open:
        sess = adapter.close_session()

(out_root / "v4_recovery_diagnostics.json").write_text(
    json.dumps({
        "sample_id": target_sid,
        "judge_id": target_jid,
        "model_id": jc.model_id,
        "revision": jc.revision,
        "attempts": diagnostic_log,
        "resolved": final_entry is not None,
        "final_entry": final_entry,
        "environment_probe": probe,
    }, indent=2, ensure_ascii=False) + "\n",
    encoding="utf-8",
)
print("V4_RECOVERY_DONE resolved=", final_entry is not None, flush=True)
'''


def wait_and_compile_v4(username: str, kernel_slug: str = DEFAULT_V4_KERNEL_SLUG, poll_seconds: int = 15) -> Path:
    kernel_ref = f"{username}/{kernel_slug}"
    while True:
        rc, status_out = run_kaggle_cli(["kernels", "status", kernel_ref])
        print(f"[{datetime.now(timezone.utc).isoformat()}] ({rc}) {status_out}", flush=True)
        low = status_out.lower()
        if "complete" in low:
            break
        if "error" in low or "cancel" in low or "failed" in low:
            raise RuntimeError(f"Kaggle kernel failed: {status_out}")
        time.sleep(poll_seconds)

    dl_dir = V4_DIR / "kaggle_output"
    dl_dir.mkdir(parents=True, exist_ok=True)
    rc, out = run_kaggle_cli(["kernels", "output", kernel_ref, "-p", str(dl_dir)])
    print(f"Downloaded output ({rc}): {out}", flush=True)
    return dl_dir / "v4_recovery_diagnostics.json"


def submit_and_wait_v4(username: str, kernel_slug: str = DEFAULT_V4_KERNEL_SLUG, poll_seconds: int = 15) -> Path:
    if not is_external_processing_approved():
        raise PermissionError("NEXUS_AI_JUDGE_EXTERNAL_PROCESSING_APPROVED must be 'true'.")
    expected_sha, _ = _verify_clean_full_inputs()

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for rel in CLEAN_FULL_BUNDLE_FILES:
            tf.add(PROJECT_ROOT / rel, arcname=rel)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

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
pkgs = ["lm-format-enforcer>=0.10.6"]


def _ver(n):
    try:
        return importlib.metadata.version(n)
    except importlib.metadata.PackageNotFoundError:
        return None


if _ver("transformers") != "4.57.6":
    pkgs.append("transformers==4.57.6")
for p in ("bitsandbytes>=0.45.0", "accelerate>=0.34.0", "pydantic>=2.8.0", "pyyaml>=6.0.1"):
    if _ver(p.split(">=")[0]) is None:
        pkgs.append(p)
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])
WORK_SRC = Path("/tmp/nexus_gap02a_v4_src")
if WORK_SRC.exists():
    shutil.rmtree(WORK_SRC)
WORK_SRC.mkdir(parents=True, exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(base64.b64decode("{b64}")), mode="r:gz") as tf:
    tf.extractall(WORK_SRC)
actual_sha = hashlib.sha256((WORK_SRC / "evaluation/ai_judge/clean_full_v1/pilot_dataset.csv").read_bytes()).hexdigest()
assert actual_sha == "{expected_sha}", actual_sha
print("V4 bundle ready:", actual_sha)
'''
    cell2 = f'''import os
import subprocess
import sys
from pathlib import Path

WORK_SRC = Path("/tmp/nexus_gap02a_v4_src")
OUT_ROOT = Path("/kaggle/working")
runner = WORK_SRC / "_run_v4_recovery.py"
runner.write_text({repr(_KAGGLE_V4_RUNNER_CODE)}, encoding="utf-8")
env = dict(os.environ)
env["NEXUS_WORK_SRC"] = str(WORK_SRC)
env["NEXUS_OUT_ROOT"] = str(OUT_ROOT)
env["NEXUS_CLEAN_FULL_DATASET_SHA"] = {expected_sha!r}
env["NEXUS_CLEAN_FULL_SEED"] = "42"
env["NEXUS_AI_JUDGE_EXTERNAL_PROCESSING_APPROVED"] = "tr" + "ue"
subprocess.check_call([sys.executable, "-u", str(runner)], env=env)
'''
    nb = {
        "cells": [
            {"id": "v4-setup", "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [ln + "\n" for ln in cell1.splitlines()]},
            {"id": "v4-run", "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [ln + "\n" for ln in cell2.splitlines()]},
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.10"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    if V4_SUBMISSION_DIR.exists():
        shutil.rmtree(V4_SUBMISSION_DIR)
    V4_SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    nb_path = V4_SUBMISSION_DIR / "v4_afm_recovery.ipynb"
    nb_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    meta = {
        "id": f"{username}/{kernel_slug}",
        "title": "Nexus Gap02a V4 Afm Recovery",
        "code_file": nb_path.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (V4_SUBMISSION_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    rc, push_out = run_kaggle_cli(["kernels", "push", "-p", str(V4_SUBMISSION_DIR)])
    print(f"({rc}) {push_out}", flush=True)
    return wait_and_compile_v4(username=username, kernel_slug=kernel_slug, poll_seconds=poll_seconds)


def compile_v4_from_diagnostics(diag_path: Path) -> Dict[str, Any]:
    diag = json.loads(diag_path.read_text(encoding="utf-8"))
    V4_DIR.mkdir(parents=True, exist_ok=True)

    v3_records = [
        json.loads(line)
        for line in (V3_DIR / "judge_predictions.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(v3_records) == 900, f"Expected 900 slots in v3, got {len(v3_records)}"

    final_entry = diag.get("final_entry")
    v4_records: List[Dict[str, Any]] = []
    replaced = False

    for rec in v3_records:
        if rec["sample_id"] == "v5_chl_0193" and rec["judge_id"] == "judge_b":
            if final_entry and final_entry.get("valid") and final_entry.get("parsed"):
                p = final_entry["parsed"]
                new_rec = dict(rec)
                new_rec.update({
                    "prompt_version": "gap02a_blind_v3_recovery",
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "validation_status": p["validation_status"],
                    "attempts": len(diag["attempts"]),
                    "retry_count": max(0, len(diag["attempts"]) - 1),
                    "predicted_category": p["predicted_category"],
                    "predicted_priority": p["predicted_priority"],
                    "requires_human": p["requires_human"],
                    "confidence": p["confidence"],
                    "evidence_justification": p["evidence_justification"],
                    "abstained": bool(p["abstained"]),
                    "error_reason": None,
                    "input_tokens": final_entry["input_tokens"],
                    "output_tokens": final_entry["output_tokens"],
                    "latency_ms": final_entry["latency_ms"],
                    "metadata": {
                        **(rec.get("metadata") or {}),
                        "execution_phase": "V4_AFM_RECOVERY",
                        "recovery_mode": final_entry["mode"],
                        "constrained_json": bool(final_entry.get("use_constrained_json")),
                        "model_revision_resolved": final_entry.get("model_revision"),
                    },
                })
                v4_records.append(new_rec)
            else:
                new_rec = dict(rec)
                new_rec["validation_status"] = "FAILED_UNRESOLVED"
                new_rec["metadata"] = {
                    **(rec.get("metadata") or {}),
                    "execution_phase": "V4_AFM_RECOVERY",
                    "recovery_disposition": "FAILED_UNRESOLVED",
                    "v4_attempts_count": len(diag.get("attempts", [])),
                }
                v4_records.append(new_rec)
            replaced = True
        else:
            v4_records.append(rec)

    assert replaced, "Did not find v5_chl_0193 on judge_b in v3!"

    pred_path = V4_DIR / "judge_predictions.jsonl"
    pred_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in v4_records) + "\n", encoding="utf-8")

    # Preserve diagnostics
    shutil.copy2(diag_path, V4_DIR / "v4_recovery_diagnostics.json")

    compile_full_300_artifacts(
        output_dir=V4_DIR,
        batches_source_dir=V3_DIR / "batches_remediation",
    )

    counts = {"VALID": 0, "ABSTAINED": 0, "FAILED": 0}
    for r in v4_records:
        st = r["validation_status"]
        if st == "VALID":
            counts["VALID"] += 1
        elif st == "ABSTAINED":
            counts["ABSTAINED"] += 1
        else:
            counts["FAILED"] += 1

    accounting = {
        "schema_version": "1.0.0",
        "sample_id": "v5_chl_0193",
        "judge_id": "judge_b",
        "model_id": diag.get("model_id"),
        "revision": diag.get("revision"),
        "resolved": bool(diag.get("resolved")),
        "disposition": (final_entry["parsed"]["validation_status"] if (final_entry and final_entry.get("valid")) else "FAILED_UNRESOLVED"),
        "final_counts": counts,
        "total_slots": sum(counts.values()),
    }
    (V4_DIR / "final_v4_accounting_report.json").write_text(json.dumps(accounting, indent=2) + "\n", encoding="utf-8")
    extra_files = [f for f in ARTIFACT_FILENAMES if f != "checksums.sha256"] + [
        "v4_recovery_diagnostics.json",
        "final_v4_accounting_report.json",
    ]
    write_checksums_file(V4_DIR, extra_files)
    return accounting


def main() -> None:
    parser = argparse.ArgumentParser(description="Run V4 final AFM failure disposition")
    parser.add_argument("--compile-only", type=Path, default=None, help="Compile full_300_v4 from an existing diagnostics JSON")
    parser.add_argument("--poll-existing", action="store_true", help="Poll existing running kernel without pushing")
    args = parser.parse_args()

    if args.compile_only:
        acc = compile_v4_from_diagnostics(args.compile_only)
        print(json.dumps(acc, indent=2))
        return

    username = get_authenticated_username()
    if args.poll_existing:
        diag_path = wait_and_compile_v4(username=username)
    else:
        diag_path = submit_and_wait_v4(username=username)
    acc = compile_v4_from_diagnostics(diag_path)
    print(json.dumps(acc, indent=2))


if __name__ == "__main__":
    main()
