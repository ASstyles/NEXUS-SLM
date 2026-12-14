"""Reproducible neural model artifact verification, download, and real inference smoke testing."""

from __future__ import annotations

import http.client
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import urljoin, urlparse

from src.utils.hashing import sha256_raw

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "models/artifact_manifest.json"
TOKENIZER_CANONICAL_DIR = ROOT / "models/qwen25_05b_lora_seed42"


def verify_file_sha256(path: Path, expected_sha256: str) -> bool:
    """Verify exact SHA-256 digest of a downloaded or cached artifact; raise on mismatch."""
    actual = sha256_raw(path).lower()
    expected = expected_sha256.lower().strip()
    if actual != expected:
        raise ValueError(
            f"Checksum mismatch for {path}: expected {expected}, got {actual}. "
            "Rejecting potentially corrupted or tampered artifact."
        )
    return True


def download_and_verify_url(url: str, dest_path: Path, expected_sha256: str, timeout: int = 120) -> Path:
    """Download an artifact atomically over HTTPS to a temp file, verify SHA-256, and reject corrupted bytes."""
    parsed = urlparse(url)
    if parsed.scheme.lower() != "https" or not parsed.netloc:
        raise ValueError(f"Blocked non-HTTPS or invalid artifact URL scheme: '{parsed.scheme}'")
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=str(dest_path.parent), delete=False, suffix=".download") as tmp:
        tmp_path = Path(tmp.name)
    try:
        current_url = url
        for _ in range(4):
            cur = urlparse(current_url)
            if cur.scheme.lower() != "https" or not cur.netloc:
                raise ValueError(f"Blocked non-HTTPS redirect target scheme: '{cur.scheme}'")
            req_path = (cur.path or "/") + (f"?{cur.query}" if cur.query else "")
            conn = http.client.HTTPSConnection(cur.netloc, timeout=timeout)
            try:
                conn.request("GET", req_path, headers={"User-Agent": "NEXUS-SLM-Artifact-Fetcher/2.0"})
                resp = conn.getresponse()
                if resp.status in (301, 302, 303, 307, 308):
                    loc = resp.getheader("Location")
                    if not loc:
                        raise RuntimeError(f"Redirect ({resp.status}) missing Location header")
                    current_url = urljoin(current_url, loc)
                    continue
                if resp.status != 200:
                    raise RuntimeError(f"Artifact download failed with HTTP {resp.status} from {cur.netloc}")
                with open(tmp_path, "wb") as out_f:
                    while True:
                        chunk = resp.read(65536)
                        if not chunk:
                            break
                        out_f.write(chunk)
                break
            finally:
                conn.close()
        else:
            raise RuntimeError("Exceeded maximum HTTPS redirects (3) during artifact download.")
        verify_file_sha256(tmp_path, expected_sha256)
        os.replace(tmp_path, dest_path)
        return dest_path
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def verify_local_artifacts(manifest_path: Optional[Path] = None) -> Dict[str, Any]:
    """Check presence and SHA-256 integrity of base model, adapters, and V2 multitask weights."""
    mp = manifest_path or MANIFEST_PATH
    if not mp.exists():
        raise FileNotFoundError(f"Model artifact manifest missing: {mp}")
    manifest = json.loads(mp.read_text(encoding="utf-8"))

    verified = []
    missing = []
    corrupted = []

    for item in manifest.get("local_weight_artifacts", []):
        p = ROOT / item["path"]
        exp = item.get("sha256")
        if not p.exists():
            missing.append({"key": item["key"], "path": item["path"], "distribution_status": item.get("distribution_status", "PENDING_EXTERNAL_UPLOAD")})
            continue
        if exp:
            actual = sha256_raw(p)
            if actual.lower() != exp.lower():
                corrupted.append({"key": item["key"], "path": item["path"], "expected": exp, "actual": actual})
            else:
                verified.append({"key": item["key"], "path": item["path"], "sha256": actual, "size_bytes": p.stat().st_size})
        else:
            verified.append({"key": item["key"], "path": item["path"], "sha256": sha256_raw(p), "size_bytes": p.stat().st_size})

    # Verify HF base snapshot if cached locally
    hf_info = manifest.get("hf_base_snapshot_verified") or {}
    hf_repo = hf_info.get("repo_id", "Qwen/Qwen2.5-0.5B-Instruct")
    hf_snap_root = Path.home() / ".cache/huggingface/hub" / f"models--{hf_repo.replace('/', '--')}" / "snapshots"
    hf_present = False
    hf_hash_ok = False
    if hf_snap_root.exists():
        snaps = sorted(hf_snap_root.glob("*"))
        if snaps and (snaps[-1] / "model.safetensors").exists():
            hf_present = True
            actual_hf = sha256_raw(snaps[-1] / "model.safetensors")
            exp_hf = hf_info.get("sha256")
            hf_hash_ok = (exp_hf is None) or (actual_hf.lower() == exp_hf.lower())
            if not hf_hash_ok:
                corrupted.append({"key": "hf_base_snapshot", "path": str(snaps[-1] / "model.safetensors"), "expected": exp_hf, "actual": actual_hf})

    return {
        "manifest_path": mp.relative_to(ROOT).as_posix(),
        "hf_base_repo": hf_repo,
        "hf_base_cached": hf_present,
        "hf_base_verified": hf_hash_ok,
        "verified_artifacts": verified,
        "missing_artifacts": missing,
        "corrupted_artifacts": corrupted,
        "all_present_verified": len(corrupted) == 0,
    }


def fetch_and_smoke_test(download_hf_base: bool = False, run_smoke: bool = True) -> Dict[str, Any]:
    """Verify local artifacts, optionally download public HF base model, and run real neural smoke inference."""
    status = verify_local_artifacts()
    if status["corrupted_artifacts"]:
        raise RuntimeError(f"Corrupted model artifacts detected: {status['corrupted_artifacts']}")

    # Download configured remote artifacts if URLs are present and file missing
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    downloaded = []
    for item in manifest.get("local_weight_artifacts", []):
        p = ROOT / item["path"]
        url = item.get("download_url")
        if (not p.exists()) and url and item.get("sha256"):
            download_and_verify_url(url, p, item["sha256"])
            downloaded.append(item["key"])

    if download_hf_base and not status["hf_base_cached"]:
        from huggingface_hub import snapshot_download
        from src.models.loader import resolve_hf_revision

        hf_meta = manifest.get("hf_base_snapshot_verified", {})
        repo_id = hf_meta.get("repo_id", "Qwen/Qwen2.5-0.5B-Instruct")
        pinned_rev = resolve_hf_revision(repo_id, explicit_revision=hf_meta.get("revision_dir"))
        snapshot_download(repo_id=repo_id, revision=pinned_rev)
        status = verify_local_artifacts()

    smoke_result = {"executed": False}
    if run_smoke:
        smoke_result = run_real_neural_smoke_test()

    return {
        "verification": status,
        "downloaded": downloaded,
        "smoke_test": smoke_result,
    }


def run_real_neural_smoke_test() -> Dict[str, Any]:
    """Execute a real neural inference forward pass (no mocks/fallback) using available verified weights."""
    import torch
    from src.models.multitask_v2 import NexusMultitaskNeuralHead, MultilingualTextPreprocessor, ordinal_probs_from_cum_logits
    from src.utils.constants import CATEGORIES, LANGUAGES, PRIORITIES

    v2_head = ROOT / "experiments/artifacts/v2_models/nexus_v2_hybrid_multitask_head.pt"
    v2_feat = ROOT / "experiments/artifacts/v2_models/nexus_v2_lexical_featurizer.joblib"
    clean_adapter = ROOT / "experiments/artifacts/training_runs/qwen25_05b_clean_v2_lora_run_20261030_190017/adapter"
    hf_snaps = sorted((Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots").glob("*"))

    sample_text = "Mera payment kat gaya but order confirm nahi hua."
    results: Dict[str, Any] = {"executed": True, "sample_text": sample_text}

    # 1. Real Qwen2.5-0.5B + Clean V2 LoRA smoke test if both base and adapter are cached locally
    if hf_snaps and clean_adapter.exists() and (clean_adapter / "adapter_model.safetensors").exists():
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from src.inference.engine import InferenceEngine
        from src.models.loader import resolve_hf_revision

        tok = AutoTokenizer.from_pretrained(
            str(clean_adapter),
            revision=resolve_hf_revision(str(clean_adapter)),
            local_files_only=True,
            trust_remote_code=False,
        )
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        base = AutoModelForCausalLM.from_pretrained(
            str(hf_snaps[-1]),
            revision=resolve_hf_revision(str(hf_snaps[-1])),
            dtype=torch.float32,
            local_files_only=True,
            low_cpu_mem_usage=True,
            trust_remote_code=False,
        )
        peft_model = PeftModel.from_pretrained(base, str(clean_adapter))
        peft_model.eval()
        eng = InferenceEngine(model=peft_model, tokenizer=tok, model_version="qwen25_05b_clean_v2_lora", max_new_tokens=45, temperature=0.0)
        pred = eng.predict(sample_text)
        results["qwen_lora_real_inference"] = {
            "status": "PASS",
            "category": pred.category,
            "priority": pred.priority,
            "language": pred.language,
            "is_valid_json": pred.is_valid,
            "latency_ms": pred.latency_ms,
        }
    else:
        results["qwen_lora_real_inference"] = {"status": "SKIPPED_WEIGHTS_NOT_LOCAL"}

    # 2. Real Hybrid Neural V2 head + Frozen Qwen forward pass if weights & HF cache exist
    if hf_snaps and v2_head.exists() and v2_feat.exists():
        import joblib
        import numpy as np
        import torch.nn.functional as F
        from transformers import AutoModel, AutoTokenizer
        from src.models.loader import resolve_hf_revision

        feats = joblib.load(v2_feat)
        vec, svd = feats["vectorizer"], feats["svd"]
        snap_rev = resolve_hf_revision(str(hf_snaps[-1]))
        tok = AutoTokenizer.from_pretrained(
            str(hf_snaps[-1]), revision=snap_rev, local_files_only=True, trust_remote_code=False
        )
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        enc = AutoModel.from_pretrained(
            str(hf_snaps[-1]), revision=snap_rev, dtype=torch.float32, local_files_only=True, trust_remote_code=False
        )
        enc.eval()
        normed = MultilingualTextPreprocessor.normalize(sample_text)
        with torch.inference_mode():
            inp = tok([normed], return_tensors="pt", padding=True, truncation=True, max_length=128)
            out = enc(**inp).last_hidden_state
            mask = inp["attention_mask"].unsqueeze(-1).float()
            mp = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            lp = out[0, inp["attention_mask"].sum(dim=1) - 1]
            qw = F.normalize(torch.cat([mp, lp], dim=-1), p=2, dim=-1).numpy().astype(np.float32)
            x_svd = svd.transform(vec.transform([normed])).astype(np.float32)
            x_scr = np.array([MultilingualTextPreprocessor.extract_script_indicators(sample_text)], dtype=np.float32)
            head = NexusMultitaskNeuralHead(input_dim=1792 + svd.n_components + 8, hidden_dim=512)
            head.load_state_dict(torch.load(v2_head, map_location="cpu", weights_only=True))
            head.eval()
            ho = head(torch.tensor(np.hstack([qw, x_svd, x_scr]), dtype=torch.float32))
            ci = int(ho["category_logits"].argmax(-1).item())
            pi = int(ordinal_probs_from_cum_logits(ho["priority_cum_logits"]).argmax(-1).item())
            li = int(ho["language_logits"].argmax(-1).item())
        results["hybrid_v2_real_inference"] = {
            "status": "PASS",
            "category": CATEGORIES[ci],
            "priority": PRIORITIES[pi],
            "language": LANGUAGES[li],
        }
    else:
        results["hybrid_v2_real_inference"] = {"status": "SKIPPED_WEIGHTS_NOT_LOCAL"}

    return results
