#!/usr/bin/env python3
"""Thermal-safe GPU/CPU full-logit extractor across locked V5 + HR70 splits.

Extracts raw 14-class cat_logits, 4-class prio_logits, and 1-d risk_logit plus
per-checkpoint calibration temperatures (fitted strictly on cal in original runs)
for verified V5 LoRA checkpoints and V2/V3 full-FT checkpoints.
Caches NPZs strictly in gitignored experiments/artifacts/research_v5/logits_cache/.
Zero test labels are touched during extraction or checkpoint loading.
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nexus.research_runner import (  # noqa: E402
    ENCODER_REGISTRY,
    ScriptAwareDualStreamClassifier,
    _attach_fp32_lora,
    _from_pretrained_safe,
    _load_validated_tokenizer,
    _resolve_hf_source,
    encode_unicode_chars_batch,
    encode_utf8_bytes_batch,
    extract_script_linguistic_features,
    load_jsonl,
)
from src.utils.constants import CATEGORIES, PRIORITIES  # noqa: E402

CACHE_DIR = ROOT / "experiments" / "artifacts" / "research_v5" / "logits_cache"
CKPT_ROOT = ROOT / "experiments" / "artifacts" / "research_v5" / "checkpoints"
V2_CKPT_ROOT = ROOT / "experiments" / "artifacts" / "research_v5" / "final_promotion_study_v2" / "checkpoints" / "winner_5seed"
V3_CKPT_ROOT = ROOT / "experiments" / "artifacts" / "research_v5" / "final_promotion_study_v3" / "checkpoints" / "winner_5seed"

SPLIT_PATHS: Dict[str, Path] = {
    "nat_val": ROOT / "data" / "v5" / "natural" / "val.jsonl",
    "nat_cal": ROOT / "data" / "v5" / "natural" / "cal.jsonl",
    "nat_test": ROOT / "data" / "v5" / "natural" / "test.jsonl",
    "unseen_org": ROOT / "data" / "v5" / "natural" / "test_unseen_org.jsonl",
    "future_time": ROOT / "data" / "v5" / "natural" / "test_future_time.jsonl",
    "ml_val": ROOT / "data" / "v5" / "multilingual" / "val.jsonl",
    "ml_cal": ROOT / "data" / "v5" / "multilingual" / "cal.jsonl",
    "ml_test": ROOT / "data" / "v5" / "multilingual" / "test.jsonl",
    "challenge": ROOT / "data" / "v5" / "challenge" / "enriched_safety_challenge_v5.jsonl",
    "hr70_challenge": ROOT / "data" / "evaluation" / "high_risk_challenge_set.jsonl",
}

SEEDS_5 = [7, 42, 99, 1337, 2026]


def get_gpu_temp_c() -> Optional[int]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return None


def wait_for_safe_gpu_temp(pause_c: int = 78, abort_c: int = 86, max_wait_s: int = 90) -> Optional[int]:
    temp = get_gpu_temp_c()
    if temp is None:
        return None
    if temp >= abort_c:
        raise RuntimeError(f"GPU thermal abort: {temp}C >= {abort_c}C safety threshold.")
    waited = 0
    while temp is not None and temp >= pause_c and waited < max_wait_s:
        print(f"  [thermal] GPU {temp}C >= {pause_c}C; cooling 10s...", flush=True)
        time.sleep(10)
        waited += 10
        temp = get_gpu_temp_c()
        if temp is not None and temp >= abort_c:
            raise RuntimeError(f"GPU thermal abort during cooldown: {temp}C >= {abort_c}C.")
    return temp


def build_jobs() -> List[Dict[str, Any]]:
    jobs: List[Dict[str, Any]] = []
    # 5-seed finalists + V2/V3 full-FT 5-seed studies
    for sd in SEEDS_5:
        jobs.append({
            "tag": f"hing_roberta_cls_s{sd}",
            "family": "hing_roberta_cls",
            "seed": sd,
            "encoder_key": "hing_roberta",
            "kind": "lora",
            "path": CKPT_ROOT / f"hing_roberta_cls_concat_encoder_only_lora_r16_len128_rw20_s{sd}.pt",
            "fusion_type": "concat",
            "ablation_mode": "encoder_only",
            "lora_r": 16,
            "max_len": 128,
        })
        jobs.append({
            "tag": f"muril_cls_s{sd}",
            "family": "muril_cls",
            "seed": sd,
            "encoder_key": "muril",
            "kind": "lora",
            "path": CKPT_ROOT / f"muril_cls_concat_encoder_only_lora_r16_len128_rw20_s{sd}.pt",
            "fusion_type": "concat",
            "ablation_mode": "encoder_only",
            "lora_r": 16,
            "max_len": 128,
        })
        jobs.append({
            "tag": f"dual_stream_gated_muril_s{sd}",
            "family": "dual_stream_gated_muril",
            "seed": sd,
            "encoder_key": "muril",
            "kind": "lora",
            "path": CKPT_ROOT / f"dual_stream_gated_muril_gated_full_lora_r16_len128_rw20_s{sd}.pt",
            "fusion_type": "gated",
            "ablation_mode": "full",
            "lora_r": 16,
            "max_len": 128,
        })
        jobs.append({
            "tag": f"dual_stream_concat_muril_s{sd}",
            "family": "dual_stream_concat_muril",
            "seed": sd,
            "encoder_key": "muril",
            "kind": "lora",
            "path": CKPT_ROOT / f"dual_stream_concat_muril_concat_full_lora_r16_len128_rw20_s{sd}.pt",
            "fusion_type": "concat",
            "ablation_mode": "full",
            "lora_r": 16,
            "max_len": 128,
        })
        jobs.append({
            "tag": f"v3_arm3_dapt_mlm_cw035_s{sd}",
            "family": "v3_arm3_dapt_mlm_cw035",
            "seed": sd,
            "encoder_key": "hing_roberta",
            "kind": "full_ft",
            "path": V3_CKPT_ROOT / f"v3_arm3_dapt_mlm_cw035_s{sd}.pt",
            "fusion_type": "concat",
            "ablation_mode": "encoder_only",
            "max_len": 160,
        })
        jobs.append({
            "tag": f"v2_arm4_hardmine_aug_dualstream_s{sd}",
            "family": "v2_arm4_hardmine_aug_dualstream",
            "seed": sd,
            "encoder_key": "hing_roberta",
            "kind": "full_ft",
            "path": V2_CKPT_ROOT / f"v2_arm4_hardmine_aug_dualstream_s{sd}.pt",
            "fusion_type": "gated",
            "ablation_mode": "full",
            "max_len": 160,
        })

    # Single-seed diversity diagnostics (s42 only; never mixed into 5-seed claims)
    for tag, fam, ek, fname, fus, abl in [
        ("indicbert_v2_cls_s42", "indicbert_v2_cls", "indicbert_v2", "indicbert_v2_cls_concat_encoder_only_lora_r16_len128_rw20_s42.pt", "concat", "encoder_only"),
        ("xlmr_cls_s42", "xlmr_cls", "xlmr", "xlmr_cls_concat_encoder_only_lora_r16_len128_rw20_s42.pt", "concat", "encoder_only"),
        ("dual_stream_gated_indicbert_v2_s42", "dual_stream_gated_indicbert_v2", "indicbert_v2", "dual_stream_gated_indicbert_v2_gated_full_lora_r16_len128_rw20_s42.pt", "gated", "full"),
        ("dual_stream_gated_xlmr_s42", "dual_stream_gated_xlmr", "xlmr", "dual_stream_gated_xlmr_gated_full_lora_r16_len128_rw20_s42.pt", "gated", "full"),
        ("dual_stream_gated_hing_roberta_s42", "dual_stream_gated_hing_roberta", "hing_roberta", "dual_stream_gated_hing_roberta_gated_full_lora_r16_len128_rw20_s42.pt", "gated", "full"),
        ("mbert_cls_s42", "mbert_cls", "mbert", "mbert_cls_concat_encoder_only_lora_r16_len128_rw20_s42.pt", "concat", "encoder_only"),
        ("distil_mbert_cls_s42", "distil_mbert_cls", "distil_mbert", "distil_mbert_cls_concat_encoder_only_lora_r16_len128_rw20_s42.pt", "concat", "encoder_only"),
    ]:
        jobs.append({
            "tag": tag,
            "family": fam,
            "seed": 42,
            "encoder_key": ek,
            "kind": "lora",
            "path": CKPT_ROOT / fname,
            "fusion_type": fus,
            "ablation_mode": abl,
            "lora_r": 16,
            "max_len": 128,
        })
    return jobs


def infer_split(
    model: ScriptAwareDualStreamClassifier,
    tokenizer: Any,
    records: List[Dict[str, Any]],
    *,
    device: torch.device,
    max_len: int,
    ablation_mode: str,
    batch_size: int = 64,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    texts = [str(r.get("text", "")) for r in records]
    n = len(texts)
    # Length-sort before batching to minimize padding overhead (3-5x faster on CPU), then restore order.
    order = sorted(range(n), key=lambda idx: len(texts[idx]))
    cat_out = np.zeros((n, len(CATEGORIES)), dtype=np.float32)
    prio_out = np.zeros((n, len(PRIORITIES)), dtype=np.float32)
    risk_out = np.zeros((n,), dtype=np.float32)
    with torch.inference_mode():
        for i in range(0, n, batch_size):
            batch_indices = order[i : i + batch_size]
            bt = [texts[j] for j in batch_indices]
            enc_in = tokenizer(bt, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            input_ids = enc_in["input_ids"].to(device)
            attention_mask = enc_in["attention_mask"].to(device)
            if ablation_mode == "encoder_only":
                bsz = input_ids.shape[0]
                b_ids = torch.zeros((bsz, 1), dtype=torch.long, device=device)
                b_mask = torch.zeros((bsz, 1), dtype=torch.float32, device=device)
                sf = torch.zeros((bsz, 16), dtype=torch.float32, device=device)
                c_ids = b_ids
                c_mask = b_mask
            else:
                b_ids, b_mask = encode_utf8_bytes_batch(bt, max_bytes=max(512, max_len * 4))
                c_ids, c_mask = encode_unicode_chars_batch(bt, max_chars=max(256, max_len * 2))
                sf = torch.tensor(extract_script_linguistic_features(bt), dtype=torch.float32)
                b_ids, b_mask = b_ids.to(device), b_mask.to(device)
                c_ids, c_mask = c_ids.to(device), c_mask.to(device)
                sf = sf.to(device)
            out = model(input_ids, attention_mask, b_ids, b_mask, sf, char_ids=c_ids, char_mask=c_mask)
            idx_arr = np.asarray(batch_indices, dtype=np.int64)
            cat_out[idx_arr] = out["cat_logits"].float().cpu().numpy()
            prio_out[idx_arr] = out["prio_logits"].float().cpu().numpy()
            risk_out[idx_arr] = out["risk_logit"].float().cpu().numpy().reshape(-1)
    return cat_out, prio_out, risk_out


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract full 14-class logits from local verified checkpoints")
    parser.add_argument("--device", default="cpu", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--cpu-threads", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--skip-existing", action="store_true", default=True)
    parser.add_argument("--families", default="", help="Comma-separated subset of families (empty = all)")
    parser.add_argument("--seeds", default="", help="Optional comma-separated seed subset")
    args = parser.parse_args()

    use_cuda = (args.device == "cuda") or (args.device == "auto" and torch.cuda.is_available())
    if not use_cuda:
        torch.set_num_threads(max(1, int(args.cpu_threads)))
    device = torch.device("cuda:0" if use_cuda else "cpu")
    print(f"Device: {device} | torch={torch.__version__} | cuda={torch.cuda.is_available()}", flush=True)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    splits: Dict[str, List[Dict[str, Any]]] = {}
    for sname, spath in SPLIT_PATHS.items():
        splits[sname] = load_jsonl(spath)
    split_ids_meta = {s: [str(r.get("id", f"{s}_{i}")) for i, r in enumerate(rs)] for s, rs in splits.items()}
    (CACHE_DIR / "split_ids.json").write_text(json.dumps(split_ids_meta, indent=2), encoding="utf-8")

    want_fams = {x.strip() for x in args.families.split(",") if x.strip()}
    want_seeds = {int(x.strip()) for x in args.seeds.split(",") if x.strip()}
    jobs = [
        j
        for j in build_jobs()
        if (not want_fams or j["family"] in want_fams) and (not want_seeds or int(j["seed"]) in want_seeds)
    ]

    meta_log: List[Dict[str, Any]] = []
    meta_path = CACHE_DIR / "extraction_manifest.json"
    if meta_path.exists():
        try:
            existing_meta = {e["tag"]: e for e in json.loads(meta_path.read_text(encoding="utf-8")).get("entries", [])}
        except Exception:
            existing_meta = {}
    else:
        existing_meta = {}

    tok_cache: Dict[str, Any] = {}
    cfg_cache: Dict[str, Any] = {}
    src_cache: Dict[str, Tuple[str, bool, Optional[str]]] = {}

    for idx, job in enumerate(jobs, start=1):
        tag = job["tag"]
        out_npz = CACHE_DIR / f"{tag}.npz"
        ckpt_path: Path = job["path"]
        if not ckpt_path.exists():
            print(f"[{idx}/{len(jobs)}] SKIP missing: {ckpt_path}", flush=True)
            continue
        if args.skip_existing and out_npz.exists() and tag in existing_meta:
            print(f"[{idx}/{len(jobs)}] CACHED: {tag}", flush=True)
            meta_log.append(existing_meta[tag])
            continue

        if use_cuda:
            temp_before = wait_for_safe_gpu_temp()
        else:
            temp_before = None

        t0 = time.perf_counter()
        ek = job["encoder_key"]
        repo = ENCODER_REGISTRY[ek]["repo"]
        if ek not in src_cache:
            src, local_only, rev = _resolve_hf_source(repo, allow_download=False)
            if not src:
                print(f"[{idx}/{len(jobs)}] SKIP uncached HF backbone: {repo}", flush=True)
                continue
            src_cache[ek] = (src, local_only, rev)
            tok_cache[ek] = _load_validated_tokenizer(AutoTokenizer, src, local_files_only=local_only, revision=rev)
            cfg_cache[ek] = _from_pretrained_safe(AutoConfig, src, local_files_only=local_only, revision=rev)

        src, local_only, rev = src_cache[ek]
        tok = tok_cache[ek]
        cfg = cfg_cache[ek]

        blob = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        sd = blob.get("trainable_state_dict") or blob.get("model_state_dict") or {}
        t_cat = float(blob.get("temperature_cat", 1.0))
        t_prio = float(blob.get("temperature_prio", 1.0))
        fusion_type = str(job["fusion_type"])
        ablation_mode = str(job["ablation_mode"])
        max_len = int(job["max_len"])
        if job["kind"] == "full_ft" and isinstance(blob.get("arm"), dict):
            arm = blob["arm"]
            fusion_type = str(arm.get("fusion_type", fusion_type))
            ablation_mode = str(arm.get("ablation_mode", ablation_mode))
            max_len = int(arm.get("max_len", max_len))
        else:
            fusion_type = str(blob.get("fusion_type", fusion_type))
            ablation_mode = str(blob.get("ablation_mode", ablation_mode))
            max_len = int(blob.get("max_len", max_len))

        enc = _from_pretrained_safe(AutoModel, src, local_files_only=local_only, revision=rev)
        enc.float()
        if job["kind"] == "lora":
            enc = _attach_fp32_lora(enc, repo, r=int(job.get("lora_r", 16)), all_proj=True)

        model = ScriptAwareDualStreamClassifier(
            encoder=enc,
            hidden_size=int(getattr(cfg, "hidden_size", 768)),
            num_categories=len(CATEGORIES),
            num_priorities=len(PRIORITIES),
            fusion_type=fusion_type,
            ablation_mode=ablation_mode,
            proj_dim=256,
            dropout=0.0,
        )
        missing, unexpected = model.load_state_dict(sd, strict=False)
        # Filter expected non-trainable backbone weights for LoRA checkpoints
        non_base_missing = [k for k in missing if not (job["kind"] == "lora" and k.startswith("encoder.") and "lora_" not in k)]
        non_temp_missing = [k for k in non_base_missing if not k.startswith("temperature_")]
        if job["kind"] == "lora" and hasattr(model.encoder, "merge_and_unload"):
            model.encoder = model.encoder.merge_and_unload()
        model.to(device)
        model.eval()

        arrays: Dict[str, np.ndarray] = {}
        for sname, recs in splits.items():
            cl, pl, rl = infer_split(
                model,
                tok,
                recs,
                device=device,
                max_len=max_len,
                ablation_mode=ablation_mode,
                batch_size=args.batch_size,
            )
            arrays[f"{sname}__cat"] = cl.astype(np.float32)
            arrays[f"{sname}__prio"] = pl.astype(np.float32)
            arrays[f"{sname}__risk"] = rl.astype(np.float32)

        np.savez_compressed(out_npz, **arrays)
        temp_after = get_gpu_temp_c() if use_cuda else None
        dt = round(time.perf_counter() - t0, 2)
        entry = {
            "tag": tag,
            "family": job["family"],
            "seed": job["seed"],
            "encoder_key": ek,
            "kind": job["kind"],
            "fusion_type": fusion_type,
            "ablation_mode": ablation_mode,
            "max_len": max_len,
            "temperature_cat": round(t_cat, 6),
            "temperature_prio": round(t_prio, 6),
            "checkpoint_path": ckpt_path.relative_to(ROOT).as_posix(),
            "missing_unexpected_summary": {"missing_non_base_non_temp": len(non_temp_missing), "unexpected": len(unexpected)},
            "elapsed_sec": dt,
            "gpu_temp_before_c": temp_before,
            "gpu_temp_after_c": temp_after,
            "npz_file": out_npz.name,
        }
        meta_log.append(entry)
        existing_meta[tag] = entry
        meta_path.write_text(
            json.dumps(
                {
                    "schema_version": "logit_extraction_manifest_v1",
                    "device": str(device),
                    "torch_version": torch.__version__,
                    "entries": list(existing_meta.values()),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(
            f"[{idx}/{len(jobs)}] OK {tag} | {dt:.1f}s | T_cat={t_cat:.3f} | "
            f"miss={len(non_temp_missing)} unexp={len(unexpected)} | GPU {temp_before}->{temp_after}C",
            flush=True,
        )

        del model, enc, blob, sd
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()

    print(f"Extraction finished: {len(existing_meta)} total cached checkpoints in {CACHE_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
