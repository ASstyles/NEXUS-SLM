#!/usr/bin/env python3
"""Fast 1-epoch / micro-step GPU smoke test on RTX 2050 4GB VRAM.

Checks VRAM, step time, projected epoch time, and GPU temperature for cached
multilingual encoders using refs/main snapshots offline (local_files_only=True).
"""

from __future__ import annotations

import gc
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

CACHE_HUB = Path("C:/Users/avira/.cache/huggingface/hub")
OUT_PATH = Path(__file__).resolve().parents[2] / "evidence" / "multilingual_closure" / "gpu_smoke_test.json"

CANDIDATES = [
    ("distilbert/distilbert-base-multilingual-cased", "models--distilbert--distilbert-base-multilingual-cased"),
    ("google/muril-base-cased", "models--google--muril-base-cased"),
    ("l3cube-pune/hing-roberta", "models--l3cube-pune--hing-roberta"),
    ("FacebookAI/xlm-roberta-base", "models--FacebookAI--xlm-roberta-base"),
]


def gpu_temp_and_mem() -> Dict[str, Any]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free,memory.used,temperature.gpu,power.draw", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        ).strip()
        parts = [p.strip() for p in out.split(",")]
        return {
            "name": parts[0],
            "mem_total_mib": float(parts[1]),
            "mem_free_mib": float(parts[2]),
            "mem_used_mib": float(parts[3]),
            "temp_c": float(parts[4]),
            "power_w": parts[5] if len(parts) > 5 else None,
        }
    except Exception as exc:
        return {"error": str(exc)}


def resolve_main_snapshot(folder_name: str) -> Dict[str, str]:
    d = CACHE_HUB / folder_name
    rev = (d / "refs" / "main").read_text(encoding="utf-8").strip()
    snap = d / "snapshots" / rev
    return {"revision": rev, "snapshot_path": str(snap)}


def smoke_one(repo_id: str, folder_name: str, batch_size: int = 8, max_len: int = 128, n_steps: int = 10, n_train_samples: int = 3009) -> Dict[str, Any]:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    info = resolve_main_snapshot(folder_name)
    snap = info["snapshot_path"]
    t0 = time.perf_counter()
    res: Dict[str, Any] = {
        "repo_id": repo_id,
        "revision": info["revision"],
        "snapshot_path": snap,
        "batch_size": batch_size,
        "max_len": max_len,
        "gpu_before": gpu_temp_and_mem(),
    }
    try:
        tok = AutoTokenizer.from_pretrained(snap, local_files_only=True, use_fast=True)
        cfg = AutoConfig.from_pretrained(snap, local_files_only=True)
        enc = AutoModel.from_pretrained(snap, local_files_only=True)
        head = nn.Linear(cfg.hidden_size, 14)
        enc.to("cuda")
        head.to("cuda")
        enc.train()
        n_params = sum(p.numel() for p in enc.parameters())
        res["total_params"] = int(n_params)
        res["hidden_size"] = int(cfg.hidden_size)
        res["num_hidden_layers"] = int(getattr(cfg, "num_hidden_layers", -1))

        opt = torch.optim.AdamW(list(enc.parameters()) + list(head.parameters()), lr=3e-5)
        scaler = torch.amp.GradScaler("cuda", enabled=True)

        # Realistic multilingual batch
        texts = [
            "मेरा पार्सल पिछले पांच दिनों से एक ही हब पर अटका हुआ है।",
            "paisa kat gya h order confirm nhi hua pls refund krdo urgent",
            "My corporate card was double charged twice for invoice #INV-9921 after downgrade.",
            "Tried checkout 3x with Mastercard, keeps throwing 3DS timeout after SMS approval.",
        ] * ((batch_size + 3) // 4)
        texts = texts[:batch_size]
        batch = tok(texts, padding="max_length", truncation=True, max_length=max_len, return_tensors="pt").to("cuda")
        labels = torch.randint(0, 14, (batch_size,), device="cuda")

        # Warmup 2 steps
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = enc(**batch).last_hidden_state[:, 0, :]
                logits = head(out)
                loss = nn.functional.cross_entropy(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        t_step0 = time.perf_counter()
        for _ in range(n_steps):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = enc(**batch).last_hidden_state[:, 0, :]
                logits = head(out)
                loss = nn.functional.cross_entropy(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t_step0
        step_ms = (elapsed / n_steps) * 1000.0
        steps_per_epoch = n_train_samples / batch_size
        est_epoch_s = steps_per_epoch * (elapsed / n_steps)

        res.update({
            "status": "OK",
            "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
            "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / (1024 ** 2), 1),
            "avg_step_ms": round(step_ms, 2),
            "est_epoch_s_for_3009": round(est_epoch_s, 1),
            "est_6ep_1seed_min": round(est_epoch_s * 6 / 60.0, 2),
            "est_6ep_5seed_min": round(est_epoch_s * 6 * 5 / 60.0, 2),
            "total_smoke_s": round(time.perf_counter() - t0, 2),
            "gpu_after": gpu_temp_and_mem(),
        })
        del opt, scaler, enc, head, batch, labels, out, logits, loss
    except Exception as exc:
        res["status"] = "ERROR"
        res["error"] = str(exc)
        res["gpu_after"] = gpu_temp_and_mem()
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main() -> None:
    print("CUDA available:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    results: List[Dict[str, Any]] = []
    # Test distilbert bs=8 and bs=16, muril bs=4 and bs=8, hing-roberta bs=4
    configs = [
        ("distilbert/distilbert-base-multilingual-cased", "models--distilbert--distilbert-base-multilingual-cased", 8, 128),
        ("google/muril-base-cased", "models--google--muril-base-cased", 4, 128),
        ("l3cube-pune/hing-roberta", "models--l3cube-pune--hing-roberta", 4, 128),
    ]
    for repo_id, folder, bs, ml in configs:
        print(f"Smoke testing {repo_id} (bs={bs}, max_len={ml}, fp16)...")
        r = smoke_one(repo_id, folder, batch_size=bs, max_len=ml, n_steps=10)
        results.append(r)
        print(json.dumps({k: v for k, v in r.items() if k not in ("snapshot_path", "gpu_before", "gpu_after")}, indent=2))
        if isinstance(r.get("gpu_after"), dict):
            print("  GPU after:", r["gpu_after"])

    payload = {
        "torch_version": torch.__version__,
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "results": results,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("Saved:", OUT_PATH)


if __name__ == "__main__":
    main()
