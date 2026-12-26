"""GPU preflight, sequential GPU job queue, meaning-preserving augmentation, and resumable training."""

from __future__ import annotations

import logging
import math
import random
import re
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts.kaggle_closure.checkpoint_manager import (
    CheckpointEntry,
    CheckpointManager,
    atomic_torch_save,
    config_fingerprint,
)

logger = logging.getLogger(__name__)

# Immutable revision-pinned candidate registry (override only after verifying commit SHA on Hugging Face).
CANDIDATE_MODELS: dict[str, dict[str, Any]] = {
    "muril_cls": {"repo": "google/muril-base-cased", "approx_params_m": 238, "min_full_ft_vram_gb": 10.0},
    "indicbert_v2_cls": {"repo": "ai4bharat/IndicBERTv2-MLM-only", "approx_params_m": 278, "min_full_ft_vram_gb": 12.0},
    "hing_roberta_cls": {"repo": "l3cube-pune/hing-roberta", "approx_params_m": 125, "min_full_ft_vram_gb": 8.0},
    "xlmr_cls": {"repo": "FacebookAI/xlm-roberta-base", "approx_params_m": 278, "min_full_ft_vram_gb": 12.0},
    "distil_mbert_cls": {"repo": "distilbert/distilbert-base-multilingual-cased", "approx_params_m": 135, "min_full_ft_vram_gb": 6.0},
}

# Safety-critical tokens that must NEVER be distorted by augmentation.
_SAFETY_PROTECT_RE = re.compile(
    r"\b(?:fraud|scam|unauthorized|stolen|hacked|otp|cvv|pin|password|phishing|dhoka|chori|thagi|police|legal|gdpr|hack)\b",
    re.IGNORECASE,
)


@dataclass
class GPUJob:
    """Single GPU experiment job serialized through GPUJobQueue."""

    job_id: str
    model_key: str
    seed: int
    estimated_vram_gb: float
    fn: Callable[[], dict[str, Any]]
    metadata: dict[str, Any] = field(default_factory=dict)


class GPUJobQueue:
    """Strict sequential GPU queue preventing concurrent full fine-tuning OOM contention."""

    def __init__(self, *, max_parallel_per_gpu: int = 1) -> None:
        if max_parallel_per_gpu != 1:
            raise ValueError("Shared GPU queue must serialize full fine-tuning jobs (max_parallel_per_gpu=1).")
        self._queue: deque[GPUJob] = deque()
        self.history: list[dict[str, Any]] = []

    def enqueue(self, job: GPUJob) -> None:
        self._queue.append(job)

    def pending_count(self) -> int:
        return len(self._queue)

    def run_all(self, *, stop_on_error: bool = False) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        while self._queue:
            job = self._queue.popleft()
            started = time.perf_counter()
            ts_start = datetime.now(timezone.utc).isoformat()
            try:
                out = job.fn()
                status = "COMPLETED"
                err = None
            except Exception as exc:
                out = {}
                status = "FAILED"
                err = f"{type(exc).__name__}: {exc}"
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if stop_on_error:
                    rec = {
                        "job_id": job.job_id,
                        "model_key": job.model_key,
                        "seed": job.seed,
                        "status": status,
                        "error": err,
                        "start_utc": ts_start,
                        "end_utc": datetime.now(timezone.utc).isoformat(),
                        "duration_s": round(time.perf_counter() - started, 3),
                        "result": out,
                    }
                    self.history.append(rec)
                    results.append(rec)
                    raise
            rec = {
                "job_id": job.job_id,
                "model_key": job.model_key,
                "seed": job.seed,
                "status": status,
                "error": err,
                "start_utc": ts_start,
                "end_utc": datetime.now(timezone.utc).isoformat(),
                "duration_s": round(time.perf_counter() - started, 3),
                "result": out,
            }
            self.history.append(rec)
            results.append(rec)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return results


class FocalLoss(nn.Module):
    """Multi-class focal loss with optional class weights and label smoothing."""

    weight: torch.Tensor | None

    def __init__(
        self,
        *,
        gamma: float = 2.0,
        weight: torch.Tensor | None = None,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.gamma = float(gamma)
        self.label_smoothing = float(label_smoothing)
        self.register_buffer("weight", weight)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        w = self.weight if isinstance(self.weight, torch.Tensor) else None
        ce = F.cross_entropy(
            logits,
            targets,
            weight=w,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )
        pt = torch.exp(-F.cross_entropy(logits, targets, reduction="none"))
        loss = ((1.0 - pt).clamp_min(1e-6) ** self.gamma) * ce
        return loss.mean()


def build_discriminative_optimizer_groups(
    model: nn.Module,
    *,
    head_lr: float = 2e-4,
    encoder_lr: float = 2e-5,
    layer_decay: float = 0.95,
    weight_decay: float = 0.01,
) -> list[dict[str, Any]]:
    """Build layer-wise discriminative learning-rate parameter groups."""
    no_decay = ("bias", "LayerNorm.weight", "layernorm.weight", "norm.weight")
    groups: list[dict[str, Any]] = []
    layer_pat = re.compile(r"\.layer\.(\d+)\.")
    max_layer = 0
    for name, _ in model.named_parameters():
        m = layer_pat.search(name)
        if m:
            max_layer = max(max_layer, int(m.group(1)))

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        wd = 0.0 if any(nd in name for nd in no_decay) else weight_decay
        m = layer_pat.search(name)
        if m:
            depth = max_layer - int(m.group(1))
            lr = encoder_lr * (layer_decay ** depth)
        elif "embeddings" in name:
            lr = encoder_lr * (layer_decay ** (max_layer + 1))
        elif "encoder" in name or "transformer" in name:
            lr = encoder_lr
        else:
            lr = head_lr
        groups.append({"params": [param], "lr": lr, "weight_decay": wd})
    return groups


def safe_hinglish_spell_variant(text: str, seed: int = 42) -> str:
    """Apply conservative meaning-preserving spelling normalization/variation for non-safety rows."""
    if _SAFETY_PROTECT_RE.search(text or ""):
        return text
    rng = random.Random(seed)
    swaps = (
        ("nahi", "nahin"),
        ("please", "pls"),
        ("karna", "krna"),
        ("mera", "mra"),
        ("refund", "refund"),
    )
    out = text
    applied = False
    for src, dst in swaps:
        pat = re.compile(rf"\b{src}\b", re.IGNORECASE)
        if pat.search(out) and rng.random() < 0.35:
            out = pat.sub(dst, out, count=1)
            applied = True
    return out if applied else text


def select_training_strategy(free_vram_gb: float, model_key: str) -> dict[str, Any]:
    """Recommend full FT vs memory-efficient gradient checkpointing vs frozen-encoder head honestly."""
    spec = CANDIDATE_MODELS.get(model_key, {"min_full_ft_vram_gb": 12.0})
    min_vram = float(spec["min_full_ft_vram_gb"])
    if free_vram_gb >= min_vram:
        return {
            "mode": "full_fine_tuning",
            "batch_size": 16 if free_vram_gb >= 14.0 else 8,
            "grad_accum_steps": 2 if free_vram_gb >= 14.0 else 4,
            "gradient_checkpointing": free_vram_gb < 15.0,
            "compromise_note": None,
        }
    if free_vram_gb >= 6.0:
        return {
            "mode": "full_fine_tuning_memory_efficient",
            "batch_size": 4,
            "grad_accum_steps": 8,
            "gradient_checkpointing": True,
            "compromise_note": f"Reduced micro-batch + gradient checkpointing ({free_vram_gb:.2f} GB < {min_vram:.1f} GB ideal).",
        }
    return {
        "mode": "frozen_encoder_or_linear_head_only",
        "batch_size": 8,
        "grad_accum_steps": 4,
        "gradient_checkpointing": True,
        "compromise_note": (
            f"GPU VRAM ({free_vram_gb:.2f} GB) insufficient for full fine-tuning of {model_key} "
            f"(requires ~{min_vram:.1f} GB). Do NOT relabel frozen-encoder probes as full fine-tuning."
        ),
    }


def run_gpu_preflight(checkpoint_dir: Path, *, seed: int = 42) -> dict[str, Any]:
    """Run real forward/backward/VRAM/speed/checkpoint-recovery probe on the actual assigned device."""
    torch.manual_seed(seed)
    cuda_ok = torch.cuda.is_available()
    device = torch.device("cuda:0" if cuda_ok else "cpu")
    free_gb = 0.0
    total_gb = 0.0
    gpu_name = "cpu"
    precision = "fp32"
    if cuda_ok:
        props = torch.cuda.get_device_properties(0)
        gpu_name = props.name
        free_b, total_b = torch.cuda.mem_get_info(0)
        free_gb = round(free_b / (1024**3), 3)
        total_gb = round(total_b / (1024**3), 3)
        cap = torch.cuda.get_device_capability(0)
        precision = (
            "bf16"
            if (cap[0] >= 8 and torch.cuda.is_bf16_supported())
            else ("fp16_gradscaler" if cap[0] >= 7 else "fp32")
        )
        torch.cuda.reset_peak_memory_stats(0)

    # Lightweight probe network testing forward, backward, optimizer step, atomic checkpoint save & reload.
    model = nn.Sequential(nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 14)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=5)
    x = torch.randn(32, 256, device=device)
    y = torch.randint(0, 14, (32,), device=device)
    criterion = FocalLoss(gamma=2.0, label_smoothing=0.05).to(device)

    t0 = time.perf_counter()
    if cuda_ok and precision in ("fp16_gradscaler", "bf16"):
        amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            loss = criterion(model(x), y)
    else:
        loss = criterion(model(x), y)
    loss.backward()
    opt.step()
    sched.step()
    if cuda_ok:
        torch.cuda.synchronize()
    step_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    peak_vram_mb = round(torch.cuda.max_memory_allocated(0) / (1024**2), 2) if cuda_ok else 0.0
    probe_ckpt = checkpoint_dir / "preflight_probe.pt"
    ckpt_sha = atomic_torch_save(
        probe_ckpt,
        {
            "model_state": model.state_dict(),
            "optimizer_state": opt.state_dict(),
            "scheduler_state": sched.state_dict(),
            "epoch": 0,
            "global_step": 1,
        },
    )
    reloaded = torch.load(probe_ckpt, map_location="cpu", weights_only=True)
    recovery_ok = (
        int(reloaded.get("global_step", -1)) == 1
        and "optimizer_state" in reloaded
        and "scheduler_state" in reloaded
    )
    try:
        probe_ckpt.unlink()
    except OSError:
        pass

    strategies = {mk: select_training_strategy(free_gb if cuda_ok else 0.0, mk) for mk in CANDIDATE_MODELS}
    return {
        "schema_version": "gpu_preflight_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "cuda_available": cuda_ok,
        "device": str(device),
        "gpu_name": gpu_name,
        "total_vram_gb": total_gb,
        "free_vram_gb": free_gb,
        "precision_policy": precision,
        "probe_loss": round(float(loss.detach().cpu().item()), 6),
        "probe_loss_finite": bool(math.isfinite(float(loss.detach().cpu().item()))),
        "probe_step_ms": step_ms,
        "peak_vram_mb": peak_vram_mb,
        "atomic_checkpoint_sha256": ckpt_sha,
        "checkpoint_recovery_verified": recovery_ok,
        "model_strategies": strategies,
    }


def save_resumable_training_checkpoint(
    mgr: CheckpointManager,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    model_key: str,
    dataset_version: str,
    dataset_checksum: str,
    split_id: str,
    seed: int,
    model_revision: str,
    tokenizer_revision: str,
    training_config: dict[str, Any],
    epoch: int,
    global_step: int,
    val_metric: float,
    best_val_metric: float | None,
    gpu_info: dict[str, Any],
    peak_vram_mb: float | None,
    completion_status: str = "IN_PROGRESS",
) -> CheckpointEntry:
    """Persist full optimizer+scheduler state atomically and register inside checkpoint_manifest.json."""
    exp_id = mgr.make_experiment_id(
        model=model_key,
        dataset_version=dataset_version,
        dataset_checksum=dataset_checksum,
        seed=seed,
        training_config=training_config,
    )
    exp_dir = mgr.checkpoints_dir / exp_id
    state = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
        "epoch": epoch,
        "global_step": global_step,
        "val_metric": val_metric,
        "seed": seed,
        "dataset_checksum": dataset_checksum,
        "config_sha256": config_fingerprint(training_config),
    }
    last_path = exp_dir / "last.pt"
    last_sha = atomic_torch_save(last_path, state)
    is_best = best_val_metric is None or val_metric > best_val_metric
    best_path_str: str | None = None
    best_sha: str | None = None
    new_best = val_metric if is_best else best_val_metric
    if is_best:
        best_path = exp_dir / "best.pt"
        best_sha = atomic_torch_save(best_path, state)
        best_path_str = str(best_path)
    else:
        existing = mgr.load_manifest()["experiments"].get(exp_id, {})
        best_path_str = existing.get("best_checkpoint_path")
        best_sha = existing.get("best_checkpoint_sha256")

    entry = CheckpointEntry(
        experiment_id=exp_id,
        model=model_key,
        dataset_version=dataset_version,
        dataset_checksum=dataset_checksum,
        split_id=split_id,
        seed=seed,
        model_revision=model_revision,
        tokenizer_revision=tokenizer_revision,
        config_sha256=config_fingerprint(training_config),
        training_config=training_config,
        has_optimizer_state=True,
        has_scheduler_state=scheduler is not None,
        epoch=epoch,
        global_step=global_step,
        best_val_metric=new_best,
        best_checkpoint_path=best_path_str,
        best_checkpoint_sha256=best_sha,
        last_checkpoint_path=str(last_path),
        last_checkpoint_sha256=last_sha,
        gpu_info=gpu_info,
        peak_vram_mb=peak_vram_mb,
        completion_status=completion_status,
        updated_at_utc=datetime.now(timezone.utc).isoformat(),
    )
    mgr.register(entry)
    return entry
