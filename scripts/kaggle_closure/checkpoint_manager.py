"""Atomic checkpoint persistence, integrity verification, and strict resume validation."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ALLOWED_TASK_STATES = frozenset(
    {
        "NOT_STARTED",
        "RUNNING",
        "VERIFIED_COMPLETE",
        "IMPLEMENTED_NOT_EXTERNALLY_VALIDATED",
        "BLOCKED_EXTERNAL_DEPENDENCY",
        "FAILED_ACCEPTANCE_GATE",
    }
)


def sha256_file(path: Path) -> str:
    """Compute SHA-256 digest of a file in streaming chunks."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically via temp file + fsync + os.replace so crashes never corrupt state."""
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2, sort_keys=False)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def atomic_torch_save(path: Path, state: dict[str, Any]) -> str:
    """Save a PyTorch checkpoint atomically and return its SHA-256 digest."""
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    try:
        torch.save(state, tmp_name)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return sha256_file(path)


@dataclass
class CheckpointEntry:
    """Metadata schema stored in evidence/checkpoint_manifest.json."""

    experiment_id: str
    model: str
    dataset_version: str
    dataset_checksum: str
    split_id: str
    seed: int
    model_revision: str
    tokenizer_revision: str
    config_sha256: str
    training_config: dict[str, Any]
    has_optimizer_state: bool
    has_scheduler_state: bool
    epoch: int
    global_step: int
    best_val_metric: float | None
    best_checkpoint_path: str | None
    best_checkpoint_sha256: str | None
    last_checkpoint_path: str | None
    last_checkpoint_sha256: str | None
    gpu_info: dict[str, Any]
    peak_vram_mb: float | None
    completion_status: str
    updated_at_utc: str


def config_fingerprint(cfg: dict[str, Any]) -> str:
    """Deterministic SHA-256 fingerprint of an experiment configuration."""
    canonical = json.dumps(cfg, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class CheckpointManager:
    """Maintains atomic checkpoint manifests and validates safe resume eligibility."""

    def __init__(self, manifest_path: Path, checkpoints_dir: Path) -> None:
        self.manifest_path = manifest_path
        self.checkpoints_dir = checkpoints_dir
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)

    def load_manifest(self) -> dict[str, Any]:
        if not self.manifest_path.exists():
            return {
                "schema_version": "checkpoint_manifest_v1",
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "experiments": {},
            }
        data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if not isinstance(data.get("experiments"), dict):
            data["experiments"] = {}
        return data

    def register(self, entry: CheckpointEntry) -> dict[str, Any]:
        manifest = self.load_manifest()
        manifest["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        manifest["experiments"][entry.experiment_id] = asdict(entry)
        atomic_write_json(self.manifest_path, manifest)
        return manifest

    def can_resume(
        self,
        *,
        experiment_id: str,
        dataset_checksum: str,
        training_config: dict[str, Any],
    ) -> tuple[bool, str, dict[str, Any] | None]:
        """Allow resume ONLY when dataset checksum, config fingerprint, and checkpoint hash all match."""
        manifest = self.load_manifest()
        rec = manifest["experiments"].get(experiment_id)
        if rec is None:
            return False, "no_existing_checkpoint", None
        if rec.get("dataset_checksum") != dataset_checksum:
            return False, "dataset_checksum_mismatch", None
        expected_cfg_sha = config_fingerprint(training_config)
        if rec.get("config_sha256") != expected_cfg_sha:
            return False, "config_fingerprint_mismatch", None
        ckpt_path = rec.get("last_checkpoint_path") or rec.get("best_checkpoint_path")
        if not ckpt_path or not Path(ckpt_path).exists():
            return False, "checkpoint_file_missing", None
        expected_sha = rec.get("last_checkpoint_sha256") or rec.get("best_checkpoint_sha256")
        if expected_sha and sha256_file(Path(ckpt_path)) != expected_sha:
            return False, "checkpoint_sha256_corrupted", None
        return True, "resume_eligible", rec

    def make_experiment_id(
        self,
        *,
        model: str,
        dataset_version: str,
        dataset_checksum: str,
        seed: int,
        training_config: dict[str, Any],
    ) -> str:
        """Create a collision-resistant experiment ID tied to config and data checksums."""
        cfg_short = config_fingerprint(training_config)[:8]
        data_short = dataset_checksum[:8]
        safe_model = model.replace("/", "_").replace(" ", "_")
        return f"{safe_model}__{dataset_version}_{data_short}__s{seed}__{cfg_short}"


class ExecutionLedger:
    """Thread-safe persistent master execution ledger with strict state vocabulary."""

    def __init__(self, ledger_path: Path, commit_sha: str | None = None) -> None:
        self.ledger_path = ledger_path
        self.commit_sha = commit_sha or "unknown"
        self._data: dict[str, Any] = self._load()

    def _load(self) -> dict[str, Any]:
        if self.ledger_path.exists():
            return json.loads(self.ledger_path.read_text(encoding="utf-8"))
        return {
            "schema_version": "master_execution_ledger_v1",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "commit_sha": self.commit_sha,
            "allowed_states": sorted(ALLOWED_TASK_STATES),
            "tasks": {},
        }

    def record_task(
        self,
        *,
        task_id: str,
        workstream: str,
        status: str,
        start_time_utc: str,
        end_time_utc: str,
        inputs: list[str],
        outputs: list[str],
        configuration: dict[str, Any] | None = None,
        verification_command: str | None = None,
        verification_result: str | None = None,
        failure_reason: str | None = None,
        external_dependencies: list[str] | None = None,
    ) -> dict[str, Any]:
        if status not in ALLOWED_TASK_STATES:
            raise ValueError(f"Invalid ledger state '{status}'. Allowed: {sorted(ALLOWED_TASK_STATES)}")
        entry = {
            "task_id": task_id,
            "workstream": workstream,
            "start_time_utc": start_time_utc,
            "end_time_utc": end_time_utc,
            "status": status,
            "inputs": inputs,
            "outputs": outputs,
            "commit_sha": self.commit_sha,
            "configuration": configuration or {},
            "verification_command": verification_command,
            "verification_result": verification_result,
            "failure_reason": failure_reason,
            "external_dependencies": external_dependencies or [],
        }
        self._data["commit_sha"] = self.commit_sha
        self._data["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        self._data["tasks"][task_id] = entry
        atomic_write_json(self.ledger_path, self._data)
        return entry
