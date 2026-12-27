"""Model registry for versioning, lifecycle state transitions, artifact hashing, and governance gates."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.utils.hashing import sha256_raw
from src.utils.logger import get_logger

logger = get_logger(__name__)

MODEL_LIFECYCLE_STATES: Tuple[str, ...] = (
    "REGISTERED",
    "EXPERIMENTAL",
    "EVALUATED",
    "CANDIDATE",
    "APPROVED",
    "REJECTED",
    "ARCHIVED",
)

ALLOWED_LIFECYCLE_TRANSITIONS: Dict[str, Tuple[str, ...]] = {
    "REGISTERED": ("EXPERIMENTAL", "EVALUATED", "REJECTED", "ARCHIVED"),
    "EXPERIMENTAL": ("EVALUATED", "REJECTED", "ARCHIVED"),
    "EVALUATED": ("CANDIDATE", "REJECTED", "ARCHIVED"),
    "CANDIDATE": ("APPROVED", "REJECTED", "ARCHIVED"),
    "APPROVED": ("ARCHIVED",),
    "REJECTED": ("ARCHIVED", "EXPERIMENTAL"),
    "ARCHIVED": ("CANDIDATE",),
}

LEGACY_STATUS_TO_LIFECYCLE: Dict[str, str] = {
    "registered": "REGISTERED",
    "experimental": "EXPERIMENTAL",
    "evaluated": "EVALUATED",
    "candidate": "CANDIDATE",
    "staged": "CANDIDATE",
    "approved": "APPROVED",
    "active": "APPROVED",
    "production": "APPROVED",
    "rejected": "REJECTED",
    "retired": "ARCHIVED",
    "archived": "ARCHIVED",
    "legacy_fallback": "ARCHIVED",
}


class ModelRegistry:
    """Tracks model versions, SHA-256 hashes, lifecycle states, evaluation metrics, and promotion gates."""

    def __init__(self, registry_path: str = "models/registry.json"):
        self.registry_path = Path(registry_path)
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_registry()

    def _ensure_registry(self) -> None:
        if not self.registry_path.exists():
            with open(self.registry_path, "w", encoding="utf-8") as f:
                json.dump([], f, indent=2)

    def _save_models(self, models: List[Dict[str, Any]]) -> None:
        tmp_path = self.registry_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(models, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_path, self.registry_path)

    def _calculate_dir_hash(self, directory_path: Path) -> str:
        """Calculates a deterministic streaming SHA-256 hash of directory files or file."""
        hasher = hashlib.sha256()
        if not directory_path.exists():
            fallback_h = hashlib.sha256(str(directory_path).encode()).hexdigest()
            return f"sha256_{fallback_h}"

        if directory_path.is_file():
            return f"sha256_{sha256_raw(directory_path)}"

        for file_path in sorted(directory_path.glob("**/*")):
            if file_path.is_file():
                hasher.update(file_path.name.encode())
                with open(file_path, "rb") as f:
                    for chunk in iter(lambda: f.read(65536), b""):
                        hasher.update(chunk)
        return f"sha256_{hasher.hexdigest()}"

    def list_models(self) -> List[Dict[str, Any]]:
        """Returns all registered model versions."""
        try:
            with open(self.registry_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []

    def get_model(self, version: str) -> Optional[Dict[str, Any]]:
        """Retrieves record for specific version tag."""
        models = self.list_models()
        for m in models:
            if m.get("version") == version:
                return m
        return None

    @staticmethod
    def get_lifecycle_state(model_record: Dict[str, Any]) -> str:
        """Resolve standardized lifecycle state with backward-compatible fallback mapping."""
        explicit = str(model_record.get("lifecycle_state") or "").strip().upper()
        if explicit in MODEL_LIFECYCLE_STATES:
            return explicit
        raw = str(
            model_record.get("status")
            or model_record.get("lifecycle_stage")
            or model_record.get("deployment_status")
            or "EXPERIMENTAL"
        ).strip().lower()
        return LEGACY_STATUS_TO_LIFECYCLE.get(raw, "EXPERIMENTAL")

    @staticmethod
    def evaluate_promotion_eligibility(
        model_record: Dict[str, Any],
        *,
        all_five_seeds_complete: bool = False,
        human_eval_verified: bool = False,
        shadow_pilot_verified: bool = False,
        checksums_verified: bool = True,
    ) -> Tuple[bool, List[str]]:
        """Enforce MODEL_PROMOTION_POLICY.md criteria before allowing APPROVED state."""
        reasons: List[str] = []
        state = ModelRegistry.get_lifecycle_state(model_record)
        if state in {"REJECTED", "ARCHIVED"}:
            reasons.append(f"lifecycle_state_is_{state.lower()}")

        gates = model_record.get("promotion_gates") or {}
        if gates:
            for gname, passed in gates.items():
                if passed is False:
                    reasons.append(f"gate_failed:{gname}")

        if not checksums_verified:
            reasons.append("artifact_checksum_verification_failed")
        if not all_five_seeds_complete:
            reasons.append("G7_five_seed_reproducibility_incomplete")
        if not human_eval_verified:
            reasons.append("G8_independent_human_eval_n300_pending")
        if not shadow_pilot_verified:
            reasons.append("G8_authorized_production_shadow_pilot_pending")

        eval_res = model_record.get("evaluation_results") or {}
        if not eval_res:
            reasons.append("missing_evaluation_results")

        return len(reasons) == 0, reasons

    def register_model(
        self,
        version: str,
        base_model_name: str,
        adapter_path: str,
        dataset_version: str = "dataset_v1",
        quantization: str = "4bit",
        training_config: Optional[Dict[str, Any]] = None,
        evaluation_results: Optional[Dict[str, Any]] = None,
        deployment_status: str = "STAGED",
        lifecycle_state: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Registers or updates a model version in the registry cleanly."""
        models = self.list_models()
        p = Path(adapter_path)
        model_hash = self._calculate_dir_hash(p)
        resolved_state = (
            lifecycle_state.strip().upper()
            if lifecycle_state
            else LEGACY_STATUS_TO_LIFECYCLE.get(deployment_status.strip().lower(), "REGISTERED")
        )
        if resolved_state not in MODEL_LIFECYCLE_STATES:
            raise ValueError(f"Unsupported lifecycle_state '{resolved_state}'. Must be one of {MODEL_LIFECYCLE_STATES}.")

        record: Dict[str, Any] = {
            "version": version,
            "lifecycle_state": resolved_state,
            "base_model": base_model_name,
            "adapter_path": str(p),
            "model_hash": model_hash,
            "dataset_version": dataset_version,
            "quantization": quantization,
            "training_config": training_config or {},
            "evaluation_results": evaluation_results or {},
            "deployment_status": deployment_status,
            "registered_at": datetime.now(timezone.utc).isoformat(),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }

        if deployment_status == "ACTIVE":
            for m in models:
                if m.get("deployment_status") == "ACTIVE" and m["version"] != version:
                    m["deployment_status"] = "ARCHIVED"
                    m["lifecycle_state"] = "ARCHIVED"

        existing_idx = next((i for i, m in enumerate(models) if m["version"] == version), None)
        if existing_idx is not None:
            models[existing_idx] = record
        else:
            models.append(record)

        self._save_models(models)
        logger.info("Model %s registered (state=%s, status=%s, hash=%s...)", version, resolved_state, deployment_status, model_hash[:10])
        return record

    def transition_lifecycle_state(
        self,
        version: str,
        target_state: str,
        *,
        all_five_seeds_complete: bool = False,
        human_eval_verified: bool = False,
        shadow_pilot_verified: bool = False,
        checksums_verified: bool = True,
    ) -> Dict[str, Any]:
        """Validate and transition a registered model's lifecycle state without bypassing promotion gates."""
        target = target_state.strip().upper()
        if target not in MODEL_LIFECYCLE_STATES:
            raise ValueError(f"Unsupported target_state '{target}'. Must be one of {MODEL_LIFECYCLE_STATES}.")

        models = self.list_models()
        idx = next((i for i, m in enumerate(models) if m.get("version") == version), None)
        if idx is None:
            raise KeyError(f"Model version '{version}' not registered.")

        rec = models[idx]
        current = self.get_lifecycle_state(rec)
        if target != current and target not in ALLOWED_LIFECYCLE_TRANSITIONS.get(current, ()):
            raise ValueError(
                f"Invalid lifecycle transition '{current}' -> '{target}' for '{version}'."
            )

        if target == "APPROVED":
            eligible, reasons = self.evaluate_promotion_eligibility(
                rec,
                all_five_seeds_complete=all_five_seeds_complete,
                human_eval_verified=human_eval_verified,
                shadow_pilot_verified=shadow_pilot_verified,
                checksums_verified=checksums_verified,
            )
            if not eligible:
                raise PermissionError(
                    f"Promotion to APPROVED blocked for '{version}' by MODEL_PROMOTION_POLICY.md: {reasons}"
                )
            for other in models:
                if other.get("version") != version and self.get_lifecycle_state(other) == "APPROVED":
                    other["lifecycle_state"] = "ARCHIVED"

        rec["lifecycle_state"] = target
        rec["updated_at"] = datetime.now(timezone.utc).isoformat()
        models[idx] = rec
        self._save_models(models)
        return rec

    def set_active_version(self, version: str) -> bool:
        """Switches active rollback runtime pointer without bypassing APPROVED governance rules."""
        models = self.list_models()
        target = next((m for m in models if m.get("version") == version), None)
        if target is None:
            return False

        target_state = self.get_lifecycle_state(target)
        target_status = str(target.get("status", "")).strip().lower()
        is_allowed_rollback = target_status in {"legacy_fallback", "production_heuristic_fallback"}
        if target_state != "APPROVED" and not is_allowed_rollback:
            raise PermissionError(
                f"Cannot activate '{version}' (lifecycle_state={target_state}, status={target_status}): "
                "must pass MODEL_PROMOTION_POLICY.md gates and transition to APPROVED first."
            )

        for m in models:
            if m["version"] == version:
                m["deployment_status"] = "ACTIVE"
            elif m.get("deployment_status") == "ACTIVE":
                m["deployment_status"] = "ARCHIVED"

        self._save_models(models)
        logger.info("Set model version %s to ACTIVE.", version)
        return True
