"""Integrity-verified classical TF-IDF baseline inference engine for NEXUS-SLM.

Loads a checksum-verified scikit-learn pipeline (`model.joblib` + `manifest.json`)
only after verifying SHA-256 integrity. Fails explicitly on missing/corrupt artifacts
so serving never silently pretends a trained model is loaded.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np

from src.inference.rules import detect_language
from src.utils.constants import CATEGORIES, PRIORITIES
from src.utils.logger import get_logger

logger = get_logger(__name__)


class ClassicalArtifactError(RuntimeError):
    """Raised when a classical baseline artifact is missing, invalid, or fails SHA-256 check."""


@dataclass
class ClassicalPrediction:
    category: str
    priority: str
    language: str
    confidence: Optional[float]
    requires_human: bool
    latency_ms: float
    raw_output: str
    is_valid: bool = True
    raw_parsed: Dict[str, Any] = field(default_factory=dict)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _apply_temperature(logits_or_probs: np.ndarray, temperature: float, is_probs: bool) -> np.ndarray:
    t = max(float(temperature), 1e-3)
    arr = np.asarray(logits_or_probs, dtype=np.float64)
    if is_probs:
        clipped = np.clip(arr, 1e-12, 1.0)
        logp = np.log(clipped) / t
    else:
        logp = arr / t
    logp = logp - np.max(logp)
    exp_v = np.exp(logp)
    return exp_v / np.sum(exp_v)


class ClassicalBaselineInferenceEngine:
    """Serving wrapper for checksum-verified calibrated TF-IDF classical baselines."""

    def __init__(
        self,
        bundle: Dict[str, Any],
        manifest: Dict[str, Any],
        artifact_dir: Path,
        model_version: str,
        model_hash: str,
    ) -> None:
        self.cat_pipeline = bundle["category_pipeline"]
        self.prio_pipeline = bundle["priority_pipeline"]
        self.cat_classes: List[str] = [str(c) for c in bundle["category_classes"]]
        self.prio_classes: List[str] = [str(c) for c in bundle["priority_classes"]]
        self.temp_cat: float = float(manifest.get("temperature_category", 1.0))
        self.temp_prio: float = float(manifest.get("temperature_priority", 1.0))
        self.manifest = manifest
        self.artifact_dir = artifact_dir
        self.model_version = model_version
        self.model_hash = model_hash
        self.encoder_repo = str(manifest.get("algorithm", "tfidf_word_char_logreg"))
        self.precision_mode = "float64_cpu_sklearn"
        self.inference_mode = "classical_baseline"
        self.inference_backend = f"trained_classical_{self.encoder_repo}"
        self.is_trained_model = True

    @classmethod
    def from_artifact_dir(
        cls,
        artifact_dir: Path | str,
        version_name: Optional[str] = None,
        max_model_bytes: int = 256 * 1024 * 1024,
    ) -> "ClassicalBaselineInferenceEngine":
        d = Path(artifact_dir)
        manifest_path = d / "manifest.json"
        if not manifest_path.exists():
            raise ClassicalArtifactError(f"Missing classical baseline manifest: {manifest_path}")

        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ClassicalArtifactError(f"Invalid manifest JSON at {manifest_path}: {exc}") from exc

        model_file = d / str(manifest.get("artifact_filename", "model.joblib"))
        expected_sha = str(manifest.get("artifact_sha256", "")).strip().lower()
        if not model_file.exists():
            raise ClassicalArtifactError(f"Missing classical baseline artifact: {model_file}")
        if len(expected_sha) != 64:
            raise ClassicalArtifactError(f"Manifest lacks valid 64-hex artifact_sha256: {manifest_path}")
        if model_file.stat().st_size > max_model_bytes:
            raise ClassicalArtifactError(
                f"Classical artifact exceeds max_model_bytes ({model_file.stat().st_size} > {max_model_bytes})"
            )

        actual_sha = _sha256_file(model_file)
        if actual_sha != expected_sha:
            raise ClassicalArtifactError(
                f"SHA-256 mismatch for {model_file}: expected {expected_sha}, got {actual_sha}"
            )

        try:
            bundle = joblib.load(model_file)
        except Exception as exc:
            raise ClassicalArtifactError(f"Failed to load joblib artifact {model_file}: {exc}") from exc

        for req_key in ("category_pipeline", "priority_pipeline", "category_classes", "priority_classes"):
            if req_key not in bundle:
                raise ClassicalArtifactError(f"Classical artifact missing required key '{req_key}'")

        ver = version_name or str(manifest.get("model_version", "nexus-classical-tfidf-v5"))
        logger.info(
            "Loaded checksum-verified classical baseline '%s' (%s, sha256=%s..., corpus=%s, license_status=%s)",
            ver,
            manifest.get("algorithm"),
            actual_sha[:12],
            manifest.get("training_corpus"),
            manifest.get("distribution_status"),
        )
        return cls(
            bundle=bundle,
            manifest=manifest,
            artifact_dir=d,
            model_version=ver,
            model_hash=actual_sha,
        )

    def _predict_probs(self, pipeline: Any, text: str, temp: float) -> tuple[np.ndarray, bool]:
        if hasattr(pipeline, "predict_proba"):
            raw = pipeline.predict_proba([text])[0]
            probs = _apply_temperature(raw, temp, is_probs=True)
            return probs, True
        scores = pipeline.decision_function([text])[0]
        if np.ndim(scores) == 0:
            scores = np.array([-float(scores), float(scores)])
        probs = _apply_temperature(scores, temp, is_probs=False)
        return probs, False

    def predict(self, text: str) -> ClassicalPrediction:
        t0 = time.perf_counter()
        lang = detect_language(text)
        try:
            cat_probs, _ = self._predict_probs(self.cat_pipeline, text, self.temp_cat)
            prio_probs, _ = self._predict_probs(self.prio_pipeline, text, self.temp_prio)
            if not (np.all(np.isfinite(cat_probs)) and np.all(np.isfinite(prio_probs))):
                raise ValueError("non-finite probabilities from classical pipeline")

            cat_idx = int(np.argmax(cat_probs))
            prio_idx = int(np.argmax(prio_probs))
            cat = self.cat_classes[cat_idx]
            prio = self.prio_classes[prio_idx]
            conf = float(cat_probs[cat_idx])
            if not math.isfinite(conf) or not (0.0 <= conf <= 1.0):
                raise ValueError(f"invalid confidence value: {conf}")
            if cat not in CATEGORIES or prio not in PRIORITIES:
                raise ValueError(f"unexpected predicted label(s): cat={cat}, prio={prio}")

            lat_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            raw_obj = {
                "category": cat,
                "priority": prio,
                "language": lang,
                "confidence": round(conf, 4),
                "backend": self.inference_backend,
            }
            return ClassicalPrediction(
                category=cat,
                priority=prio,
                language=lang,
                confidence=round(conf, 4),
                requires_human=False,
                latency_ms=lat_ms,
                raw_output=json.dumps(raw_obj),
                is_valid=True,
                raw_parsed={
                    "_raw_category": cat,
                    "_raw_priority": prio,
                    "_raw_language": lang,
                    "_calibrated_confidence": round(conf, 4),
                    "_priority_confidence": round(float(prio_probs[prio_idx]), 4),
                    "_training_corpus": self.manifest.get("training_corpus"),
                    "_distribution_status": self.manifest.get("distribution_status"),
                },
            )
        except Exception as exc:
            lat_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            logger.warning("Classical baseline inference failed cleanly: %s: %s", type(exc).__name__, exc)
            return ClassicalPrediction(
                category="general_query",
                priority="medium",
                language=lang,
                confidence=None,
                requires_human=True,
                latency_ms=lat_ms,
                raw_output=json.dumps({"error": type(exc).__name__}),
                is_valid=False,
                raw_parsed={},
            )
