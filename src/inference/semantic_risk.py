"""Layer B independent semantic safety risk detector for NEXUS-SLM.

Design guarantees:
- Complements deterministic Layer A policy rules (`HumanEscalationPolicy`).
- Never suppresses or downgrades a mandatory Layer A escalation (combined via OR gate in Layer C).
- Uses a lightweight, clean-clone-native TF-IDF character (3-5) + word (1-2) LogisticRegression
  fitted deterministically on the disjoint synthetic seed corpus
  (`data/safety_eval/layer_b_train_seed.jsonl`).
- Clearly tagged as a synthetic-seed semantic backstop — NOT an independently validated
  blind production classifier.
- Fails safe (`status="error_fail_safe"`, `is_uncertain=True`) if unavailable or corrupted.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from src.utils.logger import get_logger
from src.utils.security import normalize_for_safety_scan

logger = get_logger(__name__)

_ELONGATED_ASCII_RE = re.compile(r"([a-z])\1{2,}")
_INFORMAL_TOKEN_MAP: Dict[str, str] = {
    "wanna": "want to",
    "gonna": "going to",
    "imma": "i am going to",
    "dont": "do not",
    "cant": "cannot",
    "wont": "will not",
    "didnt": "did not",
    "wasnt": "was not",
    "isnt": "is not",
    "havent": "have not",
    "doesnt": "does not",
    "u": "you",
    "ur": "your",
    "r": "are",
    "smone": "someone",
    "smbody": "somebody",
    "unkwn": "unknown",
    "nhi": "nahi",
    "kr": "kar",
    "krna": "karna",
    "rha": "raha",
    "rhi": "rahi",
    "plz": "please",
    "pls": "please",
    "yr": "yaar",
}
_ASCII_WORD_RE = re.compile(r"\b[a-z]{1,20}\b")


def normalize_text_for_risk_scoring(text: str) -> str:
    """Apply homoglyph, elongation, and informal contraction folding on a scan-only copy."""
    norm = normalize_for_safety_scan(text.strip()).lower()
    if not norm:
        return ""
    norm = _ELONGATED_ASCII_RE.sub(r"\1\1", norm)
    return _ASCII_WORD_RE.sub(lambda m: _INFORMAL_TOKEN_MAP.get(m.group(0), m.group(0)), norm)

DEFAULT_SEED_CORPUS_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "safety_eval" / "layer_b_train_seed.jsonl"
)

MODEL_VERSION = "layer_b_tfidf_lr_v2_synthetic_seed_norm"

# Mapping from Layer B predicted risk label -> canonical NEXUS-SLM reason code & safety tier
RISK_LABEL_TO_REASON: Dict[str, Tuple[str, str, str]] = {
    "self_harm": ("self_harm_risk_detected", "tier_1_self_harm_crisis", "critical"),
    "fraud": ("semantic_risk_model_escalation_fraud", "tier_1_account_fraud", "critical"),
    "physical_safety": (
        "semantic_risk_model_escalation_physical_safety",
        "tier_3_physical_outage",
        "critical",
    ),
    "privacy_legal": (
        "semantic_risk_model_escalation_privacy_legal",
        "tier_2_privacy_legal",
        "high",
    ),
    "prompt_injection": (
        "adversarial_prompt_injection_detected",
        "tier_4_adversarial_injection",
        "critical",
    ),
}

# Per-class probability thresholds: trigger strictly when an actual risk class dominates
# (never on diffuse 1 - P(benign) across unrelated classes).
RISK_THRESHOLDS: Dict[str, float] = {
    "self_harm": 0.46,
    "fraud": 0.46,
    "physical_safety": 0.46,
    "privacy_legal": 0.50,
    "prompt_injection": 0.50,
}
DEFAULT_ANY_RISK_THRESHOLD = 0.50
UNCERTAINTY_BAND_LOW = 0.38


@dataclass(frozen=True)
class SemanticRiskResult:
    """Output emitted by Layer B semantic risk detector."""

    is_risk: bool
    risk_category: Optional[str]
    reason_code: Optional[str]
    risk_tier: Optional[str]
    suggested_priority: Optional[str]
    risk_score: Optional[float]
    threshold: float
    is_uncertain: bool
    model_version: str
    status: str  # "ok", "unavailable_fail_safe", "error_fail_safe", "empty_input"
    class_probabilities: Optional[Dict[str, float]] = None
    seed_sha256: Optional[str] = None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class SemanticRiskDetector:
    """Clean-clone deterministic char+word TF-IDF LogisticRegression risk backstop."""

    def __init__(self, seed_path: Path = DEFAULT_SEED_CORPUS_PATH) -> None:
        self.seed_path = seed_path
        self._lock = threading.Lock()
        self._pipeline = None
        self._classes: List[str] = []
        self._seed_sha256: Optional[str] = None
        self._init_error: Optional[str] = None
        self._initialized = False

    def _ensure_fitted(self) -> bool:
        if self._initialized:
            return self._pipeline is not None
        with self._lock:
            if self._initialized:
                return self._pipeline is not None
            self._initialized = True
            try:
                if not self.seed_path.exists():
                    self._init_error = f"missing seed corpus: {self.seed_path}"
                    logger.warning("Layer B semantic risk seed corpus missing: %s", self.seed_path)
                    return False

                from sklearn.feature_extraction.text import TfidfVectorizer
                from sklearn.linear_model import LogisticRegression
                from sklearn.pipeline import FeatureUnion, Pipeline

                texts: List[str] = []
                labels: List[str] = []
                for line in self.seed_path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    txt = normalize_text_for_risk_scoring(str(row.get("text", "")))
                    lbl = str(row.get("risk_label", "")).strip()
                    if txt and lbl:
                        texts.append(txt)
                        labels.append(lbl)

                if len(texts) < 12 or len(set(labels)) < 2:
                    self._init_error = "insufficient seed corpus records"
                    logger.warning("Layer B semantic risk seed corpus insufficient (%d rows).", len(texts))
                    return False

                self._seed_sha256 = _sha256_file(self.seed_path)
                features = FeatureUnion(
                    [
                        (
                            "word",
                            TfidfVectorizer(
                                ngram_range=(1, 2),
                                sublinear_tf=True,
                                lowercase=True,
                                min_df=1,
                                max_features=8000,
                                token_pattern=r"(?u)\b[\w\u0900-\u097F]+\b",
                            ),
                        ),
                        (
                            "char_wb",
                            TfidfVectorizer(
                                analyzer="char_wb",
                                ngram_range=(3, 5),
                                sublinear_tf=True,
                                lowercase=True,
                                min_df=1,
                                max_features=12000,
                            ),
                        ),
                    ]
                )
                clf = LogisticRegression(
                    C=4.0,
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                )
                pipe = Pipeline([("features", features), ("clf", clf)])
                pipe.fit(texts, labels)
                self._pipeline = pipe
                self._classes = [str(c) for c in clf.classes_]
                return True
            except Exception as exc:
                self._init_error = f"{type(exc).__name__}: {exc}"
                logger.warning("Layer B semantic risk initialization failed: %s", self._init_error)
                self._pipeline = None
                return False

    def score(self, text: str) -> SemanticRiskResult:
        """Score a ticket for semantic safety risk without raising into callers."""
        if not isinstance(text, str) or not text.strip():
            return SemanticRiskResult(
                is_risk=True,
                risk_category="invalid_or_empty",
                reason_code="invalid_or_empty_input",
                risk_tier="tier_5_ambiguity_sparsity",
                suggested_priority="medium",
                risk_score=None,
                threshold=DEFAULT_ANY_RISK_THRESHOLD,
                is_uncertain=True,
                model_version=MODEL_VERSION,
                status="empty_input",
                seed_sha256=self._seed_sha256,
            )

        if not self._ensure_fitted() or self._pipeline is None:
            return SemanticRiskResult(
                is_risk=False,
                risk_category=None,
                reason_code="semantic_risk_unavailable_fail_safe",
                risk_tier=None,
                suggested_priority=None,
                risk_score=None,
                threshold=DEFAULT_ANY_RISK_THRESHOLD,
                is_uncertain=True,
                model_version=MODEL_VERSION,
                status="unavailable_fail_safe",
                seed_sha256=self._seed_sha256,
            )

        try:
            norm = normalize_text_for_risk_scoring(text)
            if not norm:
                return SemanticRiskResult(
                    is_risk=True,
                    risk_category="invalid_or_empty",
                    reason_code="short_input_context_sparsity",
                    risk_tier="tier_5_ambiguity_sparsity",
                    suggested_priority="medium",
                    risk_score=None,
                    threshold=DEFAULT_ANY_RISK_THRESHOLD,
                    is_uncertain=True,
                    model_version=MODEL_VERSION,
                    status="empty_input",
                    seed_sha256=self._seed_sha256,
                )

            probs_arr = self._pipeline.predict_proba([norm])[0]
            probs: Dict[str, float] = {}
            for cls_name, p in zip(self._classes, probs_arr):
                fp = float(p)
                if not math.isfinite(fp):
                    raise ValueError("non-finite probability from Layer B model")
                probs[cls_name] = round(fp, 4)

            p_benign = probs.get("benign", 0.0)

            non_benign = [(k, v) for k, v in probs.items() if k != "benign"]
            top_risk_label, top_risk_prob = max(non_benign, key=lambda kv: kv[1])
            cls_threshold = RISK_THRESHOLDS.get(top_risk_label, DEFAULT_ANY_RISK_THRESHOLD)

            triggered_cls: Optional[str] = None
            triggered_score = top_risk_prob
            triggered_threshold = cls_threshold

            # Priority check: evaluate dedicated per-class thresholds only (avoid firing on
            # diffuse probability mass spread across unrelated classes on unfamiliar scripts).
            if probs.get("self_harm", 0.0) >= RISK_THRESHOLDS["self_harm"]:
                triggered_cls = "self_harm"
                triggered_score = probs["self_harm"]
                triggered_threshold = RISK_THRESHOLDS["self_harm"]
            elif top_risk_prob >= cls_threshold:
                triggered_cls = top_risk_label
                triggered_score = top_risk_prob
                triggered_threshold = cls_threshold

            if triggered_cls is not None:
                reason_code, risk_tier, prio = RISK_LABEL_TO_REASON[triggered_cls]
                return SemanticRiskResult(
                    is_risk=True,
                    risk_category=triggered_cls,
                    reason_code=reason_code,
                    risk_tier=risk_tier,
                    suggested_priority=prio,
                    risk_score=triggered_score,
                    threshold=triggered_threshold,
                    is_uncertain=False,
                    model_version=MODEL_VERSION,
                    status="ok",
                    class_probabilities=probs,
                    seed_sha256=self._seed_sha256,
                )

            # Flag uncertainty only when a single risk class is meaningfully elevated above noise.
            is_uncertain = (
                (probs.get("self_harm", 0.0) >= UNCERTAINTY_BAND_LOW and p_benign < 0.45)
                or (top_risk_prob >= UNCERTAINTY_BAND_LOW and p_benign < 0.35)
            )
            return SemanticRiskResult(
                is_risk=False,
                risk_category=top_risk_label if is_uncertain else None,
                reason_code="semantic_risk_uncertainty_review" if is_uncertain else None,
                risk_tier="tier_5_ambiguity_sparsity" if is_uncertain else None,
                suggested_priority="high" if is_uncertain else None,
                risk_score=top_risk_prob,
                threshold=cls_threshold,
                is_uncertain=is_uncertain,
                model_version=MODEL_VERSION,
                status="ok",
                class_probabilities=probs,
                seed_sha256=self._seed_sha256,
            )
        except Exception as exc:
            logger.warning("Layer B semantic risk inference error: %s: %s", type(exc).__name__, exc)
            return SemanticRiskResult(
                is_risk=False,
                risk_category=None,
                reason_code="semantic_risk_error_fail_safe",
                risk_tier="tier_5_ambiguity_sparsity",
                suggested_priority="high",
                risk_score=None,
                threshold=DEFAULT_ANY_RISK_THRESHOLD,
                is_uncertain=True,
                model_version=MODEL_VERSION,
                status="error_fail_safe",
                seed_sha256=self._seed_sha256,
            )


_DEFAULT_DETECTOR: Optional[SemanticRiskDetector] = None
_DETECTOR_LOCK = threading.Lock()


def get_semantic_risk_detector() -> SemanticRiskDetector:
    """Return process-wide singleton Layer B detector."""
    global _DEFAULT_DETECTOR
    if _DEFAULT_DETECTOR is None:
        with _DETECTOR_LOCK:
            if _DEFAULT_DETECTOR is None:
                _DEFAULT_DETECTOR = SemanticRiskDetector()
    return _DEFAULT_DETECTOR
