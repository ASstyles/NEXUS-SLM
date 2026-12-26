"""Probability calibration (Brier, ECE, temperature scaling) and validation-only threshold tuning."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar


def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def compute_brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    """Multi-class Brier score (mean squared error against one-hot targets)."""
    n, k = probs.shape
    one_hot = np.zeros((n, k), dtype=np.float64)
    one_hot[np.arange(n), labels] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def compute_ece(probs: np.ndarray, labels: np.ndarray, *, n_bins: int = 15) -> float:
    """Expected Calibration Error (ECE) over top-1 confidence bins."""
    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    accs = (preds == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(labels))
    for i in range(n_bins):
        mask = (confs > edges[i]) & (confs <= edges[i + 1]) if i > 0 else (confs >= edges[i]) & (confs <= edges[i + 1])
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(accs[mask])) - float(np.mean(confs[mask])))
    return float(ece)


def fit_temperature_scaling(val_logits: np.ndarray, val_labels: np.ndarray) -> dict[str, float]:
    """Fit single scalar temperature T > 0 strictly on validation logits via NLL minimization."""
    if val_logits.ndim != 2 or len(val_logits) == 0:
        raise ValueError("val_logits must be a non-empty 2D array.")

    def _nll(temp: float) -> float:
        p = softmax_np(val_logits / max(temp, 1e-3))
        idx = np.arange(len(val_labels))
        return float(-np.mean(np.log(np.clip(p[idx, val_labels], 1e-12, 1.0))))

    res = minimize_scalar(_nll, bounds=(0.1, 10.0), method="bounded")
    temp = float(res.x)
    raw_p = softmax_np(val_logits)
    cal_p = softmax_np(val_logits / temp)
    return {
        "temperature": round(temp, 4),
        "raw_nll": round(_nll(1.0), 4),
        "calibrated_nll": round(_nll(temp), 4),
        "raw_ece": round(compute_ece(raw_p, val_labels), 4),
        "calibrated_ece": round(compute_ece(cal_p, val_labels), 4),
        "raw_brier": round(compute_brier_score(raw_p, val_labels), 4),
        "calibrated_brier": round(compute_brier_score(cal_p, val_labels), 4),
    }


def optimize_abstention_threshold(
    val_probs: np.ndarray,
    val_labels: np.ndarray,
    *,
    target_error_rate: float = 0.05,
) -> dict[str, float]:
    """Select minimum confidence threshold achieving <= target_error_rate strictly on validation data."""
    confs = np.max(val_probs, axis=1)
    correct = np.argmax(val_probs, axis=1) == val_labels
    best = {"threshold": 0.99, "coverage": 0.0, "selective_error": 0.0}
    for t in np.linspace(0.30, 0.99, 70):
        mask = confs >= t
        cov = float(np.mean(mask))
        if cov == 0.0:
            continue
        err = float(1.0 - np.mean(correct[mask]))
        if err <= target_error_rate and cov >= best["coverage"]:
            best = {"threshold": round(float(t), 4), "coverage": round(cov, 4), "selective_error": round(err, 4)}
    return best
