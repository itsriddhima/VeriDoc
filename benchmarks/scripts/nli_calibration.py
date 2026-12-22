"""Post-hoc temperature scaling calibration for M1.4 NLI probabilities.

Pure NumPy implementation (zero PyTorch or SciPy dependencies).
Fits a single scalar temperature ``T > 0`` minimizing multiclass negative
log-likelihood (NLL) strictly on calibration-split predictions.

Mathematical note:
- Softmax is invariant to adding any constant per row to logits, so given raw
  softmax probabilities ``p`` from the frozen M1.2 ``CrossEncoderNLIProvider``,
  ``z = log(clip(p, eps, 1.0))`` recovers the logits up to an additive constant,
  making ``softmax(z / T)`` exact up to float64 precision.
- Raw probabilities are always preserved untouched; this module returns newly
  computed calibrated probabilities alongside before/after NLL, Brier, and ECE.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np


NLI_LABELS: tuple[str, ...] = ("entailment", "contradiction", "neutral")
_LABEL_TO_INDEX: dict[str, int] = {label: idx for idx, label in enumerate(NLI_LABELS)}
_PROB_CLIP_EPS = 1e-12
_GOLDEN_RATIO = (math.sqrt(5.0) - 1.0) / 2.0


@dataclass(frozen=True)
class TemperatureScalingResult:
    """Fitted scalar temperature and before/after calibration metrics."""

    temperature: float
    sample_count: int
    nll_before: float
    nll_after: float
    brier_before: float
    brier_after: float
    ece_before: float
    ece_after: float
    num_bins: int
    label_order: tuple[str, ...] = NLI_LABELS

    def to_dict(self) -> dict[str, Any]:
        return {
            "temperature": round(self.temperature, 6),
            "sample_count": self.sample_count,
            "nll_before": round(self.nll_before, 6),
            "nll_after": round(self.nll_after, 6),
            "nll_delta": round(self.nll_after - self.nll_before, 6),
            "brier_before": round(self.brier_before, 6),
            "brier_after": round(self.brier_after, 6),
            "brier_delta": round(self.brier_after - self.brier_before, 6),
            "ece_before": round(self.ece_before, 6),
            "ece_after": round(self.ece_after, 6),
            "ece_delta": round(self.ece_after - self.ece_before, 6),
            "num_bins": self.num_bins,
            "label_order": list(self.label_order),
        }


def probabilities_to_centered_logits(probs: np.ndarray) -> np.ndarray:
    """Convert probability rows ``(N, 3)`` into centered log-probabilities."""
    clipped = np.clip(probs.astype(np.float64, copy=False), _PROB_CLIP_EPS, 1.0)
    log_probs = np.log(clipped)
    return log_probs - np.mean(log_probs, axis=-1, keepdims=True)


def apply_temperature_scaling(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Apply numerically stable float64 softmax to ``logits / temperature``."""
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise ValueError(f"temperature must be a positive finite number, got {temperature!r}.")
    temp = float(temperature)
    if not math.isfinite(temp) or temp <= 0.0:
        raise ValueError(f"temperature must be a positive finite number, got {temperature!r}.")
    scaled = logits.astype(np.float64, copy=False) / temp
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)


def compute_multiclass_nll(probs: np.ndarray, gold_indices: np.ndarray) -> float:
    """Mean multiclass negative log-likelihood."""
    row_idx = np.arange(len(gold_indices))
    chosen = np.clip(probs[row_idx, gold_indices], _PROB_CLIP_EPS, 1.0)
    return float(-np.mean(np.log(chosen)))


def compute_unnormalized_brier(probs: np.ndarray, gold_indices: np.ndarray) -> float:
    """Mean unnormalized 3-class Brier score in [0.0, 2.0]."""
    one_hot = np.zeros_like(probs, dtype=np.float64)
    one_hot[np.arange(len(gold_indices)), gold_indices] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=-1)))


def compute_top_label_ece(
    probs: np.ndarray,
    gold_indices: np.ndarray,
    *,
    num_bins: int = 10,
) -> float:
    """Standard equal-width top-label Expected Calibration Error (ECE)."""
    if num_bins <= 0:
        raise ValueError("num_bins must be positive.")
    pred_indices = np.argmax(probs, axis=-1)
    top_confs = probs[np.arange(len(probs)), pred_indices]
    correct = (pred_indices == gold_indices).astype(np.float64)
    n = float(len(probs))
    ece = 0.0
    for bin_idx in range(num_bins):
        lo = bin_idx / num_bins
        hi = (bin_idx + 1) / num_bins
        if bin_idx == num_bins - 1:
            mask = (top_confs >= lo) & (top_confs <= hi)
        else:
            mask = (top_confs >= lo) & (top_confs < hi)
        count = int(np.sum(mask))
        if count > 0:
            mean_conf = float(np.mean(top_confs[mask]))
            acc = float(np.mean(correct[mask]))
            ece += (count / n) * abs(acc - mean_conf)
    return ece


def _to_prob_matrix(
    probabilities: Sequence[Mapping[str, float]],
    gold_labels: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    if not probabilities or len(probabilities) != len(gold_labels):
        raise ValueError("probabilities and gold_labels must be non-empty and equal length.")

    rows = np.zeros((len(probabilities), len(NLI_LABELS)), dtype=np.float64)
    gold_idx = np.zeros(len(gold_labels), dtype=np.int64)

    for i, (prob_map, gold) in enumerate(zip(probabilities, gold_labels)):
        if gold not in _LABEL_TO_INDEX:
            raise ValueError(f"Invalid gold label at index {i}: {gold!r}.")
        gold_idx[i] = _LABEL_TO_INDEX[gold]
        if not isinstance(prob_map, Mapping) or set(prob_map.keys()) != set(NLI_LABELS):
            raise ValueError(f"Probability mapping at index {i} must contain exact keys {list(NLI_LABELS)}.")
        row_sum = 0.0
        for j, label in enumerate(NLI_LABELS):
            val = prob_map[label]
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise ValueError(f"Invalid probability {val!r} at index {i}, label {label!r}.")
            fval = float(val)
            if fval < 0.0 or fval > 1.0:
                raise ValueError(f"Probability out of range [0, 1] at index {i}, label {label!r}: {fval}.")
            rows[i, j] = fval
            row_sum += fval
        if abs(row_sum - 1.0) > 1e-4:
            raise ValueError(f"Probabilities at index {i} must sum to ~1.0; got {row_sum}.")
    return rows, gold_idx


def fit_temperature_scaling(
    probabilities: Sequence[Mapping[str, float]],
    gold_labels: Sequence[str],
    *,
    temp_min: float = 0.05,
    temp_max: float = 10.0,
    num_grid_points: int = 240,
    num_bins: int = 10,
) -> tuple[TemperatureScalingResult, list[dict[str, float]]]:
    """Fit scalar temperature minimizing NLL via log-grid + golden-section search.

    Returns ``(result_summary, calibrated_probability_dicts)``.
    """
    if temp_min <= 0.0 or temp_max <= temp_min:
        raise ValueError("Require 0 < temp_min < temp_max.")
    if num_grid_points < 10:
        raise ValueError("num_grid_points must be >= 10.")

    raw_probs, gold_idx = _to_prob_matrix(probabilities, gold_labels)
    logits = probabilities_to_centered_logits(raw_probs)

    def objective(log_temp: float) -> float:
        scaled = apply_temperature_scaling(logits, math.exp(log_temp))
        return compute_multiclass_nll(scaled, gold_idx)

    log_grid = np.linspace(math.log(temp_min), math.log(temp_max), num_grid_points)
    grid_losses = [objective(float(lt)) for lt in log_grid]
    best_idx = int(np.argmin(grid_losses))

    lo_idx = max(0, best_idx - 1)
    hi_idx = min(len(log_grid) - 1, best_idx + 1)
    a = float(log_grid[lo_idx])
    b = float(log_grid[hi_idx])

    c = b - _GOLDEN_RATIO * (b - a)
    d = a + _GOLDEN_RATIO * (b - a)
    fc = objective(c)
    fd = objective(d)

    for _ in range(60):
        if abs(b - a) < 1e-7:
            break
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - _GOLDEN_RATIO * (b - a)
            fc = objective(c)
        else:
            a, c, fc = c, d, fd
            d = a + _GOLDEN_RATIO * (b - a)
            fd = objective(d)

    best_temp = math.exp(0.5 * (a + b))
    calibrated = apply_temperature_scaling(logits, best_temp)

    summary = TemperatureScalingResult(
        temperature=best_temp,
        sample_count=len(gold_idx),
        nll_before=compute_multiclass_nll(raw_probs, gold_idx),
        nll_after=compute_multiclass_nll(calibrated, gold_idx),
        brier_before=compute_unnormalized_brier(raw_probs, gold_idx),
        brier_after=compute_unnormalized_brier(calibrated, gold_idx),
        ece_before=compute_top_label_ece(raw_probs, gold_idx, num_bins=num_bins),
        ece_after=compute_top_label_ece(calibrated, gold_idx, num_bins=num_bins),
        num_bins=num_bins,
    )
    calibrated_dicts = [
        {label: float(calibrated[i, j]) for j, label in enumerate(NLI_LABELS)}
        for i in range(len(gold_idx))
    ]
    return summary, calibrated_dicts
