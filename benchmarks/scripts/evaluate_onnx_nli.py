"""Isolated M1.3 NLI evaluation harness running MiniLM and DeBERTa via ONNX Runtime.

Evaluates candidate models through the frozen M1.2 ``CrossEncoderNLIProvider``
without modifying backend code, installing PyTorch/Transformers, or applying
verdict thresholds. General NLI benchmarks, VeriDoc-domain datasets, and
supplementary diagnostic sets are strictly separated in both validation and
reporting.

By default, each candidate/split run executes in a fresh Python subprocess so
``peak_rss_mb`` and ``peak_rss_delta_mb`` are measured independently without
prior-model memory high-water-mark contamination.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

import psutil


BENCHMARKS_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BENCHMARKS_ROOT.parent
BACKEND_DIR = REPO_ROOT / "backend"
SCRIPTS_DIR = Path(__file__).resolve().parent

for _path in (str(SCRIPTS_DIR), str(BACKEND_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from app.schemas.verification import EvidenceItem  # noqa: E402
from app.services.nli_provider import (  # noqa: E402
    CrossEncoderNLIProvider,
    NLIInputError,
    NLIProvider,
)
from app.services.vector_store import RetrievedPassage  # noqa: E402
from nli_eval_metrics import (  # noqa: E402
    DATASET_SPLITS,
    DATASET_TRACKS,
    PILOT_SAMPLE_WARNING_THRESHOLD,
    LabelledNLIExample,
    PredictionObservation,
    evaluate_predictions,
    linear_percentile,
    load_and_validate_dataset,
    load_json_file,
    validate_split_isolation,
    write_json_atomic,
)


CANDIDATES_CONFIG_PATH = BENCHMARKS_ROOT / "config" / "onnx_nli_candidates.json"
DEFAULT_SUBPROCESS_TIMEOUT_SECONDS = 300.0
_TIMEOUT_DIAGNOSTIC_MAX_CHARS = 1000
_SAMPLING_ERROR_MAX_CHARS = 300
_FLOAT_CONSISTENCY_TOL = 1e-9
_NLI_LABELS = ("entailment", "contradiction", "neutral")
_NLI_LABEL_SET = frozenset(_NLI_LABELS)
_SAFETY_RATE_FIELDS = (
    "false_entailment_rate",
    "neutral_to_entailment_rate",
    "contradiction_to_entailment_rate",
    "false_contradiction_rate",
    "neutral_to_contradiction_rate",
    "entailment_to_contradiction_rate",
    "neutral_overcommitment_rate",
)
_SAFETY_COUNT_FIELDS = (
    "false_entailment_count",
    "non_entailment_support",
    "neutral_to_entailment_count",
    "contradiction_to_entailment_count",
    "false_contradiction_count",
    "non_contradiction_support",
    "neutral_to_contradiction_count",
    "entailment_to_contradiction_count",
    "neutral_overcommitment_count",
    "neutral_support",
)
_SAFETY_FIELD_SET = frozenset(_SAFETY_COUNT_FIELDS) | frozenset(_SAFETY_RATE_FIELDS)
_CONFIDENCE_PROFILE_KEYS = (
    "correct_entailment",
    "false_entailment",
    "correct_contradiction",
    "false_contradiction",
    "correct_neutral",
    "false_neutral",
)
_CONFIDENCE_PROFILE_KEY_SET = frozenset(_CONFIDENCE_PROFILE_KEYS)
_CONFIDENCE_PROFILE_STAT_KEY_SET = frozenset({"count", "mean", "p50", "p90"})
_RELIABILITY_BIN_KEY_SET = frozenset(
    {
        "bin_lower",
        "bin_upper",
        "count",
        "mean_confidence",
        "accuracy",
        "abs_calibration_gap",
    }
)
_CALIBRATION_KEY_SET = frozenset(
    {
        "multiclass_brier_score",
        "top_label_ece",
        "num_bins",
        "reliability_bins",
        "confidence_profiles",
    }
)
_PER_CATEGORY_KEY_SET = frozenset(
    {
        "sample_count",
        "class_support",
        "active_classes",
        "accuracy",
        "macro_f1",
        "false_entailment_rate",
        "false_contradiction_rate",
        "neutral_overcommitment_rate",
    }
)
_METRICS_TOP_LEVEL_KEY_SET = frozenset(
    {
        "track",
        "split",
        "is_pilot_sample",
        "pilot_warning",
        "sample_count",
        "accuracy",
        "macro_f1",
        "per_class",
        "confusion_matrix",
        "safety_errors",
        "calibration",
        "per_category",
    }
)
_PER_CLASS_ITEM_KEY_SET = frozenset({"precision", "recall", "f1", "support"})
_CONFUSION_MATRIX_KEY_SET = frozenset({"labels", "counts", "row_rates"})


class WorkerExecutionError(RuntimeError):
    """Raised when an isolated candidate subprocess fails with a non-zero exit."""


class WorkerTimeoutError(WorkerExecutionError):
    """Raised when an isolated candidate subprocess exceeds the configured timeout."""


class WorkerOutputError(WorkerExecutionError):
    """Raised when an isolated candidate subprocess produces missing or invalid JSON output."""


def _validate_timeout_seconds(value: Any) -> float:
    """Require a strictly positive, finite timeout in seconds (rejecting booleans)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"subprocess timeout must be a positive finite number, got {value!r}."
        )
    timeout = float(value)
    if not math.isfinite(timeout) or timeout <= 0.0:
        raise ValueError(
            f"subprocess timeout must be a positive finite number, got {value!r}."
        )
    return timeout


def _is_non_bool_int(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, int)


def _is_finite_non_negative_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
        and float(value) >= 0.0
    )


def _is_finite_number_in_range(value: Any, low: float, high: float) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    number = float(value)
    return math.isfinite(number) and low <= number <= high


def _decode_and_truncate(stream: str | bytes | None, max_chars: int) -> str:
    if stream is None:
        return ""
    if isinstance(stream, bytes):
        text = stream.decode("utf-8", errors="replace")
    else:
        text = str(stream)
    cleaned = text.strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return f"{cleaned[:max_chars]}... [truncated]"


def _format_timeout_diagnostics(
    stdout: str | bytes | None,
    stderr: str | bytes | None,
    *,
    max_chars: int = _TIMEOUT_DIAGNOSTIC_MAX_CHARS,
) -> str:
    parts: list[str] = []
    err_text = _decode_and_truncate(stderr, max_chars)
    out_text = _decode_and_truncate(stdout, max_chars)
    if err_text:
        parts.append(f"stderr: {err_text}")
    if out_text:
        parts.append(f"stdout: {out_text}")
    return "; ".join(parts) if parts else "no captured stdout/stderr"


def _validate_rejected_inputs(rejected_inputs: Any, expected_count: int) -> None:
    if not isinstance(rejected_inputs, list):
        raise WorkerOutputError(
            "Worker output field 'evaluation.rejected_inputs' must be a list of objects."
        )
    if len(rejected_inputs) != expected_count:
        raise WorkerOutputError(
            f"Worker output rejected_inputs length ({len(rejected_inputs)}) does not "
            f"match rejected_input_count ({expected_count})."
        )
    for idx, item in enumerate(rejected_inputs):
        if not isinstance(item, dict):
            raise WorkerOutputError(
                f"Worker output rejected_inputs[{idx}] must be an object."
            )
        for req_str in ("example_id", "source_id", "category", "error"):
            val = item.get(req_str)
            if not isinstance(val, str) or not val.strip():
                raise WorkerOutputError(
                    f"Worker output rejected_inputs[{idx}].{req_str} must be a non-empty string."
                )
        gold_label = item.get("gold_label")
        if not isinstance(gold_label, str) or gold_label not in _NLI_LABEL_SET:
            raise WorkerOutputError(
                f"Worker output rejected_inputs[{idx}].gold_label must be one of {list(_NLI_LABELS)}."
            )


def _validate_timing(timing: Any, *, scored_count: int, rejected_count: int) -> None:
    if not isinstance(timing, dict):
        raise WorkerOutputError("Worker output field 'evaluation.timing' must be an object.")
    if not _is_finite_non_negative_number(timing.get("load_and_warmup_seconds")):
        raise WorkerOutputError(
            "Worker output field 'evaluation.timing.load_and_warmup_seconds' must be a finite non-negative number."
        )
    for count_field, expected in (
        ("scored_count", scored_count),
        ("rejected_input_count", rejected_count),
    ):
        val = timing.get(count_field)
        if not _is_non_bool_int(val) or val != expected:
            raise WorkerOutputError(
                f"Worker output field 'evaluation.timing.{count_field}' ({val!r}) does not match "
                f"evaluation.{count_field} ({expected})."
            )
    for lat_field in ("latency_mean_ms", "latency_p50_ms", "latency_p95_ms"):
        val = timing.get(lat_field)
        if scored_count == 0:
            if val is not None:
                raise WorkerOutputError(
                    f"Worker output field 'evaluation.timing.{lat_field}' must be null when scored_count == 0."
                )
        elif not _is_finite_non_negative_number(val):
            raise WorkerOutputError(
                f"Worker output field 'evaluation.timing.{lat_field}' must be a finite non-negative number when scored_count > 0."
            )
    throughput = timing.get("throughput_pairs_per_second")
    if scored_count == 0:
        if throughput is not None:
            raise WorkerOutputError(
                "Worker output field 'evaluation.timing.throughput_pairs_per_second' must be null when scored_count == 0."
            )
    elif throughput is not None and not _is_finite_non_negative_number(throughput):
        raise WorkerOutputError(
            "Worker output field 'evaluation.timing.throughput_pairs_per_second' must be null or a finite non-negative number."
        )


def _floats_close(actual: float, expected: float, tol: float = _FLOAT_CONSISTENCY_TOL) -> bool:
    return abs(float(actual) - float(expected)) <= tol


def _validate_exact_keys(mapping: Mapping[str, Any], expected: frozenset[str], context: str) -> None:
    actual = set(mapping.keys())
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise WorkerOutputError(
            f"Worker output field '{context}' has invalid keys "
            f"(missing={missing}, unexpected={extra})."
        )


def _validate_reliability_bins(
    bins: Any,
    *,
    num_bins: int,
    sample_count: int,
    top_label_ece: float,
) -> None:
    if not isinstance(bins, list) or len(bins) != num_bins:
        raise WorkerOutputError(
            "Worker output field 'evaluation.metrics.calibration.reliability_bins' "
            "must be a list matching num_bins."
        )

    bin_count_total = 0
    derived_ece = 0.0
    for idx, entry in enumerate(bins):
        ctx = f"evaluation.metrics.calibration.reliability_bins[{idx}]"
        if not isinstance(entry, dict):
            raise WorkerOutputError(f"Worker output field '{ctx}' must be an object.")
        _validate_exact_keys(entry, _RELIABILITY_BIN_KEY_SET, ctx)

        bin_lower = entry["bin_lower"]
        bin_upper = entry["bin_upper"]
        if not _is_finite_number_in_range(bin_lower, 0.0, 1.0) or not _is_finite_number_in_range(
            bin_upper, 0.0, 1.0
        ):
            raise WorkerOutputError(
                f"Worker output field '{ctx}' boundaries must be finite numbers in [0.0, 1.0]."
            )
        expected_lower = round(idx / num_bins, 4)
        expected_upper = round((idx + 1) / num_bins, 4)
        if not _floats_close(bin_lower, expected_lower) or not _floats_close(
            bin_upper, expected_upper
        ):
            raise WorkerOutputError(
                f"Worker output field '{ctx}' boundaries ({bin_lower!r}, {bin_upper!r}) "
                f"do not match expected ({expected_lower}, {expected_upper})."
            )
        if float(bin_lower) >= float(bin_upper):
            raise WorkerOutputError(
                f"Worker output field '{ctx}' must satisfy bin_lower < bin_upper."
            )

        count = entry["count"]
        if not _is_non_bool_int(count) or count < 0:
            raise WorkerOutputError(
                f"Worker output field '{ctx}.count' must be a non-negative integer."
            )
        bin_count_total += count

        mean_conf = entry["mean_confidence"]
        acc = entry["accuracy"]
        gap = entry["abs_calibration_gap"]
        if count == 0:
            if mean_conf is not None or acc is not None or gap is not None:
                raise WorkerOutputError(
                    f"Worker output field '{ctx}' must set mean_confidence, accuracy, "
                    "and abs_calibration_gap to null when count == 0."
                )
        else:
            for stat_name, stat_val in (
                ("mean_confidence", mean_conf),
                ("accuracy", acc),
                ("abs_calibration_gap", gap),
            ):
                if not _is_finite_number_in_range(stat_val, 0.0, 1.0):
                    raise WorkerOutputError(
                        f"Worker output field '{ctx}.{stat_name}' must be a finite number "
                        "in [0.0, 1.0] when count > 0."
                    )
            raw_lo = idx / num_bins
            raw_hi = (idx + 1) / num_bins
            if float(mean_conf) < raw_lo - _FLOAT_CONSISTENCY_TOL or float(mean_conf) > raw_hi + _FLOAT_CONSISTENCY_TOL:
                raise WorkerOutputError(
                    f"Worker output field '{ctx}.mean_confidence' ({mean_conf!r}) falls outside "
                    f"bin interval [{raw_lo:.4f}, {raw_hi:.4f}]."
                )
            expected_gap = abs(float(acc) - float(mean_conf))
            if not _floats_close(gap, expected_gap):
                raise WorkerOutputError(
                    f"Worker output field '{ctx}.abs_calibration_gap' ({gap!r}) does not match "
                    f"|accuracy - mean_confidence| ({expected_gap})."
                )
            derived_ece += (count / sample_count) * float(gap)

    if bin_count_total != sample_count:
        raise WorkerOutputError(
            f"Worker output reliability_bins counts sum to {bin_count_total}, "
            f"expected sample_count ({sample_count})."
        )
    if not _floats_close(top_label_ece, derived_ece):
        raise WorkerOutputError(
            f"Worker output top_label_ece ({top_label_ece!r}) is inconsistent with "
            f"reliability_bins weighted calibration gap ({derived_ece})."
        )


def _validate_confidence_profiles(
    profiles: Any,
    *,
    counts: Mapping[str, Mapping[str, int]],
    sample_count: int,
) -> None:
    ctx_root = "evaluation.metrics.calibration.confidence_profiles"
    if not isinstance(profiles, dict):
        raise WorkerOutputError(f"Worker output field '{ctx_root}' must be an object.")
    _validate_exact_keys(profiles, _CONFIDENCE_PROFILE_KEY_SET, ctx_root)

    expected_counts = {
        "correct_entailment": counts["entailment"]["entailment"],
        "false_entailment": (
            counts["contradiction"]["entailment"] + counts["neutral"]["entailment"]
        ),
        "correct_contradiction": counts["contradiction"]["contradiction"],
        "false_contradiction": (
            counts["entailment"]["contradiction"] + counts["neutral"]["contradiction"]
        ),
        "correct_neutral": counts["neutral"]["neutral"],
        "false_neutral": (
            counts["entailment"]["neutral"] + counts["contradiction"]["neutral"]
        ),
    }

    profile_total = 0
    for key in _CONFIDENCE_PROFILE_KEYS:
        ctx = f"{ctx_root}.{key}"
        prof = profiles[key]
        if not isinstance(prof, dict):
            raise WorkerOutputError(f"Worker output field '{ctx}' must be an object.")
        _validate_exact_keys(prof, _CONFIDENCE_PROFILE_STAT_KEY_SET, ctx)

        count = prof["count"]
        if not _is_non_bool_int(count) or count < 0:
            raise WorkerOutputError(
                f"Worker output field '{ctx}.count' must be a non-negative integer."
            )
        if count != expected_counts[key]:
            raise WorkerOutputError(
                f"Worker output field '{ctx}.count' ({count}) does not match "
                f"confusion_matrix count ({expected_counts[key]})."
            )
        profile_total += count

        mean_val = prof["mean"]
        p50_val = prof["p50"]
        p90_val = prof["p90"]
        if count == 0:
            if mean_val is not None or p50_val is not None or p90_val is not None:
                raise WorkerOutputError(
                    f"Worker output field '{ctx}' must set mean, p50, and p90 to null when count == 0."
                )
        else:
            for stat_name, stat_val in (("mean", mean_val), ("p50", p50_val), ("p90", p90_val)):
                if not _is_finite_number_in_range(stat_val, 0.0, 1.0):
                    raise WorkerOutputError(
                        f"Worker output field '{ctx}.{stat_name}' must be a finite number "
                        "in [0.0, 1.0] when count > 0."
                    )
            if float(p50_val) > float(p90_val) + _FLOAT_CONSISTENCY_TOL:
                raise WorkerOutputError(
                    f"Worker output field '{ctx}' violates p50 ({p50_val!r}) <= p90 ({p90_val!r})."
                )

    if profile_total != sample_count:
        raise WorkerOutputError(
            f"Worker output confidence_profiles counts sum to {profile_total}, "
            f"expected sample_count ({sample_count})."
        )


def _validate_per_category(
    per_category: Any,
    *,
    support_by_label: Mapping[str, int],
    sample_count: int,
) -> None:
    ctx_root = "evaluation.metrics.per_category"
    if not isinstance(per_category, dict) or not per_category:
        raise WorkerOutputError(
            f"Worker output field '{ctx_root}' must be a non-empty object when scored_count > 0."
        )

    agg_support = {label: 0 for label in _NLI_LABELS}
    total_cat_samples = 0

    for category, cat_rec in per_category.items():
        if not isinstance(category, str) or not category.strip():
            raise WorkerOutputError(
                "Worker output per_category keys must be non-empty strings."
            )
        ctx = f"{ctx_root}.{category}"
        if not isinstance(cat_rec, dict):
            raise WorkerOutputError(f"Worker output field '{ctx}' must be an object.")
        _validate_exact_keys(cat_rec, _PER_CATEGORY_KEY_SET, ctx)

        cat_count = cat_rec["sample_count"]
        if not _is_non_bool_int(cat_count) or cat_count <= 0:
            raise WorkerOutputError(
                f"Worker output field '{ctx}.sample_count' must be a positive integer."
            )
        total_cat_samples += cat_count

        class_support = cat_rec["class_support"]
        if not isinstance(class_support, dict):
            raise WorkerOutputError(
                f"Worker output field '{ctx}.class_support' must be an object."
            )
        _validate_exact_keys(class_support, _NLI_LABEL_SET, f"{ctx}.class_support")

        cat_support_sum = 0
        expected_active: list[str] = []
        for label in _NLI_LABELS:
            sup = class_support[label]
            if not _is_non_bool_int(sup) or sup < 0:
                raise WorkerOutputError(
                    f"Worker output field '{ctx}.class_support.{label}' must be a non-negative integer."
                )
            cat_support_sum += sup
            agg_support[label] += sup
            if sup > 0:
                expected_active.append(label)

        if cat_support_sum != cat_count:
            raise WorkerOutputError(
                f"Worker output field '{ctx}.class_support' sum ({cat_support_sum}) "
                f"does not match category sample_count ({cat_count})."
            )

        active_classes = cat_rec["active_classes"]
        if not isinstance(active_classes, list) or active_classes != expected_active:
            raise WorkerOutputError(
                f"Worker output field '{ctx}.active_classes' ({active_classes!r}) "
                f"does not match non-zero class_support labels ({expected_active!r})."
            )

        for ratio_field in ("accuracy", "macro_f1"):
            if not _is_finite_number_in_range(cat_rec[ratio_field], 0.0, 1.0):
                raise WorkerOutputError(
                    f"Worker output field '{ctx}.{ratio_field}' must be a finite number in [0.0, 1.0]."
                )

        cat_non_entail = class_support["neutral"] + class_support["contradiction"]
        cat_non_contra = class_support["neutral"] + class_support["entailment"]
        cat_neutral = class_support["neutral"]
        for opt_rate, denom in (
            ("false_entailment_rate", cat_non_entail),
            ("false_contradiction_rate", cat_non_contra),
            ("neutral_overcommitment_rate", cat_neutral),
        ):
            val = cat_rec[opt_rate]
            if denom == 0:
                if val is not None:
                    raise WorkerOutputError(
                        f"Worker output field '{ctx}.{opt_rate}' must be null when its category support denominator is 0."
                    )
            elif not _is_finite_number_in_range(val, 0.0, 1.0):
                raise WorkerOutputError(
                    f"Worker output field '{ctx}.{opt_rate}' must be a finite number in [0.0, 1.0] "
                    "when its category support denominator is positive."
                )

    if total_cat_samples != sample_count:
        raise WorkerOutputError(
            f"Worker output per_category sample_count total ({total_cat_samples}) "
            f"does not match overall sample_count ({sample_count})."
        )
    for label in _NLI_LABELS:
        if agg_support[label] != support_by_label[label]:
            raise WorkerOutputError(
                f"Worker output per_category class_support total for {label!r} ({agg_support[label]}) "
                f"does not match per_class.{label}.support ({support_by_label[label]})."
            )


def _validate_metrics(metrics: Any, *, scored_count: int) -> None:
    if scored_count == 0:
        if metrics is not None:
            raise WorkerOutputError(
                "Worker output field 'evaluation.metrics' must be null when scored_count == 0."
            )
        return
    if not isinstance(metrics, dict):
        raise WorkerOutputError(
            "Worker output field 'evaluation.metrics' must be an object when scored_count > 0."
        )
    _validate_exact_keys(metrics, _METRICS_TOP_LEVEL_KEY_SET, "evaluation.metrics")

    track = metrics["track"]
    if not isinstance(track, str) or track not in DATASET_TRACKS:
        raise WorkerOutputError(
            f"Worker output field 'evaluation.metrics.track' must be one of {sorted(DATASET_TRACKS)}."
        )
    split = metrics["split"]
    if not isinstance(split, str) or split not in DATASET_SPLITS:
        raise WorkerOutputError(
            f"Worker output field 'evaluation.metrics.split' must be one of {sorted(DATASET_SPLITS)}."
        )

    sample_count = metrics["sample_count"]
    if not _is_non_bool_int(sample_count) or sample_count != scored_count:
        raise WorkerOutputError(
            f"Worker output field 'evaluation.metrics.sample_count' ({sample_count!r}) does not match "
            f"evaluation.scored_count ({scored_count})."
        )

    is_pilot = metrics["is_pilot_sample"]
    expected_pilot = sample_count < PILOT_SAMPLE_WARNING_THRESHOLD
    if not isinstance(is_pilot, bool) or is_pilot != expected_pilot:
        raise WorkerOutputError(
            f"Worker output field 'evaluation.metrics.is_pilot_sample' ({is_pilot!r}) "
            f"is inconsistent with sample_count ({sample_count})."
        )
    pilot_warning = metrics["pilot_warning"]
    if is_pilot:
        if not isinstance(pilot_warning, str) or not pilot_warning.strip():
            raise WorkerOutputError(
                "Worker output field 'evaluation.metrics.pilot_warning' must be a non-empty string "
                "when is_pilot_sample is true."
            )
    elif pilot_warning is not None:
        raise WorkerOutputError(
            "Worker output field 'evaluation.metrics.pilot_warning' must be null "
            "when is_pilot_sample is false."
        )

    for unit_field in ("accuracy", "macro_f1"):
        if not _is_finite_number_in_range(metrics[unit_field], 0.0, 1.0):
            raise WorkerOutputError(
                f"Worker output field 'evaluation.metrics.{unit_field}' must be a finite number in [0.0, 1.0]."
            )

    per_class = metrics["per_class"]
    if not isinstance(per_class, dict) or set(per_class.keys()) != _NLI_LABEL_SET:
        raise WorkerOutputError(
            f"Worker output field 'evaluation.metrics.per_class' must contain exact keys {list(_NLI_LABELS)}."
        )
    support_by_label: dict[str, int] = {}
    for label in _NLI_LABELS:
        cls_rec = per_class[label]
        if not isinstance(cls_rec, dict):
            raise WorkerOutputError(
                f"Worker output field 'evaluation.metrics.per_class.{label}' must be an object."
            )
        _validate_exact_keys(
            cls_rec,
            _PER_CLASS_ITEM_KEY_SET,
            f"evaluation.metrics.per_class.{label}",
        )
        for ratio_field in ("precision", "recall", "f1"):
            if not _is_finite_number_in_range(cls_rec[ratio_field], 0.0, 1.0):
                raise WorkerOutputError(
                    f"Worker output field 'evaluation.metrics.per_class.{label}.{ratio_field}' "
                    "must be a finite number in [0.0, 1.0]."
                )
        support = cls_rec["support"]
        if not _is_non_bool_int(support) or support < 0:
            raise WorkerOutputError(
                f"Worker output field 'evaluation.metrics.per_class.{label}.support' "
                "must be a non-negative integer."
            )
        support_by_label[label] = support
    if sum(support_by_label.values()) != sample_count:
        raise WorkerOutputError(
            "Worker output per_class support counts do not sum to evaluation.metrics.sample_count."
        )

    cm = metrics["confusion_matrix"]
    if not isinstance(cm, dict):
        raise WorkerOutputError(
            "Worker output field 'evaluation.metrics.confusion_matrix' must be an object."
        )
    _validate_exact_keys(cm, _CONFUSION_MATRIX_KEY_SET, "evaluation.metrics.confusion_matrix")
    if cm["labels"] != list(_NLI_LABELS):
        raise WorkerOutputError(
            f"Worker output field 'evaluation.metrics.confusion_matrix.labels' must equal {list(_NLI_LABELS)}."
        )
    counts = cm["counts"]
    row_rates = cm["row_rates"]
    if not isinstance(counts, dict) or set(counts.keys()) != _NLI_LABEL_SET:
        raise WorkerOutputError(
            "Worker output confusion_matrix.counts must define all 3 NLI gold rows."
        )
    if not isinstance(row_rates, dict) or set(row_rates.keys()) != _NLI_LABEL_SET:
        raise WorkerOutputError(
            "Worker output confusion_matrix.row_rates must define all 3 NLI gold rows."
        )
    cm_total = 0
    for gold in _NLI_LABELS:
        row = counts[gold]
        rate_row = row_rates[gold]
        if not isinstance(row, dict) or set(row.keys()) != _NLI_LABEL_SET:
            raise WorkerOutputError(
                f"Worker output confusion_matrix.counts.{gold} must define all 3 NLI predicted columns."
            )
        if not isinstance(rate_row, dict) or set(rate_row.keys()) != _NLI_LABEL_SET:
            raise WorkerOutputError(
                f"Worker output confusion_matrix.row_rates.{gold} must define all 3 NLI predicted columns."
            )
        row_sum = 0
        for pred in _NLI_LABELS:
            cell = row[pred]
            if not _is_non_bool_int(cell) or cell < 0:
                raise WorkerOutputError(
                    f"Worker output confusion_matrix.counts.{gold}.{pred} must be a non-negative integer."
                )
            if not _is_finite_number_in_range(rate_row[pred], 0.0, 1.0):
                raise WorkerOutputError(
                    f"Worker output confusion_matrix.row_rates.{gold}.{pred} must be a finite number in [0.0, 1.0]."
                )
            row_sum += cell
        if row_sum != support_by_label[gold]:
            raise WorkerOutputError(
                f"Worker output confusion_matrix row sum for {gold!r} ({row_sum}) does not match "
                f"per_class.{gold}.support ({support_by_label[gold]})."
            )
        for pred in _NLI_LABELS:
            expected_row_rate = row[pred] / row_sum if row_sum > 0 else 0.0
            if not _floats_close(rate_row[pred], expected_row_rate):
                raise WorkerOutputError(
                    f"Worker output confusion_matrix.row_rates.{gold}.{pred} ({rate_row[pred]!r}) "
                    f"does not match counts[{gold!r}][{pred!r}] / support ({expected_row_rate})."
                )
        cm_total += row_sum
    if cm_total != sample_count:
        raise WorkerOutputError(
            "Worker output confusion_matrix total does not match sample_count."
        )

    # Cross-field consistency: accuracy, per-class precision/recall/F1, and 3-class macro-F1.
    diagonal_correct = sum(counts[label][label] for label in _NLI_LABELS)
    expected_accuracy = diagonal_correct / sample_count
    if not _floats_close(metrics["accuracy"], expected_accuracy):
        raise WorkerOutputError(
            f"Worker output accuracy ({metrics['accuracy']!r}) is inconsistent with "
            f"confusion_matrix diagonal ({diagonal_correct}/{sample_count} = {expected_accuracy})."
        )

    derived_f1s: list[float] = []
    for label in _NLI_LABELS:
        tp = counts[label][label]
        pred_total = sum(counts[gold][label] for gold in _NLI_LABELS)
        sup = support_by_label[label]
        expected_precision = tp / pred_total if pred_total > 0 else 0.0
        expected_recall = tp / sup if sup > 0 else 0.0
        expected_f1 = (
            2.0 * expected_precision * expected_recall / (expected_precision + expected_recall)
            if (expected_precision + expected_recall) > 0.0
            else 0.0
        )
        cls_rec = per_class[label]
        for field_name, expected_val in (
            ("precision", expected_precision),
            ("recall", expected_recall),
            ("f1", expected_f1),
        ):
            if not _floats_close(cls_rec[field_name], expected_val):
                raise WorkerOutputError(
                    f"Worker output per_class.{label}.{field_name} ({cls_rec[field_name]!r}) "
                    f"is inconsistent with confusion_matrix ({expected_val})."
                )
        derived_f1s.append(expected_f1)

    expected_macro_f1 = sum(derived_f1s) / len(_NLI_LABELS)
    if not _floats_close(metrics["macro_f1"], expected_macro_f1):
        raise WorkerOutputError(
            f"Worker output macro_f1 ({metrics['macro_f1']!r}) is inconsistent with "
            f"3-class per_class F1 mean ({expected_macro_f1})."
        )

    # Cross-field consistency: safety_errors counts and nullable rates.
    safety = metrics["safety_errors"]
    if not isinstance(safety, dict):
        raise WorkerOutputError(
            "Worker output field 'evaluation.metrics.safety_errors' must be an object."
        )
    _validate_exact_keys(safety, _SAFETY_FIELD_SET, "evaluation.metrics.safety_errors")
    for count_field in _SAFETY_COUNT_FIELDS:
        val = safety[count_field]
        if not _is_non_bool_int(val) or val < 0:
            raise WorkerOutputError(
                f"Worker output field 'evaluation.metrics.safety_errors.{count_field}' must be a non-negative integer."
            )

    gold_neutral = support_by_label["neutral"]
    gold_contra = support_by_label["contradiction"]
    gold_entail = support_by_label["entailment"]
    n2e = counts["neutral"]["entailment"]
    c2e = counts["contradiction"]["entailment"]
    n2c = counts["neutral"]["contradiction"]
    e2c = counts["entailment"]["contradiction"]
    non_entail_sup = gold_neutral + gold_contra
    non_contra_sup = gold_neutral + gold_entail

    expected_safety_counts = {
        "false_entailment_count": n2e + c2e,
        "non_entailment_support": non_entail_sup,
        "neutral_to_entailment_count": n2e,
        "contradiction_to_entailment_count": c2e,
        "false_contradiction_count": n2c + e2c,
        "non_contradiction_support": non_contra_sup,
        "neutral_to_contradiction_count": n2c,
        "entailment_to_contradiction_count": e2c,
        "neutral_overcommitment_count": n2e + n2c,
        "neutral_support": gold_neutral,
    }
    for count_field, exp_count in expected_safety_counts.items():
        if safety[count_field] != exp_count:
            raise WorkerOutputError(
                f"Worker output safety_errors.{count_field} ({safety[count_field]}) "
                f"is inconsistent with confusion_matrix ({exp_count})."
            )

    expected_safety_rates = (
        ("false_entailment_rate", n2e + c2e, non_entail_sup),
        ("neutral_to_entailment_rate", n2e, gold_neutral),
        ("contradiction_to_entailment_rate", c2e, gold_contra),
        ("false_contradiction_rate", n2c + e2c, non_contra_sup),
        ("neutral_to_contradiction_rate", n2c, gold_neutral),
        ("entailment_to_contradiction_rate", e2c, gold_entail),
        ("neutral_overcommitment_rate", n2e + n2c, gold_neutral),
    )
    for rate_field, numerator, denominator in expected_safety_rates:
        val = safety[rate_field]
        if denominator == 0:
            if val is not None:
                raise WorkerOutputError(
                    f"Worker output field 'evaluation.metrics.safety_errors.{rate_field}' "
                    "must be null when its support denominator is 0."
                )
        else:
            if not _is_finite_number_in_range(val, 0.0, 1.0):
                raise WorkerOutputError(
                    f"Worker output field 'evaluation.metrics.safety_errors.{rate_field}' "
                    "must be a finite number in [0.0, 1.0] when its support denominator is positive."
                )
            exp_rate = numerator / denominator
            if not _floats_close(val, exp_rate):
                raise WorkerOutputError(
                    f"Worker output safety_errors.{rate_field} ({val!r}) does not match "
                    f"{numerator}/{denominator} ({exp_rate})."
                )

    cal = metrics["calibration"]
    if not isinstance(cal, dict):
        raise WorkerOutputError(
            "Worker output field 'evaluation.metrics.calibration' must be an object."
        )
    _validate_exact_keys(cal, _CALIBRATION_KEY_SET, "evaluation.metrics.calibration")
    if not _is_finite_number_in_range(cal["multiclass_brier_score"], 0.0, 2.0):
        raise WorkerOutputError(
            "Worker output field 'evaluation.metrics.calibration.multiclass_brier_score' "
            "must be a finite number in [0.0, 2.0]."
        )
    if not _is_finite_number_in_range(cal["top_label_ece"], 0.0, 1.0):
        raise WorkerOutputError(
            "Worker output field 'evaluation.metrics.calibration.top_label_ece' "
            "must be a finite number in [0.0, 1.0]."
        )
    num_bins = cal["num_bins"]
    if not _is_non_bool_int(num_bins) or num_bins <= 0:
        raise WorkerOutputError(
            "Worker output field 'evaluation.metrics.calibration.num_bins' must be a positive integer."
        )
    _validate_reliability_bins(
        cal["reliability_bins"],
        num_bins=num_bins,
        sample_count=sample_count,
        top_label_ece=float(cal["top_label_ece"]),
    )
    _validate_confidence_profiles(
        cal["confidence_profiles"],
        counts=counts,
        sample_count=sample_count,
    )

    _validate_per_category(
        metrics["per_category"],
        support_by_label=support_by_label,
        sample_count=sample_count,
    )


def validate_worker_record(
    record: Any,
    *,
    expected_candidate_key: str,
) -> dict[str, Any]:
    """Validate the JSON payload returned by an isolated single-candidate worker.

    Rejects missing fields, wrong types, mismatched ``candidate_key``, or
    inconsistent counts/metrics without silently repairing malformed records.
    """
    if not isinstance(record, dict):
        raise WorkerOutputError(
            f"Worker output must be a JSON object, got {type(record).__name__}."
        )

    for str_field in (
        "candidate_key",
        "display_name",
        "role",
        "model_id",
        "model_revision",
        "onnx_sha256",
    ):
        value = record.get(str_field)
        if not isinstance(value, str) or not value.strip():
            raise WorkerOutputError(
                f"Worker output field '{str_field}' must be a non-empty string."
            )

    if record["candidate_key"] != expected_candidate_key:
        raise WorkerOutputError(
            f"Worker output candidate_key {record['candidate_key']!r} does not match "
            f"requested candidate {expected_candidate_key!r}."
        )

    memory = record.get("memory")
    if not isinstance(memory, dict):
        raise WorkerOutputError("Worker output field 'memory' must be an object.")
    if not isinstance(memory.get("isolated_subprocess"), bool):
        raise WorkerOutputError(
            "Worker output field 'memory.isolated_subprocess' must be a boolean."
        )
    sampling_ok = memory.get("sampling_ok")
    if not isinstance(sampling_ok, bool):
        raise WorkerOutputError(
            "Worker output field 'memory.sampling_ok' must be a boolean."
        )
    sampling_error = memory.get("sampling_error")
    if sampling_ok:
        if sampling_error is not None:
            raise WorkerOutputError(
                "Worker output field 'memory.sampling_error' must be null when sampling_ok is true."
            )
        for mem_field in ("baseline_rss_mb", "peak_rss_mb", "peak_rss_delta_mb"):
            if not _is_finite_non_negative_number(memory.get(mem_field)):
                raise WorkerOutputError(
                    f"Worker output field 'memory.{mem_field}' must be a finite non-negative number "
                    "when sampling_ok is true."
                )
    else:
        if not isinstance(sampling_error, str) or not sampling_error.strip():
            raise WorkerOutputError(
                "Worker output field 'memory.sampling_error' must be a non-empty string "
                "when sampling_ok is false."
            )
        for mem_field in ("baseline_rss_mb", "peak_rss_mb", "peak_rss_delta_mb"):
            if memory.get(mem_field) is not None:
                raise WorkerOutputError(
                    f"Worker output field 'memory.{mem_field}' must be null when sampling_ok is false."
                )

    evaluation = record.get("evaluation")
    if not isinstance(evaluation, dict):
        raise WorkerOutputError("Worker output field 'evaluation' must be an object.")

    for int_field in ("total_examples", "scored_count", "rejected_input_count"):
        value = evaluation.get(int_field)
        if not _is_non_bool_int(value) or value < 0:
            raise WorkerOutputError(
                f"Worker output field 'evaluation.{int_field}' must be a non-negative integer."
            )

    total = evaluation["total_examples"]
    scored = evaluation["scored_count"]
    rejected = evaluation["rejected_input_count"]
    if scored + rejected != total:
        raise WorkerOutputError(
            f"Worker output count mismatch: scored_count ({scored}) + "
            f"rejected_input_count ({rejected}) != total_examples ({total})."
        )

    _validate_rejected_inputs(evaluation.get("rejected_inputs"), rejected)
    _validate_timing(
        evaluation.get("timing"),
        scored_count=scored,
        rejected_count=rejected,
    )
    _validate_metrics(evaluation.get("metrics"), scored_count=scored)

    return record


class _RSSMonitor:
    """Periodically sample process RSS during one candidate evaluation run.

    Measurement semantics (observational estimates, not absolute maxima):
    - ``baseline_rss_mb``: RSS sampled after process startup and module imports.
    - ``peak_rss_mb``: maximum RSS observed by periodic sampling during evaluation.
    - ``peak_rss_delta_mb``: sampled peak above ``baseline_rss_mb`` (clamped >= 0).
    - Because sampling runs on a 20 ms interval by default, very short-lived
      memory spikes between samples can be missed.
    - If sampling fails at any point (baseline, background loop, or final read),
      ``sampling_ok`` is set to ``False``, ``sampling_error`` records the error
      summary, and all RSS measurements are reported as ``None`` so incomplete
      data is never presented as a trustworthy peak.
    """

    def __init__(
        self,
        *,
        isolated_subprocess: bool,
        interval_seconds: float = 0.02,
    ) -> None:
        self._isolated_subprocess = isolated_subprocess
        self._interval = interval_seconds
        self._stop = threading.Event()
        self._state_lock = threading.Lock()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._started = False
        self._sampling_error: str | None = None
        self.baseline_mb: float | None = None
        self.peak_mb: float | None = None
        try:
            self._process: psutil.Process | None = psutil.Process()
            initial_mb = self._rss_mb()
            self.baseline_mb = initial_mb
            self.peak_mb = initial_mb
        except Exception as exc:
            self._process = None
            self._record_error(exc)

    def _record_error(self, exc: BaseException) -> None:
        detail = f"{type(exc).__name__}: {exc}".strip()
        if len(detail) > _SAMPLING_ERROR_MAX_CHARS:
            detail = f"{detail[:_SAMPLING_ERROR_MAX_CHARS]}... [truncated]"
        with self._state_lock:
            if self._sampling_error is None:
                self._sampling_error = detail
        self._stop.set()

    def _rss_mb(self) -> float:
        assert self._process is not None
        value = self._process.memory_info().rss / (1024.0 * 1024.0)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"Invalid RSS reading: {value!r}")
        return value

    def _sample(self) -> None:
        while not self._stop.wait(self._interval):
            try:
                reading = self._rss_mb()
            except Exception as exc:
                self._record_error(exc)
                return
            with self._state_lock:
                if self.peak_mb is None or reading > self.peak_mb:
                    self.peak_mb = reading

    def start(self) -> None:
        with self._state_lock:
            already_failed = self._sampling_error is not None
        if not self._started and not already_failed:
            self._started = True
            self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._started and self._thread.is_alive():
            self._thread.join()

        with self._state_lock:
            failed = self._sampling_error is not None

        if not failed:
            try:
                final_mb = self._rss_mb()
            except Exception as exc:
                self._record_error(exc)
            else:
                with self._state_lock:
                    if self.peak_mb is None or final_mb > self.peak_mb:
                        self.peak_mb = final_mb

        with self._state_lock:
            error = self._sampling_error
            baseline = self.baseline_mb
            peak = self.peak_mb

        if error is not None or baseline is None or peak is None:
            return {
                "isolated_subprocess": self._isolated_subprocess,
                "sampling_ok": False,
                "sampling_error": error or "RSS sampling produced no valid measurements.",
                "baseline_rss_mb": None,
                "peak_rss_mb": None,
                "peak_rss_delta_mb": None,
            }

        return {
            "isolated_subprocess": self._isolated_subprocess,
            "sampling_ok": True,
            "sampling_error": None,
            "baseline_rss_mb": round(baseline, 2),
            "peak_rss_mb": round(peak, 2),
            "peak_rss_delta_mb": round(max(0.0, peak - baseline), 2),
        }


def build_provider_for_candidate(
    candidate: Mapping[str, Any],
    *,
    runtime_defaults: Mapping[str, Any],
    num_threads: int | None = None,
) -> CrossEncoderNLIProvider:
    """Construct a CrossEncoderNLIProvider from pinned candidate metadata."""
    if not isinstance(candidate, Mapping) or "expected_labels" not in candidate:
        raise ValueError("Candidate definition is missing required 'expected_labels' mapping.")
    raw_labels = candidate["expected_labels"]
    if not isinstance(raw_labels, Mapping):
        raise ValueError("Candidate 'expected_labels' must be a mapping.")

    return CrossEncoderNLIProvider(
        model_id=candidate["model_id"],
        model_revision=candidate["model_revision"],
        onnx_filename=candidate["onnx_filename"],
        expected_sha256=candidate["expected_sha256"],
        expected_file_sha256=candidate["expected_file_sha256"],
        expected_labels=raw_labels,
        max_length=int(runtime_defaults["max_length"]),
        batch_size=int(runtime_defaults["batch_size"]),
        num_threads=int(num_threads or runtime_defaults["num_threads"]),
    )


def _example_to_evidence_item(example: LabelledNLIExample, index: int) -> EvidenceItem:
    passage = RetrievedPassage(
        text=example.premise,
        source_type="eval",
        source_id=example.source_id,
        chunk_index=index,
        score=1.0,
        locator_type="eval_example",
        locator={"example_id": example.example_id, "category": example.category},
    )
    return EvidenceItem.from_retrieved_passage(passage)


def evaluate_candidate_on_examples(
    provider: NLIProvider,
    examples: Sequence[LabelledNLIExample],
) -> dict[str, Any]:
    """Evaluate one split with an NLIProvider, tracking input-length rejections explicitly.

    Any ``NLIInputError`` (e.g., >512 combined tokens under strict non-truncation)
    is recorded as a rejected example and NEVER silently converted into ``neutral``
    or an abstention verdict. Any ``NLIModelLoadError`` or ``NLIInferenceError``
    propagates immediately without masking.
    """
    scored_examples: list[LabelledNLIExample] = []
    observations: list[PredictionObservation] = []
    rejected_inputs: list[dict[str, Any]] = []
    latencies_ms: list[float] = []

    # Separate one-time lazy model load + single warmup pair from per-example latency.
    warmup_started = time.perf_counter()
    warmup_item = EvidenceItem.from_retrieved_passage(
        RetrievedPassage(
            text="Warmup premise.",
            source_type="eval",
            source_id="warmup",
            chunk_index=0,
            score=1.0,
            locator_type="warmup",
            locator={"warmup": True},
        )
    )
    provider.evaluate("Warmup hypothesis.", [warmup_item])
    load_and_warmup_seconds = time.perf_counter() - warmup_started

    for index, example in enumerate(examples):
        evidence_item = _example_to_evidence_item(example, index)
        started = time.perf_counter()
        try:
            results = provider.evaluate(example.hypothesis, [evidence_item])
        except NLIInputError as exc:
            rejected_inputs.append(
                {
                    "example_id": example.example_id,
                    "source_id": example.source_id,
                    "category": example.category,
                    "gold_label": example.label,
                    "error": str(exc),
                }
            )
            continue

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        latencies_ms.append(elapsed_ms)

        result = results[0]
        scored_examples.append(example)
        observations.append(
            PredictionObservation(
                example_id=example.example_id,
                predicted_label=result.predicted_label.value,
                probabilities={
                    "entailment": result.scores.entailment,
                    "contradiction": result.scores.contradiction,
                    "neutral": result.scores.neutral,
                },
            )
        )

    metrics = (
        evaluate_predictions(scored_examples, observations)
        if scored_examples
        else None
    )
    total_ms = sum(latencies_ms)
    timing = {
        "load_and_warmup_seconds": load_and_warmup_seconds,
        "scored_count": len(scored_examples),
        "rejected_input_count": len(rejected_inputs),
        "latency_mean_ms": statistics.mean(latencies_ms) if latencies_ms else None,
        "latency_p50_ms": linear_percentile(latencies_ms, 0.50),
        "latency_p95_ms": linear_percentile(latencies_ms, 0.95),
        "throughput_pairs_per_second": (
            len(latencies_ms) / (total_ms / 1000.0) if total_ms > 0 else None
        ),
    }

    return {
        "total_examples": len(examples),
        "scored_count": len(scored_examples),
        "rejected_input_count": len(rejected_inputs),
        "rejected_inputs": rejected_inputs,
        "timing": timing,
        "metrics": metrics,
    }


def _execute_single_candidate(
    *,
    cand: Mapping[str, Any],
    runtime_defaults: Mapping[str, Any],
    examples: Sequence[LabelledNLIExample],
    threads: int | None,
    isolated_subprocess: bool,
) -> dict[str, Any]:
    gc.collect()
    rss = _RSSMonitor(isolated_subprocess=isolated_subprocess)
    provider: CrossEncoderNLIProvider | None = None
    memory: dict[str, Any] | None = None
    active_error: BaseException | None = None
    try:
        rss.start()
        provider = build_provider_for_candidate(
            cand,
            runtime_defaults=runtime_defaults,
            num_threads=threads,
        )
        evaluation = evaluate_candidate_on_examples(provider, examples)
    except BaseException as exc:
        active_error = exc
        raise
    finally:
        try:
            memory = rss.stop()
        except Exception:
            if active_error is None:
                raise
        if provider is not None:
            del provider
        gc.collect()

    return {
        "candidate_key": cand["key"],
        "display_name": cand["display_name"],
        "role": cand["role"],
        "model_id": cand["model_id"],
        "model_revision": cand["model_revision"],
        "onnx_sha256": cand["expected_sha256"],
        "memory": memory,
        "evaluation": evaluation,
    }


def _run_candidate_in_subprocess(
    *,
    candidate_key: str,
    dataset_path: Path,
    expected_track: str,
    expected_split: str,
    threads: int | None,
    timeout_seconds: float = DEFAULT_SUBPROCESS_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    timeout = _validate_timeout_seconds(timeout_seconds)
    with tempfile.TemporaryDirectory(prefix="veridoc_m13_worker_") as tmp_dir:
        worker_out = Path(tmp_dir) / f"{candidate_key}_{expected_split}.json"
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--_single-worker",
            "--candidates",
            candidate_key,
            "--track",
            expected_track,
            "--_worker-dataset",
            str(dataset_path.resolve()),
            "--_worker-split",
            expected_split,
            "--output-json",
            str(worker_out),
        ]
        if threads is not None:
            cmd.extend(["--threads", str(threads)])

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            diag = _format_timeout_diagnostics(exc.stdout, exc.stderr)
            raise WorkerTimeoutError(
                f"Isolated subprocess evaluation timed out for candidate '{candidate_key}' "
                f"on split '{expected_split}' after {timeout:g}s ({diag})."
            ) from exc

        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()
            raise WorkerExecutionError(
                f"Isolated subprocess evaluation failed for candidate '{candidate_key}' "
                f"on split '{expected_split}' (exit {proc.returncode}): {detail}"
            )

        if not worker_out.is_file():
            raise WorkerOutputError(
                f"Isolated subprocess evaluation for candidate '{candidate_key}' "
                f"on split '{expected_split}' did not produce expected output file: {worker_out}."
            )
        try:
            raw_record = load_json_file(worker_out)
        except (OSError, ValueError) as exc:
            raise WorkerOutputError(
                f"Isolated subprocess evaluation for candidate '{candidate_key}' "
                f"on split '{expected_split}' produced unreadable/invalid JSON: {exc}"
            ) from exc

        return validate_worker_record(
            raw_record,
            expected_candidate_key=candidate_key,
        )


def render_markdown_summary(report: dict[str, Any]) -> str:
    """Render a track-separated Markdown summary with explicit non-selection guardrails."""
    lines = [
        "# VeriDoc M1.3 ONNX NLI Evaluation Report",
        "",
        f"Generated (UTC): `{report['generated_at_utc']}`",
        "",
        "> **Scope & Epistemic Boundary:** NLI evaluates premise/hypothesis consistency,",
        "> not objective factual truth. General NLI benchmarks, VeriDoc-domain datasets,",
        "> and supplementary diagnostic slices are reported strictly separately below.",
        "> **No production model or verdict threshold is approved or selected by this report.**",
        "",
    ]

    for track_run in report.get("track_evaluations", []):
        lines.extend(
            [
                f"## Track: `{track_run['track']}` — Split: `{track_run['split']}`",
                "",
                f"- Dataset file: `{track_run['dataset']['file_name']}` "
                f"(SHA-256: `{track_run['dataset']['sha256']}`)",
                f"- Examples: `{track_run['dataset']['sample_count']}` "
                f"(Unique sources: `{track_run['dataset']['unique_source_count']}`)",
                f"- Label distribution: `{json.dumps(track_run['dataset']['label_counts'])}`",
            ]
        )
        if track_run["dataset"].get("is_pilot_sample"):
            lines.append(
                "- **Pilot sample warning:** Dataset has fewer than 200 examples; "
                "do not draw production reliability conclusions."
            )
        lines.extend(
            [
                "",
                "| Candidate | Scored / Total | Rejected (>512 tok) | Acc | Macro-F1 (3-class) | False Entail Rate | False Contra Rate | Neutral Overcommit | ECE | Brier [0,2] | p50 (ms) | Peak RSS (MB) | Isolated RSS |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for cand in track_run["candidates"]:
            ev = cand["evaluation"]
            m = ev["metrics"] or {}
            safety = m.get("safety_errors", {})
            cal = m.get("calibration", {})
            tim = ev["timing"]
            mem = cand["memory"]

            def _fmt(val: Any, digits: int = 4) -> str:
                return f"{val:.{digits}f}" if isinstance(val, (int, float)) else "—"

            iso_label = "yes" if mem.get("isolated_subprocess") else "no (in-process)"
            lines.append(
                f"| `{cand['model_id']}` | {ev['scored_count']}/{ev['total_examples']} "
                f"| {ev['rejected_input_count']} "
                f"| {_fmt(m.get('accuracy'))} "
                f"| {_fmt(m.get('macro_f1'))} "
                f"| {_fmt(safety.get('false_entailment_rate'))} "
                f"| {_fmt(safety.get('false_contradiction_rate'))} "
                f"| {_fmt(safety.get('neutral_overcommitment_rate'))} "
                f"| {_fmt(cal.get('top_label_ece'))} "
                f"| {_fmt(cal.get('multiclass_brier_score'))} "
                f"| {_fmt(tim.get('latency_p50_ms'), 2)} "
                f"| {_fmt(mem.get('peak_rss_mb'), 1)} "
                f"| {iso_label} |"
            )
        lines.append("")

    return "\n".join(lines)


def run_cli(arguments: argparse.Namespace) -> dict[str, Any]:
    config = load_json_file(CANDIDATES_CONFIG_PATH)
    requested_keys = arguments.candidates or [c["key"] for c in config["candidates"]]
    candidates = [c for c in config["candidates"] if c["key"] in requested_keys]
    if len(candidates) != len(requested_keys):
        known = {c["key"] for c in config["candidates"]}
        raise ValueError(
            f"Unknown candidate key(s): {sorted(set(requested_keys) - known)}."
        )

    if getattr(arguments, "_single_worker", False):
        if len(candidates) != 1:
            raise ValueError("Internal single-worker mode requires exactly one candidate.")
        examples, _ = load_and_validate_dataset(
            arguments._worker_dataset,
            expected_track=arguments.track,
            expected_split=arguments._worker_split,
        )
        worker_record = _execute_single_candidate(
            cand=candidates[0],
            runtime_defaults=config["runtime_defaults"],
            examples=examples,
            threads=arguments.threads,
            isolated_subprocess=True,
        )
        write_json_atomic(arguments.output_json, worker_record)
        return worker_record

    datasets_to_run: list[tuple[Path, tuple[LabelledNLIExample, ...], dict[str, Any]]] = []
    if arguments.calibration_dataset and arguments.held_out_dataset:
        cal_ex, cal_meta = load_and_validate_dataset(
            arguments.calibration_dataset,
            expected_track=arguments.track,
            expected_split="calibration",
        )
        test_ex, test_meta = load_and_validate_dataset(
            arguments.held_out_dataset,
            expected_track=arguments.track,
            expected_split="held_out_test",
        )
        validate_split_isolation(cal_ex, test_ex)
        datasets_to_run.extend(
            [
                (arguments.calibration_dataset, cal_ex, cal_meta),
                (arguments.held_out_dataset, test_ex, test_meta),
            ]
        )
    elif arguments.calibration_dataset:
        cal_ex, cal_meta = load_and_validate_dataset(
            arguments.calibration_dataset,
            expected_track=arguments.track,
            expected_split="calibration",
        )
        datasets_to_run.append((arguments.calibration_dataset, cal_ex, cal_meta))
    elif arguments.held_out_dataset:
        test_ex, test_meta = load_and_validate_dataset(
            arguments.held_out_dataset,
            expected_track=arguments.track,
            expected_split="held_out_test",
        )
        datasets_to_run.append((arguments.held_out_dataset, test_ex, test_meta))
    else:
        raise ValueError(
            "Supply at least one of --calibration-dataset or --held-out-dataset."
        )

    use_subprocesses = not getattr(arguments, "in_process", False)
    subprocess_timeout = _validate_timeout_seconds(
        getattr(
            arguments,
            "subprocess_timeout_seconds",
            DEFAULT_SUBPROCESS_TIMEOUT_SECONDS,
        )
    )
    track_evaluations: list[dict[str, Any]] = []

    for dataset_path, examples, dataset_meta in datasets_to_run:
        candidate_runs: list[dict[str, Any]] = []
        for cand in candidates:
            if use_subprocesses:
                run_record = _run_candidate_in_subprocess(
                    candidate_key=cand["key"],
                    dataset_path=dataset_path,
                    expected_track=dataset_meta["track"],
                    expected_split=dataset_meta["split"],
                    threads=arguments.threads,
                    timeout_seconds=subprocess_timeout,
                )
            else:
                run_record = _execute_single_candidate(
                    cand=cand,
                    runtime_defaults=config["runtime_defaults"],
                    examples=examples,
                    threads=arguments.threads,
                    isolated_subprocess=False,
                )
            candidate_runs.append(run_record)

        track_evaluations.append(
            {
                "track": dataset_meta["track"],
                "split": dataset_meta["split"],
                "dataset": dataset_meta,
                "candidates": candidate_runs,
            }
        )

    report = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "production_model_selected": False,
        "isolated_subprocess_rss": use_subprocesses,
        "track_evaluations": track_evaluations,
    }
    write_json_atomic(arguments.output_json, report)
    if arguments.output_markdown is not None:
        arguments.output_markdown.parent.mkdir(parents=True, exist_ok=True)
        arguments.output_markdown.write_text(
            render_markdown_summary(report),
            encoding="utf-8",
        )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate pinned MiniLM and DeBERTa ONNX NLI models on isolated M1.3 tracks."
    )
    parser.add_argument(
        "--candidates",
        nargs="+",
        choices=("minilm", "deberta"),
        default=["minilm", "deberta"],
    )
    parser.add_argument(
        "--track",
        choices=("general_benchmark", "veridoc_domain", "supplementary_diagnostic"),
        default=None,
    )
    parser.add_argument("--calibration-dataset", type=Path, default=None)
    parser.add_argument("--held-out-dataset", type=Path, default=None)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument(
        "--subprocess-timeout-seconds",
        type=float,
        default=DEFAULT_SUBPROCESS_TIMEOUT_SECONDS,
        help=(
            "Maximum wall-clock seconds allowed per isolated candidate/split "
            f"subprocess (positive finite number; default: {DEFAULT_SUBPROCESS_TIMEOUT_SECONDS:g})."
        ),
    )
    parser.add_argument(
        "--in-process",
        action="store_true",
        help="Disable subprocess isolation (makes peak RSS order-dependent).",
    )
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, default=None)

    # Internal flags used strictly for per-candidate subprocess memory isolation.
    parser.add_argument("--_single-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--_worker-dataset", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_worker-split", type=str, default=None, help=argparse.SUPPRESS)

    arguments = parser.parse_args()
    if arguments.threads is not None and arguments.threads <= 0:
        parser.error("--threads must be positive.")
    try:
        arguments.subprocess_timeout_seconds = _validate_timeout_seconds(
            arguments.subprocess_timeout_seconds
        )
    except ValueError as exc:
        parser.error(str(exc))

    run_cli(arguments)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
