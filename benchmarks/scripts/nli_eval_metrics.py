"""Dataset validation, split-leakage guards, and NLI evaluation metrics for M1.3.

This module is isolated benchmark/evaluation infrastructure. It introduces no
production dependencies, verdict thresholds, or claim-level verdict policies.

Metric conventions:
- Overall ``macro_f1``: unweighted arithmetic mean of F1 across all three NLI
  classes (``entailment``, ``contradiction``, ``neutral``).
- Category ``macro_f1`` (``per_category[cat]["macro_f1"]``): unweighted
  arithmetic mean of F1 across only the active NLI classes with non-zero gold
  support (``support > 0``) in that category, reported alongside
  ``class_support`` and ``active_classes``. Mispredictions into zero-support
  classes still penalize active-class recall and therefore lower category
  ``macro_f1``, while a 100%-accurate single-class category reports ``1.0``
  rather than ``0.3333``.
- ``multiclass_brier_score``: unnormalized sum of squared probability errors
  across the three classes averaged over N examples,
  ``(1/N) * sum_i sum_c (p_{i,c} - y_{i,c})^2``, with range ``[0.0, 2.0]``.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
import csv
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any


NLI_LABELS: tuple[str, ...] = ("entailment", "contradiction", "neutral")
# Deterministic tie-break order matching backend/app/schemas/verification.py.
NLI_TIE_BREAK_ORDER: tuple[str, ...] = ("neutral", "contradiction", "entailment")
NLI_SCORE_SUM_TOLERANCE = 1e-6

DATASET_TRACKS: frozenset[str] = frozenset(
    {"general_benchmark", "veridoc_domain", "supplementary_diagnostic"}
)
DATASET_SPLITS: frozenset[str] = frozenset({"calibration", "held_out_test"})
PILOT_SAMPLE_WARNING_THRESHOLD = 200
NEAR_DUPLICATE_JACCARD_THRESHOLD = 0.90

_WHITESPACE_RE = re.compile(r"\s+")
_WORD_TOKEN_RE = re.compile(r"\w+", flags=re.UNICODE)


class DatasetValidationError(ValueError):
    """Raised when an M1.3 evaluation dataset violates schema, duplicate, or leakage rules."""


@dataclass(frozen=True)
class LabelledNLIExample:
    """One validated NLI evaluation pair with source-grouping and provenance metadata."""

    example_id: str
    track: str
    split: str
    source_id: str
    category: str
    premise: str
    hypothesis: str
    label: str
    provenance: str


@dataclass(frozen=True)
class PredictionObservation:
    """One NLI model prediction aligned to a validated LabelledNLIExample."""

    example_id: str
    predicted_label: str
    probabilities: dict[str, float]


def normalize_text_for_dedup(text: str) -> str:
    """Normalize text for duplicate/leakage detection only (never used for inference)."""
    return _WHITESPACE_RE.sub(" ", text.strip()).casefold()


def load_json_file(path: Path) -> Any:
    """Load UTF-8 JSON from disk."""
    with path.open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def write_json_atomic(path: Path, payload: Any) -> None:
    """Atomically write UTF-8 JSON without allowing NaN/Infinity."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp_path.replace(path)


def linear_percentile(values: Sequence[float], quantile: float) -> float | None:
    """Linearly interpolated percentile in [0.0, 1.0], or None when empty."""
    if not values:
        return None
    if quantile < 0.0 or quantile > 1.0:
        raise ValueError("quantile must be between 0.0 and 1.0.")
    ordered = sorted(values)
    pos = (len(ordered) - 1) * quantile
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    weight = pos - lo
    return ordered[lo] * (1.0 - weight) + ordered[hi] * weight


def _token_set(text: str) -> frozenset[str]:
    return frozenset(_WORD_TOKEN_RE.findall(text.casefold()))


def _jaccard_similarity(left: frozenset[str], right: frozenset[str]) -> float:
    if not left and not right:
        return 1.0
    union = left | right
    if not union:
        return 0.0
    return len(left & right) / len(union)


def _require_identifier(value: Any, field_name: str, location: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise DatasetValidationError(
            f"{location}: '{field_name}' must be a non-empty string without surrounding whitespace."
        )
    return value


def _require_content_text(value: Any, field_name: str, location: str) -> str:
    """Require non-empty text while preserving original whitespace verbatim for tokenization."""
    if not isinstance(value, str) or not value.strip():
        raise DatasetValidationError(
            f"{location}: '{field_name}' must be a non-empty, non-whitespace string."
        )
    return value


def parse_example_record(record: Mapping[str, Any], *, location: str) -> LabelledNLIExample:
    """Validate one raw dictionary row from JSONL or CSV into LabelledNLIExample."""
    if not isinstance(record, Mapping):
        raise DatasetValidationError(f"{location}: record must be an object/mapping.")

    example_id = _require_identifier(record.get("example_id"), "example_id", location)
    track = _require_identifier(record.get("track"), "track", location)
    if track not in DATASET_TRACKS:
        raise DatasetValidationError(
            f"{location}: invalid track {track!r}; expected one of {sorted(DATASET_TRACKS)}."
        )

    split = _require_identifier(record.get("split"), "split", location)
    if split not in DATASET_SPLITS:
        raise DatasetValidationError(
            f"{location}: invalid split {split!r}; expected one of {sorted(DATASET_SPLITS)}."
        )

    source_id = _require_identifier(record.get("source_id"), "source_id", location)
    category = _require_identifier(record.get("category"), "category", location)
    premise = _require_content_text(record.get("premise"), "premise", location)
    hypothesis = _require_content_text(record.get("hypothesis"), "hypothesis", location)

    raw_label = record.get("label")
    if not isinstance(raw_label, str) or raw_label != raw_label.strip():
        raise DatasetValidationError(
            f"{location}: 'label' must be one of {list(NLI_LABELS)} without surrounding whitespace."
        )
    label = raw_label.lower()
    if raw_label != label or label not in NLI_LABELS:
        raise DatasetValidationError(
            f"{location}: invalid label {raw_label!r}; expected lowercase {list(NLI_LABELS)}."
        )

    provenance = _require_identifier(record.get("provenance"), "provenance", location)

    return LabelledNLIExample(
        example_id=example_id,
        track=track,
        split=split,
        source_id=source_id,
        category=category,
        premise=premise,
        hypothesis=hypothesis,
        label=label,
        provenance=provenance,
    )


def _validate_example_instance(example: Any, index: int) -> LabelledNLIExample:
    """Validate a LabelledNLIExample object (even if constructed directly in Python)."""
    if not isinstance(example, LabelledNLIExample):
        raise DatasetValidationError(
            f"examples[{index}]: expected LabelledNLIExample, got {type(example).__name__}."
        )
    return parse_example_record(
        {
            "example_id": example.example_id,
            "track": example.track,
            "split": example.split,
            "source_id": example.source_id,
            "category": example.category,
            "premise": example.premise,
            "hypothesis": example.hypothesis,
            "label": example.label,
            "provenance": example.provenance,
        },
        location=f"examples[{index}]",
    )


def _near_duplicate_matches(
    left_examples: Sequence[LabelledNLIExample],
    right_examples: Sequence[LabelledNLIExample],
    *,
    same_collection: bool,
    threshold: float = NEAR_DUPLICATE_JACCARD_THRESHOLD,
) -> list[dict[str, Any]]:
    if threshold <= 0.0 or threshold > 1.0:
        raise ValueError("threshold must be in (0.0, 1.0].")

    left_sigs = [
        (ex.example_id, ex.source_id, _token_set(ex.premise), _token_set(ex.hypothesis))
        for ex in left_examples
    ]
    right_sigs = (
        left_sigs
        if same_collection
        else [
            (ex.example_id, ex.source_id, _token_set(ex.premise), _token_set(ex.hypothesis))
            for ex in right_examples
        ]
    )

    flagged: list[dict[str, Any]] = []
    for idx, (id_a, src_a, p_a, h_a) in enumerate(left_sigs):
        start_j = (idx + 1) if same_collection else 0
        for jdx in range(start_j, len(right_sigs)):
            id_b, src_b, p_b, h_b = right_sigs[jdx]
            p_sim = _jaccard_similarity(p_a, p_b)
            if p_sim < threshold:
                continue
            h_sim = _jaccard_similarity(h_a, h_b)
            if h_sim >= threshold:
                flagged.append(
                    {
                        "left_example_id": id_a,
                        "right_example_id": id_b,
                        "same_source_id": src_a == src_b,
                        "premise_jaccard": round(p_sim, 4),
                        "hypothesis_jaccard": round(h_sim, 4),
                    }
                )
    flagged.sort(key=lambda item: (item["left_example_id"], item["right_example_id"]))
    return flagged


def find_near_duplicates(
    examples: Sequence[LabelledNLIExample],
    *,
    threshold: float = NEAR_DUPLICATE_JACCARD_THRESHOLD,
) -> list[dict[str, Any]]:
    """Flag high token-overlap pairs within a single split."""
    return _near_duplicate_matches(
        examples,
        examples,
        same_collection=True,
        threshold=threshold,
    )


def validate_example_collection(
    examples: Sequence[LabelledNLIExample],
    *,
    expected_track: str | None = None,
    expected_split: str | None = None,
) -> dict[str, Any]:
    """Validate single-track/single-split homogeneity and reject exact pair duplicates.

    Within a single split, multiple distinct hypotheses for the same premise and
    ``source_id`` are explicitly permitted.
    """
    if not examples:
        raise DatasetValidationError("Evaluation dataset cannot be empty.")

    validated_examples = [
        _validate_example_instance(ex, idx) for idx, ex in enumerate(examples)
    ]

    tracks = {ex.track for ex in validated_examples}
    if len(tracks) != 1:
        raise DatasetValidationError(
            f"Dataset mixes multiple evaluation tracks {sorted(tracks)}; "
            "keep general_benchmark, veridoc_domain, and supplementary_diagnostic separate."
        )
    actual_track = next(iter(tracks))
    if expected_track is not None and actual_track != expected_track:
        raise DatasetValidationError(
            f"Expected dataset track {expected_track!r}, got {actual_track!r}."
        )

    splits = {ex.split for ex in validated_examples}
    if len(splits) != 1:
        raise DatasetValidationError(
            f"Dataset file mixes splits {sorted(splits)}; store calibration and held_out_test separately."
        )
    actual_split = next(iter(splits))
    if expected_split is not None and actual_split != expected_split:
        raise DatasetValidationError(
            f"Expected dataset split {expected_split!r}, got {actual_split!r}."
        )

    seen_ids: set[str] = set()
    seen_pairs: dict[tuple[str, str], str] = {}
    label_counts: Counter[str] = Counter()
    category_counts: Counter[str] = Counter()
    source_ids: set[str] = set()

    for ex in validated_examples:
        if ex.example_id in seen_ids:
            raise DatasetValidationError(
                f"Duplicate example_id detected: {ex.example_id!r}."
            )
        seen_ids.add(ex.example_id)

        norm_pair = (
            normalize_text_for_dedup(ex.premise),
            normalize_text_for_dedup(ex.hypothesis),
        )
        if norm_pair in seen_pairs:
            prior_id = seen_pairs[norm_pair]
            raise DatasetValidationError(
                f"Duplicate normalized (premise, hypothesis) pair between "
                f"{prior_id!r} and {ex.example_id!r}."
            )
        seen_pairs[norm_pair] = ex.example_id

        label_counts[ex.label] += 1
        category_counts[ex.category] += 1
        source_ids.add(ex.source_id)

    near_duplicates = find_near_duplicates(validated_examples)

    return {
        "track": actual_track,
        "split": actual_split,
        "sample_count": len(validated_examples),
        "unique_source_count": len(source_ids),
        "label_counts": {label: label_counts[label] for label in NLI_LABELS},
        "missing_labels": [label for label in NLI_LABELS if label_counts[label] == 0],
        "category_counts": dict(sorted(category_counts.items())),
        "near_duplicate_pairs": near_duplicates,
        "is_pilot_sample": len(validated_examples) < PILOT_SAMPLE_WARNING_THRESHOLD,
    }


def load_and_validate_dataset(
    path: Path,
    *,
    expected_track: str | None = None,
    expected_split: str | None = None,
) -> tuple[tuple[LabelledNLIExample, ...], dict[str, Any]]:
    """Load a JSONL or CSV M1.3 dataset, validate all invariants, and compute SHA-256."""
    if not path.is_file():
        raise DatasetValidationError(f"Dataset file does not exist: {path}")

    suffix = path.suffix.lower()
    examples: list[LabelledNLIExample] = []

    if suffix == ".jsonl":
        with path.open("r", encoding="utf-8-sig") as handle:
            for line_no, raw_line in enumerate(handle, start=1):
                if not raw_line.strip():
                    continue
                try:
                    record = json.loads(raw_line)
                except ValueError as exc:
                    raise DatasetValidationError(
                        f"{path.name}:{line_no}: invalid JSON: {exc}"
                    ) from exc
                examples.append(
                    parse_example_record(record, location=f"{path.name}:{line_no}")
                )
    elif suffix == ".csv":
        required_cols = {
            "example_id",
            "track",
            "split",
            "source_id",
            "category",
            "premise",
            "hypothesis",
            "label",
            "provenance",
        }
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or not required_cols.issubset(set(reader.fieldnames)):
                missing = sorted(required_cols - set(reader.fieldnames or ()))
                raise DatasetValidationError(
                    f"{path.name}: missing required CSV columns: {missing}."
                )
            for row_no, row in enumerate(reader, start=2):
                examples.append(
                    parse_example_record(row, location=f"{path.name}:{row_no}")
                )
    else:
        raise DatasetValidationError(
            f"Unsupported dataset file extension {suffix!r}; use '.jsonl' or '.csv'."
        )

    summary = validate_example_collection(
        examples,
        expected_track=expected_track,
        expected_split=expected_split,
    )

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)

    metadata = {
        "file_name": path.name,
        "sha256": digest.hexdigest(),
        **summary,
    }
    return tuple(examples), metadata


def validate_split_isolation(
    calibration_examples: Sequence[LabelledNLIExample],
    held_out_examples: Sequence[LabelledNLIExample],
    *,
    near_duplicate_threshold: float = NEAR_DUPLICATE_JACCARD_THRESHOLD,
) -> None:
    """Enforce zero ID, source, pair, premise, hypothesis, or near-duplicate leakage across splits."""
    cal_summary = validate_example_collection(
        calibration_examples, expected_split="calibration"
    )
    test_summary = validate_example_collection(
        held_out_examples, expected_split="held_out_test"
    )

    if cal_summary["track"] != test_summary["track"]:
        raise DatasetValidationError(
            f"Calibration track ({cal_summary['track']!r}) and held-out test track "
            f"({test_summary['track']!r}) must match."
        )

    cal_ids = {ex.example_id for ex in calibration_examples}
    test_ids = {ex.example_id for ex in held_out_examples}
    shared_ids = sorted(cal_ids & test_ids)
    if shared_ids:
        raise DatasetValidationError(
            f"Split leakage: overlapping example_id values across calibration and held_out_test: {shared_ids[:5]}."
        )

    cal_sources = {ex.source_id for ex in calibration_examples}
    test_sources = {ex.source_id for ex in held_out_examples}
    shared_sources = sorted(cal_sources & test_sources)
    if shared_sources:
        raise DatasetValidationError(
            f"Source-group split leakage: overlapping source_id values across calibration and held_out_test: {shared_sources[:5]}."
        )

    cal_pairs: dict[tuple[str, str], str] = {}
    for ex in sorted(calibration_examples, key=lambda item: item.example_id):
        key = (normalize_text_for_dedup(ex.premise), normalize_text_for_dedup(ex.hypothesis))
        cal_pairs.setdefault(key, ex.example_id)

    exact_pair_leaks: list[tuple[str, str]] = []
    for ex in sorted(held_out_examples, key=lambda item: item.example_id):
        key = (normalize_text_for_dedup(ex.premise), normalize_text_for_dedup(ex.hypothesis))
        if key in cal_pairs:
            exact_pair_leaks.append((cal_pairs[key], ex.example_id))
    if exact_pair_leaks:
        cal_id, test_id = exact_pair_leaks[0]
        raise DatasetValidationError(
            f"Cross-split exact (premise, hypothesis) duplicate between calibration "
            f"{cal_id!r} and held_out_test {test_id!r} ({len(exact_pair_leaks)} pair(s))."
        )

    cal_premises: dict[str, str] = {}
    for ex in sorted(calibration_examples, key=lambda item: item.example_id):
        cal_premises.setdefault(normalize_text_for_dedup(ex.premise), ex.example_id)

    premise_leaks: list[tuple[str, str]] = []
    for ex in sorted(held_out_examples, key=lambda item: item.example_id):
        norm_p = normalize_text_for_dedup(ex.premise)
        if norm_p in cal_premises:
            premise_leaks.append((cal_premises[norm_p], ex.example_id))
    if premise_leaks:
        cal_id, test_id = premise_leaks[0]
        raise DatasetValidationError(
            f"Premise split leakage: identical normalized evidence passage between "
            f"calibration {cal_id!r} and held_out_test {test_id!r} ({len(premise_leaks)} pair(s))."
        )

    cal_hypotheses: dict[str, str] = {}
    for ex in sorted(calibration_examples, key=lambda item: item.example_id):
        cal_hypotheses.setdefault(normalize_text_for_dedup(ex.hypothesis), ex.example_id)

    hypothesis_leaks: list[tuple[str, str]] = []
    for ex in sorted(held_out_examples, key=lambda item: item.example_id):
        norm_h = normalize_text_for_dedup(ex.hypothesis)
        if norm_h in cal_hypotheses:
            hypothesis_leaks.append((cal_hypotheses[norm_h], ex.example_id))
    if hypothesis_leaks:
        cal_id, test_id = hypothesis_leaks[0]
        raise DatasetValidationError(
            f"Hypothesis split leakage: identical normalized claim between "
            f"calibration {cal_id!r} and held_out_test {test_id!r} ({len(hypothesis_leaks)} pair(s))."
        )

    cross_near_dups = _near_duplicate_matches(
        calibration_examples,
        held_out_examples,
        same_collection=False,
        threshold=near_duplicate_threshold,
    )
    if cross_near_dups:
        first = cross_near_dups[0]
        raise DatasetValidationError(
            f"Cross-split near-duplicate leakage between calibration {first['left_example_id']!r} "
            f"and held_out_test {first['right_example_id']!r} "
            f"(premise_jaccard={first['premise_jaccard']}, hypothesis_jaccard={first['hypothesis_jaccard']})."
        )


def predicted_label_from_probabilities(probabilities: Mapping[str, float]) -> str:
    """Return the deterministic highest-scoring label using NLI_TIE_BREAK_ORDER.

    On exact ties, conservative precedence applies:
    ``neutral`` > ``contradiction`` > ``entailment``.
    """
    return max(NLI_TIE_BREAK_ORDER, key=lambda label: float(probabilities[label]))


def _summary_stats(values: Sequence[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "mean": None, "p50": None, "p90": None}
    ordered = sorted(values)
    return {
        "count": len(ordered),
        "mean": sum(ordered) / len(ordered),
        "p50": linear_percentile(ordered, 0.50),
        "p90": linear_percentile(ordered, 0.90),
    }


def _compute_classification_and_safety(
    examples: Sequence[LabelledNLIExample],
    predictions_by_id: Mapping[str, PredictionObservation],
) -> dict[str, Any]:
    total = len(examples)
    if total == 0:
        raise ValueError("Cannot compute metrics on zero examples.")

    matrix: dict[str, dict[str, int]] = {
        gold: {pred: 0 for pred in NLI_LABELS} for gold in NLI_LABELS
    }
    correct = 0

    for ex in examples:
        obs = predictions_by_id[ex.example_id]
        matrix[ex.label][obs.predicted_label] += 1
        if ex.label == obs.predicted_label:
            correct += 1

    per_class: dict[str, dict[str, float | int]] = {}
    all_class_f1: list[float] = []
    active_class_f1: list[float] = []
    active_classes: list[str] = []
    class_support: dict[str, int] = {}

    for label in NLI_LABELS:
        tp = matrix[label][label]
        support = sum(matrix[label][p] for p in NLI_LABELS)
        class_support[label] = support
        predicted_total = sum(matrix[g][label] for g in NLI_LABELS)
        fp = predicted_total - tp
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / support if support > 0 else 0.0
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if (precision + recall) > 0.0
            else 0.0
        )
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
        all_class_f1.append(f1)
        if support > 0:
            active_classes.append(label)
            active_class_f1.append(f1)

    row_rates: dict[str, dict[str, float]] = {}
    for gold in NLI_LABELS:
        row_sum = sum(matrix[gold].values())
        row_rates[gold] = {
            pred: (matrix[gold][pred] / row_sum if row_sum > 0 else 0.0)
            for pred in NLI_LABELS
        }

    # Safety-critical error rates
    gold_neutral = class_support["neutral"]
    gold_contra = class_support["contradiction"]
    gold_entail = class_support["entailment"]

    non_entail_total = gold_neutral + gold_contra
    neutral_to_entail = matrix["neutral"]["entailment"]
    contra_to_entail = matrix["contradiction"]["entailment"]
    false_entail_total = neutral_to_entail + contra_to_entail

    non_contra_total = gold_neutral + gold_entail
    neutral_to_contra = matrix["neutral"]["contradiction"]
    entail_to_contra = matrix["entailment"]["contradiction"]
    false_contra_total = neutral_to_contra + entail_to_contra

    neutral_overcommit = neutral_to_entail + neutral_to_contra

    return {
        "sample_count": total,
        "accuracy": correct / total,
        "macro_f1": sum(all_class_f1) / len(all_class_f1),
        "active_class_macro_f1": sum(active_class_f1) / len(active_class_f1),
        "active_classes": active_classes,
        "class_support": class_support,
        "per_class": per_class,
        "confusion_matrix": {
            "labels": list(NLI_LABELS),
            "counts": matrix,
            "row_rates": row_rates,
        },
        "safety_errors": {
            "false_entailment_count": false_entail_total,
            "non_entailment_support": non_entail_total,
            "false_entailment_rate": (
                false_entail_total / non_entail_total if non_entail_total > 0 else None
            ),
            "neutral_to_entailment_count": neutral_to_entail,
            "neutral_to_entailment_rate": (
                neutral_to_entail / gold_neutral if gold_neutral > 0 else None
            ),
            "contradiction_to_entailment_count": contra_to_entail,
            "contradiction_to_entailment_rate": (
                contra_to_entail / gold_contra if gold_contra > 0 else None
            ),
            "false_contradiction_count": false_contra_total,
            "non_contradiction_support": non_contra_total,
            "false_contradiction_rate": (
                false_contra_total / non_contra_total if non_contra_total > 0 else None
            ),
            "neutral_to_contradiction_count": neutral_to_contra,
            "neutral_to_contradiction_rate": (
                neutral_to_contra / gold_neutral if gold_neutral > 0 else None
            ),
            "entailment_to_contradiction_count": entail_to_contra,
            "entailment_to_contradiction_rate": (
                entail_to_contra / gold_entail if gold_entail > 0 else None
            ),
            "neutral_overcommitment_count": neutral_overcommit,
            "neutral_support": gold_neutral,
            "neutral_overcommitment_rate": (
                neutral_overcommit / gold_neutral if gold_neutral > 0 else None
            ),
        },
    }


def _compute_calibration(
    examples: Sequence[LabelledNLIExample],
    predictions_by_id: Mapping[str, PredictionObservation],
    *,
    num_bins: int = 10,
) -> dict[str, Any]:
    """Compute unnormalized 3-class Brier score (range [0, 2]), 10-bin ECE, and profiles."""
    if num_bins <= 0:
        raise ValueError("num_bins must be positive.")

    total = len(examples)
    brier_sum = 0.0
    bin_conf_sums = [0.0] * num_bins
    bin_correct_counts = [0] * num_bins
    bin_totals = [0] * num_bins

    confidence_by_outcome: dict[str, list[float]] = defaultdict(list)

    for ex in examples:
        obs = predictions_by_id[ex.example_id]
        probs = obs.probabilities
        for label in NLI_LABELS:
            target = 1.0 if ex.label == label else 0.0
            brier_sum += (probs[label] - target) ** 2

        top_conf = probs[obs.predicted_label]
        is_correct = ex.label == obs.predicted_label
        bin_idx = min(int(top_conf * num_bins), num_bins - 1)
        bin_totals[bin_idx] += 1
        bin_conf_sums[bin_idx] += top_conf
        if is_correct:
            bin_correct_counts[bin_idx] += 1

        bucket_key = (
            f"correct_{obs.predicted_label}"
            if is_correct
            else f"false_{obs.predicted_label}"
        )
        confidence_by_outcome[bucket_key].append(top_conf)

    ece = 0.0
    bins_report: list[dict[str, Any]] = []
    for idx in range(num_bins):
        lo = idx / num_bins
        hi = (idx + 1) / num_bins
        count = bin_totals[idx]
        if count > 0:
            mean_conf = bin_conf_sums[idx] / count
            acc = bin_correct_counts[idx] / count
            gap = abs(acc - mean_conf)
            ece += (count / total) * gap
        else:
            mean_conf = None
            acc = None
            gap = None
        bins_report.append(
            {
                "bin_lower": round(lo, 4),
                "bin_upper": round(hi, 4),
                "count": count,
                "mean_confidence": mean_conf,
                "accuracy": acc,
                "abs_calibration_gap": gap,
            }
        )

    confidence_profiles = {
        key: _summary_stats(confidence_by_outcome[key])
        for key in (
            "correct_entailment",
            "false_entailment",
            "correct_contradiction",
            "false_contradiction",
            "correct_neutral",
            "false_neutral",
        )
    }

    return {
        "multiclass_brier_score": brier_sum / total,
        "top_label_ece": ece,
        "num_bins": num_bins,
        "reliability_bins": bins_report,
        "confidence_profiles": confidence_profiles,
    }


def evaluate_predictions(
    examples: Sequence[LabelledNLIExample],
    predictions: Sequence[PredictionObservation],
    *,
    num_calibration_bins: int = 10,
) -> dict[str, Any]:
    """Compute complete M1.3 NLI quality, safety-error, calibration, and category metrics."""
    summary = validate_example_collection(examples)

    if len(predictions) != len(examples):
        raise ValueError(
            f"Expected {len(examples)} predictions matching examples, got {len(predictions)}."
        )

    predictions_by_id: dict[str, PredictionObservation] = {}
    for idx, obs in enumerate(predictions):
        if not isinstance(obs, PredictionObservation):
            raise ValueError(
                f"predictions[{idx}] must be a PredictionObservation, got {type(obs).__name__}."
            )
        if not isinstance(obs.example_id, str) or not obs.example_id.strip():
            raise ValueError(f"predictions[{idx}] has an empty or invalid example_id.")
        if obs.example_id in predictions_by_id:
            raise ValueError(f"Duplicate prediction for example_id={obs.example_id!r}.")
        if not isinstance(obs.predicted_label, str) or obs.predicted_label not in NLI_LABELS:
            raise ValueError(
                f"Invalid predicted_label {obs.predicted_label!r} for {obs.example_id!r}."
            )
        if not isinstance(obs.probabilities, Mapping) or set(obs.probabilities.keys()) != set(
            NLI_LABELS
        ):
            raise ValueError(
                f"Prediction probabilities for {obs.example_id!r} must contain exact keys {list(NLI_LABELS)}."
            )

        normalized_probs: dict[str, float] = {}
        for label, score in obs.probabilities.items():
            if (
                isinstance(score, bool)
                or not isinstance(score, (int, float))
                or not math.isfinite(score)
                or score < 0.0
                or score > 1.0
            ):
                raise ValueError(
                    f"Invalid probability {score!r} for label {label!r} on {obs.example_id!r}."
                )
            normalized_probs[label] = float(score)

        prob_sum = sum(normalized_probs.values())
        if abs(prob_sum - 1.0) > NLI_SCORE_SUM_TOLERANCE:
            raise ValueError(
                f"Probabilities for {obs.example_id!r} must sum to 1.0 within "
                f"{NLI_SCORE_SUM_TOLERANCE}; got {prob_sum}."
            )

        expected_argmax_label = predicted_label_from_probabilities(normalized_probs)
        if obs.predicted_label != expected_argmax_label:
            raise ValueError(
                f"predicted_label {obs.predicted_label!r} on {obs.example_id!r} does not match "
                f"argmax/tie-break label {expected_argmax_label!r}."
            )

        predictions_by_id[obs.example_id] = PredictionObservation(
            example_id=obs.example_id,
            predicted_label=obs.predicted_label,
            probabilities=normalized_probs,
        )

    expected_ids = {ex.example_id for ex in examples}
    if set(predictions_by_id.keys()) != expected_ids:
        missing = sorted(expected_ids - set(predictions_by_id.keys()))
        extra = sorted(set(predictions_by_id.keys()) - expected_ids)
        raise ValueError(
            f"Predictions do not align with examples (missing={missing[:5]}, extra={extra[:5]})."
        )

    overall = _compute_classification_and_safety(examples, predictions_by_id)
    # Keep overall macro_f1 strictly as the 3-class convention; omit internal helper fields at top level.
    overall_public = {
        key: value
        for key, value in overall.items()
        if key not in {"active_class_macro_f1", "active_classes", "class_support"}
    }

    calibration = _compute_calibration(
        examples,
        predictions_by_id,
        num_bins=num_calibration_bins,
    )

    by_category_examples: dict[str, list[LabelledNLIExample]] = defaultdict(list)
    for ex in examples:
        by_category_examples[ex.category].append(ex)

    per_category: dict[str, Any] = {}
    for category in sorted(by_category_examples):
        cat_slice = _compute_classification_and_safety(
            by_category_examples[category],
            predictions_by_id,
        )
        per_category[category] = {
            "sample_count": cat_slice["sample_count"],
            "class_support": cat_slice["class_support"],
            "active_classes": cat_slice["active_classes"],
            "accuracy": cat_slice["accuracy"],
            # Category macro-F1 averages ONLY across classes present in this category (support > 0).
            "macro_f1": cat_slice["active_class_macro_f1"],
            "false_entailment_rate": cat_slice["safety_errors"]["false_entailment_rate"],
            "false_contradiction_rate": cat_slice["safety_errors"][
                "false_contradiction_rate"
            ],
            "neutral_overcommitment_rate": cat_slice["safety_errors"][
                "neutral_overcommitment_rate"
            ],
        }

    is_pilot = summary["is_pilot_sample"]
    pilot_notice = (
        f"PILOT SAMPLE ({len(examples)} < {PILOT_SAMPLE_WARNING_THRESHOLD} examples): "
        "insufficient statistical power to declare production model reliability."
        if is_pilot
        else None
    )

    return {
        "track": summary["track"],
        "split": summary["split"],
        "is_pilot_sample": is_pilot,
        "pilot_warning": pilot_notice,
        **overall_public,
        "calibration": calibration,
        "per_category": per_category,
    }
