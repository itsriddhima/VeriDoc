"""Shared serialization and classification metrics for isolated benchmarks."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Sequence


NLI_LABELS = ("entailment", "contradiction", "neutral")


def load_json(path: Path) -> Any:
    """Load UTF-8 JSON from a local benchmark file."""
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def write_json(path: Path, value: Any) -> None:
    """Write JSON atomically so an interrupted run does not leave partial output."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(path)


def write_csv(
    path: Path,
    rows: Sequence[dict[str, Any]],
    fieldnames: Sequence[str],
) -> None:
    """Write CSV rows, encoding nested values as JSON and nulls as blank cells."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: (
                        json.dumps(value, ensure_ascii=False, sort_keys=True)
                        if isinstance(value, (dict, list))
                        else "" if value is None else value
                    )
                    for key, value in row.items()
                }
            )


def sha256_file(path: Path) -> str:
    """Return a streaming SHA-256 digest for a local dataset file."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def percentile(values: Sequence[float], quantile: float) -> float | None:
    """Return a linearly interpolated percentile, or None for no observations."""
    if not values:
        return None
    if quantile < 0 or quantile > 1:
        raise ValueError("quantile must be between 0 and 1.")

    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def classification_metrics(
    expected: Sequence[str],
    predicted: Sequence[str],
    labels: Sequence[str] = NLI_LABELS,
) -> dict[str, Any]:
    """Calculate accuracy, macro-F1, and per-class precision/recall/F1."""
    if not expected or len(expected) != len(predicted):
        raise ValueError("Expected and predicted labels must be non-empty and aligned.")

    accumulator = ClassificationMetricsAccumulator(labels)
    for actual, guess in zip(expected, predicted, strict=True):
        accumulator.add(actual, guess)
    return accumulator.result()


class ClassificationMetricsAccumulator:
    """Compute fixed-label metrics incrementally without storing whole datasets."""

    def __init__(self, labels: Sequence[str] = NLI_LABELS) -> None:
        self.labels = tuple(labels)
        self.label_set = set(self.labels)
        self.true_positive: Counter[str] = Counter()
        self.predicted_count: Counter[str] = Counter()
        self.support: Counter[str] = Counter()
        self.correct = 0
        self.sample_count = 0

    def add(self, expected: str, predicted: str) -> None:
        unknown_labels = {expected, predicted} - self.label_set
        if unknown_labels:
            raise ValueError(f"Unknown classification labels: {sorted(unknown_labels)}")
        self.sample_count += 1
        self.support[expected] += 1
        self.predicted_count[predicted] += 1
        if expected == predicted:
            self.correct += 1
            self.true_positive[expected] += 1

    def result(self) -> dict[str, Any]:
        if self.sample_count == 0:
            raise ValueError("Cannot calculate metrics for an empty evaluation.")

        per_class: dict[str, dict[str, float | int]] = {}
        f1_values: list[float] = []
        for label in self.labels:
            true_positive = self.true_positive[label]
            false_positive = self.predicted_count[label] - true_positive
            support = self.support[label]
            precision = (
                true_positive / (true_positive + false_positive)
                if true_positive + false_positive
                else 0.0
            )
            recall = true_positive / support if support else 0.0
            f1 = (
                2 * precision * recall / (precision + recall)
                if precision + recall
                else 0.0
            )
            per_class[label] = {
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": support,
            }
            f1_values.append(f1)
        return {
            "sample_count": self.sample_count,
            "accuracy": self.correct / self.sample_count,
            "macro_f1": sum(f1_values) / len(f1_values),
            "per_class": per_class,
        }


def evaluate_provider_response(
    parsed_response: Any,
    raw_response: str,
    case: dict[str, Any],
) -> dict[str, Any]:
    """Run transparent phrase/quote checks; leave semantic judgments for review."""
    valid = (
        isinstance(parsed_response, dict)
        and isinstance(parsed_response.get("corrected_answer"), str)
        and isinstance(parsed_response.get("evidence_quotes"), list)
        and all(isinstance(item, str) for item in parsed_response.get("evidence_quotes", []))
    )
    if not valid:
        return {
            "response_valid": False,
            "evidence_quote_match": False,
            "correction_phrases_present": False,
            "preservation_phrases_present": False,
            "required_phrases_present": False,
            "prohibited_phrases_absent": False,
            "unsupported_new_claims": "manual_review_required",
            "output_consistency": "not_measured_single_response",
        }

    answer = parsed_response["corrected_answer"].casefold()
    evidence = case["evidence"].casefold()
    quotes = parsed_response["evidence_quotes"]
    evidence_quote_match = bool(quotes) and all(
        quote.strip() and quote.casefold() in evidence for quote in quotes
    )
    correction_phrases_present = all(
        phrase.casefold() in answer for phrase in case["correction_phrases"]
    )
    preservation_phrases_present = all(
        phrase.casefold() in answer for phrase in case["preservation_phrases"]
    )
    required_phrases_present = all(
        phrase.casefold() in answer for phrase in case["required_phrases"]
    )
    prohibited_phrases_absent = all(
        phrase.casefold() not in answer for phrase in case["prohibited_phrases"]
    )

    return {
        "response_valid": True,
        "evidence_quote_match": evidence_quote_match,
        "correction_phrases_present": correction_phrases_present,
        "preservation_phrases_present": preservation_phrases_present,
        "required_phrases_present": required_phrases_present,
        "prohibited_phrases_absent": prohibited_phrases_absent,
        "unsupported_new_claims": "manual_review_required",
        "output_consistency": "not_measured_single_response",
        "raw_response_present": bool(raw_response),
    }
