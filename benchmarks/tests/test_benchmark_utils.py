"""Unit tests for benchmark metrics and result serialization."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIRECTORY = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIRECTORY))

from benchmark_utils import (  # noqa: E402
    classification_metrics,
    evaluate_provider_response,
    percentile,
    write_csv,
    write_json,
)


class BenchmarkUtilityTests(unittest.TestCase):
    def test_classification_metrics_calculate_accuracy_and_macro_f1(self):
        metrics = classification_metrics(
            ["entailment", "contradiction", "neutral", "neutral"],
            ["entailment", "neutral", "neutral", "contradiction"],
        )

        self.assertEqual(metrics["sample_count"], 4)
        self.assertAlmostEqual(metrics["accuracy"], 0.5)
        self.assertAlmostEqual(metrics["macro_f1"], 0.5)
        self.assertEqual(metrics["per_class"]["contradiction"]["support"], 1)
        self.assertEqual(metrics["per_class"]["neutral"]["precision"], 0.5)
        self.assertEqual(metrics["per_class"]["neutral"]["recall"], 0.5)

    def test_classification_metrics_reject_unaligned_or_unknown_labels(self):
        with self.assertRaises(ValueError):
            classification_metrics(["entailment"], [])
        with self.assertRaises(ValueError):
            classification_metrics(["unknown"], ["neutral"])

    def test_percentile_interpolates_and_handles_empty_input(self):
        self.assertEqual(percentile([], 0.5), None)
        self.assertEqual(percentile([10.0, 20.0], 0.5), 15.0)
        with self.assertRaises(ValueError):
            percentile([1.0], 1.1)

    def test_provider_phrase_and_quote_checks_are_explicit(self):
        case = {
            "evidence": "The garden closes at 5 p.m. It has 12 greenhouses.",
            "correction_phrases": ["5 p.m."],
            "preservation_phrases": ["12 greenhouses"],
            "required_phrases": ["5 p.m.", "12 greenhouses"],
            "prohibited_phrases": ["6 p.m."],
        }
        parsed = {
            "corrected_answer": "The garden closes at 5 p.m. and has 12 greenhouses.",
            "evidence_quotes": ["The garden closes at 5 p.m."],
        }

        result = evaluate_provider_response(parsed, json.dumps(parsed), case)

        self.assertTrue(result["response_valid"])
        self.assertTrue(result["evidence_quote_match"])
        self.assertTrue(result["correction_phrases_present"])
        self.assertTrue(result["preservation_phrases_present"])
        self.assertTrue(result["required_phrases_present"])
        self.assertTrue(result["prohibited_phrases_absent"])
        self.assertEqual(result["unsupported_new_claims"], "manual_review_required")
        self.assertEqual(result["output_consistency"], "not_measured_single_response")

    def test_json_and_csv_result_serialization_round_trip(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            json_path = root / "results.json"
            csv_path = root / "results.csv"
            payload = {"status": "completed", "metrics": None}

            write_json(json_path, payload)
            write_csv(
                csv_path,
                [{"model": "candidate", "metrics": {"accuracy": 1.0}, "error": None}],
                ["model", "metrics", "error"],
            )

            self.assertEqual(json.loads(json_path.read_text("utf-8")), payload)
            with csv_path.open("r", encoding="utf-8-sig", newline="") as file:
                row = next(csv.DictReader(file))
            self.assertEqual(row["model"], "candidate")
            self.assertEqual(json.loads(row["metrics"]), {"accuracy": 1.0})
            self.assertEqual(row["error"], "")


if __name__ == "__main__":
    unittest.main()
