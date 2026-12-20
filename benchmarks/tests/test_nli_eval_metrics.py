"""Unit tests for M1.3 NLI dataset validation, split isolation, metrics, and ONNX harness."""

from __future__ import annotations

from collections.abc import Sequence
import copy
import csv
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
BACKEND_DIR = Path(__file__).resolve().parents[2] / "backend"
for _p in (str(SCRIPTS_DIR), str(BACKEND_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from app.schemas.verification import EvidenceItem, NLIResult, NLIScores  # noqa: E402
from app.services.nli_provider import NLIInferenceError, NLIInputError  # noqa: E402
from evaluate_onnx_nli import (  # noqa: E402
    CANDIDATES_CONFIG_PATH,
    DEFAULT_SUBPROCESS_TIMEOUT_SECONDS,
    WorkerExecutionError,
    WorkerOutputError,
    WorkerTimeoutError,
    _execute_single_candidate,
    _run_candidate_in_subprocess,
    _validate_timeout_seconds,
    build_provider_for_candidate,
    evaluate_candidate_on_examples,
    render_markdown_summary,
    validate_worker_record,
)
from nli_eval_metrics import (  # noqa: E402
    DatasetValidationError,
    LabelledNLIExample,
    PredictionObservation,
    evaluate_predictions,
    load_and_validate_dataset,
    load_json_file,
    parse_example_record,
    predicted_label_from_probabilities,
    validate_example_collection,
    validate_split_isolation,
)


def _example(
    example_id: str = "ex-1",
    *,
    track: str = "veridoc_domain",
    split: str = "held_out_test",
    source_id: str = "doc-1",
    category: str = "direct_support",
    premise: str = "The museum opened in 1924.",
    hypothesis: str = "The museum opened in 1924.",
    label: str = "entailment",
    provenance: str = "human_verified_veridoc_v1",
) -> LabelledNLIExample:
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


class _StubNLIProvider:
    """Deterministic stub implementing NLIProvider protocol for harness tests."""

    model_id = "stub/nli-model"
    model_revision = "0" * 40

    def evaluate(
        self,
        claim_text: str,
        evidence: Sequence[EvidenceItem],
    ) -> tuple[NLIResult, ...]:
        if "INFERENCE_CRASH" in claim_text:
            raise NLIInferenceError("Simulated ONNX Runtime failure.")
        if "OVERFLOW_513" in claim_text:
            raise NLIInputError("513 tokens exceeds maximum allowed length 512.")
        results: list[NLIResult] = []
        for item in evidence:
            if "1924" in claim_text and "1924" in item.text:
                scores = NLIScores(entailment=0.90, contradiction=0.05, neutral=0.05)
            elif "1931" in claim_text:
                scores = NLIScores(entailment=0.05, contradiction=0.90, neutral=0.05)
            else:
                scores = NLIScores(entailment=0.10, contradiction=0.10, neutral=0.80)
            results.append(
                NLIResult(
                    evidence_id=item.evidence_id,
                    scores=scores,
                    predicted_label=scores.predicted_label(),
                    model_id=self.model_id,
                    model_revision=self.model_revision,
                )
            )
        return tuple(results)


class M13DatasetAndMetricsTests(unittest.TestCase):
    def test_candidates_config_pins_minilm_and_deberta_onnx_hashes(self):
        cfg = load_json_file(CANDIDATES_CONFIG_PATH)
        by_key = {c["key"]: c for c in cfg["candidates"]}
        self.assertEqual(set(by_key.keys()), {"minilm", "deberta"})
        for cand in by_key.values():
            self.assertEqual(len(cand["expected_sha256"]), 64)
            self.assertEqual(
                set(cand["expected_file_sha256"].keys()),
                {"config.json", "tokenizer.json", "tokenizer_config.json"},
            )

    def test_build_provider_rejects_missing_or_invalid_expected_labels(self):
        cfg = load_json_file(CANDIDATES_CONFIG_PATH)
        defaults = cfg["runtime_defaults"]
        base_cand = dict(cfg["candidates"][0])

        missing_labels_cand = dict(base_cand)
        missing_labels_cand.pop("expected_labels")
        with self.assertRaisesRegex(ValueError, "expected_labels"):
            build_provider_for_candidate(missing_labels_cand, runtime_defaults=defaults)

        for bad_labels in (
            {"0": "contradiction", "1": "entailment"},  # missing neutral
            {"0": "contradiction", "1": "entailment", "2": "unknown_class"},
            {"0": "contradiction", "1": "entailment", "2": "entailment"},
            {True: "contradiction", 1: "entailment", 2: "neutral"},
            ["contradiction", "entailment", "neutral"],
        ):
            bad_cand = dict(base_cand, expected_labels=bad_labels)
            with self.assertRaises(ValueError):
                build_provider_for_candidate(bad_cand, runtime_defaults=defaults)

    def test_csv_loading_and_missing_column_rejection(self):
        fieldnames = [
            "example_id",
            "track",
            "split",
            "source_id",
            "category",
            "premise",
            "hypothesis",
            "label",
            "provenance",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "valid.csv"
            with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerow(_example("csv-1", premise=" Premise A. ").__dict__)
                writer.writerow(
                    _example(
                        "csv-2",
                        premise=" Premise A. ",
                        hypothesis="Distinct second claim.",
                        label="neutral",
                    ).__dict__
                )
            loaded, meta = load_and_validate_dataset(
                csv_path,
                expected_track="veridoc_domain",
                expected_split="held_out_test",
            )
            self.assertEqual(len(loaded), 2)
            self.assertEqual(loaded[0].premise, " Premise A. ")
            self.assertEqual(meta["unique_source_count"], 1)

            bad_csv = Path(tmp) / "bad.csv"
            with bad_csv.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames[:-1])
                writer.writeheader()
                writer.writerow({k: "x" for k in fieldnames[:-1]})
            with self.assertRaisesRegex(DatasetValidationError, "missing required CSV columns"):
                load_and_validate_dataset(bad_csv)

    def test_rejects_empty_datasets(self):
        with self.assertRaisesRegex(DatasetValidationError, "cannot be empty"):
            validate_example_collection([])

        with tempfile.TemporaryDirectory() as tmp:
            empty_jsonl = Path(tmp) / "empty.jsonl"
            empty_jsonl.write_text("\n   \n", encoding="utf-8")
            with self.assertRaisesRegex(DatasetValidationError, "cannot be empty"):
                load_and_validate_dataset(empty_jsonl)

    def test_preserves_verbatim_premise_and_hypothesis_whitespace_and_bom(self):
        ex = parse_example_record(
            {
                "example_id": "ex-ws",
                "track": "veridoc_domain",
                "split": "calibration",
                "source_id": "src-1",
                "category": "paraphrase",
                "premise": "  Leading and trailing spaces.\n",
                "hypothesis": " Claim with leading space. ",
                "label": "entailment",
                "provenance": "human_verified_veridoc_v1",
            },
            location="mem:1",
        )
        self.assertEqual(ex.premise, "  Leading and trailing spaces.\n")
        self.assertEqual(ex.hypothesis, " Claim with leading space. ")

        with tempfile.TemporaryDirectory() as tmp:
            bom_path = Path(tmp) / "bom.jsonl"
            bom_path.write_bytes(
                b"\xef\xbb\xbf"
                + (json.dumps(_example("bom-1").__dict__) + "\n").encode("utf-8")
            )
            loaded, meta = load_and_validate_dataset(bom_path)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(meta["sample_count"], 1)

    def test_allows_multiple_hypotheses_per_premise_within_single_split(self):
        same_premise = "The agency approved the solar grant in March 2024."
        examples = [
            _example("m1", source_id="doc-solar", premise=same_premise, hypothesis="The solar grant was approved in March 2024.", label="entailment"),
            _example("m2", source_id="doc-solar", premise=same_premise, hypothesis="The solar grant was rejected in March 2024.", label="contradiction"),
            _example("m3", source_id="doc-solar", premise=same_premise, hypothesis="The grant totaled 50 million dollars.", label="neutral"),
        ]
        summary = validate_example_collection(examples)
        self.assertEqual(summary["sample_count"], 3)
        self.assertEqual(summary["unique_source_count"], 1)

    def test_rejects_invalid_tracks_splits_labels_and_malformed_examples(self):
        with self.assertRaises(DatasetValidationError):
            parse_example_record(
                {
                    "example_id": "1",
                    "track": "unknown_track",
                    "split": "calibration",
                    "source_id": "s1",
                    "category": "c1",
                    "premise": "P.",
                    "hypothesis": "H.",
                    "label": "entailment",
                    "provenance": "p",
                },
                location="mem:1",
            )

        # Direct Python dataclass construction with invalid gold label is still caught.
        malformed_ex = _example("bad-lbl", label="SUPPORTED")
        obs = PredictionObservation(
            "bad-lbl",
            "entailment",
            {"entailment": 0.8, "contradiction": 0.1, "neutral": 0.1},
        )
        with self.assertRaises(DatasetValidationError):
            evaluate_predictions([malformed_ex], [obs])

        with self.assertRaises(DatasetValidationError):
            evaluate_predictions(["not-an-example"], [obs])  # type: ignore[list-item]

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mixed.jsonl"
            rows = [
                _example("e1", track="general_benchmark").__dict__,
                _example("e2", track="veridoc_domain", premise="Other P.").__dict__,
            ]
            path.write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(DatasetValidationError, "mixes multiple evaluation tracks"):
                load_and_validate_dataset(path)

    def test_rejects_exact_duplicates_and_flags_near_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            dup_path = Path(tmp) / "dup.jsonl"
            rows = [
                _example("e1", premise="Water boils at  100 C.", hypothesis="Water boils at 100 C.").__dict__,
                _example("e2", premise="water boils at 100 c.", hypothesis="WATER boils at 100 c.").__dict__,
            ]
            dup_path.write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(DatasetValidationError, "Duplicate normalized"):
                load_and_validate_dataset(dup_path)

            near_path = Path(tmp) / "near.jsonl"
            near_rows = [
                _example(
                    "n1",
                    premise="The municipal science museum opened to visitors in northern Berlin during 1924.",
                    hypothesis="The municipal science museum opened to visitors in northern Berlin in 1924.",
                ).__dict__,
                _example(
                    "n2",
                    premise="The municipal science museum opened to all visitors in northern Berlin during 1924.",
                    hypothesis="The municipal science museum opened to all visitors in northern Berlin in 1924.",
                ).__dict__,
            ]
            near_path.write_text(
                "\n".join(json.dumps(r) for r in near_rows) + "\n", encoding="utf-8"
            )
            _, meta = load_and_validate_dataset(near_path)
            self.assertEqual(len(meta["near_duplicate_pairs"]), 1)

    def test_split_isolation_rejects_id_source_pair_premise_hypothesis_and_near_duplicate_leakage(self):
        cal = [
            _example(
                "c1",
                split="calibration",
                source_id="doc-cal",
                premise="The municipal science museum opened to visitors in northern Berlin during 1924.",
                hypothesis="The municipal science museum opened to visitors in northern Berlin in 1924.",
            )
        ]

        # 1. Reused example_id
        with self.assertRaisesRegex(DatasetValidationError, "overlapping example_id"):
            validate_split_isolation(
                cal,
                [_example("c1", split="held_out_test", source_id="doc-test", premise="Unique P.", hypothesis="Unique H.")],
            )

        # 2. Reused source_id
        with self.assertRaisesRegex(DatasetValidationError, "Source-group split leakage"):
            validate_split_isolation(
                cal,
                [_example("t1", split="held_out_test", source_id="doc-cal", premise="Unique P.", hypothesis="Unique H.")],
            )

        # 3. Cross-split exact normalized (premise, hypothesis) duplicate
        with self.assertRaisesRegex(DatasetValidationError, "Cross-split exact"):
            validate_split_isolation(
                cal,
                [
                    _example(
                        "t2",
                        split="held_out_test",
                        source_id="doc-test",
                        premise="  the municipal science museum opened to visitors in northern berlin during 1924. ",
                        hypothesis="THE MUNICIPAL SCIENCE MUSEUM OPENED TO VISITORS IN NORTHERN BERLIN IN 1924.",
                    )
                ],
            )

        # 4. Cross-split premise leakage (different hypothesis)
        with self.assertRaisesRegex(DatasetValidationError, "Premise split leakage"):
            validate_split_isolation(
                cal,
                [
                    _example(
                        "t3",
                        split="held_out_test",
                        source_id="doc-test",
                        premise="the municipal science museum opened to visitors in northern berlin during 1924.",
                        hypothesis="Completely different hypothesis.",
                    )
                ],
            )

        # 5. Cross-split hypothesis leakage (different premise and source)
        with self.assertRaisesRegex(DatasetValidationError, "Hypothesis split leakage"):
            validate_split_isolation(
                cal,
                [
                    _example(
                        "t4",
                        split="held_out_test",
                        source_id="doc-test",
                        premise="Completely different evidence passage.",
                        hypothesis="  the municipal science museum opened to visitors in northern berlin in 1924. ",
                    )
                ],
            )

        # 6. Cross-split near-duplicate leakage (distinct premise & hypothesis strings, Jaccard >= 0.90)
        with self.assertRaisesRegex(DatasetValidationError, "Cross-split near-duplicate leakage"):
            validate_split_isolation(
                cal,
                [
                    _example(
                        "t5",
                        split="held_out_test",
                        source_id="doc-test",
                        premise="The municipal science museum opened to all visitors in northern Berlin during 1924.",
                        hypothesis="The municipal science museum opened to all visitors in northern Berlin in 1924.",
                    )
                ],
            )

        # 7. Clean disjoint split succeeds
        clean_test = [
            _example(
                "t6",
                split="held_out_test",
                source_id="doc-clean",
                premise="Oceanic crust subducts beneath continental lithosphere at convergent boundaries.",
                hypothesis="Oceanic crust subducts at convergent plate boundaries.",
            )
        ]
        validate_split_isolation(cal, clean_test)

    def test_rejects_invalid_probabilities_argmax_mismatch_and_verifies_deterministic_ties(self):
        ex = [_example("e1")]

        for bad_probs in (
            {"entailment": math.nan, "contradiction": 0.0, "neutral": 1.0},
            {"entailment": math.inf, "contradiction": 0.0, "neutral": 0.0},
            {"entailment": -math.inf, "contradiction": 1.0, "neutral": 0.0},
            {"entailment": True, "contradiction": 0.0, "neutral": 0.0},
            {"entailment": -0.05, "contradiction": 0.05, "neutral": 1.0},
            {"entailment": 1.05, "contradiction": 0.0, "neutral": -0.05},
            {"entailment": 0.50, "contradiction": 0.25, "neutral": 0.20},  # sum 0.95
            {"entailment": 0.50 + 5e-6, "contradiction": 0.25, "neutral": 0.25},  # > 1e-6 tol
            {"entailment": 0.80, "contradiction": 0.20},  # missing key
        ):
            with self.assertRaises(ValueError):
                evaluate_predictions(
                    ex,
                    [PredictionObservation("e1", "entailment", bad_probs)],  # type: ignore[arg-type]
                )

        # Unknown predicted_label
        with self.assertRaisesRegex(ValueError, "Invalid predicted_label"):
            evaluate_predictions(
                ex,
                [
                    PredictionObservation(
                        "e1",
                        "SUPPORTED",
                        {"entailment": 0.8, "contradiction": 0.1, "neutral": 0.1},
                    )
                ],
            )

        # Argmax mismatch
        with self.assertRaisesRegex(ValueError, "does not match argmax"):
            evaluate_predictions(
                ex,
                [
                    PredictionObservation(
                        "e1",
                        "contradiction",
                        {"entailment": 0.8, "contradiction": 0.1, "neutral": 0.1},
                    )
                ],
            )

        # Deterministic ties: neutral > contradiction > entailment
        self.assertEqual(
            predicted_label_from_probabilities(
                {"entailment": 0.45, "contradiction": 0.10, "neutral": 0.45}
            ),
            "neutral",
        )
        self.assertEqual(
            predicted_label_from_probabilities(
                {"entailment": 0.45, "contradiction": 0.45, "neutral": 0.10}
            ),
            "contradiction",
        )
        self.assertEqual(
            predicted_label_from_probabilities(
                {"entailment": 1 / 3, "contradiction": 1 / 3, "neutral": 1 / 3}
            ),
            "neutral",
        )

        # Tie accepted when predicted_label matches deterministic tie-break rule
        tie_res = evaluate_predictions(
            ex,
            [
                PredictionObservation(
                    "e1",
                    "contradiction",
                    {"entailment": 0.45, "contradiction": 0.45, "neutral": 0.10},
                )
            ],
        )
        self.assertEqual(tie_res["sample_count"], 1)

        # Tie rejected when predicted_label violates deterministic tie-break rule
        with self.assertRaisesRegex(ValueError, "does not match argmax/tie-break"):
            evaluate_predictions(
                ex,
                [
                    PredictionObservation(
                        "e1",
                        "entailment",
                        {"entailment": 0.45, "contradiction": 0.45, "neutral": 0.10},
                    )
                ],
            )

    def test_top_confidence_one_and_unnormalized_brier_bounds(self):
        ex = [_example("e1", label="entailment")]
        perfect = evaluate_predictions(
            ex,
            [
                PredictionObservation(
                    "e1",
                    "entailment",
                    {"entailment": 1.0, "contradiction": 0.0, "neutral": 0.0},
                )
            ],
        )
        self.assertAlmostEqual(perfect["calibration"]["multiclass_brier_score"], 0.0)
        self.assertAlmostEqual(perfect["calibration"]["top_label_ece"], 0.0)
        self.assertEqual(perfect["calibration"]["reliability_bins"][-1]["count"], 1)

        worst = evaluate_predictions(
            ex,
            [
                PredictionObservation(
                    "e1",
                    "contradiction",
                    {"entailment": 0.0, "contradiction": 1.0, "neutral": 0.0},
                )
            ],
        )
        # Unnormalized sum across classes: (0 - 1)^2 + (1 - 0)^2 + (0 - 0)^2 == 2.0
        self.assertAlmostEqual(worst["calibration"]["multiclass_brier_score"], 2.0)
        self.assertAlmostEqual(worst["calibration"]["top_label_ece"], 1.0)

    def test_category_macro_f1_excludes_zero_support_classes_while_preserving_overall_3_class_macro_f1(self):
        # Single-class dataset (all entailment), 100% accurate:
        # - Overall 3-class macro-F1 remains (1.0 + 0.0 + 0.0) / 3 = 1/3
        # - Single-class category macro-F1 is 1.0 (NOT 0.3333)
        single_class_examples = [
            _example("s1", source_id="d1", category="direct_support", premise="P1", hypothesis="H1", label="entailment"),
            _example("s2", source_id="d2", category="direct_support", premise="P2", hypothesis="H2", label="entailment"),
        ]
        single_class_preds = [
            PredictionObservation("s1", "entailment", {"entailment": 0.9, "contradiction": 0.05, "neutral": 0.05}),
            PredictionObservation("s2", "entailment", {"entailment": 0.95, "contradiction": 0.02, "neutral": 0.03}),
        ]
        single_res = evaluate_predictions(single_class_examples, single_class_preds)
        self.assertAlmostEqual(single_res["macro_f1"], 1.0 / 3.0)
        cat_info = single_res["per_category"]["direct_support"]
        self.assertAlmostEqual(cat_info["macro_f1"], 1.0)
        self.assertNotAlmostEqual(cat_info["macro_f1"], 1.0 / 3.0)
        self.assertEqual(cat_info["active_classes"], ["entailment"])
        self.assertEqual(
            cat_info["class_support"],
            {"entailment": 2, "contradiction": 0, "neutral": 0},
        )

        # Two-class category (neutral + contradiction), 100% accurate -> category macro-F1 == 1.0
        two_class_examples = [
            _example("q1", source_id="d3", category="quantifier_shift", premise="P3", hypothesis="H3", label="neutral"),
            _example("q2", source_id="d4", category="quantifier_shift", premise="P4", hypothesis="H4", label="contradiction"),
        ]
        two_class_preds = [
            PredictionObservation("q1", "neutral", {"entailment": 0.05, "contradiction": 0.05, "neutral": 0.90}),
            PredictionObservation("q2", "contradiction", {"entailment": 0.05, "contradiction": 0.90, "neutral": 0.05}),
        ]
        two_res = evaluate_predictions(two_class_examples, two_class_preds)
        q_cat = two_res["per_category"]["quantifier_shift"]
        self.assertAlmostEqual(q_cat["macro_f1"], 1.0)
        self.assertEqual(q_cat["active_classes"], ["contradiction", "neutral"])

    def test_confusion_matrix_safety_error_rates_and_calibration_math(self):
        examples = [
            _example("e1", source_id="s1", category="direct_support", premise="P1", hypothesis="H1", label="entailment"),
            _example("e2", source_id="s2", category="numeric_mismatch", premise="P2", hypothesis="H2", label="contradiction"),
            _example("e3", source_id="s3", category="high_overlap_neutral", premise="P3", hypothesis="H3", label="neutral"),
            _example("e4", source_id="s4", category="high_overlap_neutral", premise="P4", hypothesis="H4", label="neutral"),
        ]
        predictions = [
            PredictionObservation("e1", "entailment", {"entailment": 0.90, "contradiction": 0.05, "neutral": 0.05}),
            PredictionObservation("e2", "entailment", {"entailment": 0.80, "contradiction": 0.10, "neutral": 0.10}),
            PredictionObservation("e3", "contradiction", {"entailment": 0.10, "contradiction": 0.70, "neutral": 0.20}),
            PredictionObservation("e4", "neutral", {"entailment": 0.10, "contradiction": 0.10, "neutral": 0.80}),
        ]

        result = evaluate_predictions(examples, predictions)

        self.assertTrue(result["is_pilot_sample"])
        self.assertEqual(result["sample_count"], 4)
        self.assertAlmostEqual(result["accuracy"], 0.5)

        counts = result["confusion_matrix"]["counts"]
        self.assertEqual(counts["entailment"]["entailment"], 1)
        self.assertEqual(counts["contradiction"]["entailment"], 1)
        self.assertEqual(counts["neutral"]["contradiction"], 1)
        self.assertEqual(counts["neutral"]["neutral"], 1)

        safety = result["safety_errors"]
        self.assertEqual(safety["false_entailment_count"], 1)
        self.assertAlmostEqual(safety["false_entailment_rate"], 1.0 / 3.0)
        self.assertAlmostEqual(safety["contradiction_to_entailment_rate"], 1.0)
        self.assertAlmostEqual(safety["neutral_to_entailment_rate"], 0.0)
        self.assertEqual(safety["false_contradiction_count"], 1)
        self.assertAlmostEqual(safety["false_contradiction_rate"], 1.0 / 3.0)
        self.assertAlmostEqual(safety["neutral_to_contradiction_rate"], 0.5)
        self.assertEqual(safety["neutral_overcommitment_count"], 1)
        self.assertAlmostEqual(safety["neutral_overcommitment_rate"], 0.5)

        # Single-class 'direct_support' had 1/1 gold entailment predicted entailment, plus 1 FP from e2 -> P=0.5, R=1.0, F1=2/3.
        # Within the 'direct_support' slice alone, only e1 is evaluated -> 1/1 accurate -> category macro_f1 == 1.0.
        self.assertAlmostEqual(result["per_category"]["direct_support"]["macro_f1"], 1.0)
        # Within 'high_overlap_neutral' slice (2 neutral examples: 1 neutral, 1 contra) -> P=1.0, R=0.5, F1=2/3 across 1 active class ('neutral').
        self.assertAlmostEqual(result["per_category"]["high_overlap_neutral"]["macro_f1"], 2.0 / 3.0)

    def test_harness_records_512_overflow_and_propagates_inference_errors(self):
        examples = [
            _example("ok-1", source_id="s1", premise="The museum opened in 1924.", hypothesis="The museum opened in 1924.", label="entailment"),
            _example("ok-2", source_id="s2", premise="The museum opened in 1924.", hypothesis="The museum opened in 1931.", label="contradiction"),
            _example("long-3", source_id="s3", premise="The museum opened in 1924.", hypothesis="OVERFLOW_513 claim", label="neutral"),
        ]
        provider = _StubNLIProvider()
        outcome = evaluate_candidate_on_examples(provider, examples)

        self.assertEqual(outcome["total_examples"], 3)
        self.assertEqual(outcome["scored_count"], 2)
        self.assertEqual(outcome["rejected_input_count"], 1)
        self.assertEqual(outcome["rejected_inputs"][0]["example_id"], "long-3")
        self.assertAlmostEqual(outcome["metrics"]["accuracy"], 1.0)

        # NLIInferenceError must propagate immediately, never turn into rejected_inputs or neutral.
        crash_examples = [
            _example("crash-1", source_id="s9", premise="Premise.", hypothesis="INFERENCE_CRASH", label="neutral")
        ]
        with self.assertRaisesRegex(NLIInferenceError, "Simulated ONNX Runtime failure"):
            evaluate_candidate_on_examples(provider, crash_examples)

        md = render_markdown_summary(
            {
                "generated_at_utc": "2026-12-20T00:00:00+00:00",
                "track_evaluations": [
                    {
                        "track": "veridoc_domain",
                        "split": "held_out_test",
                        "dataset": {
                            "file_name": "veridoc_test.jsonl",
                            "sha256": "a" * 64,
                            "sample_count": 3,
                            "unique_source_count": 3,
                            "label_counts": {"entailment": 1, "contradiction": 1, "neutral": 1},
                            "is_pilot_sample": True,
                        },
                        "candidates": [
                            {
                                "model_id": provider.model_id,
                                "memory": {"peak_rss_mb": 250.0, "isolated_subprocess": True},
                                "evaluation": outcome,
                            }
                        ],
                    }
                ],
            }
        )
        self.assertIn("No production model or verdict threshold is approved", md)
        self.assertIn("Pilot sample warning", md)
        self.assertIn("yes", md)

    def _valid_worker_record(self, candidate_key: str = "minilm") -> dict:
        scored_ex = [
            _example("ok-1", source_id="s1", category="direct_support", label="entailment")
        ]
        scored_preds = [
            PredictionObservation(
                "ok-1",
                "entailment",
                {"entailment": 0.90, "contradiction": 0.05, "neutral": 0.05},
            )
        ]
        real_metrics = evaluate_predictions(scored_ex, scored_preds)
        return {
            "candidate_key": candidate_key,
            "display_name": "MiniLM-L6-v2 NLI (ONNX FP32)",
            "role": "provisional_baseline",
            "model_id": "cross-encoder/nli-MiniLM2-L6-H768",
            "model_revision": "b95119ce93d3e065de6214e38cd4a97b0f2f2c6d",
            "onnx_sha256": "807d33fffefd95ad60e2a91f54eed50a92aa53c077945a6842bb587a49a3fdf3",
            "memory": {
                "isolated_subprocess": True,
                "sampling_ok": True,
                "sampling_error": None,
                "baseline_rss_mb": 120.5,
                "peak_rss_mb": 340.2,
                "peak_rss_delta_mb": 219.7,
            },
            "evaluation": {
                "total_examples": 2,
                "scored_count": 1,
                "rejected_input_count": 1,
                "rejected_inputs": [
                    {
                        "example_id": "long-1",
                        "source_id": "s2",
                        "category": "high_overlap_neutral",
                        "gold_label": "neutral",
                        "error": "513 tokens exceeds maximum allowed length 512.",
                    }
                ],
                "timing": {
                    "load_and_warmup_seconds": 1.2,
                    "scored_count": 1,
                    "rejected_input_count": 1,
                    "latency_mean_ms": 12.5,
                    "latency_p50_ms": 12.5,
                    "latency_p95_ms": 12.5,
                    "throughput_pairs_per_second": 80.0,
                },
                "metrics": real_metrics,
            },
        }

    def test_rss_monitor_stops_on_success_provider_failure_and_inference_failure(self):
        cfg = load_json_file(CANDIDATES_CONFIG_PATH)
        cand = cfg["candidates"][0]
        defaults = cfg["runtime_defaults"]
        examples = [_example("r1")]

        created_monitors: list = []
        import evaluate_onnx_nli as eval_mod

        orig_rss = eval_mod._RSSMonitor

        class _TrackedRSS(orig_rss):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.stop_calls = 0
                created_monitors.append(self)

            def stop(self):
                self.stop_calls += 1
                return super().stop()

        # 1. Success path stops monitor and terminates thread.
        with (
            mock.patch.object(eval_mod, "_RSSMonitor", _TrackedRSS),
            mock.patch.object(eval_mod, "build_provider_for_candidate", return_value=_StubNLIProvider()),
        ):
            rec = _execute_single_candidate(
                cand=cand,
                runtime_defaults=defaults,
                examples=examples,
                threads=1,
                isolated_subprocess=False,
            )
        self.assertEqual(rec["memory"]["isolated_subprocess"], False)
        self.assertEqual(created_monitors[-1].stop_calls, 1)
        self.assertFalse(created_monitors[-1]._thread.is_alive())

        # 2. Provider construction failure stops monitor and propagates original error.
        with (
            mock.patch.object(eval_mod, "_RSSMonitor", _TrackedRSS),
            mock.patch.object(
                eval_mod,
                "build_provider_for_candidate",
                side_effect=ValueError("provider init boom"),
            ),
        ):
            with self.assertRaisesRegex(ValueError, "provider init boom"):
                _execute_single_candidate(
                    cand=cand,
                    runtime_defaults=defaults,
                    examples=examples,
                    threads=1,
                    isolated_subprocess=True,
                )
        self.assertEqual(created_monitors[-1].stop_calls, 1)
        self.assertFalse(created_monitors[-1]._thread.is_alive())

        # 3. Evaluation/inference failure stops monitor and propagates original error.
        with (
            mock.patch.object(eval_mod, "_RSSMonitor", _TrackedRSS),
            mock.patch.object(eval_mod, "build_provider_for_candidate", return_value=_StubNLIProvider()),
        ):
            with self.assertRaisesRegex(NLIInferenceError, "Simulated ONNX Runtime failure"):
                _execute_single_candidate(
                    cand=cand,
                    runtime_defaults=defaults,
                    examples=[_example("r-crash", hypothesis="INFERENCE_CRASH")],
                    threads=1,
                    isolated_subprocess=True,
                )
        self.assertEqual(created_monitors[-1].stop_calls, 1)
        self.assertFalse(created_monitors[-1]._thread.is_alive())

        # 4. Cleanup failure during stop() must not mask original exception.
        class _BrokenStopRSS(_TrackedRSS):
            def stop(self):
                self.stop_calls += 1
                orig_rss.stop(self)
                raise RuntimeError("cleanup boom")

        with (
            mock.patch.object(eval_mod, "_RSSMonitor", _BrokenStopRSS),
            mock.patch.object(eval_mod, "build_provider_for_candidate", return_value=_StubNLIProvider()),
        ):
            with self.assertRaisesRegex(NLIInferenceError, "Simulated ONNX Runtime failure"):
                _execute_single_candidate(
                    cand=cand,
                    runtime_defaults=defaults,
                    examples=[_example("r-crash-2", hypothesis="INFERENCE_CRASH")],
                    threads=1,
                    isolated_subprocess=True,
                )
        self.assertEqual(created_monitors[-1].stop_calls, 1)
        self.assertFalse(created_monitors[-1]._thread.is_alive())

    def test_validate_timeout_seconds_rejects_invalid_values(self):
        self.assertEqual(_validate_timeout_seconds(DEFAULT_SUBPROCESS_TIMEOUT_SECONDS), 300.0)
        self.assertEqual(_validate_timeout_seconds(10), 10.0)
        for bad in (0, -1, -0.1, math.nan, math.inf, -math.inf, True, False, "10"):
            with self.assertRaises(ValueError):
                _validate_timeout_seconds(bad)

    def test_subprocess_runner_success_timeout_nonzero_exit_and_temp_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds_path = Path(tmp) / "ds.jsonl"
            ds_path.write_text("{}\n", encoding="utf-8")

            # 1. Success writes valid JSON and passes timeout through.
            valid_record = self._valid_worker_record("minilm")

            def fake_ok_run(cmd, **_kwargs):
                out_idx = cmd.index("--output-json") + 1
                Path(cmd[out_idx]).write_text(json.dumps(valid_record), encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with mock.patch("evaluate_onnx_nli.subprocess.run", side_effect=fake_ok_run) as mocked_run:
                result = _run_candidate_in_subprocess(
                    candidate_key="minilm",
                    dataset_path=ds_path,
                    expected_track="veridoc_domain",
                    expected_split="held_out_test",
                    threads=2,
                    timeout_seconds=12.5,
                )
            self.assertEqual(result["candidate_key"], "minilm")
            self.assertEqual(mocked_run.call_args.kwargs["timeout"], 12.5)

            # 2. Timeout raises WorkerTimeoutError with context and cleans up temp dir.
            captured_tmp_dirs: list[Path] = []

            def fake_timeout_run(cmd, **_kwargs):
                out_idx = cmd.index("--output-json") + 1
                captured_tmp_dirs.append(Path(cmd[out_idx]).parent)
                raise subprocess.TimeoutExpired(cmd=cmd, timeout=5.0)

            with mock.patch("evaluate_onnx_nli.subprocess.run", side_effect=fake_timeout_run):
                with self.assertRaises(WorkerTimeoutError) as ctx:
                    _run_candidate_in_subprocess(
                        candidate_key="deberta",
                        dataset_path=ds_path,
                        expected_track="veridoc_domain",
                        expected_split="calibration",
                        threads=None,
                        timeout_seconds=5.0,
                    )
            msg = str(ctx.exception)
            self.assertIn("deberta", msg)
            self.assertIn("calibration", msg)
            self.assertIn("5s", msg)
            self.assertEqual(len(captured_tmp_dirs), 1)
            self.assertFalse(captured_tmp_dirs[0].exists())

            # 3. Non-zero exit raises WorkerExecutionError (not WorkerTimeoutError or WorkerOutputError).
            with mock.patch(
                "evaluate_onnx_nli.subprocess.run",
                return_value=subprocess.CompletedProcess(["py"], 2, stdout="", stderr="boom"),
            ):
                with self.assertRaises(WorkerExecutionError) as err_ctx:
                    _run_candidate_in_subprocess(
                        candidate_key="minilm",
                        dataset_path=ds_path,
                        expected_track="veridoc_domain",
                        expected_split="held_out_test",
                        threads=None,
                    )
            self.assertNotIsInstance(err_ctx.exception, WorkerTimeoutError)
            self.assertNotIsInstance(err_ctx.exception, WorkerOutputError)

            # 4. Missing output file raises WorkerOutputError.
            with mock.patch(
                "evaluate_onnx_nli.subprocess.run",
                return_value=subprocess.CompletedProcess(["py"], 0, stdout="", stderr=""),
            ):
                with self.assertRaises(WorkerOutputError):
                    _run_candidate_in_subprocess(
                        candidate_key="minilm",
                        dataset_path=ds_path,
                        expected_track="veridoc_domain",
                        expected_split="held_out_test",
                        threads=None,
                    )

            # 5. Invalid JSON output raises WorkerOutputError.
            def fake_bad_json(cmd, **_kwargs):
                out_idx = cmd.index("--output-json") + 1
                Path(cmd[out_idx]).write_text("{not-json", encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with mock.patch("evaluate_onnx_nli.subprocess.run", side_effect=fake_bad_json):
                with self.assertRaises(WorkerOutputError):
                    _run_candidate_in_subprocess(
                        candidate_key="minilm",
                        dataset_path=ds_path,
                        expected_track="veridoc_domain",
                        expected_split="held_out_test",
                        threads=None,
                    )

    def test_validate_worker_record_rejects_malformed_and_mismatched_payloads(self):
        valid = self._valid_worker_record("minilm")
        self.assertEqual(
            validate_worker_record(valid, expected_candidate_key="minilm")["candidate_key"],
            "minilm",
        )

        # Wrong top-level type
        with self.assertRaises(WorkerOutputError):
            validate_worker_record([], expected_candidate_key="minilm")

        # Candidate key mismatch
        with self.assertRaisesRegex(WorkerOutputError, "does not match"):
            validate_worker_record(valid, expected_candidate_key="deberta")

        # Missing required top-level field
        missing_model = dict(valid)
        missing_model.pop("model_id")
        with self.assertRaises(WorkerOutputError):
            validate_worker_record(missing_model, expected_candidate_key="minilm")

        # Malformed memory block
        bad_mem = json.loads(json.dumps(valid))
        bad_mem["memory"]["peak_rss_mb"] = -1.0
        with self.assertRaises(WorkerOutputError):
            validate_worker_record(bad_mem, expected_candidate_key="minilm")

        bad_iso = json.loads(json.dumps(valid))
        bad_iso["memory"]["isolated_subprocess"] = "yes"
        with self.assertRaises(WorkerOutputError):
            validate_worker_record(bad_iso, expected_candidate_key="minilm")

        # Malformed evaluation counts / nested structures
        bad_counts = json.loads(json.dumps(valid))
        bad_counts["evaluation"]["total_examples"] = 5
        with self.assertRaises(WorkerOutputError):
            validate_worker_record(bad_counts, expected_candidate_key="minilm")

        bad_bool_count = json.loads(json.dumps(valid))
        bad_bool_count["evaluation"]["scored_count"] = True
        with self.assertRaises(WorkerOutputError):
            validate_worker_record(bad_bool_count, expected_candidate_key="minilm")

        bad_metrics = json.loads(json.dumps(valid))
        bad_metrics["evaluation"]["metrics"] = None
        with self.assertRaises(WorkerOutputError):
            validate_worker_record(bad_metrics, expected_candidate_key="minilm")

        bad_rejected = json.loads(json.dumps(valid))
        bad_rejected["evaluation"]["rejected_inputs"] = ["not-a-dict"]
        with self.assertRaises(WorkerOutputError):
            validate_worker_record(bad_rejected, expected_candidate_key="minilm")

        # Empty evaluation (all inputs rejected) with properly nullable metrics & latencies is valid.
        all_rejected = json.loads(json.dumps(valid))
        all_rejected["evaluation"]["total_examples"] = 1
        all_rejected["evaluation"]["scored_count"] = 0
        all_rejected["evaluation"]["rejected_input_count"] = 1
        all_rejected["evaluation"]["metrics"] = None
        all_rejected["evaluation"]["timing"] = {
            "load_and_warmup_seconds": 1.0,
            "scored_count": 0,
            "rejected_input_count": 1,
            "latency_mean_ms": None,
            "latency_p50_ms": None,
            "latency_p95_ms": None,
            "throughput_pairs_per_second": None,
        }
        validate_worker_record(all_rejected, expected_candidate_key="minilm")

        # Finding A: nested timing validation
        missing_timing = json.loads(json.dumps(valid))
        missing_timing["evaluation"]["timing"].pop("latency_p50_ms")
        with self.assertRaises(WorkerOutputError):
            validate_worker_record(missing_timing, expected_candidate_key="minilm")

        bad_timing_type = json.loads(json.dumps(valid))
        bad_timing_type["evaluation"]["timing"]["latency_mean_ms"] = "12.5"
        with self.assertRaises(WorkerOutputError):
            validate_worker_record(bad_timing_type, expected_candidate_key="minilm")

        for non_finite in (math.nan, math.inf, -1.0):
            bad_lat = json.loads(json.dumps(valid))
            bad_lat["evaluation"]["timing"]["load_and_warmup_seconds"] = non_finite
            with self.assertRaises(WorkerOutputError):
                validate_worker_record(bad_lat, expected_candidate_key="minilm")

        # Finding A: nested metrics range & confusion-matrix consistency
        bad_acc = json.loads(json.dumps(valid))
        bad_acc["evaluation"]["metrics"]["accuracy"] = 1.5
        with self.assertRaises(WorkerOutputError):
            validate_worker_record(bad_acc, expected_candidate_key="minilm")

        bad_brier = json.loads(json.dumps(valid))
        bad_brier["evaluation"]["metrics"]["calibration"]["multiclass_brier_score"] = 2.5
        with self.assertRaises(WorkerOutputError):
            validate_worker_record(bad_brier, expected_candidate_key="minilm")

        bad_cm = json.loads(json.dumps(valid))
        bad_cm["evaluation"]["metrics"]["confusion_matrix"]["counts"]["entailment"]["entailment"] = 9
        with self.assertRaises(WorkerOutputError):
            validate_worker_record(bad_cm, expected_candidate_key="minilm")

        # Finding A: malformed rejected_input record
        bad_rej_rec = json.loads(json.dumps(valid))
        bad_rej_rec["evaluation"]["rejected_inputs"][0]["gold_label"] = "SUPPORTED"
        with self.assertRaises(WorkerOutputError):
            validate_worker_record(bad_rej_rec, expected_candidate_key="minilm")

        # Finding C: memory sampling_ok consistency
        bad_mem_ok = json.loads(json.dumps(valid))
        bad_mem_ok["memory"]["sampling_error"] = "should be null"
        with self.assertRaises(WorkerOutputError):
            validate_worker_record(bad_mem_ok, expected_candidate_key="minilm")

        valid_mem_failed = json.loads(json.dumps(valid))
        valid_mem_failed["memory"] = {
            "isolated_subprocess": True,
            "sampling_ok": False,
            "sampling_error": "AccessDenied: cannot inspect process",
            "baseline_rss_mb": None,
            "peak_rss_mb": None,
            "peak_rss_delta_mb": None,
        }
        validate_worker_record(valid_mem_failed, expected_candidate_key="minilm")

        bad_mem_failed = json.loads(json.dumps(valid_mem_failed))
        bad_mem_failed["memory"]["peak_rss_mb"] = 100.0
        with self.assertRaises(WorkerOutputError):
            validate_worker_record(bad_mem_failed, expected_candidate_key="minilm")

    def test_timeout_diagnostics_include_truncated_str_and_bytes_streams(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds_path = Path(tmp) / "ds.jsonl"
            ds_path.write_text("{}\n", encoding="utf-8")

            cases = [
                ("stdout-only", "out info", None, ["stdout: out info"]),
                ("stderr-only", None, "err info", ["stderr: err info"]),
                ("both", "out msg", "err msg", ["stderr: err msg", "stdout: out msg"]),
                ("bytes", b"out \xff bytes", b"err \xfe bytes", ["stderr: err", "stdout: out"]),
                ("truncate", "A" * 2000, "B" * 2000, ["... [truncated]"]),
            ]
            for label, stdout_val, stderr_val, expected_parts in cases:
                with self.subTest(case=label):
                    def fake_timeout(cmd, **_kwargs):
                        raise subprocess.TimeoutExpired(
                            cmd=cmd,
                            timeout=3.0,
                            output=stdout_val,
                            stderr=stderr_val,
                        )

                    with mock.patch("evaluate_onnx_nli.subprocess.run", side_effect=fake_timeout):
                        with self.assertRaises(WorkerTimeoutError) as ctx:
                            _run_candidate_in_subprocess(
                                candidate_key="deberta",
                                dataset_path=ds_path,
                                expected_track="veridoc_domain",
                                expected_split="held_out_test",
                                threads=None,
                                timeout_seconds=3.0,
                            )
                    msg = str(ctx.exception)
                    self.assertIn("deberta", msg)
                    self.assertIn("held_out_test", msg)
                    self.assertIn("3s", msg)
                    for part in expected_parts:
                        self.assertIn(part, msg)
                    self.assertIsInstance(ctx.exception.__cause__, subprocess.TimeoutExpired)

    def test_rss_monitor_handles_init_and_mid_run_sampling_failures_deterministically(self):
        import evaluate_onnx_nli as eval_mod

        # 1. Failure before any successful sample (during __init__).
        with mock.patch.object(eval_mod.psutil, "Process", side_effect=OSError("proc unavailable")):
            mon = eval_mod._RSSMonitor(isolated_subprocess=True, interval_seconds=0.005)
            mon.start()
            self.assertFalse(mon._thread.is_alive())
            report = mon.stop()
        self.assertFalse(report["sampling_ok"])
        self.assertIn("OSError", report["sampling_error"])
        self.assertIsNone(report["baseline_rss_mb"])
        self.assertIsNone(report["peak_rss_mb"])
        self.assertIsNone(report["peak_rss_delta_mb"])

        # 2. Failure after successful baseline + one background sample.
        calls = 0
        sampled_once = threading.Event()

        class _FlakyRSS(eval_mod._RSSMonitor):
            def _rss_mb(self) -> float:
                nonlocal calls
                calls += 1
                if calls == 1:
                    return 100.0  # baseline
                if calls == 2:
                    sampled_once.set()
                    return 150.0  # valid sample in background thread
                raise RuntimeError("rss read vanished")

        mon2 = _FlakyRSS(isolated_subprocess=True, interval_seconds=0.001)
        mon2.start()
        self.assertTrue(sampled_once.wait(timeout=2.0))
        # Give background thread one quick turn to hit the failure without sleeping long.
        mon2._thread.join(timeout=2.0)
        self.assertFalse(mon2._thread.is_alive())
        report2 = mon2.stop()
        self.assertFalse(report2["sampling_ok"])
        self.assertIn("RuntimeError: rss read vanished", report2["sampling_error"])
        self.assertIsNone(report2["baseline_rss_mb"])
        self.assertIsNone(report2["peak_rss_mb"])
        self.assertIsNone(report2["peak_rss_delta_mb"])

    def _multi_class_worker_record(self, candidate_key: str = "minilm") -> dict:
        """Build a valid worker record from real evaluate_predictions() output across all 3 classes and 3 categories."""
        examples = [
            _example(
                "mc-1",
                source_id="src-1",
                category="direct_support",
                premise="The quarterly revenue was 42 million dollars.",
                hypothesis="Quarterly revenue reached 42 million dollars.",
                label="entailment",
            ),
            _example(
                "mc-2",
                source_id="src-2",
                category="direct_support",
                premise="The server cluster runs exclusively on Linux.",
                hypothesis="The server cluster runs on Linux.",
                label="entailment",
            ),
            _example(
                "mc-3",
                source_id="src-3",
                category="negation_mismatch",
                premise="Clinical trials showed no improvement over placebo.",
                hypothesis="Clinical trials demonstrated significant improvement over placebo.",
                label="contradiction",
            ),
            _example(
                "mc-4",
                source_id="src-4",
                category="negation_mismatch",
                premise="Access to the vault requires two hardware keys.",
                hypothesis="The vault can be opened without any hardware key.",
                label="contradiction",
            ),
            _example(
                "mc-5",
                source_id="src-5",
                category="high_overlap_neutral",
                premise="The library opens at 9 AM on weekdays.",
                hypothesis="The library has over fifty thousand rare manuscripts.",
                label="neutral",
            ),
            _example(
                "mc-6",
                source_id="src-6",
                category="high_overlap_neutral",
                premise="Dr. Lin published a paper on ocean currents in 2022.",
                hypothesis="Dr. Lin won a national prize for oceanography in 2024.",
                label="neutral",
            ),
        ]
        predictions = [
            # Correct entailment with exact 1.0 top confidence (tests upper bin boundary)
            PredictionObservation(
                "mc-1",
                "entailment",
                {"entailment": 1.0, "contradiction": 0.0, "neutral": 0.0},
            ),
            # Entailment mispredicted as contradiction (entailment -> contradiction)
            PredictionObservation(
                "mc-2",
                "contradiction",
                {"entailment": 0.20, "contradiction": 0.70, "neutral": 0.10},
            ),
            # Correct contradiction
            PredictionObservation(
                "mc-3",
                "contradiction",
                {"entailment": 0.05, "contradiction": 0.85, "neutral": 0.10},
            ),
            # Contradiction mispredicted as entailment (false entailment)
            PredictionObservation(
                "mc-4",
                "entailment",
                {"entailment": 0.65, "contradiction": 0.20, "neutral": 0.15},
            ),
            # Correct neutral
            PredictionObservation(
                "mc-5",
                "neutral",
                {"entailment": 0.15, "contradiction": 0.10, "neutral": 0.75},
            ),
            # Neutral mispredicted as entailment (neutral overcommitment / false entailment)
            PredictionObservation(
                "mc-6",
                "entailment",
                {"entailment": 0.55, "contradiction": 0.25, "neutral": 0.20},
            ),
        ]
        real_metrics = evaluate_predictions(examples, predictions)
        base = self._valid_worker_record(candidate_key)
        base["evaluation"]["total_examples"] = len(examples)
        base["evaluation"]["scored_count"] = len(examples)
        base["evaluation"]["rejected_input_count"] = 0
        base["evaluation"]["rejected_inputs"] = []
        base["evaluation"]["timing"]["scored_count"] = len(examples)
        base["evaluation"]["timing"]["rejected_input_count"] = 0
        base["evaluation"]["metrics"] = real_metrics
        return base

    def test_worker_validation_accepts_valid_populated_and_nullable_metric_records(self):
        # 1. Single-class valid record (contains nullable safety/category rates, empty bins, 0-count profiles).
        single_class = self._valid_worker_record("minilm")
        self.assertIsNone(
            single_class["evaluation"]["metrics"]["safety_errors"]["false_entailment_rate"]
        )
        self.assertIsNone(
            single_class["evaluation"]["metrics"]["safety_errors"]["neutral_overcommitment_rate"]
        )
        self.assertIsNone(
            single_class["evaluation"]["metrics"]["per_category"]["direct_support"][
                "false_entailment_rate"
            ]
        )
        self.assertEqual(
            single_class["evaluation"]["metrics"]["calibration"]["confidence_profiles"][
                "false_entailment"
            ],
            {"count": 0, "mean": None, "p50": None, "p90": None},
        )
        validate_worker_record(single_class, expected_candidate_key="minilm")

        # 2. Multi-class, multi-category valid record (including top_conf == 1.0 in last reliability bin).
        multi_class = self._multi_class_worker_record("minilm")
        validate_worker_record(multi_class, expected_candidate_key="minilm")

    def test_worker_validation_rejects_malformed_reliability_bins(self):
        base = self._multi_class_worker_record("minilm")

        # Find one empty bin (count == 0) and one populated bin (count > 0).
        bins = base["evaluation"]["metrics"]["calibration"]["reliability_bins"]
        empty_idx = next(i for i, b in enumerate(bins) if b["count"] == 0)
        pop_idx = next(i for i, b in enumerate(bins) if b["count"] > 0)

        def _clone():
            return copy.deepcopy(base)

        # Non-dict bin entry
        bad = _clone()
        bad["evaluation"]["metrics"]["calibration"]["reliability_bins"][0] = "invalid"
        with self.assertRaisesRegex(WorkerOutputError, "reliability_bins"):
            validate_worker_record(bad, expected_candidate_key="minilm")

        # Missing required key and unexpected extra key
        bad = _clone()
        del bad["evaluation"]["metrics"]["calibration"]["reliability_bins"][0]["abs_calibration_gap"]
        with self.assertRaisesRegex(WorkerOutputError, "reliability_bins"):
            validate_worker_record(bad, expected_candidate_key="minilm")

        bad = _clone()
        bad["evaluation"]["metrics"]["calibration"]["reliability_bins"][0]["extra"] = 1
        with self.assertRaisesRegex(WorkerOutputError, "reliability_bins"):
            validate_worker_record(bad, expected_candidate_key="minilm")

        # Wrong bin boundary
        bad = _clone()
        bad["evaluation"]["metrics"]["calibration"]["reliability_bins"][0]["bin_upper"] = 0.25
        with self.assertRaisesRegex(WorkerOutputError, "boundaries"):
            validate_worker_record(bad, expected_candidate_key="minilm")

        # Boolean count / boolean accuracy masquerading as numbers
        bad = _clone()
        bad["evaluation"]["metrics"]["calibration"]["reliability_bins"][empty_idx]["count"] = False
        with self.assertRaisesRegex(WorkerOutputError, "count"):
            validate_worker_record(bad, expected_candidate_key="minilm")

        bad = _clone()
        bad["evaluation"]["metrics"]["calibration"]["reliability_bins"][pop_idx]["accuracy"] = True
        with self.assertRaisesRegex(WorkerOutputError, "accuracy"):
            validate_worker_record(bad, expected_candidate_key="minilm")

        # Non-null stats when count == 0
        for field in ("mean_confidence", "accuracy", "abs_calibration_gap"):
            bad = _clone()
            bad["evaluation"]["metrics"]["calibration"]["reliability_bins"][empty_idx][field] = 0.0
            with self.assertRaisesRegex(WorkerOutputError, "null when count == 0"):
                validate_worker_record(bad, expected_candidate_key="minilm")

        # Null or non-finite or out-of-range stats when count > 0
        for bad_val in (None, -0.1, 1.1, math.nan, math.inf):
            bad = _clone()
            bad["evaluation"]["metrics"]["calibration"]["reliability_bins"][pop_idx][
                "accuracy"
            ] = bad_val
            with self.assertRaises(WorkerOutputError):
                validate_worker_record(bad, expected_candidate_key="minilm")

        # Mean confidence outside bin interval
        bad = _clone()
        bad["evaluation"]["metrics"]["calibration"]["reliability_bins"][pop_idx][
            "mean_confidence"
        ] = 0.01
        with self.assertRaisesRegex(WorkerOutputError, "falls outside bin interval"):
            validate_worker_record(bad, expected_candidate_key="minilm")

        # abs_calibration_gap inconsistent with |accuracy - mean_confidence|
        bad = _clone()
        pop_bin = bad["evaluation"]["metrics"]["calibration"]["reliability_bins"][pop_idx]
        pop_bin["abs_calibration_gap"] = min(1.0, pop_bin["abs_calibration_gap"] + 0.05)
        with self.assertRaisesRegex(WorkerOutputError, "abs_calibration_gap"):
            validate_worker_record(bad, expected_candidate_key="minilm")

        # Bin counts not summing to sample_count
        bad = _clone()
        bad["evaluation"]["metrics"]["calibration"]["reliability_bins"][pop_idx]["count"] += 1
        with self.assertRaisesRegex(WorkerOutputError, "reliability_bins counts sum"):
            validate_worker_record(bad, expected_candidate_key="minilm")

        # top_label_ece inconsistent with weighted reliability_bins gaps
        bad = _clone()
        ece = bad["evaluation"]["metrics"]["calibration"]["top_label_ece"]
        bad["evaluation"]["metrics"]["calibration"]["top_label_ece"] = (
            ece + 0.05 if ece <= 0.9 else ece - 0.05
        )
        with self.assertRaisesRegex(WorkerOutputError, "top_label_ece"):
            validate_worker_record(bad, expected_candidate_key="minilm")

    def test_worker_validation_rejects_invalid_confidence_profiles(self):
        base = self._multi_class_worker_record("minilm")

        def _clone():
            return copy.deepcopy(base)

        # Missing or unexpected profile key
        bad = _clone()
        del bad["evaluation"]["metrics"]["calibration"]["confidence_profiles"]["false_neutral"]
        with self.assertRaisesRegex(WorkerOutputError, "confidence_profiles"):
            validate_worker_record(bad, expected_candidate_key="minilm")

        bad = _clone()
        bad["evaluation"]["metrics"]["calibration"]["confidence_profiles"]["unknown_profile"] = {
            "count": 0,
            "mean": None,
            "p50": None,
            "p90": None,
        }
        with self.assertRaisesRegex(WorkerOutputError, "confidence_profiles"):
            validate_worker_record(bad, expected_candidate_key="minilm")

        # Missing or extra inner stat key
        bad = _clone()
        del bad["evaluation"]["metrics"]["calibration"]["confidence_profiles"][
            "correct_entailment"
        ]["p90"]
        with self.assertRaisesRegex(WorkerOutputError, "correct_entailment"):
            validate_worker_record(bad, expected_candidate_key="minilm")

        # Boolean count or stat value
        bad = _clone()
        bad["evaluation"]["metrics"]["calibration"]["confidence_profiles"]["correct_entailment"][
            "count"
        ] = True
        with self.assertRaisesRegex(WorkerOutputError, "correct_entailment.count"):
            validate_worker_record(bad, expected_candidate_key="minilm")

        bad = _clone()
        bad["evaluation"]["metrics"]["calibration"]["confidence_profiles"]["correct_entailment"][
            "p50"
        ] = True
        with self.assertRaisesRegex(WorkerOutputError, "correct_entailment.p50"):
            validate_worker_record(bad, expected_candidate_key="minilm")

        # Non-null stats when count == 0 (false_neutral has count == 0 in _multi_class_worker_record)
        self.assertEqual(
            base["evaluation"]["metrics"]["calibration"]["confidence_profiles"]["false_neutral"][
                "count"
            ],
            0,
        )
        for stat in ("mean", "p50", "p90"):
            bad = _clone()
            bad["evaluation"]["metrics"]["calibration"]["confidence_profiles"]["false_neutral"][
                stat
            ] = 0.5
            with self.assertRaisesRegex(WorkerOutputError, "null when count == 0"):
                validate_worker_record(bad, expected_candidate_key="minilm")

        # Null, out-of-range, or NaN stats when count > 0
        for bad_val in (None, -0.01, 1.01, math.nan, math.inf):
            bad = _clone()
            bad["evaluation"]["metrics"]["calibration"]["confidence_profiles"][
                "false_entailment"
            ]["mean"] = bad_val
            with self.assertRaises(WorkerOutputError):
                validate_worker_record(bad, expected_candidate_key="minilm")

        # p50 > p90 violation
        bad = _clone()
        prof = bad["evaluation"]["metrics"]["calibration"]["confidence_profiles"][
            "false_entailment"
        ]
        prof["p50"] = 0.85
        prof["p90"] = 0.60
        with self.assertRaisesRegex(WorkerOutputError, "p50.*<= p90"):
            validate_worker_record(bad, expected_candidate_key="minilm")

        # Profile count mismatching confusion matrix
        bad = _clone()
        bad["evaluation"]["metrics"]["calibration"]["confidence_profiles"]["false_entailment"][
            "count"
        ] += 1
        with self.assertRaisesRegex(WorkerOutputError, "does not match confusion_matrix"):
            validate_worker_record(bad, expected_candidate_key="minilm")

    def test_worker_validation_rejects_invalid_per_category_support_and_active_classes(self):
        base = self._multi_class_worker_record("minilm")

        def _clone():
            return copy.deepcopy(base)

        # Empty per_category when scored_count > 0
        bad = _clone()
        bad["evaluation"]["metrics"]["per_category"] = {}
        with self.assertRaisesRegex(WorkerOutputError, "non-empty object"):
            validate_worker_record(bad, expected_candidate_key="minilm")

        # Unexpected field in category record
        bad = _clone()
        bad["evaluation"]["metrics"]["per_category"]["direct_support"]["unexpected"] = 123
        with self.assertRaisesRegex(WorkerOutputError, "direct_support"):
            validate_worker_record(bad, expected_candidate_key="minilm")

        # Missing or unknown class key in class_support
        bad = _clone()
        del bad["evaluation"]["metrics"]["per_category"]["direct_support"]["class_support"][
            "neutral"
        ]
        with self.assertRaisesRegex(WorkerOutputError, "class_support"):
            validate_worker_record(bad, expected_candidate_key="minilm")

        bad = _clone()
        bad["evaluation"]["metrics"]["per_category"]["direct_support"]["class_support"][
            "SUPPORTED"
        ] = 0
        with self.assertRaisesRegex(WorkerOutputError, "class_support"):
            validate_worker_record(bad, expected_candidate_key="minilm")

        # Boolean or negative support count
        for bad_sup in (True, -1):
            bad = _clone()
            bad["evaluation"]["metrics"]["per_category"]["direct_support"]["class_support"][
                "entailment"
            ] = bad_sup
            with self.assertRaisesRegex(WorkerOutputError, "class_support.entailment"):
                validate_worker_record(bad, expected_candidate_key="minilm")

        # class_support sum mismatching category sample_count
        bad = _clone()
        bad["evaluation"]["metrics"]["per_category"]["direct_support"]["class_support"][
            "entailment"
        ] = 1
        with self.assertRaisesRegex(WorkerOutputError, "does not match category sample_count"):
            validate_worker_record(bad, expected_candidate_key="minilm")

        # active_classes including a zero-support class or wrong order
        bad = _clone()
        bad["evaluation"]["metrics"]["per_category"]["direct_support"]["active_classes"] = [
            "entailment",
            "neutral",
        ]
        with self.assertRaisesRegex(WorkerOutputError, "active_classes"):
            validate_worker_record(bad, expected_candidate_key="minilm")

        # Category nullable rate violated: direct_support has only entailment (non_entail == 0)
        bad = _clone()
        bad["evaluation"]["metrics"]["per_category"]["direct_support"][
            "false_entailment_rate"
        ] = 0.0
        with self.assertRaisesRegex(WorkerOutputError, "must be null"):
            validate_worker_record(bad, expected_candidate_key="minilm")

        # Category non-null rate violated: high_overlap_neutral has neutral support > 0
        bad = _clone()
        bad["evaluation"]["metrics"]["per_category"]["high_overlap_neutral"][
            "neutral_overcommitment_rate"
        ] = None
        with self.assertRaisesRegex(WorkerOutputError, "must be a finite number"):
            validate_worker_record(bad, expected_candidate_key="minilm")

        # Cross-category class_support totals mismatching overall per_class support
        bad = _clone()
        ds_cat = bad["evaluation"]["metrics"]["per_category"]["direct_support"]
        ds_cat["class_support"] = {"entailment": 1, "contradiction": 1, "neutral": 0}
        ds_cat["active_classes"] = ["entailment", "contradiction"]
        ds_cat["false_entailment_rate"] = 0.0
        with self.assertRaisesRegex(
            WorkerOutputError, "per_category class_support total for 'entailment'"
        ):
            validate_worker_record(bad, expected_candidate_key="minilm")

    def test_worker_validation_rejects_cross_field_metric_inconsistencies(self):
        base = self._multi_class_worker_record("minilm")

        def _clone():
            return copy.deepcopy(base)

        # 1. Inconsistent accuracy vs confusion_matrix diagonal
        bad = _clone()
        bad["evaluation"]["metrics"]["accuracy"] = 1.0
        with self.assertRaisesRegex(WorkerOutputError, "accuracy.*inconsistent"):
            validate_worker_record(bad, expected_candidate_key="minilm")

        # 2. Inconsistent confusion_matrix row_rates vs counts
        bad = _clone()
        bad["evaluation"]["metrics"]["confusion_matrix"]["row_rates"]["entailment"][
            "entailment"
        ] = 0.99
        with self.assertRaisesRegex(WorkerOutputError, "row_rates"):
            validate_worker_record(bad, expected_candidate_key="minilm")

        # 3. Inconsistent per_class precision, recall, F1, and overall macro_f1
        for cls_field in ("precision", "recall", "f1"):
            bad = _clone()
            cur = bad["evaluation"]["metrics"]["per_class"]["entailment"][cls_field]
            bad["evaluation"]["metrics"]["per_class"]["entailment"][cls_field] = (
                cur + 0.1 if cur <= 0.8 else cur - 0.1
            )
            with self.assertRaisesRegex(WorkerOutputError, f"per_class.entailment.{cls_field}"):
                validate_worker_record(bad, expected_candidate_key="minilm")

        bad = _clone()
        cur_macro = bad["evaluation"]["metrics"]["macro_f1"]
        bad["evaluation"]["metrics"]["macro_f1"] = (
            cur_macro + 0.1 if cur_macro <= 0.8 else cur_macro - 0.1
        )
        with self.assertRaisesRegex(WorkerOutputError, "macro_f1.*inconsistent"):
            validate_worker_record(bad, expected_candidate_key="minilm")

        # 4. Inconsistent safety_errors counts and rates
        bad = _clone()
        bad["evaluation"]["metrics"]["safety_errors"]["false_entailment_count"] += 1
        with self.assertRaisesRegex(WorkerOutputError, "safety_errors.false_entailment_count"):
            validate_worker_record(bad, expected_candidate_key="minilm")

        bad = _clone()
        cur_fe = bad["evaluation"]["metrics"]["safety_errors"]["false_entailment_rate"]
        bad["evaluation"]["metrics"]["safety_errors"]["false_entailment_rate"] = (
            cur_fe + 0.1 if cur_fe <= 0.8 else cur_fe - 0.1
        )
        with self.assertRaisesRegex(WorkerOutputError, "safety_errors.false_entailment_rate"):
            validate_worker_record(bad, expected_candidate_key="minilm")

        bad = _clone()
        bad["evaluation"]["metrics"]["safety_errors"]["false_entailment_rate"] = None
        with self.assertRaisesRegex(WorkerOutputError, "safety_errors.false_entailment_rate"):
            validate_worker_record(bad, expected_candidate_key="minilm")

        # Single-class record where non_entailment_support == 0 must reject non-null false_entailment_rate
        single_bad = copy.deepcopy(self._valid_worker_record("minilm"))
        single_bad["evaluation"]["metrics"]["safety_errors"]["false_entailment_rate"] = 0.0
        with self.assertRaisesRegex(WorkerOutputError, "must be null"):
            validate_worker_record(single_bad, expected_candidate_key="minilm")

        # Unexpected extra key in safety_errors
        bad = _clone()
        bad["evaluation"]["metrics"]["safety_errors"]["extra_metric"] = 0
        with self.assertRaisesRegex(WorkerOutputError, "safety_errors"):
            validate_worker_record(bad, expected_candidate_key="minilm")


if __name__ == "__main__":
    unittest.main()
