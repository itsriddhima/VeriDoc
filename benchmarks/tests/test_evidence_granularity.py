"""Unit tests for M1.4 evidence granularity, provenance, and temperature calibration."""

from __future__ import annotations

from collections.abc import Sequence
import math
from pathlib import Path
import sys
import unittest

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
BACKEND_DIR = Path(__file__).resolve().parents[2] / "backend"
for _p in (str(SCRIPTS_DIR), str(BACKEND_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from app.schemas.verification import EvidenceItem, NLIResult, NLIScores  # noqa: E402
from app.services.nli_provider import NLIInferenceError, NLIInputError  # noqa: E402
from app.services.vector_store import RetrievedPassage  # noqa: E402
from evidence_granularity import (  # noqa: E402
    GranularityStrategy,
    WindowEvaluationRecord,
    build_evidence_windows,
    deduplicate_evidence_items,
    segment_sentences,
    summarize_window_results,
)
from nli_calibration import (  # noqa: E402
    apply_temperature_scaling,
    fit_temperature_scaling,
    probabilities_to_centered_logits,
)
from nli_eval_metrics import LabelledNLIExample  # noqa: E402
from run_granularity_ablation import evaluate_strategy  # noqa: E402


def _make_evidence(
    text: str,
    *,
    source_id: str = "doc-1",
    chunk_index: int = 0,
) -> EvidenceItem:
    return EvidenceItem.from_retrieved_passage(
        RetrievedPassage(
            text=text,
            source_type="pdf",
            source_id=source_id,
            chunk_index=chunk_index,
            score=0.88,
            locator_type="page",
            locator={"page_number": 1},
        )
    )


class _ScriptedWindowProvider:
    """Deterministic stub NLI provider driven by premise text substrings."""

    model_id = "stub/granularity-nli"
    model_revision = "0" * 40

    def evaluate(
        self,
        claim_text: str,
        evidence: Sequence[EvidenceItem],
    ) -> tuple[NLIResult, ...]:
        if "FAIL_MODEL" in claim_text:
            raise NLIInferenceError("Simulated ONNX failure.")
        if "OVERFLOW_513" in claim_text:
            raise NLIInputError("513 tokens exceeds maximum allowed length 512.")

        out: list[NLIResult] = []
        for item in evidence:
            txt = item.text
            if "SUPPORT_SIGNAL" in txt and "CONTRA_SIGNAL" in txt:
                scores = NLIScores(entailment=0.10, contradiction=0.10, neutral=0.80)
            elif "SUPPORT_SIGNAL" in txt:
                scores = NLIScores(entailment=0.92, contradiction=0.04, neutral=0.04)
            elif "CONTRA_SIGNAL" in txt:
                scores = NLIScores(entailment=0.03, contradiction=0.93, neutral=0.04)
            elif "JOINT_A" in txt and "JOINT_B" in txt:
                scores = NLIScores(entailment=0.90, contradiction=0.05, neutral=0.05)
            else:
                scores = NLIScores(entailment=0.05, contradiction=0.05, neutral=0.90)
            out.append(
                NLIResult(
                    evidence_id=item.evidence_id,
                    scores=scores,
                    predicted_label=scores.predicted_label(),
                    model_id=self.model_id,
                    model_revision=self.model_revision,
                )
            )
        return tuple(out)


class EvidenceGranularityTests(unittest.TestCase):
    def test_sentence_segmentation_handles_abbreviations_decimals_initials_and_ellipsis(self):
        text = (
            "Dr. J. Smith reported growth of 3.14 percent in the U.S. market... "
            "However, Fig. 2 shows a decline in Q4. The board met in Jan. 2024."
        )
        sents = segment_sentences(text)
        self.assertEqual(len(sents), 2)
        self.assertIn("Dr. J. Smith", sents[0])
        self.assertIn("3.14 percent", sents[0])
        self.assertIn("Fig. 2", sents[0])
        self.assertEqual(sents[1], "The board met in Jan. 2024.")

    def test_rejects_empty_and_whitespace_only_passages(self):
        for bad in ("", "   ", "\n\t  ", None):
            with self.assertRaises(ValueError):
                segment_sentences(bad)  # type: ignore[arg-type]

    def test_window_boundaries_overlapping_flags_and_full_provenance(self):
        ev = _make_evidence(
            "Sentence one. Sentence two. Sentence three. Sentence four.",
            source_id="src-42",
            chunk_index=3,
        )

        full = build_evidence_windows(ev, GranularityStrategy.FULL_CHUNK)
        self.assertEqual(len(full), 1)
        self.assertEqual(full[0].sentence_indices, (0, 1, 2, 3))
        self.assertFalse(full[0].is_overlapping)

        sents = build_evidence_windows(ev, GranularityStrategy.SENTENCE)
        self.assertEqual(len(sents), 4)
        self.assertTrue(all(not w.is_overlapping for w in sents))
        self.assertEqual([w.sentence_indices for w in sents], [(0,), (1,), (2,), (3,)])

        w2 = build_evidence_windows(ev, GranularityStrategy.WINDOW_2)
        self.assertEqual(len(w2), 3)
        self.assertEqual([w.sentence_indices for w in w2], [(0, 1), (1, 2), (2, 3)])
        self.assertTrue(all(w.is_overlapping for w in w2))

        w3 = build_evidence_windows(ev, GranularityStrategy.WINDOW_3_SLIDING)
        self.assertEqual(len(w3), 2)
        self.assertEqual([w.sentence_indices for w in w3], [(0, 1, 2), (1, 2, 3)])
        self.assertTrue(all(w.is_overlapping for w in w3))

        # Verify full provenance survives conversion to EvidenceItem.
        ev_item = w2[1].to_evidence_item()
        self.assertEqual(ev_item.source_id, "src-42")
        self.assertEqual(ev_item.chunk_index, 3)
        self.assertEqual(ev_item.locator["original_evidence_id"], ev.evidence_id)
        self.assertEqual(ev_item.locator["sentence_indices"], [1, 2])
        self.assertEqual(ev_item.locator["strategy"], "window_2")
        self.assertTrue(ev_item.locator["is_overlapping"])

        # Reproducibility: identical input produces identical deterministic window IDs.
        w2_repeat = build_evidence_windows(ev, GranularityStrategy.WINDOW_2)
        self.assertEqual([w.window_id for w in w2], [w.window_id for w in w2_repeat])

    def test_enforces_max_windows_bound_without_silent_truncation(self):
        long_text = " ".join(f"Sentence number {i} stands alone." for i in range(10))
        ev = _make_evidence(long_text)
        with self.assertRaisesRegex(ValueError, "exceeding max_windows=3"):
            build_evidence_windows(ev, GranularityStrategy.SENTENCE, max_windows=3)

    def test_deduplicate_evidence_items_preserves_first_seen_order(self):
        e1 = _make_evidence("First passage.", chunk_index=0)
        e2 = _make_evidence("Second passage.", chunk_index=1)
        unique = deduplicate_evidence_items([e1, e2, e1])
        self.assertEqual(unique, (e1, e2))

    def test_conflict_across_windows_is_preserved_and_never_erased_by_max_entailment(self):
        ev = _make_evidence("SUPPORT_SIGNAL fact one. CONTRA_SIGNAL fact two.")
        windows = build_evidence_windows(ev, GranularityStrategy.SENTENCE)
        provider = _ScriptedWindowProvider()
        results = provider.evaluate("Claim.", [w.to_evidence_item() for w in windows])
        records = [WindowEvaluationRecord(w, r) for w, r in zip(windows, results)]

        summary = summarize_window_results(
            original_evidence_id=ev.evidence_id,
            source_id=ev.source_id,
            strategy=GranularityStrategy.SENTENCE,
            window_results=records,
        )
        self.assertTrue(summary.has_entailment)
        self.assertTrue(summary.has_contradiction)
        self.assertTrue(summary.has_conflict)
        self.assertEqual(summary.conflict_aware_label, "neutral")
        self.assertEqual(summary.independent_source_count, 1)
        # Unsafe diagnostic demonstrates why max-entailment hides contradictions.
        self.assertEqual(summary.max_entailment_diagnostic_label, "entailment")

    def test_multi_sentence_joint_evidence_is_captured_by_window_2_not_single_sentence(self):
        ev = _make_evidence("JOINT_A context. JOINT_B conclusion.")
        provider = _ScriptedWindowProvider()

        sent_wins = build_evidence_windows(ev, GranularityStrategy.SENTENCE)
        sent_res = provider.evaluate("Claim.", [w.to_evidence_item() for w in sent_wins])
        sent_sum = summarize_window_results(
            original_evidence_id=ev.evidence_id,
            source_id=ev.source_id,
            strategy=GranularityStrategy.SENTENCE,
            window_results=[WindowEvaluationRecord(w, r) for w, r in zip(sent_wins, sent_res)],
        )
        self.assertEqual(sent_sum.conflict_aware_label, "neutral")

        win2_wins = build_evidence_windows(ev, GranularityStrategy.WINDOW_2)
        win2_res = provider.evaluate("Claim.", [w.to_evidence_item() for w in win2_wins])
        win2_sum = summarize_window_results(
            original_evidence_id=ev.evidence_id,
            source_id=ev.source_id,
            strategy=GranularityStrategy.WINDOW_2,
            window_results=[WindowEvaluationRecord(w, r) for w, r in zip(win2_wins, win2_res)],
        )
        self.assertEqual(win2_sum.conflict_aware_label, "entailment")

    def test_evaluate_strategy_propagates_model_failure_and_tracks_rejections(self):
        provider = _ScriptedWindowProvider()
        examples = [
            LabelledNLIExample(
                example_id="ex-1",
                track="veridoc_domain",
                split="calibration",
                source_id="src-1",
                category="direct_support",
                premise="SUPPORT_SIGNAL fact. Filler text.",
                hypothesis="Claim one.",
                label="entailment",
                provenance="unit_test",
            ),
            LabelledNLIExample(
                example_id="ex-2",
                track="veridoc_domain",
                split="calibration",
                source_id="src-2",
                category="high_overlap_neutral",
                premise="Filler text.",
                hypothesis="OVERFLOW_513 claim.",
                label="neutral",
                provenance="unit_test",
            ),
        ]
        res = evaluate_strategy(
            provider=provider,
            examples=examples,
            strategy=GranularityStrategy.SENTENCE,
        )
        self.assertEqual(res["scored_count"], 1)
        self.assertEqual(res["rejected_input_count"], 1)
        self.assertEqual(res["metrics"]["accuracy"], 1.0)

        crash_example = [
            LabelledNLIExample(
                example_id="ex-crash",
                track="veridoc_domain",
                split="calibration",
                source_id="src-3",
                category="direct_support",
                premise="Text.",
                hypothesis="FAIL_MODEL",
                label="entailment",
                provenance="unit_test",
            )
        ]
        with self.assertRaises(NLIInferenceError):
            evaluate_strategy(
                provider=provider,
                examples=crash_example,
                strategy=GranularityStrategy.SENTENCE,
            )

    def test_temperature_scaling_reduces_overconfidence_and_is_deterministic(self):
        # Overconfident predictions (wrong 30% of the time with 0.96 confidence) -> T > 1.
        probs = (
            [{"entailment": 0.96, "contradiction": 0.02, "neutral": 0.02}] * 7
            + [{"entailment": 0.96, "contradiction": 0.02, "neutral": 0.02}] * 3
        )
        labels = ["entailment"] * 7 + ["neutral"] * 3

        res1, cal1 = fit_temperature_scaling(probs, labels)
        res2, cal2 = fit_temperature_scaling(probs, labels)
        self.assertEqual(res1, res2)
        self.assertEqual(cal1, cal2)
        self.assertGreater(res1.temperature, 1.0)
        self.assertLess(res1.nll_after, res1.nll_before)
        self.assertLess(res1.ece_after, res1.ece_before)

        # Invalid temperature rejected explicitly.
        logits = probabilities_to_centered_logits(np.array([[0.8, 0.1, 0.1]]))
        for bad_t in (0.0, -1.0, math.nan, math.inf, True):
            with self.assertRaises(ValueError):
                apply_temperature_scaling(logits, bad_t)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
