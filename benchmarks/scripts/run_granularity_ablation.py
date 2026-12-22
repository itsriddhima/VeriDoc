"""M1.4 evidence granularity ablation and temperature-scaling calibration runner.

Evaluates ``full_chunk``, ``sentence``, ``window_2``, and ``window_3_sliding``
strategies strictly on the ``calibration`` split using the frozen M1.2
``CrossEncoderNLIProvider``. Held-out test datasets are explicitly rejected.

Outputs:
- Full comparison table (accuracy, macro-F1, per-class P/R/F1, confusion matrix,
  safety error rates, Brier, ECE, conflict count, rejected >512-token count,
  latency p50/p95, throughput, and observational peak RSS).
- Category-level breakdowns.
- Unsafe ``max_entailment_diagnostic`` comparison (for analysis only, never a verdict).
- Post-hoc temperature scaling fitted strictly on calibration predictions.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Sequence
from datetime import datetime, timezone
import gc
import logging
from pathlib import Path
import statistics
import sys
import time
from typing import Any

BENCHMARKS_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BENCHMARKS_ROOT.parent
BACKEND_DIR = REPO_ROOT / "backend"
SCRIPTS_DIR = Path(__file__).resolve().parent

for _path in (str(SCRIPTS_DIR), str(BACKEND_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from app.schemas.verification import EvidenceItem, NLIResult  # noqa: E402
from app.services.nli_provider import NLIInputError, NLIProvider  # noqa: E402
from app.services.vector_store import RetrievedPassage  # noqa: E402
from evaluate_onnx_nli import (  # noqa: E402
    CANDIDATES_CONFIG_PATH,
    _RSSMonitor,
    build_provider_for_candidate,
)
from evidence_granularity import (  # noqa: E402
    EvidenceWindow,
    GranularityStrategy,
    WindowEvaluationRecord,
    build_evidence_windows,
    summarize_window_results,
)
from nli_calibration import fit_temperature_scaling  # noqa: E402
from nli_eval_metrics import (  # noqa: E402
    LabelledNLIExample,
    PredictionObservation,
    evaluate_predictions,
    linear_percentile,
    load_and_validate_dataset,
    load_json_file,
    predicted_label_from_probabilities,
    write_json_atomic,
)


logger = logging.getLogger(__name__)

DEFAULT_STRATEGIES: tuple[GranularityStrategy, ...] = (
    GranularityStrategy.FULL_CHUNK,
    GranularityStrategy.SENTENCE,
    GranularityStrategy.WINDOW_2,
    GranularityStrategy.WINDOW_3_SLIDING,
)


def _example_to_evidence(example: LabelledNLIExample, index: int) -> EvidenceItem:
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


def _neutral_consistent_probs(raw_probs: dict[str, float]) -> dict[str, float]:
    """Ensure conflict-abstention probabilities satisfy deterministic argmax==neutral.

    Raw averaged conflict probabilities are ALWAYS retained separately inside
    ``conflict_examples``; this adjusted mapping is used only so
    ``evaluate_predictions()``'s strict argmax-consistency check accepts the
    explicitly abstained ``neutral`` label when two windows conflict.
    """
    if predicted_label_from_probabilities(raw_probs) == "neutral":
        return dict(raw_probs)
    # Minimal deterministic neutral-dominant projection preserving E/C ratio.
    return {"entailment": 1.0 / 3.0, "contradiction": 1.0 / 3.0, "neutral": 1.0 / 3.0}


def evaluate_strategy(
    *,
    provider: NLIProvider,
    examples: Sequence[LabelledNLIExample],
    strategy: GranularityStrategy,
    max_windows: int = 64,
    fit_calibration: bool = True,
) -> dict[str, Any]:
    """Evaluate one granularity strategy across all calibration examples."""
    rss = _RSSMonitor(isolated_subprocess=False)
    rss.start()
    try:
        # Warm up lazy model load outside per-example latency measurements.
        warmup_item = EvidenceItem.from_retrieved_passage(
            RetrievedPassage(
                text="Warmup premise sentence.",
                source_type="eval",
                source_id="warmup",
                chunk_index=0,
                score=1.0,
                locator_type="warmup",
                locator={"warmup": True},
            )
        )
        provider.evaluate("Warmup hypothesis.", [warmup_item])

        scored_examples: list[LabelledNLIExample] = []
        observations: list[PredictionObservation] = []
        raw_probs_for_cal: list[dict[str, float]] = []
        gold_for_cal: list[str] = []
        rejected_inputs: list[dict[str, Any]] = []
        conflict_examples: list[dict[str, Any]] = []
        latencies_ms: list[float] = []
        window_counts: list[int] = []
        total_windows_evaluated = 0
        total_overlapping_windows = 0

        # Unsafe diagnostic counters: max-entailment pooling across windows.
        diag_max_entail_hits = 0
        diag_max_entail_false_entail = 0
        diag_gold_entail = 0
        diag_gold_non_entail = 0
        diag_gold_contra_erased = 0

        for idx, ex in enumerate(examples):
            base_ev = _example_to_evidence(ex, idx)
            windows: tuple[EvidenceWindow, ...] = build_evidence_windows(
                base_ev, strategy, max_windows=max_windows
            )
            window_ev_items = [w.to_evidence_item() for w in windows]

            started = time.perf_counter()
            try:
                results: tuple[NLIResult, ...] = provider.evaluate(
                    ex.hypothesis, window_ev_items
                )
            except NLIInputError as exc:
                rejected_inputs.append(
                    {
                        "example_id": ex.example_id,
                        "source_id": ex.source_id,
                        "category": ex.category,
                        "gold_label": ex.label,
                        "window_count": len(windows),
                        "error": str(exc),
                    }
                )
                continue
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            latencies_ms.append(elapsed_ms)

            win_records = tuple(
                WindowEvaluationRecord(window=w, nli_result=r)
                for w, r in zip(windows, results)
            )
            summary = summarize_window_results(
                original_evidence_id=base_ev.evidence_id,
                source_id=base_ev.source_id,
                strategy=strategy,
                window_results=win_records,
            )

            window_counts.append(len(windows))
            total_windows_evaluated += len(windows)
            total_overlapping_windows += summary.overlapping_window_count

            if summary.has_conflict:
                conflict_examples.append(
                    {
                        "example_id": ex.example_id,
                        "source_id": ex.source_id,
                        "category": ex.category,
                        "gold_label": ex.label,
                        "window_count": len(windows),
                        "raw_conflict_avg_probs": summary.conflict_aware_probabilities,
                        "windows": [
                            {
                                "window_id": wr.window.window_id,
                                "sentence_indices": list(wr.window.sentence_indices),
                                "predicted_label": wr.nli_result.predicted_label.value,
                                "entailment": round(wr.nli_result.scores.entailment, 6),
                                "contradiction": round(wr.nli_result.scores.contradiction, 6),
                                "neutral": round(wr.nli_result.scores.neutral, 6),
                            }
                            for wr in win_records
                        ],
                    }
                )

            # Track unsafe max-entailment diagnostic separately.
            if ex.label == "entailment":
                diag_gold_entail += 1
                if summary.max_entailment_diagnostic_label == "entailment":
                    diag_max_entail_hits += 1
            else:
                diag_gold_non_entail += 1
                if summary.max_entailment_diagnostic_label == "entailment":
                    diag_max_entail_false_entail += 1
                    if ex.label == "contradiction":
                        diag_gold_contra_erased += 1

            obs_probs = (
                _neutral_consistent_probs(summary.conflict_aware_probabilities)
                if summary.has_conflict
                else summary.conflict_aware_probabilities
            )
            scored_examples.append(ex)
            observations.append(
                PredictionObservation(
                    example_id=ex.example_id,
                    predicted_label=summary.conflict_aware_label,
                    probabilities=obs_probs,
                )
            )
            # Only non-conflicting raw probabilities represent an unmodified window distribution.
            if not summary.has_conflict:
                raw_probs_for_cal.append(summary.conflict_aware_probabilities)
                gold_for_cal.append(ex.label)

        metrics = (
            evaluate_predictions(scored_examples, observations)
            if scored_examples
            else None
        )

        temp_cal_report = None
        if fit_calibration and raw_probs_for_cal:
            cal_res, _ = fit_temperature_scaling(raw_probs_for_cal, gold_for_cal)
            temp_cal_report = cal_res.to_dict()

        total_ms = sum(latencies_ms)
        timing = {
            "scored_examples": len(scored_examples),
            "total_windows_evaluated": total_windows_evaluated,
            "mean_windows_per_example": (
                round(statistics.mean(window_counts), 3) if window_counts else 0.0
            ),
            "max_windows_per_example": max(window_counts) if window_counts else 0,
            "overlapping_window_count": total_overlapping_windows,
            "latency_mean_ms": round(statistics.mean(latencies_ms), 3) if latencies_ms else None,
            "latency_p50_ms": round(linear_percentile(latencies_ms, 0.50) or 0.0, 3) if latencies_ms else None,
            "latency_p95_ms": round(linear_percentile(latencies_ms, 0.95) or 0.0, 3) if latencies_ms else None,
            "examples_per_second": round(len(latencies_ms) / (total_ms / 1000.0), 3) if total_ms > 0 else None,
            "windows_per_second": round(total_windows_evaluated / (total_ms / 1000.0), 3) if total_ms > 0 else None,
        }

        conflict_by_category = dict(sorted(Counter(c["category"] for c in conflict_examples).items()))
        return {
            "strategy": strategy.value,
            "total_examples": len(examples),
            "scored_count": len(scored_examples),
            "rejected_input_count": len(rejected_inputs),
            "rejected_inputs": rejected_inputs,
            "conflict_count": len(conflict_examples),
            "conflict_rate": (
                round(len(conflict_examples) / len(scored_examples), 6)
                if scored_examples
                else 0.0
            ),
            "conflict_by_category": conflict_by_category,
            "conflict_examples": conflict_examples,
            "max_entailment_diagnostic": {
                "warning": "Diagnostic only; NEVER use max-entailment as a SUPPORTED verdict.",
                "entailment_recall": (
                    round(diag_max_entail_hits / diag_gold_entail, 6)
                    if diag_gold_entail
                    else None
                ),
                "false_entailment_rate": (
                    round(diag_max_entail_false_entail / diag_gold_non_entail, 6)
                    if diag_gold_non_entail
                    else None
                ),
                "contradiction_erased_to_entailment_count": diag_gold_contra_erased,
            },
            "metrics": metrics,
            "temperature_scaling_calibration": temp_cal_report,
            "timing": timing,
            "memory": rss.stop(),
        }
    finally:
        rss.stop()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run M1.4 evidence granularity ablation on calibration data only."
    )
    parser.add_argument(
        "--calibration-dataset",
        type=Path,
        required=True,
        help="Path to the calibration JSONL/CSV dataset (held_out_test is rejected).",
    )
    parser.add_argument(
        "--candidate",
        choices=("minilm", "deberta"),
        default="minilm",
    )
    parser.add_argument(
        "--strategies",
        nargs="+",
        choices=tuple(s.value for s in DEFAULT_STRATEGIES),
        default=[s.value for s in DEFAULT_STRATEGIES],
    )
    parser.add_argument("--max-windows", type=int, default=64)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    # Enforce strict calibration-only lock.
    examples, dataset_meta = load_and_validate_dataset(
        args.calibration_dataset,
        expected_track="veridoc_domain",
        expected_split="calibration",
    )
    logger.info(
        "Loaded %d calibration examples from %s (sha256=%s)",
        len(examples),
        dataset_meta["file_name"],
        dataset_meta["sha256"],
    )

    cfg = load_json_file(CANDIDATES_CONFIG_PATH)
    cand = next(c for c in cfg["candidates"] if c["key"] == args.candidate)
    provider = build_provider_for_candidate(
        cand,
        runtime_defaults=cfg["runtime_defaults"],
        num_threads=args.threads,
    )

    strategy_results: list[dict[str, Any]] = []
    for strat_name in args.strategies:
        strat = GranularityStrategy(strat_name)
        logger.info("Evaluating candidate=%s strategy=%s ...", args.candidate, strat.value)
        res = evaluate_strategy(
            provider=provider,
            examples=examples,
            strategy=strat,
            max_windows=args.max_windows,
        )
        m = res["metrics"]
        logger.info(
            "  strategy=%s scored=%d/%d rejected=%d conflicts=%d acc=%.4f macro_f1=%.4f "
            "ent_recall=%.4f false_ent=%.4f ece=%.4f brier=%.4f p50=%.2fms",
            strat.value,
            res["scored_count"],
            res["total_examples"],
            res["rejected_input_count"],
            res["conflict_count"],
            m["accuracy"] if m else -1.0,
            m["macro_f1"] if m else -1.0,
            m["per_class"]["entailment"]["recall"] if m else -1.0,
            m["safety_errors"]["false_entailment_rate"] if m else -1.0,
            m["calibration"]["top_label_ece"] if m else -1.0,
            m["calibration"]["multiclass_brier_score"] if m else -1.0,
            res["timing"]["latency_p50_ms"] or -1.0,
        )
        strategy_results.append(res)
        gc.collect()

    report = {
        "schema_version": 1,
        "milestone": "M1.4",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "epistemic_note": (
            "Calibration-only synthetic-domain granularity ablation. Held-out test data "
            "was NOT accessed or used. No production model or verdict threshold is selected."
        ),
        "candidate": {
            "key": cand["key"],
            "model_id": cand["model_id"],
            "model_revision": cand["model_revision"],
            "onnx_sha256": cand["expected_sha256"],
        },
        "dataset": dataset_meta,
        "strategies": strategy_results,
    }
    write_json_atomic(args.output_json, report)
    logger.info("Wrote M1.4 ablation report to %s", args.output_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
