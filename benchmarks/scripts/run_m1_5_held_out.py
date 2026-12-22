"""M1.5 held-out evaluation of MiniLM window_2 on the locked synthetic test split.

Strictly read-only evaluation:
- Verifies SHA-256 checksums against ``synthetic_dataset_manifest.json``.
- Verifies zero ID, source, pair, premise, hypothesis, and near-duplicate
  leakage between ``calibration`` and ``held_out_test``.
- Runs ``evaluate_strategy(..., strategy=GranularityStrategy.WINDOW_2,
  fit_calibration=False)`` through the frozen M1.2 ``CrossEncoderNLIProvider``.
- Never fits temperature scaling or tunes any parameter on held-out labels.
- Optionally evaluates the *pre-fitted* M1.4 calibration temperature strictly
  out-of-sample without modifying it.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import sys
from typing import Any

import numpy as np

BENCHMARKS_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BENCHMARKS_ROOT.parent
BACKEND_DIR = REPO_ROOT / "backend"
SCRIPTS_DIR = Path(__file__).resolve().parent

for _path in (str(SCRIPTS_DIR), str(BACKEND_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from evaluate_onnx_nli import (  # noqa: E402
    CANDIDATES_CONFIG_PATH,
    build_provider_for_candidate,
)
from evidence_granularity import GranularityStrategy  # noqa: E402
from nli_calibration import (  # noqa: E402
    NLI_LABELS,
    apply_temperature_scaling,
    compute_multiclass_nll,
    compute_top_label_ece,
    compute_unnormalized_brier,
    probabilities_to_centered_logits,
)
from nli_eval_metrics import (  # noqa: E402
    load_and_validate_dataset,
    load_json_file,
    validate_split_isolation,
    write_json_atomic,
)
from run_granularity_ablation import evaluate_strategy  # noqa: E402

logger = logging.getLogger(__name__)

DS_DIR = BENCHMARKS_ROOT / "datasets" / "synthetic_veridoc"
MANIFEST_PATH = DS_DIR / "synthetic_dataset_manifest.json"
CAL_PATH = DS_DIR / "veridoc_synthetic_calibration.jsonl"
TEST_PATH = DS_DIR / "veridoc_synthetic_held_out_test.jsonl"
M1_4_REPORT_PATH = BENCHMARKS_ROOT / "results" / "m1_4_minilm_calibration_ablation.json"
OUTPUT_JSON_PATH = BENCHMARKS_ROOT / "results" / "m1_5_minilm_window2_held_out.json"


def _evaluate_frozen_temperature(
    m1_4_temp: float,
    cal_probs: list[dict[str, float]],
    gold_labels: list[str],
) -> dict[str, Any]:
    """Evaluate a pre-fitted calibration temperature out-of-sample (no fitting)."""
    label_to_idx = {lbl: idx for idx, lbl in enumerate(NLI_LABELS)}
    raw = np.array(
        [[p[lbl] for lbl in NLI_LABELS] for p in cal_probs],
        dtype=np.float64,
    )
    gold_idx = np.array([label_to_idx[g] for g in gold_labels], dtype=np.int64)
    logits = probabilities_to_centered_logits(raw)
    scaled = apply_temperature_scaling(logits, m1_4_temp)
    return {
        "applied_temperature_from_m1_4": m1_4_temp,
        "fitted_on_held_out": False,
        "sample_count": len(gold_idx),
        "nll_before": round(compute_multiclass_nll(raw, gold_idx), 6),
        "nll_after": round(compute_multiclass_nll(scaled, gold_idx), 6),
        "brier_before": round(compute_unnormalized_brier(raw, gold_idx), 6),
        "brier_after": round(compute_unnormalized_brier(scaled, gold_idx), 6),
        "ece_before": round(compute_top_label_ece(raw, gold_idx), 6),
        "ece_after": round(compute_top_label_ece(scaled, gold_idx), 6),
    }


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    manifest = load_json_file(MANIFEST_PATH)
    expected_cal_sha = manifest["leakage_and_split_audit"]["calibration"]["sha256"]
    expected_test_sha = manifest["leakage_and_split_audit"]["held_out_test"]["sha256"]

    cal_ex, cal_meta = load_and_validate_dataset(
        CAL_PATH, expected_track="veridoc_domain", expected_split="calibration"
    )
    test_ex, test_meta = load_and_validate_dataset(
        TEST_PATH, expected_track="veridoc_domain", expected_split="held_out_test"
    )
    if cal_meta["sha256"] != expected_cal_sha:
        raise SystemExit(
            f"Calibration SHA-256 mismatch: {cal_meta['sha256']} != {expected_cal_sha}"
        )
    if test_meta["sha256"] != expected_test_sha:
        raise SystemExit(
            f"Held-out SHA-256 mismatch: {test_meta['sha256']} != {expected_test_sha}"
        )
    validate_split_isolation(cal_ex, test_ex)
    logger.info(
        "Checksum & split-isolation checks passed (cal=%d, held_out=%d).",
        len(cal_ex),
        len(test_ex),
    )

    m1_4_report = load_json_file(M1_4_REPORT_PATH)
    m1_4_win2 = next(s for s in m1_4_report["strategies"] if s["strategy"] == "window_2")
    frozen_temp = float(m1_4_win2["temperature_scaling_calibration"]["temperature"])

    cfg = load_json_file(CANDIDATES_CONFIG_PATH)
    cand = next(c for c in cfg["candidates"] if c["key"] == "minilm")
    provider = build_provider_for_candidate(
        cand,
        runtime_defaults=cfg["runtime_defaults"],
        num_threads=4,
    )

    logger.info("Running MiniLM window_2 on locked held-out split (%d examples)...", len(test_ex))
    held_out_result = evaluate_strategy(
        provider=provider,
        examples=test_ex,
        strategy=GranularityStrategy.WINDOW_2,
        max_windows=64,
        fit_calibration=False,
    )

    report = {
        "schema_version": 1,
        "milestone": "M1.5",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "epistemic_note": (
            "Synthetic AI-QC held-out evaluation only. NOT human-verified ground truth "
            "and NOT production readiness evidence. No parameters or temperatures were "
            "fitted on held-out labels."
        ),
        "candidate": {
            "key": cand["key"],
            "model_id": cand["model_id"],
            "model_revision": cand["model_revision"],
            "onnx_sha256": cand["expected_sha256"],
        },
        "m1_4_reference": {
            "calibration_dataset_sha256": cal_meta["sha256"],
            "frozen_temperature_from_m1_4": frozen_temp,
            "accuracy": m1_4_win2["metrics"]["accuracy"],
            "macro_f1": m1_4_win2["metrics"]["macro_f1"],
            "entailment_recall": m1_4_win2["metrics"]["per_class"]["entailment"]["recall"],
            "entailment_precision": m1_4_win2["metrics"]["per_class"]["entailment"]["precision"],
            "false_entailment_rate": m1_4_win2["metrics"]["safety_errors"]["false_entailment_rate"],
            "ece": m1_4_win2["metrics"]["calibration"]["top_label_ece"],
            "brier": m1_4_win2["metrics"]["calibration"]["multiclass_brier_score"],
        },
        "dataset": test_meta,
        "held_out_evaluation": held_out_result,
    }
    write_json_atomic(OUTPUT_JSON_PATH, report)
    m = held_out_result["metrics"]
    logger.info(
        "M1.5 DONE: scored=%d/%d rejected=%d conflicts=%d acc=%.4f macro_f1=%.4f "
        "ent_r=%.4f ent_p=%.4f false_ent=%.4f ece=%.4f brier=%.4f p50=%.2fms",
        held_out_result["scored_count"],
        held_out_result["total_examples"],
        held_out_result["rejected_input_count"],
        held_out_result["conflict_count"],
        m["accuracy"],
        m["macro_f1"],
        m["per_class"]["entailment"]["recall"],
        m["per_class"]["entailment"]["precision"],
        m["safety_errors"]["false_entailment_rate"],
        m["calibration"]["top_label_ece"],
        m["calibration"]["multiclass_brier_score"],
        held_out_result["timing"]["latency_p50_ms"],
    )
    logger.info("Saved M1.5 report to %s", OUTPUT_JSON_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
