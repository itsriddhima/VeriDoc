"""Collect reproducible per-window MiniLM window_2 NLI predictions on calibration data ONLY.

Strictly rejects any non-calibration split. Never accesses held-out test data.
Persists one JSONL row per evaluated window with full provenance so downstream
aggregation-policy evaluations (M1.6.2+) never need to re-run ONNX inference.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import sys

BENCHMARKS_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BENCHMARKS_ROOT.parent
BACKEND_DIR = REPO_ROOT / "backend"
SCRIPTS_DIR = Path(__file__).resolve().parent

for _path in (str(SCRIPTS_DIR), str(BACKEND_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from app.schemas.verification import EvidenceItem  # noqa: E402
from app.services.vector_store import RetrievedPassage  # noqa: E402
from evaluate_onnx_nli import (  # noqa: E402
    CANDIDATES_CONFIG_PATH,
    build_provider_for_candidate,
)
from evidence_granularity import (  # noqa: E402
    GranularityStrategy,
    build_evidence_windows,
)
from nli_eval_metrics import (  # noqa: E402
    load_and_validate_dataset,
    load_json_file,
    write_json_atomic,
)

logger = logging.getLogger(__name__)

DS_DIR = BENCHMARKS_ROOT / "datasets" / "synthetic_veridoc"
MANIFEST_PATH = DS_DIR / "synthetic_dataset_manifest.json"
CAL_PATH = DS_DIR / "veridoc_synthetic_calibration.jsonl"
OUT_JSONL = BENCHMARKS_ROOT / "results" / "m1_6_2_calibration_window2_predictions.jsonl"
OUT_META = BENCHMARKS_ROOT / "results" / "m1_6_2_calibration_window2_predictions.meta.json"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    manifest = load_json_file(MANIFEST_PATH)
    expected_cal_sha = manifest["leakage_and_split_audit"]["calibration"]["sha256"]

    cal_ex, cal_meta = load_and_validate_dataset(
        CAL_PATH, expected_track="veridoc_domain", expected_split="calibration"
    )
    if cal_meta["sha256"] != expected_cal_sha:
        raise SystemExit(
            f"Calibration SHA-256 mismatch: {cal_meta['sha256']} != {expected_cal_sha}"
        )

    cfg = load_json_file(CANDIDATES_CONFIG_PATH)
    cand = next(c for c in cfg["candidates"] if c["key"] == "minilm")
    provider = build_provider_for_candidate(
        cand, runtime_defaults=cfg["runtime_defaults"], num_threads=4
    )

    # Warm up lazy model load cleanly before looping.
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

    OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = OUT_JSONL.with_suffix(OUT_JSONL.suffix + ".tmp")

    total_windows = 0
    rejected_count = 0
    with tmp_path.open("w", encoding="utf-8") as handle:
        for idx, ex in enumerate(cal_ex):
            base_ev = EvidenceItem.from_retrieved_passage(
                RetrievedPassage(
                    text=ex.premise,
                    source_type="eval",
                    source_id=ex.source_id,
                    chunk_index=idx,
                    score=1.0,
                    locator_type="eval_example",
                    locator={"example_id": ex.example_id, "category": ex.category},
                )
            )
            windows = build_evidence_windows(
                base_ev, GranularityStrategy.WINDOW_2, max_windows=64
            )
            window_items = [w.to_evidence_item() for w in windows]
            results = provider.evaluate(ex.hypothesis, window_items)
            for w, res in zip(windows, results):
                row = {
                    "example_id": ex.example_id,
                    "source_type": "eval_window",
                    "source_id": ex.source_id,
                    "category": ex.category,
                    "claim_text": ex.hypothesis,
                    "gold_label": ex.label,
                    "chunk_index": idx,
                    "window_id": w.window_id,
                    "parent_evidence_id": w.original_evidence_id,
                    "sentence_indices": list(w.sentence_indices),
                    "window_text": w.text,
                    "strategy": w.strategy.value,
                    "is_overlapping": w.is_overlapping,
                    "nli_evidence_id": res.evidence_id,
                    "predicted_label": res.predicted_label.value,
                    "entailment": res.scores.entailment,
                    "contradiction": res.scores.contradiction,
                    "neutral": res.scores.neutral,
                    "model_id": res.model_id,
                    "model_revision": res.model_revision,
                }
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                total_windows += 1

            if (idx + 1) % 100 == 0 or (idx + 1) == len(cal_ex):
                logger.info("Processed %d/%d calibration examples (%d windows)", idx + 1, len(cal_ex), total_windows)

    tmp_path.replace(OUT_JSONL)
    artifact_sha = _sha256_file(OUT_JSONL)

    meta = {
        "schema_version": 1,
        "milestone": "M1.6.2",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "epistemic_note": (
            "Synthetic AI-QC calibration split ONLY. NOT human-verified ground truth. "
            "Held-out test dataset was NOT accessed."
        ),
        "dataset": {
            "file_name": cal_meta["file_name"],
            "sha256": cal_meta["sha256"],
            "track": cal_meta["track"],
            "split": cal_meta["split"],
            "sample_count": cal_meta["sample_count"],
            "unique_source_count": cal_meta["unique_source_count"],
            "label_counts": cal_meta["label_counts"],
        },
        "candidate": {
            "key": cand["key"],
            "model_id": cand["model_id"],
            "model_revision": cand["model_revision"],
            "onnx_sha256": cand["expected_sha256"],
        },
        "strategy": GranularityStrategy.WINDOW_2.value,
        "predictions_file": OUT_JSONL.name,
        "predictions_sha256": artifact_sha,
        "example_count": len(cal_ex),
        "window_count": total_windows,
        "rejected_input_count": rejected_count,
    }
    write_json_atomic(OUT_META, meta)
    logger.info("Saved %d window predictions (sha256=%s) to %s", total_windows, artifact_sha, OUT_JSONL)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
