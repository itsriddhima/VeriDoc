"""Run one pinned NLI candidate on CPU and write one isolated result record."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import statistics
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError

from benchmark_utils import (
    NLI_LABELS,
    ClassificationMetricsAccumulator,
    load_json,
    percentile,
    sha256_file,
    write_json,
)


ROOT = Path(__file__).resolve().parents[1]
MODELS_PATH = ROOT / "config" / "nli_models.json"
SMOKE_PATH = ROOT / "config" / "nli_smoke_cases.json"
MODEL_FILES = [
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "spm.model",
    "sentencepiece.bpe.model",
    "tokenizer.model",
]


class PeakRSSMonitor:
    """Sample this process's resident set size while a model is being measured."""

    def __init__(self, interval_seconds: float = 0.02) -> None:
        self.process = psutil.Process()
        self.interval_seconds = interval_seconds
        self.baseline_mb = self._rss_mb()
        self.peak_mb = self.baseline_mb
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)

    def _rss_mb(self) -> float:
        return self.process.memory_info().rss / (1024 * 1024)

    def _sample(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            self.peak_mb = max(self.peak_mb, self._rss_mb())

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> dict[str, float]:
        self.peak_mb = max(self.peak_mb, self._rss_mb())
        self._stop.set()
        self._thread.join()
        return {
            "baseline_rss_mb": round(self.baseline_mb, 2),
            "peak_rss_mb": round(self.peak_mb, 2),
            "peak_rss_delta_mb": round(max(0.0, self.peak_mb - self.baseline_mb), 2),
        }


def _validate_dataset_row(row: dict[str, str], row_number: int) -> None:
    """Validate one labelled example without retaining its contents."""
    label = (row.get("label") or "").strip().lower()
    premise = row.get("premise") or ""
    hypothesis = row.get("hypothesis") or ""
    example_id = row.get("example_id") or ""
    if not example_id.strip():
        raise ValueError(f"CSV row {row_number} has an empty example_id.")
    if label not in NLI_LABELS:
        raise ValueError(f"Invalid label on CSV row {row_number}: {label!r}.")
    if not premise.strip() or not hypothesis.strip():
        raise ValueError(f"CSV row {row_number} has an empty premise or hypothesis.")


def read_labelled_dataset(path: Path) -> dict[str, Any]:
    """Validate and fingerprint a CSV in streaming passes, retaining no examples."""
    required_columns = {"example_id", "premise", "hypothesis", "label"}
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or not required_columns.issubset(reader.fieldnames):
            raise ValueError(
                "Labelled CSV must contain example_id,premise,hypothesis,label."
            )
        sample_count = 0
        for row_number, row in enumerate(reader, start=2):
            _validate_dataset_row(row, row_number)
            sample_count += 1
    if sample_count == 0:
        raise ValueError("Labelled evaluation CSV contains no examples.")

    return {
        "name": path.stem,
        "version": "unspecified",
        "file_name": path.name,
        "sha256": sha256_file(path),
        "sample_count": sample_count,
    }


def iter_labelled_dataset(path: Path):
    """Yield validated CSV examples for one-at-a-time inference."""
    required_columns = {"example_id", "premise", "hypothesis", "label"}
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or not required_columns.issubset(reader.fieldnames):
            raise ValueError(
                "Labelled CSV must contain example_id,premise,hypothesis,label."
            )
        for row_number, row in enumerate(reader, start=2):
            _validate_dataset_row(row, row_number)
            row["label"] = row["label"].strip().lower()
            yield row


def make_label_map(model: Any, configured_labels: dict[str, str]) -> dict[int, str]:
    """Use semantic model labels when available, otherwise the pinned model map."""
    raw_labels = getattr(model.config, "id2label", {})
    observed: dict[int, str] = {}
    if isinstance(raw_labels, dict):
        for index, label in raw_labels.items():
            try:
                observed[int(index)] = str(label).strip().lower()
            except (TypeError, ValueError):
                continue

    if set(observed.values()) == set(NLI_LABELS):
        return observed

    fallback = {int(index): label for index, label in configured_labels.items()}
    if set(fallback.values()) != set(NLI_LABELS):
        raise ValueError("Pinned label map must contain all three NLI labels.")
    if getattr(model.config, "num_labels", len(fallback)) != len(fallback):
        raise ValueError("Model output count does not match the configured NLI labels.")
    return fallback


def predict_pair(
    premise: str,
    hypothesis: str,
    tokenizer: Any,
    model: Any,
    label_map: dict[int, str],
    max_length: int,
) -> dict[str, Any]:
    """Tokenize one premise/hypothesis pair and return labels and probabilities."""
    encoded = tokenizer(
        premise,
        hypothesis,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
    )
    with torch.inference_mode():
        logits = model(**encoded).logits[0]
        probabilities = torch.softmax(logits, dim=-1)
        predicted_index = int(torch.argmax(probabilities).item())

    return {
        "predicted_label": label_map[predicted_index],
        "predicted_label_index": predicted_index,
        "probabilities": {
            label_map[index]: round(float(probabilities[index].item()), 6)
            for index in sorted(label_map)
        },
    }


def resolve_model_snapshot(candidate: dict[str, Any]) -> tuple[Path, str, float]:
    """Resolve a pinned cache snapshot or download only tokenizer/FP32 weights."""
    snapshot_arguments = {
        "repo_id": candidate["model_id"],
        "revision": candidate["revision"],
        "allow_patterns": MODEL_FILES,
    }
    try:
        snapshot_path = snapshot_download(
            **snapshot_arguments,
            local_files_only=True,
        )
        return Path(snapshot_path), "cached", 0.0
    except LocalEntryNotFoundError:
        download_started = time.perf_counter()
        snapshot_path = snapshot_download(**snapshot_arguments)
        return (
            Path(snapshot_path),
            "downloaded",
            time.perf_counter() - download_started,
        )


def run(arguments: argparse.Namespace) -> dict[str, Any]:
    config = load_json(MODELS_PATH)
    candidate = next(
        (model for model in config["models"] if model["key"] == arguments.candidate),
        None,
    )
    if candidate is None:
        raise ValueError(f"Unknown NLI candidate: {arguments.candidate}")

    inference_config = config["inference"]
    threads = arguments.threads or inference_config["threads"]
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)

    smoke_cases = load_json(SMOKE_PATH)
    dataset_metadata: dict[str, Any] | None = None
    dataset_path: Path | None = None
    if arguments.dataset:
        dataset_path = arguments.dataset.resolve()
        dataset_metadata = read_labelled_dataset(dataset_path)
        if arguments.dataset_name:
            dataset_metadata["name"] = arguments.dataset_name
        if arguments.dataset_version:
            dataset_metadata["version"] = arguments.dataset_version

    result: dict[str, Any] = {
        "candidate_key": candidate["key"],
        "display_name": candidate["display_name"],
        "model_id": candidate["model_id"],
        "configured_revision": candidate["revision"],
        "license": candidate.get("license"),
        "published_training_data": candidate.get("published_training_data", []),
        "run_started_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "running",
        "device": "cpu",
        "torch_threads": threads,
        "torch_interop_threads": torch.get_num_interop_threads(),
        "max_length": inference_config["max_length"],
        "mode": arguments.mode,
        "dataset": dataset_metadata,
        "model_cache_status": "unknown",
        "download_seconds": None,
        "smoke_test": {"status": "pending", "sample_count": len(smoke_cases)},
        "performance": {"status": "not_run"},
        "labelled_evaluation": {
            "status": "pending_dataset" if dataset_path is None else "pending",
            "metrics": None,
        },
    }

    memory_monitor = PeakRSSMonitor()
    memory_monitor.start()
    tokenizer = None
    model = None
    try:
        snapshot_path, cache_status, download_seconds = resolve_model_snapshot(candidate)
        result["model_cache_status"] = cache_status
        result["download_seconds"] = download_seconds
        load_started = time.perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(
            str(snapshot_path),
            local_files_only=True,
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            str(snapshot_path),
            local_files_only=True,
            use_safetensors=True,
        )
        model.to(device="cpu", dtype=torch.float32)
        model.eval()
        load_seconds = time.perf_counter() - load_started
        label_map = make_label_map(model, candidate["labels"])
        result["resolved_revision"] = (
            getattr(model.config, "_commit_hash", None) or candidate["revision"]
        )
        result["model_labels"] = {
            str(index): label for index, label in sorted(label_map.items())
        }

        warmup_started = time.perf_counter()
        for _ in range(inference_config["warmup_repeats"]):
            predict_pair(
                smoke_cases[0]["premise"],
                smoke_cases[0]["hypothesis"],
                tokenizer,
                model,
                label_map,
                inference_config["max_length"],
            )
        warmup_seconds = time.perf_counter() - warmup_started

        smoke_predictions = []
        for case in smoke_cases:
            prediction = predict_pair(
                case["premise"],
                case["hypothesis"],
                tokenizer,
                model,
                label_map,
                inference_config["max_length"],
            )
            smoke_predictions.append({"case_id": case["case_id"], **prediction})
        result["smoke_test"] = {
            "status": "completed",
            "sample_count": len(smoke_predictions),
            "predictions": smoke_predictions,
            "scored_as_quality": False,
        }

        if arguments.mode == "full":
            representative = smoke_cases[0]
            latencies_ms = []
            for _ in range(inference_config["benchmark_repeats"]):
                started = time.perf_counter()
                predict_pair(
                    representative["premise"],
                    representative["hypothesis"],
                    tokenizer,
                    model,
                    label_map,
                    inference_config["max_length"],
                )
                latencies_ms.append((time.perf_counter() - started) * 1000)
            result["performance"] = {
                "status": "completed",
                "batch_size": 1,
                "repeats": len(latencies_ms),
                "load_seconds": load_seconds,
                "warmup_repeats": inference_config["warmup_repeats"],
                "warmup_seconds": warmup_seconds,
                "latency_mean_ms": statistics.mean(latencies_ms),
                "latency_p50_ms": percentile(latencies_ms, 0.50),
                "latency_p95_ms": percentile(latencies_ms, 0.95),
                "throughput_pairs_per_second": (
                    len(latencies_ms) / (sum(latencies_ms) / 1000)
                    if sum(latencies_ms)
                    else None
                ),
                "latency_samples_ms": latencies_ms,
            }

            if dataset_path is not None and dataset_metadata is not None:
                metrics_accumulator = ClassificationMetricsAccumulator()
                evaluation_started = time.perf_counter()
                for row in iter_labelled_dataset(dataset_path):
                    predicted = predict_pair(
                        row["premise"],
                        row["hypothesis"],
                        tokenizer,
                        model,
                        label_map,
                        inference_config["max_length"],
                    )["predicted_label"]
                    metrics_accumulator.add(row["label"], predicted)
                if sha256_file(dataset_path) != dataset_metadata["sha256"]:
                    raise ValueError(
                        "Labelled dataset changed during evaluation; results discarded."
                    )
                result["labelled_evaluation"] = {
                    "status": "completed",
                    "metrics": metrics_accumulator.result(),
                    "dataset": dataset_metadata,
                    "evaluation_seconds": time.perf_counter() - evaluation_started,
                }
            else:
                result["labelled_evaluation"] = {
                    "status": "pending_dataset",
                    "reason": "No labelled NLI CSV was supplied.",
                    "metrics": None,
                }
        else:
            result["performance"] = {
                "status": "not_run_smoke_only",
                "load_seconds": load_seconds,
                "warmup_seconds": warmup_seconds,
            }
            result["labelled_evaluation"] = {
                "status": "not_run_smoke_only",
                "metrics": None,
            }

        result["status"] = "completed"
        result["memory"] = memory_monitor.stop()
        return result
    finally:
        if tokenizer is not None:
            del tokenizer
        if model is not None:
            del model
        gc.collect()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", required=True, choices=("minilm", "deberta"))
    parser.add_argument("--mode", choices=("full", "smoke-only"), default="full")
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--dataset-name")
    parser.add_argument("--dataset-version")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    if arguments.threads is not None and arguments.threads <= 0:
        parser.error("--threads must be positive.")

    try:
        result = run(arguments)
    except Exception as exc:
        result = {
            "candidate_key": arguments.candidate,
            "mode": arguments.mode,
            "status": "failed",
            "error": {
                "type": type(exc).__name__,
                "message": str(exc),
            },
        }
        write_json(arguments.output, result)
        print(
            f"NLI candidate {arguments.candidate} failed: "
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 1

    write_json(arguments.output, result)
    print(
        f"{result['model_id']} {arguments.mode}: "
        f"{result['status']} (CPU, {result['torch_threads']} threads)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
