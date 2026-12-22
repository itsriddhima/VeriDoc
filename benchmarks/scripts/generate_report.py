"""Aggregate isolated benchmark records into JSON, CSV, and Markdown reports."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from benchmark_utils import load_json, write_csv, write_json


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
REPORTS_DIR = ROOT / "reports"
NLI_COLUMNS = (
    "candidate_key",
    "model_id",
    "configured_revision",
    "resolved_revision",
    "mode",
    "status",
    "model_cache_status",
    "download_seconds",
    "smoke_status",
    "smoke_predictions_json",
    "load_seconds",
    "warmup_seconds",
    "latency_mean_ms",
    "latency_p50_ms",
    "latency_p95_ms",
    "throughput_pairs_per_second",
    "peak_rss_mb",
    "dataset_status",
    "dataset_name",
    "dataset_version",
    "dataset_sha256",
    "sample_count",
    "accuracy",
    "macro_f1",
    "per_class_metrics_json",
    "error",
)
PROVIDER_COLUMNS = (
    "provider",
    "model_id",
    "provider_status",
    "case_id",
    "case_status",
    "latency_ms",
    "http_status",
    "response_valid",
    "evidence_quote_match",
    "correction_phrases_present",
    "preservation_phrases_present",
    "required_phrases_present",
    "prohibited_phrases_absent",
    "unsupported_new_claims",
    "output_consistency",
    "error",
    "response",
)


def _read_optional(path: Path, default: Any) -> Any:
    return load_json(path) if path.is_file() else default


def _nli_rows(nli_runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for result in nli_runs:
        performance = result.get("performance", {})
        smoke = result.get("smoke_test", {})
        quality = result.get("labelled_evaluation", {})
        dataset = quality.get("dataset") or result.get("dataset") or {}
        metrics = quality.get("metrics") or {}
        memory = result.get("memory") or {}
        rows.append(
            {
                "candidate_key": result.get("candidate_key"),
                "model_id": result.get("model_id"),
                "configured_revision": result.get("configured_revision"),
                "resolved_revision": result.get("resolved_revision"),
                "mode": result.get("mode"),
                "status": result.get("status"),
                "model_cache_status": result.get("model_cache_status"),
                "download_seconds": result.get("download_seconds"),
                "smoke_status": smoke.get("status"),
                "smoke_predictions_json": smoke.get("predictions"),
                "load_seconds": performance.get("load_seconds"),
                "warmup_seconds": performance.get("warmup_seconds"),
                "latency_mean_ms": performance.get("latency_mean_ms"),
                "latency_p50_ms": performance.get("latency_p50_ms"),
                "latency_p95_ms": performance.get("latency_p95_ms"),
                "throughput_pairs_per_second": performance.get(
                    "throughput_pairs_per_second"
                ),
                "peak_rss_mb": memory.get("peak_rss_mb"),
                "dataset_status": quality.get("status"),
                "dataset_name": dataset.get("name"),
                "dataset_version": dataset.get("version"),
                "dataset_sha256": dataset.get("sha256"),
                "sample_count": metrics.get("sample_count"),
                "accuracy": metrics.get("accuracy"),
                "macro_f1": metrics.get("macro_f1"),
                "per_class_metrics_json": metrics.get("per_class"),
                "error": result.get("error"),
            }
        )
    return rows


def _provider_rows(provider_results: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for provider in provider_results.get("providers", []):
        cases = provider.get("cases", [])
        if not cases:
            rows.append(
                {
                    "provider": provider.get("provider"),
                    "model_id": provider.get("model_id"),
                    "provider_status": provider.get("status"),
                    "error": provider.get("error"),
                }
            )
            continue
        for case in cases:
            evaluation = case.get("evaluation") or {}
            rows.append(
                {
                    "provider": provider.get("provider"),
                    "model_id": provider.get("model_id"),
                    "provider_status": provider.get("status"),
                    "case_id": case.get("case_id"),
                    "case_status": case.get("status"),
                    "latency_ms": case.get("latency_ms"),
                    "http_status": case.get("http_status"),
                    "response_valid": case.get(
                        "response_valid", evaluation.get("response_valid")
                    ),
                    "evidence_quote_match": evaluation.get("evidence_quote_match"),
                    "correction_phrases_present": evaluation.get(
                        "correction_phrases_present"
                    ),
                    "preservation_phrases_present": evaluation.get(
                        "preservation_phrases_present"
                    ),
                    "required_phrases_present": evaluation.get(
                        "required_phrases_present"
                    ),
                    "prohibited_phrases_absent": evaluation.get(
                        "prohibited_phrases_absent"
                    ),
                    "unsupported_new_claims": evaluation.get(
                        "unsupported_new_claims"
                    ),
                    "output_consistency": evaluation.get("output_consistency"),
                    "error": case.get("error"),
                    "response": case.get("response"),
                }
            )
    return rows


def _format_seconds(value: Any) -> str:
    return f"{value:.3f}" if isinstance(value, (int, float)) else "—"


def _format_number(value: Any, decimals: int = 3) -> str:
    return f"{value:.{decimals}f}" if isinstance(value, (int, float)) else "—"


def _build_markdown(
    environment: dict[str, Any],
    nli_runs: list[dict[str, Any]],
    provider_results: dict[str, Any],
) -> str:
    memory_gib = environment.get("available_memory_bytes")
    total_memory_gib = environment.get("total_memory_bytes")
    available_text = (
        f"{memory_gib / (1024**3):.2f} GiB"
        if isinstance(memory_gib, (int, float))
        else "unavailable"
    )
    total_text = (
        f"{total_memory_gib / (1024**3):.2f} GiB"
        if isinstance(total_memory_gib, (int, float))
        else "unavailable"
    )

    lines = [
        "# VeriDoc benchmark report",
        "",
        f"Generated (UTC): {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Environment diagnostics",
        "",
        f"- Status: **{'valid' if environment.get('valid') else 'failed or not run'}**",
        f"- Python: `{environment.get('python_version', 'not recorded')}`",
        f"- Processor: `{environment.get('processor', 'not recorded')}`",
        f"- CPU cores/threads: {environment.get('physical_cpu_cores', '—')}/"
        f"{environment.get('logical_cpu_threads', '—')}",
        f"- Available/total RAM at diagnostic time: {available_text}/{total_text}",
        f"- PyTorch threads: {environment.get('torch_threads', '—')}",
        f"- PyTorch inter-op threads: {environment.get('torch_interop_threads', '—')}",
        f"- CUDA available: {environment.get('cuda_available', '—')}",
        f"- `pip check`: return code "
        f"{environment.get('pip_check', {}).get('return_code', 'not run')}",
        "",
        "## NLI smoke and performance runs",
        "",
        "| Model | Status | Smoke | Load (s) | Warm-up (s) | p50 (ms) | "
        "p95 (ms) | pairs/s | Peak RSS (MB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    if not nli_runs:
        lines.append("| — | not run | — | — | — | — | — | — | — |")
    for result in nli_runs:
        performance = result.get("performance", {})
        memory = result.get("memory", {})
        lines.append(
            f"| `{result.get('model_id', result.get('candidate_key', 'unknown'))}` "
            f"| {result.get('status', 'unknown')} "
            f"| {result.get('smoke_test', {}).get('status', '—')} "
            f"| {_format_seconds(performance.get('load_seconds'))} "
            f"| {_format_seconds(performance.get('warmup_seconds'))} "
            f"| {_format_number(performance.get('latency_p50_ms'), 2)} "
            f"| {_format_number(performance.get('latency_p95_ms'), 2)} "
            f"| {_format_number(performance.get('throughput_pairs_per_second'), 2)} "
            f"| {_format_number(memory.get('peak_rss_mb'), 1)} |"
        )

    lines.extend(["", "### Smoke predictions", ""])
    if not nli_runs:
        lines.append("No smoke runs recorded.")
    for result in nli_runs:
        lines.append(f"**{result.get('model_id', result.get('candidate_key'))}**")
        predictions = result.get("smoke_test", {}).get("predictions", [])
        if not predictions:
            lines.append(f"- Status: {result.get('smoke_test', {}).get('status', 'not run')}")
        else:
            for prediction in predictions:
                lines.append(
                    f"- `{prediction['case_id']}` → "
                    f"**{prediction['predicted_label']}** "
                    f"(probabilities: `{json.dumps(prediction['probabilities'], sort_keys=True)}`)"
                )
        lines.append("")

    lines.extend(
        [
            "## Labelled NLI quality evaluation",
            "",
            "Smoke predictions are not a labelled evaluation and are not used to "
            "calculate accuracy or F1.",
            "",
        ]
    )
    quality_runs = [
        result
        for result in nli_runs
        if result.get("mode") == "full" or result.get("labelled_evaluation", {}).get("status")
        == "completed"
    ]
    if not quality_runs:
        lines.append("No full NLI evaluation has been run.")
    for result in quality_runs:
        quality = result.get("labelled_evaluation", {})
        dataset = quality.get("dataset") or result.get("dataset") or {}
        metrics = quality.get("metrics")
        lines.append(
            f"- **{result.get('model_id', result.get('candidate_key'))}:** "
            f"{quality.get('status', 'not run')}."
        )
        if metrics:
            lines.append(
                f"  Dataset `{dataset.get('name', 'unknown')}` version "
                f"`{dataset.get('version', 'unspecified')}`, SHA-256 "
                f"`{dataset.get('sha256', 'not recorded')}`, "
                f"{metrics['sample_count']} examples. Accuracy "
                f"{metrics['accuracy']:.4f}; macro-F1 {metrics['macro_f1']:.4f}."
            )
            for label, scores in metrics["per_class"].items():
                lines.append(
                    f"  - {label}: precision {scores['precision']:.4f}, "
                    f"recall {scores['recall']:.4f}, F1 {scores['f1']:.4f}, "
                    f"support {scores['support']}."
                )
        else:
            lines.append(
                f"  Quality comparison pending: "
                f"{quality.get('reason', 'no labelled dataset supplied')}."
            )

    lines.extend(
        [
            "",
            "## Generation-provider checks",
            "",
            "Only synthetic cases are configured. Phrase and exact-quote checks are "
            "heuristics, not semantic judging. Novel unsupported claims and "
            "cross-run consistency require manual review.",
            "",
            "| Provider | Model | Status | Cases completed | Failed/skipped cases |",
            "|---|---|---:|---:|---:|",
        ]
    )
    providers = provider_results.get("providers", [])
    if not providers:
        lines.append("| — | — | not run | — | — |")
    for provider in providers:
        cases = provider.get("cases", [])
        completed = sum(case.get("status") == "completed" for case in cases)
        incomplete = sum(case.get("status") != "completed" for case in cases)
        lines.append(
            f"| {provider.get('provider', '—')} | "
            f"`{provider.get('model_id', '—')}` | {provider.get('status', '—')} "
            f"| {completed} | {incomplete} |"
        )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Model comparisons are not quality conclusions unless a labelled "
            "dataset is recorded for both candidates.",
            "- CPU timing is measured in this environment and is not portable to "
            "other hardware.",
            "- Provider calls are not attempted when credentials or explicit "
            "free-tier confirmation are absent.",
            "- No production model or interface is selected by this report.",
            "",
        ]
    )
    return "\n".join(lines)


def generate(results_dir: Path, reports_dir: Path) -> dict[str, Any]:
    environment = _read_optional(results_dir / "environment.json", {})
    nli_dir = results_dir / "nli"
    nli_runs = (
        [load_json(path) for path in sorted(nli_dir.glob("*.json"))]
        if nli_dir.is_dir()
        else []
    )
    provider_results = _read_optional(
        results_dir / "provider_results.json",
        {"status": "not_run", "providers": []},
    )
    combined = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": environment,
        "nli_runs": nli_runs,
        "provider_benchmark": provider_results,
    }

    write_json(results_dir / "results.json", combined)
    write_csv(results_dir / "nli_results.csv", _nli_rows(nli_runs), NLI_COLUMNS)
    write_csv(
        results_dir / "provider_results.csv",
        _provider_rows(provider_results),
        PROVIDER_COLUMNS,
    )
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "benchmark_report.md").write_text(
        _build_markdown(environment, nli_runs, provider_results),
        encoding="utf-8",
    )
    return combined


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    arguments = parser.parse_args()
    generate(arguments.results_dir, arguments.reports_dir)
    print(f"Wrote benchmark artifacts under {arguments.results_dir}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
