"""M1.3 dataset governance: category taxonomy, human-review gates, and manifest validation.

Extends ``nli_eval_metrics.py`` without duplicating its core 9-field parsing,
deduplication, or cross-split leakage checks. Enforces:
1. Track-specific category taxonomies and category-to-label compatibility rules.
2. Usable-text hygiene (rejecting NUL/control characters and zero-alphanumeric strings)
   while preserving original whitespace verbatim for tokenization.
3. Human-annotation worksheet validation and deterministic compilation of
   ``approved`` human-reviewed examples into 9-field M1.3 evaluation JSONL files.
4. Provenance manifest validation, path-traversal containment, training-set
   contamination blocks, and reproducible SHA-256 verification.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from nli_eval_metrics import (  # noqa: E402
    DATASET_SPLITS,
    DATASET_TRACKS,
    NLI_LABELS,
    PILOT_SAMPLE_WARNING_THRESHOLD,
    DatasetValidationError,
    LabelledNLIExample,
    load_and_validate_dataset,
    load_json_file,
    parse_example_record,
    validate_example_collection,
    validate_split_isolation,
)


VERIDOC_DOMAIN_CATEGORY_LABELS: Mapping[str, frozenset[str]] = {
    "direct_support": frozenset({"entailment"}),
    "paraphrase_support": frozenset({"entailment"}),
    "numeric_date_mismatch": frozenset({"contradiction"}),
    "entity_negation_mismatch": frozenset({"contradiction"}),
    "high_overlap_neutral": frozenset({"neutral"}),
    "extrinsic_hallucination": frozenset({"neutral"}),
    "quantifier_hedge_shift": frozenset({"neutral", "contradiction"}),
}
VERIDOC_DOMAIN_CATEGORIES: frozenset[str] = frozenset(
    VERIDOC_DOMAIN_CATEGORY_LABELS.keys()
)

GENERAL_BENCHMARK_CATEGORIES: frozenset[str] = frozenset(
    {
        "mnli_facetoface",
        "mnli_fiction",
        "mnli_government",
        "mnli_letters",
        "mnli_nineeleven",
        "mnli_oup",
        "mnli_slate",
        "mnli_telephone",
        "mnli_travel",
        "mnli_verbatim",
        "anli_r1",
        "anli_r2",
        "anli_r3",
    }
)

SUPPLEMENTARY_DIAGNOSTIC_CATEGORIES: frozenset[str] = (
    VERIDOC_DOMAIN_CATEGORIES | frozenset({"ragtruth_single_passage_qa"})
)

ANNOTATION_REVIEW_STATUSES: frozenset[str] = frozenset(
    {"pending_human_review", "approved", "needs_revision", "rejected"}
)

MANIFEST_ARTIFACT_ROLES: frozenset[str] = frozenset(
    {"compiled_evaluation_split", "annotation_worksheet", "raw_reference_only"}
)

MANIFEST_HUMAN_REVIEW_STATUSES: frozenset[str] = frozenset(
    {
        "peer_reviewed_public_benchmark",
        "human_verified",
        "pending_human_review",
        "raw_unconverted",
    }
)

_ANNOTATION_REQUIRED_KEYS: frozenset[str] = frozenset(
    {
        "example_id",
        "track",
        "split",
        "source_id",
        "category",
        "premise",
        "hypothesis",
        "gold_label",
        "review_status",
        "candidate_origin",
        "source_license",
        "source_locator",
        "reviewer_id",
        "reviewed_at_utc",
        "review_notes",
    }
)

_FORBIDDEN_AUTOMATED_REVIEWER_TOKENS: frozenset[str] = frozenset(
    {
        "ai",
        "auto",
        "automated",
        "bot",
        "claude",
        "deberta",
        "gemini",
        "gpt",
        "heuristic",
        "llm",
        "minilm",
        "model",
        "pipeline",
        "script",
        "synthetic",
        "system",
        "unreviewed",
    }
)

_HEX_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")
_VERSION_TAG_RE = re.compile(r"^[A-Za-z0-9._-]+$")


class AnnotationIncompleteError(DatasetValidationError):
    """Raised when an annotation worksheet still contains unreviewed or incomplete records."""


class ManifestValidationError(DatasetValidationError):
    """Raised when a dataset provenance manifest fails schema, path, or checksum verification."""


@dataclass(frozen=True)
class VeriDocAnnotationRecord:
    """One human-annotation worksheet entry before compilation into M1.3 evaluation JSONL."""

    example_id: str
    track: str
    split: str
    source_id: str
    category: str
    premise: str
    hypothesis: str
    gold_label: str | None
    review_status: str
    candidate_origin: str
    source_license: str
    source_locator: str
    reviewer_id: str | None
    reviewed_at_utc: str | None
    review_notes: str


def compute_sha256(path: Path) -> tuple[str, int]:
    """Compute streaming lowercase SHA-256 hex digest and exact byte size of a file."""
    digest = hashlib.sha256()
    total_bytes = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
            total_bytes += len(chunk)
    return digest.hexdigest(), total_bytes


def verify_path_within_root(target_path: Path, root_dir: Path, *, context: str) -> Path:
    """Resolve ``target_path`` relative to ``root_dir`` and block path traversal or escapes."""
    if target_path.is_absolute():
        raise ManifestValidationError(
            f"{context}: path {str(target_path)!r} must be relative to {root_dir}, not absolute."
        )
    if ".." in target_path.parts:
        raise ManifestValidationError(
            f"{context}: path {str(target_path)!r} contains forbidden '..' traversal segment."
        )
    resolved_root = root_dir.resolve()
    resolved_target = (resolved_root / target_path).resolve()
    if not resolved_target.is_relative_to(resolved_root):
        raise ManifestValidationError(
            f"{context}: resolved path {resolved_target} escapes root directory {resolved_root}."
        )
    return resolved_target


def validate_usable_text(
    text: Any,
    *,
    field_name: str,
    location: str,
    reject_c1_controls: bool = True,
) -> str:
    """Validate text usability without stripping or normalizing original content."""
    if not isinstance(text, str) or not text.strip():
        raise DatasetValidationError(
            f"{location}: '{field_name}' must be a non-empty, non-whitespace string."
        )
    for idx, ch in enumerate(text):
        code = ord(ch)
        is_c0_or_del = code == 0 or (code < 32 and ch not in ("\t", "\n", "\r")) or code == 127
        is_c1 = reject_c1_controls and (128 <= code <= 159)
        if is_c0_or_del or is_c1:
            raise DatasetValidationError(
                f"{location}: '{field_name}' contains forbidden control character "
                f"U+{code:04X} at character index {idx}."
            )
    if not any(ch.isalnum() for ch in text):
        raise DatasetValidationError(
            f"{location}: '{field_name}' contains no alphanumeric content."
        )
    return text


def validate_track_category_and_label(
    *,
    track: str,
    category: str,
    label: str | None,
    location: str,
) -> None:
    """Enforce track-specific category allowlists and category-to-label consistency."""
    if track == "veridoc_domain":
        if category not in VERIDOC_DOMAIN_CATEGORIES:
            raise DatasetValidationError(
                f"{location}: invalid veridoc_domain category {category!r}; "
                f"expected one of {sorted(VERIDOC_DOMAIN_CATEGORIES)}."
            )
        if label is not None:
            permitted = VERIDOC_DOMAIN_CATEGORY_LABELS[category]
            if label not in permitted:
                raise DatasetValidationError(
                    f"{location}: label {label!r} is incompatible with veridoc_domain "
                    f"category {category!r}; permitted labels: {sorted(permitted)}."
                )
    elif track == "general_benchmark":
        if category not in GENERAL_BENCHMARK_CATEGORIES:
            raise DatasetValidationError(
                f"{location}: invalid general_benchmark category {category!r}; "
                f"expected one of {sorted(GENERAL_BENCHMARK_CATEGORIES)}."
            )
    elif track == "supplementary_diagnostic":
        if category not in SUPPLEMENTARY_DIAGNOSTIC_CATEGORIES:
            raise DatasetValidationError(
                f"{location}: invalid supplementary_diagnostic category {category!r}; "
                f"expected one of {sorted(SUPPLEMENTARY_DIAGNOSTIC_CATEGORIES)}."
            )
        if label is not None and category in VERIDOC_DOMAIN_CATEGORY_LABELS:
            permitted = VERIDOC_DOMAIN_CATEGORY_LABELS[category]
            if label not in permitted:
                raise DatasetValidationError(
                    f"{location}: label {label!r} is incompatible with category "
                    f"{category!r}; permitted labels: {sorted(permitted)}."
                )
    else:
        raise DatasetValidationError(
            f"{location}: unknown track {track!r}; expected one of {sorted(DATASET_TRACKS)}."
        )


def _require_clean_str(value: Any, field_name: str, location: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise DatasetValidationError(
            f"{location}: '{field_name}' must be a non-empty string without surrounding whitespace."
        )
    if any(ord(ch) < 32 or (127 <= ord(ch) <= 159) for ch in value):
        raise DatasetValidationError(
            f"{location}: '{field_name}' must not contain control characters."
        )
    return value


def _validate_iso8601_utc(value: Any, field_name: str, location: str) -> str:
    raw = _require_clean_str(value, field_name, location)
    normalized = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise DatasetValidationError(
            f"{location}: '{field_name}' ({raw!r}) is not a valid ISO-8601 timestamp."
        ) from exc
    if parsed.tzinfo is None:
        raise DatasetValidationError(
            f"{location}: '{field_name}' ({raw!r}) must include an explicit UTC timezone offset."
        )
    return raw


def _validate_human_reviewer_id(value: Any, location: str) -> str:
    reviewer = _require_clean_str(value, "reviewer_id", location)
    if ":" in reviewer:
        raise DatasetValidationError(
            f"{location}: 'reviewer_id' ({reviewer!r}) must not contain ':' delimiter."
        )
    tokens = {tok for tok in _TOKEN_SPLIT_RE.split(reviewer.casefold()) if tok}
    if not tokens:
        raise DatasetValidationError(
            f"{location}: 'reviewer_id' ({reviewer!r}) must contain alphanumeric characters."
        )
    forbidden_hits = sorted(tokens & _FORBIDDEN_AUTOMATED_REVIEWER_TOKENS)
    if forbidden_hits:
        raise DatasetValidationError(
            f"{location}: 'reviewer_id' ({reviewer!r}) contains automated/non-human "
            f"identifier token(s) {forbidden_hits}; gold labels require human review."
        )
    return reviewer


def parse_annotation_record(
    record: Mapping[str, Any],
    *,
    location: str,
) -> VeriDocAnnotationRecord:
    """Validate one raw JSON object from an annotation worksheet."""
    if not isinstance(record, Mapping):
        raise DatasetValidationError(f"{location}: annotation record must be a JSON object.")

    actual_keys = set(record.keys())
    if actual_keys != _ANNOTATION_REQUIRED_KEYS:
        missing = sorted(_ANNOTATION_REQUIRED_KEYS - actual_keys)
        extra = sorted(actual_keys - _ANNOTATION_REQUIRED_KEYS)
        raise DatasetValidationError(
            f"{location}: annotation schema mismatch (missing={missing}, unexpected={extra})."
        )

    example_id = _require_clean_str(record["example_id"], "example_id", location)
    track = _require_clean_str(record["track"], "track", location)
    if track not in {"veridoc_domain", "supplementary_diagnostic"}:
        raise DatasetValidationError(
            f"{location}: annotation worksheet track must be 'veridoc_domain' or "
            f"'supplementary_diagnostic', got {track!r}."
        )
    split = _require_clean_str(record["split"], "split", location)
    if split not in DATASET_SPLITS:
        raise DatasetValidationError(
            f"{location}: invalid split {split!r}; expected one of {sorted(DATASET_SPLITS)}."
        )

    source_id = _require_clean_str(record["source_id"], "source_id", location)
    category = _require_clean_str(record["category"], "category", location)
    premise = validate_usable_text(record["premise"], field_name="premise", location=location)
    hypothesis = validate_usable_text(
        record["hypothesis"], field_name="hypothesis", location=location
    )

    review_status = _require_clean_str(record["review_status"], "review_status", location)
    if review_status not in ANNOTATION_REVIEW_STATUSES:
        raise DatasetValidationError(
            f"{location}: invalid review_status {review_status!r}; "
            f"expected one of {sorted(ANNOTATION_REVIEW_STATUSES)}."
        )

    raw_gold = record["gold_label"]
    gold_label: str | None
    if raw_gold is None:
        if review_status == "approved":
            raise DatasetValidationError(
                f"{location}: 'gold_label' cannot be null when review_status is 'approved'."
            )
        gold_label = None
    else:
        gold_label = _require_clean_str(raw_gold, "gold_label", location)
        if gold_label not in NLI_LABELS:
            raise DatasetValidationError(
                f"{location}: invalid gold_label {gold_label!r}; expected one of {list(NLI_LABELS)}."
            )

    validate_track_category_and_label(
        track=track,
        category=category,
        label=gold_label,
        location=location,
    )

    candidate_origin = _require_clean_str(
        record["candidate_origin"], "candidate_origin", location
    )
    source_license = _require_clean_str(record["source_license"], "source_license", location)
    source_locator = _require_clean_str(record["source_locator"], "source_locator", location)

    raw_reviewer = record["reviewer_id"]
    raw_reviewed_at = record["reviewed_at_utc"]
    if review_status == "approved":
        reviewer_id = _validate_human_reviewer_id(raw_reviewer, location)
        reviewed_at_utc = _validate_iso8601_utc(raw_reviewed_at, "reviewed_at_utc", location)
    else:
        reviewer_id = (
            _validate_human_reviewer_id(raw_reviewer, location)
            if raw_reviewer is not None
            else None
        )
        reviewed_at_utc = (
            _validate_iso8601_utc(raw_reviewed_at, "reviewed_at_utc", location)
            if raw_reviewed_at is not None
            else None
        )

    review_notes = record["review_notes"]
    if not isinstance(review_notes, str):
        raise DatasetValidationError(f"{location}: 'review_notes' must be a string.")

    return VeriDocAnnotationRecord(
        example_id=example_id,
        track=track,
        split=split,
        source_id=source_id,
        category=category,
        premise=premise,
        hypothesis=hypothesis,
        gold_label=gold_label,
        review_status=review_status,
        candidate_origin=candidate_origin,
        source_license=source_license,
        source_locator=source_locator,
        reviewer_id=reviewer_id,
        reviewed_at_utc=reviewed_at_utc,
        review_notes=review_notes,
    )


def _annotation_to_labelled_example(
    record: VeriDocAnnotationRecord,
    *,
    dataset_version: str,
) -> LabelledNLIExample:
    assert record.review_status == "approved"
    assert record.gold_label is not None
    assert record.reviewer_id is not None
    provenance = f"human_verified:{record.reviewer_id}:{dataset_version}"
    return parse_example_record(
        {
            "example_id": record.example_id,
            "track": record.track,
            "split": record.split,
            "source_id": record.source_id,
            "category": record.category,
            "premise": record.premise,
            "hypothesis": record.hypothesis,
            "label": record.gold_label,
            "provenance": provenance,
        },
        location=f"approved:{record.example_id}",
    )


def validate_annotation_file(
    path: Path,
    *,
    dataset_version: str = "v1",
    require_complete: bool = False,
) -> tuple[tuple[VeriDocAnnotationRecord, ...], dict[str, Any]]:
    """Validate a raw human-annotation JSONL worksheet and inspect review readiness."""
    if not path.is_file():
        raise DatasetValidationError(f"Annotation worksheet does not exist: {path}")
    if path.suffix.lower() != ".jsonl":
        raise DatasetValidationError(
            f"Annotation worksheet must be a '.jsonl' file, got {path.name!r}."
        )
    if not _VERSION_TAG_RE.match(dataset_version):
        raise DatasetValidationError(
            f"Invalid dataset_version {dataset_version!r}; use alphanumeric/._- characters only."
        )

    records: list[VeriDocAnnotationRecord] = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            if not raw_line.strip():
                continue
            try:
                payload = json.loads(raw_line)
            except ValueError as exc:
                raise DatasetValidationError(
                    f"{path.name}:{line_no}: invalid JSON: {exc}"
                ) from exc
            records.append(parse_annotation_record(payload, location=f"{path.name}:{line_no}"))

    if not records:
        raise DatasetValidationError(f"{path.name}: annotation worksheet cannot be empty.")

    tracks = {rec.track for rec in records}
    if len(tracks) != 1:
        raise DatasetValidationError(
            f"{path.name}: annotation worksheet mixes multiple tracks {sorted(tracks)}."
        )
    track = next(iter(tracks))

    seen_ids: set[str] = set()
    active_source_split: dict[str, tuple[str, str]] = {}
    status_counts: Counter[str] = Counter()
    approved_by_split: dict[str, list[LabelledNLIExample]] = {
        "calibration": [],
        "held_out_test": [],
    }
    status_by_split: dict[str, Counter[str]] = {
        "calibration": Counter(),
        "held_out_test": Counter(),
    }

    for rec in records:
        if rec.example_id in seen_ids:
            raise DatasetValidationError(
                f"{path.name}: duplicate example_id {rec.example_id!r}."
            )
        seen_ids.add(rec.example_id)

        status_counts[rec.review_status] += 1
        status_by_split[rec.split][rec.review_status] += 1

        if rec.review_status != "rejected":
            prior = active_source_split.get(rec.source_id)
            if prior is not None and prior[0] != rec.split:
                raise DatasetValidationError(
                    f"{path.name}: source_id {rec.source_id!r} crosses splits between "
                    f"{prior[1]!r} ({prior[0]}) and {rec.example_id!r} ({rec.split})."
                )
            active_source_split.setdefault(rec.source_id, (rec.split, rec.example_id))

        if rec.review_status == "approved":
            approved_by_split[rec.split].append(
                _annotation_to_labelled_example(rec, dataset_version=dataset_version)
            )

    # Validate each split that already has approved items, and enforce cross-split isolation when both do.
    approved_split_summaries: dict[str, Any] = {}
    for split_name in ("calibration", "held_out_test"):
        split_items = approved_by_split[split_name]
        if split_items:
            approved_split_summaries[split_name] = validate_example_collection(
                split_items,
                expected_track=track,
                expected_split=split_name,
            )

    if approved_by_split["calibration"] and approved_by_split["held_out_test"]:
        validate_split_isolation(
            approved_by_split["calibration"],
            approved_by_split["held_out_test"],
        )

    unresolved_count = (
        status_counts["pending_human_review"] + status_counts["needs_revision"]
    )
    has_both_approved_splits = bool(
        approved_by_split["calibration"] and approved_by_split["held_out_test"]
    )
    is_complete = unresolved_count == 0 and has_both_approved_splits

    sha256, byte_size = compute_sha256(path)
    summary = {
        "file_name": path.name,
        "sha256": sha256,
        "byte_size": byte_size,
        "track": track,
        "total_records": len(records),
        "review_status_counts": {
            status: status_counts[status] for status in sorted(ANNOTATION_REVIEW_STATUSES)
        },
        "split_review_status_counts": {
            sp: {
                status: status_by_split[sp][status]
                for status in sorted(ANNOTATION_REVIEW_STATUSES)
            }
            for sp in ("calibration", "held_out_test")
        },
        "approved_split_summaries": approved_split_summaries,
        "is_evaluation_ready": is_complete,
    }

    if require_complete and not is_complete:
        raise AnnotationIncompleteError(
            f"{path.name}: annotation worksheet is NOT evaluation-ready "
            f"(pending_human_review={status_counts['pending_human_review']}, "
            f"needs_revision={status_counts['needs_revision']}, "
            f"approved_calibration={len(approved_by_split['calibration'])}, "
            f"approved_held_out_test={len(approved_by_split['held_out_test'])})."
        )

    return tuple(records), summary


def compile_approved_annotations(
    annotation_path: Path,
    *,
    calibration_output: Path,
    held_out_output: Path,
    dataset_version: str = "v1",
    require_complete: bool = True,
) -> dict[str, Any]:
    """Compile human-approved annotations into source-disjoint M1.3 evaluation JSONL files."""
    records, summary = validate_annotation_file(
        annotation_path,
        dataset_version=dataset_version,
        require_complete=require_complete,
    )

    by_split: dict[str, list[LabelledNLIExample]] = {
        "calibration": [],
        "held_out_test": [],
    }
    for rec in sorted(records, key=lambda item: item.example_id):
        if rec.review_status == "approved":
            by_split[rec.split].append(
                _annotation_to_labelled_example(rec, dataset_version=dataset_version)
            )

    if not by_split["calibration"] or not by_split["held_out_test"]:
        raise AnnotationIncompleteError(
            f"{annotation_path.name}: cannot compile evaluation splits unless both "
            "'calibration' and 'held_out_test' contain >= 1 human-approved example "
            f"(got calibration={len(by_split['calibration'])}, "
            f"held_out_test={len(by_split['held_out_test'])})."
        )

    validate_split_isolation(by_split["calibration"], by_split["held_out_test"])

    outputs: dict[str, Any] = {}
    for split_name, out_path in (
        ("calibration", calibration_output),
        ("held_out_test", held_out_output),
    ):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
        with tmp_path.open("w", encoding="utf-8", newline="\n") as handle:
            for ex in by_split[split_name]:
                row = {
                    "example_id": ex.example_id,
                    "track": ex.track,
                    "split": ex.split,
                    "source_id": ex.source_id,
                    "category": ex.category,
                    "premise": ex.premise,
                    "hypothesis": ex.hypothesis,
                    "label": ex.label,
                    "provenance": ex.provenance,
                }
                handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        tmp_path.replace(out_path)
        _, validated_meta = validate_compiled_dataset_file(
            out_path,
            expected_track=summary["track"],
            expected_split=split_name,
        )
        outputs[split_name] = validated_meta

    return {
        "source_annotation_summary": summary,
        "dataset_version": dataset_version,
        "compiled_splits": outputs,
    }


def validate_compiled_dataset_file(
    path: Path,
    *,
    expected_track: str | None = None,
    expected_split: str | None = None,
) -> tuple[tuple[LabelledNLIExample, ...], dict[str, Any]]:
    """Run ``load_and_validate_dataset`` plus strict category/label and usable-text checks."""
    examples, metadata = load_and_validate_dataset(
        path,
        expected_track=expected_track,
        expected_split=expected_split,
    )
    reject_c1 = metadata["track"] != "general_benchmark"
    for idx, ex in enumerate(examples, start=1):
        loc = f"{path.name}:example[{idx}]({ex.example_id})"
        validate_usable_text(
            ex.premise,
            field_name="premise",
            location=loc,
            reject_c1_controls=reject_c1,
        )
        validate_usable_text(
            ex.hypothesis,
            field_name="hypothesis",
            location=loc,
            reject_c1_controls=reject_c1,
        )
        validate_track_category_and_label(
            track=ex.track,
            category=ex.category,
            label=ex.label,
            location=loc,
        )
    _, byte_size = compute_sha256(path)
    enriched = {
        **metadata,
        "byte_size": byte_size,
        "meets_veridoc_m1_3_split_minimum": (
            len(examples) >= (140 if metadata["split"] == "calibration" else 220)
            if metadata["track"] == "veridoc_domain"
            else None
        ),
        "clears_per_split_pilot_warning_threshold": (
            len(examples) >= PILOT_SAMPLE_WARNING_THRESHOLD
        ),
    }
    return examples, enriched


def validate_dataset_manifest(
    manifest_path: Path,
    *,
    datasets_root: Path | None = None,
) -> dict[str, Any]:
    """Verify every dataset artifact's provenance, license metadata, SHA-256, and leakage status."""
    if not manifest_path.is_file():
        raise ManifestValidationError(f"Dataset manifest does not exist: {manifest_path}")

    root_dir = (datasets_root or manifest_path.parent).resolve()
    payload = load_json_file(manifest_path)
    if not isinstance(payload, dict):
        raise ManifestValidationError("Dataset manifest top-level JSON must be an object.")

    schema_version = payload.get("schema_version")
    if isinstance(schema_version, bool) or schema_version != 1:
        raise ManifestValidationError(
            f"Unsupported manifest schema_version {schema_version!r}; expected 1."
        )
    _validate_iso8601_utc(payload.get("generated_at_utc"), "generated_at_utc", "manifest")

    artifacts = payload.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        raise ManifestValidationError(
            "Manifest 'artifacts' must be a non-empty list of dataset descriptors."
        )

    seen_artifact_ids: set[str] = set()
    seen_paths: set[Path] = set()
    compiled_pairs: dict[str, dict[str, tuple[LabelledNLIExample, ...]]] = {}
    compiled_pair_enforce_flag: dict[str, bool] = {}
    verified_entries: list[dict[str, Any]] = []

    for idx, entry in enumerate(artifacts):
        ctx = f"manifest.artifacts[{idx}]"
        if not isinstance(entry, dict):
            raise ManifestValidationError(f"{ctx}: entry must be a JSON object.")

        dataset_id = _require_clean_str(entry.get("dataset_id"), "dataset_id", ctx)
        if dataset_id in seen_artifact_ids:
            raise ManifestValidationError(f"{ctx}: duplicate dataset_id {dataset_id!r}.")
        seen_artifact_ids.add(dataset_id)

        source_name = _require_clean_str(entry.get("source_name"), "source_name", ctx)
        source_url = _require_clean_str(entry.get("source_url"), "source_url", ctx)
        if not (source_url.startswith("https://") or source_url.startswith("local://")):
            raise ManifestValidationError(
                f"{ctx}: 'source_url' ({source_url!r}) must use 'https://' or 'local://'."
            )
        _require_clean_str(entry.get("pinned_revision"), "pinned_revision", ctx)
        _require_clean_str(entry.get("license"), "license", ctx)
        if not isinstance(entry.get("commercial_use_permitted"), bool):
            raise ManifestValidationError(
                f"{ctx}: 'commercial_use_permitted' must be a boolean."
            )
        _require_clean_str(entry.get("permitted_usage"), "permitted_usage", ctx)
        _validate_iso8601_utc(entry.get("acquisition_date_utc"), "acquisition_date_utc", ctx)

        contamination = _require_clean_str(
            entry.get("training_contamination_status"),
            "training_contamination_status",
            ctx,
        )
        if contamination == "contaminated_forbidden":
            raise ManifestValidationError(
                f"{ctx}: contaminated training dataset ({dataset_id!r}) is forbidden."
            )
        local_rel_str = _require_clean_str(entry.get("local_path"), "local_path", ctx)
        if "multinli" in source_name.casefold() and "train" in local_rel_str.casefold():
            raise ManifestValidationError(
                f"{ctx}: MultiNLI training data ({local_rel_str!r}) is strictly forbidden."
            )

        role = _require_clean_str(entry.get("artifact_role"), "artifact_role", ctx)
        if role not in MANIFEST_ARTIFACT_ROLES:
            raise ManifestValidationError(
                f"{ctx}: invalid artifact_role {role!r}; expected {sorted(MANIFEST_ARTIFACT_ROLES)}."
            )

        review_status = _require_clean_str(
            entry.get("human_review_status"), "human_review_status", ctx
        )
        if review_status not in MANIFEST_HUMAN_REVIEW_STATUSES:
            raise ManifestValidationError(
                f"{ctx}: invalid human_review_status {review_status!r}; "
                f"expected {sorted(MANIFEST_HUMAN_REVIEW_STATUSES)}."
            )

        resolved_path = verify_path_within_root(Path(local_rel_str), root_dir, context=ctx)
        if resolved_path in seen_paths:
            raise ManifestValidationError(
                f"{ctx}: duplicate local_path {local_rel_str!r} in manifest."
            )
        seen_paths.add(resolved_path)
        if not resolved_path.is_file():
            raise ManifestValidationError(
                f"{ctx}: referenced artifact file does not exist on disk: {resolved_path}"
            )

        expected_sha = _require_clean_str(entry.get("sha256"), "sha256", ctx)
        if not _HEX_SHA256_RE.match(expected_sha):
            raise ManifestValidationError(
                f"{ctx}: 'sha256' must be a 64-character lowercase hex digest."
            )
        expected_bytes = entry.get("byte_size")
        if isinstance(expected_bytes, bool) or not isinstance(expected_bytes, int) or expected_bytes < 0:
            raise ManifestValidationError(
                f"{ctx}: 'byte_size' must be a non-negative integer."
            )

        actual_sha, actual_bytes = compute_sha256(resolved_path)
        if actual_bytes != expected_bytes:
            raise ManifestValidationError(
                f"{ctx} ({dataset_id}): byte_size mismatch on {local_rel_str!r} "
                f"(manifest={expected_bytes}, actual={actual_bytes})."
            )
        if actual_sha != expected_sha:
            raise ManifestValidationError(
                f"{ctx} ({dataset_id}): SHA-256 mismatch on {local_rel_str!r} "
                f"(manifest={expected_sha}, actual={actual_sha})."
            )

        upstream_sha = entry.get("upstream_archive_sha256")
        if upstream_sha is not None and (
            not isinstance(upstream_sha, str) or not _HEX_SHA256_RE.match(upstream_sha)
        ):
            raise ManifestValidationError(
                f"{ctx}: 'upstream_archive_sha256' must be null or a 64-character lowercase hex digest."
            )

        if role == "compiled_evaluation_split":
            if review_status not in {"peer_reviewed_public_benchmark", "human_verified"}:
                raise ManifestValidationError(
                    f"{ctx} ({dataset_id}): compiled_evaluation_split cannot have "
                    f"unreviewed human_review_status {review_status!r}."
                )
            track = _require_clean_str(entry.get("track"), "track", ctx)
            split = _require_clean_str(entry.get("split"), "split", ctx)
            examples, meta = validate_compiled_dataset_file(
                resolved_path,
                expected_track=track,
                expected_split=split,
            )
            if entry.get("sample_count") != meta["sample_count"]:
                raise ManifestValidationError(
                    f"{ctx} ({dataset_id}): sample_count mismatch "
                    f"(manifest={entry.get('sample_count')!r}, actual={meta['sample_count']})."
                )
            if entry.get("unique_source_count") != meta["unique_source_count"]:
                raise ManifestValidationError(
                    f"{ctx} ({dataset_id}): unique_source_count mismatch "
                    f"(manifest={entry.get('unique_source_count')!r}, actual={meta['unique_source_count']})."
                )
            if entry.get("label_counts") != meta["label_counts"]:
                raise ManifestValidationError(
                    f"{ctx} ({dataset_id}): label_counts mismatch "
                    f"(manifest={entry.get('label_counts')!r}, actual={meta['label_counts']})."
                )

            pair_id = entry.get("split_pair_id")
            if pair_id is not None:
                pair_key = _require_clean_str(pair_id, "split_pair_id", ctx)
                enforce = entry.get("enforce_pair_split_isolation", True)
                if not isinstance(enforce, bool):
                    raise ManifestValidationError(
                        f"{ctx}: 'enforce_pair_split_isolation' must be a boolean."
                    )
                if (
                    pair_key in compiled_pair_enforce_flag
                    and compiled_pair_enforce_flag[pair_key] != enforce
                ):
                    raise ManifestValidationError(
                        f"{ctx}: inconsistent enforce_pair_split_isolation flag on pair {pair_key!r}."
                    )
                compiled_pair_enforce_flag[pair_key] = enforce
                pair_bucket = compiled_pairs.setdefault(pair_key, {})
                if split in pair_bucket:
                    raise ManifestValidationError(
                        f"{ctx}: duplicate split {split!r} registered under split_pair_id {pair_key!r}."
                    )
                pair_bucket[split] = examples

        elif role == "annotation_worksheet":
            _, ann_summary = validate_annotation_file(resolved_path, require_complete=False)
            if entry.get("total_records") != ann_summary["total_records"]:
                raise ManifestValidationError(
                    f"{ctx} ({dataset_id}): total_records mismatch "
                    f"(manifest={entry.get('total_records')!r}, actual={ann_summary['total_records']})."
                )

        verified_entries.append(
            {
                "dataset_id": dataset_id,
                "artifact_role": role,
                "local_path": local_rel_str,
                "sha256": actual_sha,
                "byte_size": actual_bytes,
                "human_review_status": review_status,
            }
        )

    pair_isolation_results: dict[str, str] = {}
    for pair_key, splits_map in sorted(compiled_pairs.items()):
        if set(splits_map.keys()) != {"calibration", "held_out_test"}:
            raise ManifestValidationError(
                f"Manifest split_pair_id {pair_key!r} must define both 'calibration' "
                f"and 'held_out_test' (got {sorted(splits_map.keys())})."
            )
        if compiled_pair_enforce_flag[pair_key]:
            validate_split_isolation(
                splits_map["calibration"],
                splits_map["held_out_test"],
            )
            pair_isolation_results[pair_key] = "strict_isolation_verified"
        else:
            pair_isolation_results[pair_key] = "independent_splits_upstream_overlap_documented"

    return {
        "manifest_path": str(manifest_path),
        "datasets_root": str(root_dir),
        "verified_artifact_count": len(verified_entries),
        "pair_isolation_results": pair_isolation_results,
        "artifacts": verified_entries,
    }


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate M1.3 NLI annotations, compiled datasets, and provenance manifests."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ann = sub.add_parser("validate-annotations", help="Validate a raw annotation JSONL worksheet.")
    p_ann.add_argument("--input", type=Path, required=True)
    p_ann.add_argument("--dataset-version", type=str, default="v1")
    p_ann.add_argument("--require-complete", action="store_true")

    p_comp = sub.add_parser(
        "compile-annotations",
        help="Compile human-approved annotations into calibration and held-out M1.3 JSONL files.",
    )
    p_comp.add_argument("--input", type=Path, required=True)
    p_comp.add_argument("--dataset-version", type=str, default="v1")
    p_comp.add_argument("--calibration-out", type=Path, required=True)
    p_comp.add_argument("--held-out-out", type=Path, required=True)
    p_comp.add_argument(
        "--allow-partial",
        action="store_true",
        help="Compile currently approved rows even if pending_human_review rows remain.",
    )

    p_ds = sub.add_parser("validate-dataset", help="Validate one or two compiled M1.3 dataset files.")
    p_ds.add_argument("--track", choices=sorted(DATASET_TRACKS), required=True)
    p_ds.add_argument("--calibration-dataset", type=Path, default=None)
    p_ds.add_argument("--held-out-dataset", type=Path, default=None)

    p_man = sub.add_parser("validate-manifest", help="Validate dataset_manifest.json and checksums.")
    p_man.add_argument("--manifest", type=Path, required=True)
    p_man.add_argument("--datasets-root", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(argv)

    if args.command == "validate-annotations":
        _, summary = validate_annotation_file(
            args.input,
            dataset_version=args.dataset_version,
            require_complete=args.require_complete,
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "compile-annotations":
        report = compile_approved_annotations(
            args.input,
            calibration_output=args.calibration_out,
            held_out_output=args.held_out_out,
            dataset_version=args.dataset_version,
            require_complete=not args.allow_partial,
        )
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "validate-dataset":
        if args.calibration_dataset is None and args.held_out_dataset is None:
            parser.error("Provide at least one of --calibration-dataset or --held-out-dataset.")
        result: dict[str, Any] = {"track": args.track}
        cal_ex: tuple[LabelledNLIExample, ...] | None = None
        test_ex: tuple[LabelledNLIExample, ...] | None = None
        if args.calibration_dataset is not None:
            cal_ex, cal_meta = validate_compiled_dataset_file(
                args.calibration_dataset,
                expected_track=args.track,
                expected_split="calibration",
            )
            result["calibration"] = cal_meta
        if args.held_out_dataset is not None:
            test_ex, test_meta = validate_compiled_dataset_file(
                args.held_out_dataset,
                expected_track=args.track,
                expected_split="held_out_test",
            )
            result["held_out_test"] = test_meta
        if cal_ex is not None and test_ex is not None:
            validate_split_isolation(cal_ex, test_ex)
            result["split_isolation"] = "passed"
        print(json.dumps(result, indent=2))
        return 0

    if args.command == "validate-manifest":
        report = validate_dataset_manifest(
            args.manifest,
            datasets_root=args.datasets_root,
        )
        print(json.dumps(report, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
