"""Rich provenance schema and split/template leakage validators for VeriDoc's synthetic data factory.

Maintains strict epistemic separation between:
- ``original_human_labelled`` (public benchmarks such as MultiNLI and ANLI),
- ``programmatic_transformation`` (newly constructed synthetic candidates prior to QC),
- ``programmatic_transformation_ai_qc_verified`` (synthetic examples accepted by the
  independent multi-evaluator QC jury).

Synthetic or AI-reviewed examples are NEVER permitted to carry ``human_verified`` or
``original_human_labelled`` provenance tags.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from m1_3_dataset_validation import (  # noqa: E402
    VERIDOC_DOMAIN_CATEGORIES,
    VERIDOC_DOMAIN_CATEGORY_LABELS,
    compute_sha256,
    validate_compiled_dataset_file,
    validate_track_category_and_label,
    validate_usable_text,
)
from nli_eval_metrics import (  # noqa: E402
    DATASET_SPLITS,
    NLI_LABELS,
    DatasetValidationError,
    LabelledNLIExample,
    normalize_text_for_dedup,
    parse_example_record,
    validate_split_isolation,
)


SYNTHETIC_QC_STATUSES: frozenset[str] = frozenset(
    {"accepted", "quarantined", "rejected"}
)

SYNTHETIC_LABEL_ORIGINS: frozenset[str] = frozenset(
    {
        "programmatic_transformation",
        "programmatic_transformation_ai_qc_verified",
    }
)

FORBIDDEN_SYNTHETIC_LABEL_ORIGINS: frozenset[str] = frozenset(
    {"human_verified", "original_human_labelled", "peer_reviewed_public_benchmark"}
)

FORBIDDEN_CANDIDATE_JUDGE_MODELS: frozenset[str] = frozenset(
    {
        "cross-encoder/nli-MiniLM2-L6-H768",
        "cross-encoder/nli-deberta-v3-small",
    }
)

SYNTHETIC_RECORD_REQUIRED_KEYS: frozenset[str] = frozenset(
    {
        "example_id",
        "source_id",
        "source_title",
        "source_url",
        "source_revision",
        "license",
        "premise",
        "hypothesis",
        "gold_label",
        "category",
        "generation_method",
        "transformation_metadata",
        "label_origin",
        "quality_control_status",
        "evaluator_metadata",
        "track",
        "split",
    }
)

_WORD_RE = re.compile(r"\w+", flags=re.UNICODE)
PARAPHRASE_HYPOTHESIS_JACCARD_LIMIT = 0.85


class SyntheticSchemaError(DatasetValidationError):
    """Raised when a synthetic dataset record violates provenance, QC, or leakage invariants."""


@dataclass(frozen=True)
class SourceDocumentRecord:
    """One real, permissively licensed source document acquired for synthetic chunking."""

    source_id: str
    split: str
    domain_family: str
    source_title: str
    source_url: str
    source_revision: str
    retrieval_date_utc: str
    license: str
    commercial_use_permitted: bool
    sha256: str
    text: str


@dataclass(frozen=True)
class SyntheticEvaluationRecord:
    """Full 17-field provenance, transformation, and AI-QC record for one synthetic example."""

    example_id: str
    source_id: str
    source_title: str
    source_url: str
    source_revision: str
    license: str
    premise: str
    hypothesis: str
    gold_label: str
    category: str
    generation_method: str
    transformation_metadata: dict[str, Any]
    label_origin: str
    quality_control_status: str
    evaluator_metadata: dict[str, Any]
    track: str
    split: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _require_non_empty_str(value: Any, field_name: str, location: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise SyntheticSchemaError(
            f"{location}: '{field_name}' must be a non-empty string without leading/trailing whitespace."
        )
    return value


def validate_synthetic_record(
    raw: Mapping[str, Any],
    *,
    location: str = "record",
) -> SyntheticEvaluationRecord:
    """Validate all 17 provenance, transformation, label-origin, and QC fields."""
    if not isinstance(raw, Mapping):
        raise SyntheticSchemaError(f"{location}: synthetic record must be a JSON object.")

    keys = set(raw.keys())
    if keys != SYNTHETIC_RECORD_REQUIRED_KEYS:
        missing = sorted(SYNTHETIC_RECORD_REQUIRED_KEYS - keys)
        extra = sorted(keys - SYNTHETIC_RECORD_REQUIRED_KEYS)
        raise SyntheticSchemaError(
            f"{location}: synthetic record keys mismatch (missing={missing}, unexpected={extra})."
        )

    example_id = _require_non_empty_str(raw["example_id"], "example_id", location)
    source_id = _require_non_empty_str(raw["source_id"], "source_id", location)
    source_title = _require_non_empty_str(raw["source_title"], "source_title", location)
    source_url = _require_non_empty_str(raw["source_url"], "source_url", location)
    if not source_url.startswith("https://"):
        raise SyntheticSchemaError(
            f"{location}: 'source_url' ({source_url!r}) must be an https:// URL."
        )
    source_revision = _require_non_empty_str(
        raw["source_revision"], "source_revision", location
    )
    license_name = _require_non_empty_str(raw["license"], "license", location)

    track = _require_non_empty_str(raw["track"], "track", location)
    if track != "veridoc_domain":
        raise SyntheticSchemaError(
            f"{location}: synthetic VeriDoc factory track must be 'veridoc_domain', got {track!r}."
        )
    split = _require_non_empty_str(raw["split"], "split", location)
    if split not in DATASET_SPLITS:
        raise SyntheticSchemaError(
            f"{location}: invalid split {split!r}; expected {sorted(DATASET_SPLITS)}."
        )

    premise = validate_usable_text(
        raw["premise"], field_name="premise", location=location, reject_c1_controls=True
    )
    hypothesis = validate_usable_text(
        raw["hypothesis"],
        field_name="hypothesis",
        location=location,
        reject_c1_controls=True,
    )

    gold_label = _require_non_empty_str(raw["gold_label"], "gold_label", location)
    if gold_label not in NLI_LABELS:
        raise SyntheticSchemaError(
            f"{location}: invalid gold_label {gold_label!r}; expected {list(NLI_LABELS)}."
        )
    category = _require_non_empty_str(raw["category"], "category", location)
    validate_track_category_and_label(
        track=track,
        category=category,
        label=gold_label,
        location=location,
    )

    generation_method = _require_non_empty_str(
        raw["generation_method"], "generation_method", location
    )

    trans_meta = raw["transformation_metadata"]
    if not isinstance(trans_meta, dict):
        raise SyntheticSchemaError(
            f"{location}: 'transformation_metadata' must be a JSON object."
        )
    for req_tkey in (
        "anchor_sentence",
        "base_claim",
        "template_id",
        "template_split_group",
        "operator_family",
        "expected_label_shift",
    ):
        _require_non_empty_str(
            trans_meta.get(req_tkey), f"transformation_metadata.{req_tkey}", location
        )
    if trans_meta["template_split_group"] != split:
        raise SyntheticSchemaError(
            f"{location}: template_split_group ({trans_meta['template_split_group']!r}) "
            f"does not match example split ({split!r}); template leakage across splits is forbidden."
        )

    label_origin = _require_non_empty_str(raw["label_origin"], "label_origin", location)
    if label_origin in FORBIDDEN_SYNTHETIC_LABEL_ORIGINS or "human" in label_origin.casefold():
        raise SyntheticSchemaError(
            f"{location}: synthetic example cannot claim human label_origin {label_origin!r}."
        )
    if label_origin not in SYNTHETIC_LABEL_ORIGINS:
        raise SyntheticSchemaError(
            f"{location}: invalid label_origin {label_origin!r}; "
            f"expected {sorted(SYNTHETIC_LABEL_ORIGINS)}."
        )

    qc_status = _require_non_empty_str(
        raw["quality_control_status"], "quality_control_status", location
    )
    if qc_status not in SYNTHETIC_QC_STATUSES:
        raise SyntheticSchemaError(
            f"{location}: invalid quality_control_status {qc_status!r}; "
            f"expected {sorted(SYNTHETIC_QC_STATUSES)}."
        )
    if qc_status == "accepted" and label_origin != "programmatic_transformation_ai_qc_verified":
        raise SyntheticSchemaError(
            f"{location}: accepted synthetic examples must carry "
            "label_origin='programmatic_transformation_ai_qc_verified'."
        )

    eval_meta = raw["evaluator_metadata"]
    if not isinstance(eval_meta, dict):
        raise SyntheticSchemaError(
            f"{location}: 'evaluator_metadata' must be a JSON object."
        )
    evaluators = eval_meta.get("evaluators")
    if not isinstance(evaluators, list) or len(evaluators) < 2:
        raise SyntheticSchemaError(
            f"{location}: 'evaluator_metadata.evaluators' must list at least 2 independent evaluators."
        )
    for e_idx, ev in enumerate(evaluators):
        ev_ctx = f"{location}:evaluator_metadata.evaluators[{e_idx}]"
        if not isinstance(ev, dict):
            raise SyntheticSchemaError(f"{ev_ctx}: must be an object.")
        _require_non_empty_str(ev.get("evaluator_id"), "evaluator_id", ev_ctx)
        model_id = _require_non_empty_str(ev.get("model_id"), "model_id", ev_ctx)
        if model_id in FORBIDDEN_CANDIDATE_JUDGE_MODELS:
            raise SyntheticSchemaError(
                f"{ev_ctx}: evaluated candidate model {model_id!r} is forbidden from serving as a QC judge."
            )
        _require_non_empty_str(ev.get("model_revision"), "model_revision", ev_ctx)
        _require_non_empty_str(ev.get("rationale"), "rationale", ev_ctx)
        conf = ev.get("confidence")
        if conf is not None and (
            isinstance(conf, bool)
            or not isinstance(conf, (int, float))
            or not math.isfinite(float(conf))
            or not (0.0 <= float(conf) <= 1.0)
        ):
            raise SyntheticSchemaError(
                f"{ev_ctx}: 'confidence' must be null or a finite number in [0.0, 1.0]."
            )

    return SyntheticEvaluationRecord(
        example_id=example_id,
        source_id=source_id,
        source_title=source_title,
        source_url=source_url,
        source_revision=source_revision,
        license=license_name,
        premise=premise,
        hypothesis=hypothesis,
        gold_label=gold_label,
        category=category,
        generation_method=generation_method,
        transformation_metadata=dict(trans_meta),
        label_origin=label_origin,
        quality_control_status=qc_status,
        evaluator_metadata=dict(eval_meta),
        track=track,
        split=split,
    )


def synthetic_record_to_m13_example(record: SyntheticEvaluationRecord) -> LabelledNLIExample:
    """Convert an ``accepted`` SyntheticEvaluationRecord into a 9-field LabelledNLIExample."""
    if record.quality_control_status != "accepted":
        raise SyntheticSchemaError(
            f"Cannot export non-accepted synthetic record {record.example_id!r} "
            f"(status={record.quality_control_status!r}) to M1.3 evaluation split."
        )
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
            "provenance": f"synthetic_ai_qc_v1:{record.generation_method}",
        },
        location=f"accepted:{record.example_id}",
    )


def write_records_jsonl_atomic(
    path: Path,
    records: Sequence[Mapping[str, Any]],
) -> tuple[str, int]:
    """Write JSONL records atomically with UTF-8 LF newlines and return (sha256, byte_size)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in records:
            handle.write(json.dumps(dict(row), ensure_ascii=False, allow_nan=False) + "\n")
    tmp_path.replace(path)
    return compute_sha256(path)


def _content_tokens(text: str) -> frozenset[str]:
    stop = {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
        "has", "have", "in", "into", "is", "of", "on", "or", "that",
        "the", "to", "was", "were", "with",
    }
    return frozenset(t for t in _WORD_RE.findall(text.casefold()) if t not in stop)


def validate_synthetic_split_pair(
    *,
    accepted_records: Sequence[SyntheticEvaluationRecord],
    calibration_m13_path: Path,
    held_out_m13_path: Path,
    require_all_seven_categories: bool = True,
) -> dict[str, Any]:
    """Verify source, URL, template, paraphrase, and M1.3 cross-split isolation on accepted splits."""
    if not accepted_records:
        raise SyntheticSchemaError("No accepted synthetic records supplied for validation.")

    validated = [
        validate_synthetic_record(rec.to_dict(), location=f"accepted[{idx}]")
        for idx, rec in enumerate(accepted_records)
    ]
    for rec in validated:
        if rec.quality_control_status != "accepted":
            raise SyntheticSchemaError(
                f"Non-accepted record {rec.example_id!r} passed to validate_synthetic_split_pair."
            )

    by_split: dict[str, list[SyntheticEvaluationRecord]] = {
        "calibration": [],
        "held_out_test": [],
    }
    for rec in validated:
        by_split[rec.split].append(rec)

    if not by_split["calibration"] or not by_split["held_out_test"]:
        raise SyntheticSchemaError(
            "Both 'calibration' and 'held_out_test' must contain accepted synthetic examples."
        )

    cal_urls = {r.source_url for r in by_split["calibration"]}
    test_urls = {r.source_url for r in by_split["held_out_test"]}
    shared_urls = sorted(cal_urls & test_urls)
    if shared_urls:
        raise SyntheticSchemaError(
            f"Source URL leakage across splits: {shared_urls[:5]}."
        )

    cal_titles = {normalize_text_for_dedup(r.source_title) for r in by_split["calibration"]}
    test_titles = {normalize_text_for_dedup(r.source_title) for r in by_split["held_out_test"]}
    shared_titles = sorted(cal_titles & test_titles)
    if shared_titles:
        raise SyntheticSchemaError(
            f"Source title leakage across splits: {shared_titles[:5]}."
        )

    cal_templates = {
        r.transformation_metadata["template_id"] for r in by_split["calibration"]
    }
    test_templates = {
        r.transformation_metadata["template_id"] for r in by_split["held_out_test"]
    }
    shared_templates = sorted(cal_templates & test_templates)
    if shared_templates:
        raise SyntheticSchemaError(
            f"Template leakage across calibration and held_out_test: {shared_templates[:5]}."
        )

    # Hypothesis-only cross-split paraphrase overlap check (stricter than pair-level Jaccard).
    cal_hyp_sigs = [(r.example_id, _content_tokens(r.hypothesis)) for r in by_split["calibration"]]
    test_hyp_sigs = [
        (r.example_id, _content_tokens(r.hypothesis)) for r in by_split["held_out_test"]
    ]
    for cal_id, cal_toks in cal_hyp_sigs:
        if len(cal_toks) < 4:
            continue
        for test_id, test_toks in test_hyp_sigs:
            if len(test_toks) < 4:
                continue
            union = cal_toks | test_toks
            sim = len(cal_toks & test_toks) / len(union)
            if sim >= PARAPHRASE_HYPOTHESIS_JACCARD_LIMIT:
                raise SyntheticSchemaError(
                    f"Cross-split paraphrased hypothesis duplicate detected between "
                    f"{cal_id!r} and {test_id!r} (content_jaccard={sim:.4f})."
                )

    cal_ex, cal_meta = validate_compiled_dataset_file(
        calibration_m13_path,
        expected_track="veridoc_domain",
        expected_split="calibration",
    )
    test_ex, test_meta = validate_compiled_dataset_file(
        held_out_m13_path,
        expected_track="veridoc_domain",
        expected_split="held_out_test",
    )
    if len(cal_ex) != len(by_split["calibration"]) or len(test_ex) != len(
        by_split["held_out_test"]
    ):
        raise SyntheticSchemaError(
            "Compiled M1.3 split counts do not match accepted synthetic record counts."
        )

    validate_split_isolation(cal_ex, test_ex)

    if require_all_seven_categories:
        for sp_name, meta in (("calibration", cal_meta), ("held_out_test", test_meta)):
            present_cats = set(meta["category_counts"].keys())
            missing_cats = sorted(VERIDOC_DOMAIN_CATEGORIES - present_cats)
            if missing_cats:
                raise SyntheticSchemaError(
                    f"Synthetic split {sp_name!r} is missing required VeriDoc categories: {missing_cats}."
                )

    method_counts = Counter(r.generation_method for r in validated)
    license_counts = Counter(r.license for r in validated)
    return {
        "total_accepted": len(validated),
        "calibration": cal_meta,
        "held_out_test": test_meta,
        "unique_calibration_templates": len(cal_templates),
        "unique_held_out_templates": len(test_templates),
        "shared_template_count": 0,
        "shared_source_url_count": 0,
        "shared_source_title_count": 0,
        "cross_split_paraphrase_leak_count": 0,
        "generation_method_counts": dict(sorted(method_counts.items())),
        "license_counts": dict(sorted(license_counts.items())),
        "category_label_rules_verified": sorted(VERIDOC_DOMAIN_CATEGORY_LABELS.keys()),
    }
