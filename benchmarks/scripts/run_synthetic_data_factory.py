"""End-to-end automated synthetic VeriDoc NLI evaluation data factory orchestrator.

Pipeline stages:
1. Idempotently load or acquire real, permissively licensed source documents
   partitioned strictly at the source-group level into ``calibration`` and ``held_out_test``.
2. Generate controlled programmatic claim transformations across all 7 VeriDoc
   phenomenon categories using split-disjoint template banks.
3. Run the 4-evaluator independent AI quality-control jury (excluding the evaluated
   candidate models MiniLM and DeBERTa-v3-small).
4. Enforce cross-split paraphrase/near-duplicate quarantine on calibration records
   against the locked held-out test split (preserving every quarantined/rejected
   example in the full audit ledger with zero silent data loss).
5. Export accepted splits into 9-field M1.3 evaluation JSONL files, run full split,
   source, URL, template, and paraphrase leakage checks, and write a SHA-256-verified
   ``synthetic_dataset_manifest.json``.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
BENCHMARKS_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from m1_3_dataset_validation import compute_sha256, verify_path_within_root  # noqa: E402
from nli_eval_metrics import (  # noqa: E402
    NEAR_DUPLICATE_JACCARD_THRESHOLD,
    load_json_file,
    normalize_text_for_dedup,
    write_json_atomic,
)
from synthetic_claim_transforms import generate_programmatic_candidates  # noqa: E402
from synthetic_data_schema import (  # noqa: E402
    FORBIDDEN_CANDIDATE_JUDGE_MODELS,
    PARAPHRASE_HYPOTHESIS_JACCARD_LIMIT,
    SyntheticEvaluationRecord,
    SyntheticSchemaError,
    _content_tokens,
    synthetic_record_to_m13_example,
    validate_synthetic_record,
    validate_synthetic_split_pair,
    write_records_jsonl_atomic,
)
from synthetic_qc_jury import run_independent_qc_jury  # noqa: E402
from synthetic_source_corpus import load_or_acquire_source_corpus  # noqa: E402


DEFAULT_FACTORY_CONFIG = BENCHMARKS_ROOT / "config" / "veridoc_synthetic_factory.json"
DEFAULT_SYNTHETIC_DIR = BENCHMARKS_ROOT / "datasets" / "synthetic_veridoc"
_WORD_TOKEN_RE = re.compile(r"\w+", flags=re.UNICODE)


def quarantine_cross_split_overlaps(
    records: Sequence[SyntheticEvaluationRecord],
) -> list[SyntheticEvaluationRecord]:
    """Quarantine accepted calibration records that collide or near-duplicate held-out test records.

    Never mutates or filters ``held_out_test`` based on ``calibration``; any cross-split
    proximity moves the offending ``calibration`` record from ``accepted`` to ``quarantined``
    with explicit provenance so zero records are dropped from the audit ledger.
    """
    accepted_test = [
        r for r in records if r.split == "held_out_test" and r.quality_control_status == "accepted"
    ]
    test_norm_premises = {normalize_text_for_dedup(r.premise) for r in accepted_test}
    test_norm_hyps = {normalize_text_for_dedup(r.hypothesis) for r in accepted_test}
    test_content_hyps = [
        (r.example_id, _content_tokens(r.hypothesis)) for r in accepted_test
    ]
    test_pair_sigs = [
        (
            r.example_id,
            frozenset(_WORD_TOKEN_RE.findall(r.premise.casefold())),
            frozenset(_WORD_TOKEN_RE.findall(r.hypothesis.casefold())),
        )
        for r in accepted_test
    ]

    updated: list[SyntheticEvaluationRecord] = []
    for rec in records:
        if rec.split != "calibration" or rec.quality_control_status != "accepted":
            updated.append(rec)
            continue

        quarantine_reason: str | None = None
        if normalize_text_for_dedup(rec.premise) in test_norm_premises:
            quarantine_reason = "quarantined_cross_split_exact_premise_collision"
        elif normalize_text_for_dedup(rec.hypothesis) in test_norm_hyps:
            quarantine_reason = "quarantined_cross_split_exact_hypothesis_collision"

        if quarantine_reason is None:
            cal_ctoks = _content_tokens(rec.hypothesis)
            if len(cal_ctoks) >= 4:
                for test_id, t_ctoks in test_content_hyps:
                    if len(t_ctoks) < 4:
                        continue
                    sim = len(cal_ctoks & t_ctoks) / len(cal_ctoks | t_ctoks)
                    if sim >= PARAPHRASE_HYPOTHESIS_JACCARD_LIMIT:
                        quarantine_reason = (
                            f"quarantined_cross_split_paraphrase_overlap_with_{test_id}"
                        )
                        break

        if quarantine_reason is None:
            p_toks = frozenset(_WORD_TOKEN_RE.findall(rec.premise.casefold()))
            h_toks = frozenset(_WORD_TOKEN_RE.findall(rec.hypothesis.casefold()))
            for test_id, tp, th in test_pair_sigs:
                pu = p_toks | tp
                if not pu or (len(p_toks & tp) / len(pu)) < NEAR_DUPLICATE_JACCARD_THRESHOLD:
                    continue
                hu = h_toks | th
                if hu and (len(h_toks & th) / len(hu)) >= NEAR_DUPLICATE_JACCARD_THRESHOLD:
                    quarantine_reason = f"quarantined_cross_split_near_duplicate_with_{test_id}"
                    break

        if quarantine_reason is None:
            updated.append(rec)
        else:
            new_eval_meta = dict(rec.evaluator_metadata)
            new_eval_meta["consensus_decision"] = "quarantined"
            new_eval_meta["decision_reason"] = quarantine_reason
            quarantined_rec = replace(
                rec,
                label_origin="programmatic_transformation",
                quality_control_status="quarantined",
                evaluator_metadata=new_eval_meta,
            )
            updated.append(
                validate_synthetic_record(quarantined_rec.to_dict(), location=rec.example_id)
            )

    return updated


def validate_synthetic_manifest(manifest_path: Path) -> dict[str, Any]:
    """Verify checksums, path containment, counts, and epistemic-honesty tags on synthetic manifest."""
    if not manifest_path.is_file():
        raise SyntheticSchemaError(f"Synthetic manifest not found: {manifest_path}")
    root_dir = manifest_path.parent.resolve()
    manifest = load_json_file(manifest_path)
    if manifest.get("schema_version") != 1:
        raise SyntheticSchemaError(
            f"Unsupported synthetic manifest schema_version: {manifest.get('schema_version')!r}."
        )
    if manifest.get("is_human_verified") is not False:
        raise SyntheticSchemaError(
            "Synthetic dataset manifest must explicitly declare is_human_verified=False."
        )
    if set(manifest.get("candidate_models_excluded_from_qc") or ()) != set(
        FORBIDDEN_CANDIDATE_JUDGE_MODELS
    ):
        raise SyntheticSchemaError(
            "Synthetic manifest must confirm exclusion of evaluated candidate models from QC."
        )

    verified_files: list[dict[str, Any]] = []
    for key, fmeta in manifest["files"].items():
        rel_str = str(fmeta["local_path"])
        resolved = verify_path_within_root(Path(rel_str), root_dir, context=f"files.{key}")
        if not resolved.is_file():
            raise SyntheticSchemaError(f"Missing synthetic artifact {rel_str!r} on disk.")
        actual_sha, actual_bytes = compute_sha256(resolved)
        if actual_sha != fmeta["sha256"] or actual_bytes != fmeta["byte_size"]:
            raise SyntheticSchemaError(
                f"Checksum/size mismatch for synthetic artifact {rel_str!r}: "
                f"expected ({fmeta['sha256']}, {fmeta['byte_size']}), "
                f"got ({actual_sha}, {actual_bytes})."
            )
        verified_files.append({"key": key, "local_path": rel_str, "sha256": actual_sha})

    counts = manifest["counts"]
    if (
        counts["accepted"] + counts["quarantined"] + counts["rejected"]
        != counts["total_generated"]
    ):
        raise SyntheticSchemaError("Manifest QC status counts do not sum to total_generated.")

    return {
        "manifest_path": str(manifest_path),
        "verified_file_count": len(verified_files),
        "counts": counts,
    }


def run_factory(
    *,
    config_path: Path = DEFAULT_FACTORY_CONFIG,
    output_dir: Path = DEFAULT_SYNTHETIC_DIR,
    max_fetch_workers: int = 4,
) -> dict[str, Any]:
    """Execute the complete synthetic data factory and return summary statistics."""
    cfg: Mapping[str, Any] = load_json_file(config_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = output_dir / "source_corpus.jsonl"

    # 1. Acquire / load licensed source documents
    documents = load_or_acquire_source_corpus(
        factory_config=cfg,
        cache_path=corpus_path,
        max_workers=max_fetch_workers,
    )
    corpus_sha, corpus_bytes = compute_sha256(corpus_path)

    # 2. Generate controlled programmatic claim candidates
    candidates = generate_programmatic_candidates(documents, factory_config=cfg)

    # 3. Run 4-evaluator independent AI quality-control jury (with idempotent score cache)
    qc_records = run_independent_qc_jury(
        candidates,
        factory_config=cfg,
        cache_dir=output_dir,
    )

    # 4. Quarantine any cross-split paraphrase/near-duplicate overlaps on calibration
    final_records = quarantine_cross_split_overlaps(qc_records)

    accepted = [r for r in final_records if r.quality_control_status == "accepted"]
    quarantined = [r for r in final_records if r.quality_control_status == "quarantined"]
    rejected = [r for r in final_records if r.quality_control_status == "rejected"]

    # 5. Persist complete audit ledgers atomically (zero silent data loss)
    ledger_path = output_dir / "synthetic_full_qc_ledger.jsonl"
    acc_ledger_path = output_dir / "synthetic_accepted_records.jsonl"
    quar_ledger_path = output_dir / "synthetic_quarantined_records.jsonl"
    rej_ledger_path = output_dir / "synthetic_rejected_records.jsonl"

    ledger_sha, ledger_bytes = write_records_jsonl_atomic(
        ledger_path, [r.to_dict() for r in final_records]
    )
    acc_sha, acc_bytes = write_records_jsonl_atomic(
        acc_ledger_path, [r.to_dict() for r in accepted]
    )
    quar_sha, quar_bytes = write_records_jsonl_atomic(
        quar_ledger_path, [r.to_dict() for r in quarantined]
    )
    rej_sha, rej_bytes = write_records_jsonl_atomic(
        rej_ledger_path, [r.to_dict() for r in rejected]
    )

    # 6. Export accepted splits to 9-field M1.3 evaluation JSONL files
    cal_m13_rows: list[dict[str, Any]] = []
    test_m13_rows: list[dict[str, Any]] = []
    for rec in accepted:
        m13_ex = synthetic_record_to_m13_example(rec)
        payload = {
            "example_id": m13_ex.example_id,
            "track": m13_ex.track,
            "split": m13_ex.split,
            "source_id": m13_ex.source_id,
            "category": m13_ex.category,
            "premise": m13_ex.premise,
            "hypothesis": m13_ex.hypothesis,
            "label": m13_ex.label,
            "provenance": m13_ex.provenance,
        }
        if rec.split == "calibration":
            cal_m13_rows.append(payload)
        else:
            test_m13_rows.append(payload)

    cal_m13_path = output_dir / "veridoc_synthetic_calibration.jsonl"
    test_m13_path = output_dir / "veridoc_synthetic_held_out_test.jsonl"
    cal_sha, cal_bytes = write_records_jsonl_atomic(cal_m13_path, cal_m13_rows)
    test_sha, test_bytes = write_records_jsonl_atomic(test_m13_path, test_m13_rows)

    # 7. Run comprehensive split, source, URL, template, paraphrase, and category validation
    leakage_and_dist_report = validate_synthetic_split_pair(
        accepted_records=accepted,
        calibration_m13_path=cal_m13_path,
        held_out_m13_path=test_m13_path,
        require_all_seven_categories=True,
    )

    decision_reasons = Counter(
        str(r.evaluator_metadata.get("decision_reason")) for r in final_records
    )
    generated_by_cat = Counter(r.category for r in final_records)
    accepted_by_cat = Counter(r.category for r in accepted)
    quarantined_by_cat = Counter(r.category for r in quarantined)
    rejected_by_cat = Counter(r.category for r in rejected)

    generated_by_label = Counter(r.gold_label for r in final_records)
    accepted_by_label = Counter(r.gold_label for r in accepted)

    doc_licenses = Counter(d.license for d in documents)
    doc_domains = Counter(d.domain_family.split(":")[0] for d in documents)

    manifest = {
        "schema_version": 1,
        "factory_version": cfg["factory_version"],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "deterministic_seed": int(cfg["deterministic_seed"]),
        "dataset_nature": "programmatic_synthetic_ai_qc_verified",
        "is_human_verified": False,
        "epistemic_caveat": (
            "Programmatically constructed from real permissively licensed documents and filtered "
            "by a 4-evaluator independent AI quality-control jury. Performance on this dataset "
            "measures synthetic-domain chunk-to-claim consistency, NOT human-verified production reliability."
        ),
        "candidate_models_excluded_from_qc": sorted(FORBIDDEN_CANDIDATE_JUDGE_MODELS),
        "independent_qc_judges": cfg["independent_qc_judges"],
        "source_corpus_summary": {
            "total_documents": len(documents),
            "calibration_documents": sum(1 for d in documents if d.split == "calibration"),
            "held_out_test_documents": sum(1 for d in documents if d.split == "held_out_test"),
            "license_counts": dict(sorted(doc_licenses.items())),
            "domain_family_counts": dict(sorted(doc_domains.items())),
        },
        "counts": {
            "total_generated": len(final_records),
            "accepted": len(accepted),
            "quarantined": len(quarantined),
            "rejected": len(rejected),
            "acceptance_rate": round(len(accepted) / max(len(final_records), 1), 4),
            "quarantine_rate": round(len(quarantined) / max(len(final_records), 1), 4),
            "rejection_rate": round(len(rejected) / max(len(final_records), 1), 4),
        },
        "decision_reason_counts": dict(sorted(decision_reasons.items())),
        "distributions": {
            "generated_by_label": dict(sorted(generated_by_label.items())),
            "accepted_by_label": dict(sorted(accepted_by_label.items())),
            "by_category": {
                cat: {
                    "generated": generated_by_cat[cat],
                    "accepted": accepted_by_cat[cat],
                    "quarantined": quarantined_by_cat[cat],
                    "rejected": rejected_by_cat[cat],
                    "acceptance_rate": round(
                        accepted_by_cat[cat] / max(generated_by_cat[cat], 1), 4
                    ),
                }
                for cat in sorted(generated_by_cat.keys())
            },
        },
        "leakage_and_split_audit": leakage_and_dist_report,
        "files": {
            "source_corpus": {
                "local_path": corpus_path.name,
                "sha256": corpus_sha,
                "byte_size": corpus_bytes,
            },
            "full_qc_ledger": {
                "local_path": ledger_path.name,
                "sha256": ledger_sha,
                "byte_size": ledger_bytes,
            },
            "accepted_records_17field": {
                "local_path": acc_ledger_path.name,
                "sha256": acc_sha,
                "byte_size": acc_bytes,
            },
            "quarantined_records_17field": {
                "local_path": quar_ledger_path.name,
                "sha256": quar_sha,
                "byte_size": quar_bytes,
            },
            "rejected_records_17field": {
                "local_path": rej_ledger_path.name,
                "sha256": rej_sha,
                "byte_size": rej_bytes,
            },
            "m13_calibration_split": {
                "local_path": cal_m13_path.name,
                "sha256": cal_sha,
                "byte_size": cal_bytes,
            },
            "m13_held_out_test_split": {
                "local_path": test_m13_path.name,
                "sha256": test_sha,
                "byte_size": test_bytes,
            },
        },
    }

    manifest_path = output_dir / "synthetic_dataset_manifest.json"
    write_json_atomic(manifest_path, manifest)
    manifest_check = validate_synthetic_manifest(manifest_path)

    return {
        "manifest_verification": manifest_check,
        "counts": manifest["counts"],
        "decision_reason_counts": manifest["decision_reason_counts"],
        "accepted_by_label": manifest["distributions"]["accepted_by_label"],
        "by_category": manifest["distributions"]["by_category"],
        "calibration_sample_count": leakage_and_dist_report["calibration"]["sample_count"],
        "held_out_sample_count": leakage_and_dist_report["held_out_test"]["sample_count"],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run VeriDoc's automated programmatic + AI-QC synthetic evaluation data factory."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_FACTORY_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_SYNTHETIC_DIR)
    parser.add_argument("--max-fetch-workers", type=int, default=4)
    args = parser.parse_args(argv)
    if args.max_fetch_workers <= 0:
        parser.error("--max-fetch-workers must be positive.")

    summary = run_factory(
        config_path=args.config,
        output_dir=args.output_dir,
        max_fetch_workers=args.max_fetch_workers,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
