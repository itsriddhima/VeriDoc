"""Unit and integration tests for M1.3 dataset acquisition, annotation gates, and manifest validation."""

from __future__ import annotations

from collections.abc import Sequence
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
BACKEND_DIR = Path(__file__).resolve().parents[2] / "backend"
for _p in (str(SCRIPTS_DIR), str(BACKEND_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from acquire_m1_3_datasets import (  # noqa: E402
    DatasetAcquisitionError,
    _validate_zip_member_name,
    convert_anli_archive,
    convert_multinli_archive,
    seed_veridoc_candidate_worksheet,
)
from app.schemas.verification import EvidenceItem, NLIResult, NLIScores  # noqa: E402
from evaluate_onnx_nli import evaluate_candidate_on_examples  # noqa: E402
from m1_3_dataset_validation import (  # noqa: E402
    VERIDOC_DOMAIN_CATEGORY_LABELS,
    AnnotationIncompleteError,
    ManifestValidationError,
    compile_approved_annotations,
    compute_sha256,
    parse_annotation_record,
    validate_annotation_file,
    validate_compiled_dataset_file,
    validate_dataset_manifest,
    validate_track_category_and_label,
    validate_usable_text,
    verify_path_within_root,
)
from nli_eval_metrics import DatasetValidationError, write_json_atomic  # noqa: E402


class _DeterministicStubProvider:
    """Offline NLIProvider stub for testing compiled dataset integration with evaluate_onnx_nli."""

    def evaluate(
        self,
        claim_text: str,
        evidence: Sequence[EvidenceItem],
    ) -> tuple[NLIResult, ...]:
        results: list[NLIResult] = []
        for item in evidence:
            scores = NLIScores(entailment=0.80, contradiction=0.10, neutral=0.10)
            results.append(
                NLIResult(
                    evidence_id=item.evidence_id,
                    scores=scores,
                    predicted_label=scores.predicted_label(),
                    model_id="stub/nli",
                    model_revision="0" * 40,
                )
            )
        return tuple(results)


def _make_annotation_row(
    example_id: str = "vd_cal_0001",
    *,
    track: str = "veridoc_domain",
    split: str = "calibration",
    source_id: str = "doc_cal_01",
    category: str = "direct_support",
    premise: str = "Backup snapshots are retained in cold storage for 90 days.",
    hypothesis: str = "Backup snapshots remain in cold storage for 90 days.",
    gold_label: str | None = "entailment",
    review_status: str = "approved",
    candidate_origin: str = "human_authored",
    source_license: str = "CC-BY-4.0",
    source_locator: str = "page=4",
    reviewer_id: str | None = "riddhima",
    reviewed_at_utc: str | None = "2026-12-20T18:00:00Z",
    review_notes: str = "Verified exact match.",
) -> dict:
    return {
        "example_id": example_id,
        "track": track,
        "split": split,
        "source_id": source_id,
        "category": category,
        "premise": premise,
        "hypothesis": hypothesis,
        "gold_label": gold_label,
        "review_status": review_status,
        "candidate_origin": candidate_origin,
        "source_license": source_license,
        "source_locator": source_locator,
        "reviewer_id": reviewer_id,
        "reviewed_at_utc": reviewed_at_utc,
        "review_notes": review_notes,
    }


class M13DataPipelineTests(unittest.TestCase):
    def test_veridoc_category_taxonomy_and_label_compatibility(self):
        for category, allowed_labels in VERIDOC_DOMAIN_CATEGORY_LABELS.items():
            for label in ("entailment", "contradiction", "neutral"):
                if label in allowed_labels:
                    validate_track_category_and_label(
                        track="veridoc_domain",
                        category=category,
                        label=label,
                        location="test",
                    )
                else:
                    with self.assertRaisesRegex(DatasetValidationError, "incompatible"):
                        validate_track_category_and_label(
                            track="veridoc_domain",
                            category=category,
                            label=label,
                            location="test",
                        )

        with self.assertRaisesRegex(DatasetValidationError, "invalid veridoc_domain category"):
            validate_track_category_and_label(
                track="veridoc_domain",
                category="mnli_fiction",
                label="entailment",
                location="test",
            )

        with self.assertRaisesRegex(DatasetValidationError, "invalid general_benchmark category"):
            validate_track_category_and_label(
                track="general_benchmark",
                category="direct_support",
                label="entailment",
                location="test",
            )

    def test_usable_text_hygiene_preserves_verbatim_whitespace_and_rejects_corrupted_text(self):
        raw_chunk = "  Line 1:\tValue = 42.0%\nLine 2: Verified.  "
        self.assertEqual(
            validate_usable_text(raw_chunk, field_name="premise", location="t"),
            raw_chunk,
        )

        for bad_text in ("", "   \n\t  ", "--- ... ???", "Valid\x00Null", "Bell\x07Char", "Del\x7fChar"):
            with self.assertRaises(DatasetValidationError):
                validate_usable_text(bad_text, field_name="premise", location="t")

        # C1 control (U+0097) is rejected in curated veridoc_domain text, allowed in verbatim general_benchmark.
        with self.assertRaisesRegex(DatasetValidationError, "U\\+0097"):
            validate_usable_text(
                "SACRAMENTO \x97 News wire.",
                field_name="premise",
                location="t",
                reject_c1_controls=True,
            )
        self.assertEqual(
            validate_usable_text(
                "SACRAMENTO \x97 News wire.",
                field_name="premise",
                location="t",
                reject_c1_controls=False,
            ),
            "SACRAMENTO \x97 News wire.",
        )

    def test_annotation_governance_blocks_automated_reviewers_and_missing_signoff(self):
        # Human handles containing 'ai' as a substring (e.g., 'caitlin') must be accepted.
        rec = parse_annotation_record(
            _make_annotation_row(reviewer_id="caitlin_reviewer"),
            location="line:1",
        )
        self.assertEqual(rec.reviewer_id, "caitlin_reviewer")

        # Automated / model handles must be rejected.
        for automated_id in ("ai", "auto_labeler", "llm-bot", "gpt_4", "minilm", "deberta", "script"):
            with self.assertRaisesRegex(DatasetValidationError, "automated/non-human"):
                parse_annotation_record(
                    _make_annotation_row(reviewer_id=automated_id),
                    location="line:1",
                )

        # Approved record without gold_label, reviewer_id, or UTC timezone must fail.
        with self.assertRaisesRegex(DatasetValidationError, "gold_label"):
            parse_annotation_record(_make_annotation_row(gold_label=None), location="line:1")
        with self.assertRaisesRegex(DatasetValidationError, "reviewer_id"):
            parse_annotation_record(_make_annotation_row(reviewer_id=None), location="line:1")
        with self.assertRaisesRegex(DatasetValidationError, "timezone"):
            parse_annotation_record(
                _make_annotation_row(reviewed_at_utc="2026-12-20T18:00:00"),
                location="line:1",
            )

    def test_annotation_compilation_blocks_incomplete_batches_and_integrates_with_harness(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ws_path = tmp_dir / "batch.annotations.jsonl"

            # Seeded VeriDoc candidate worksheet must be valid as a pending worksheet
            # but MUST fail --require-complete and compile_approved_annotations.
            seed_entry = seed_veridoc_candidate_worksheet(
                output_dir=tmp_dir,
                acquisition_date_utc="2026-12-20T18:00:00Z",
            )
            seeded_ws = tmp_dir / seed_entry["local_path"]
            _, seeded_summary = validate_annotation_file(seeded_ws, require_complete=False)
            self.assertFalse(seeded_summary["is_evaluation_ready"])
            self.assertEqual(seeded_summary["review_status_counts"]["approved"], 0)
            with self.assertRaises(AnnotationIncompleteError):
                validate_annotation_file(seeded_ws, require_complete=True)
            with self.assertRaises(AnnotationIncompleteError):
                compile_approved_annotations(
                    seeded_ws,
                    calibration_output=tmp_dir / "cal.jsonl",
                    held_out_output=tmp_dir / "test.jsonl",
                    require_complete=True,
                )

            # Source crossing splits even while pending_human_review is caught immediately.
            leaking_rows = [
                _make_annotation_row(
                    "vd_1",
                    split="calibration",
                    source_id="shared_doc",
                    review_status="pending_human_review",
                    gold_label=None,
                    reviewer_id=None,
                    reviewed_at_utc=None,
                ),
                _make_annotation_row(
                    "vd_2",
                    split="held_out_test",
                    source_id="shared_doc",
                    premise="Completely different chunk from same document.",
                    hypothesis="Different claim from same document.",
                    review_status="pending_human_review",
                    gold_label=None,
                    reviewer_id=None,
                    reviewed_at_utc=None,
                ),
            ]
            ws_path.write_text(
                "\n".join(json.dumps(r) for r in leaking_rows) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(DatasetValidationError, "crosses splits"):
                validate_annotation_file(ws_path, require_complete=False)

            # Complete human-reviewed batch (with one rejected noisy candidate excluded cleanly)
            complete_rows = [
                _make_annotation_row(
                    "vd_cal_1",
                    split="calibration",
                    source_id="src_cal_1",
                    category="direct_support",
                    premise="The TLS certificate rotates every 60 days.",
                    hypothesis="TLS certificates rotate on a 60-day schedule.",
                    gold_label="entailment",
                ),
                _make_annotation_row(
                    "vd_cal_rej",
                    split="calibration",
                    source_id="src_cal_2",
                    category="high_overlap_neutral",
                    premise="Ambiguous draft chunk.",
                    hypothesis="It changed.",
                    gold_label=None,
                    review_status="rejected",
                    reviewer_id="riddhima",
                    reviewed_at_utc="2026-12-20T18:05:00Z",
                    review_notes="Dangling pronoun rejected.",
                ),
                _make_annotation_row(
                    "vd_test_1",
                    split="held_out_test",
                    source_id="src_test_1",
                    category="numeric_date_mismatch",
                    premise="Maximum upload payload size is 10 megabytes.",
                    hypothesis="Maximum upload payload size is 50 megabytes.",
                    gold_label="contradiction",
                ),
                _make_annotation_row(
                    "vd_test_2",
                    split="held_out_test",
                    source_id="src_test_2",
                    category="high_overlap_neutral",
                    premise="The cluster upgraded to PostgreSQL 17 in November.",
                    hypothesis="Upgrading to PostgreSQL 17 reduced query latency by 40 percent.",
                    gold_label="neutral",
                ),
            ]
            ws_path.write_text(
                "\n".join(json.dumps(r) for r in complete_rows) + "\n",
                encoding="utf-8",
            )
            cal_out = tmp_dir / "compiled_cal.jsonl"
            test_out = tmp_dir / "compiled_test.jsonl"
            comp_report = compile_approved_annotations(
                ws_path,
                calibration_output=cal_out,
                held_out_output=test_out,
                dataset_version="v1_test",
                require_complete=True,
            )
            self.assertEqual(comp_report["compiled_splits"]["calibration"]["sample_count"], 1)
            self.assertEqual(comp_report["compiled_splits"]["held_out_test"]["sample_count"], 2)

            # Verify compiled output runs directly through evaluate_onnx_nli harness logic.
            test_examples, _ = validate_compiled_dataset_file(
                test_out,
                expected_track="veridoc_domain",
                expected_split="held_out_test",
            )
            eval_out = evaluate_candidate_on_examples(_DeterministicStubProvider(), test_examples)
            self.assertEqual(eval_out["scored_count"], 2)
            self.assertEqual(eval_out["metrics"]["track"], "veridoc_domain")

    def test_manifest_validation_enforces_path_containment_checksums_and_train_ban(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ManifestValidationError, "not absolute"):
                verify_path_within_root(root / "a.jsonl", root, context="t")
            with self.assertRaisesRegex(ManifestValidationError, "traversal"):
                verify_path_within_root(Path("../outside.jsonl"), root, context="t")

            ds_rel = Path("general_benchmark/anli_mini.jsonl")
            ds_file = root / ds_rel
            ds_file.parent.mkdir(parents=True, exist_ok=True)
            row = {
                "example_id": "anli_r1_test_u1",
                "track": "general_benchmark",
                "split": "held_out_test",
                "source_id": "anli_ctx_001",
                "category": "anli_r1",
                "premise": "The conservatory opened to the public in 1912.",
                "hypothesis": "The conservatory opened in 1912.",
                "label": "entailment",
                "provenance": "anli_v1.0:R1_test",
            }
            ds_file.write_text(json.dumps(row) + "\n", encoding="utf-8")
            sha, size = compute_sha256(ds_file)

            valid_manifest = {
                "schema_version": 1,
                "generated_at_utc": "2026-12-20T18:10:00Z",
                "artifacts": [
                    {
                        "dataset_id": "anli_mini_test",
                        "artifact_role": "compiled_evaluation_split",
                        "human_review_status": "peer_reviewed_public_benchmark",
                        "track": "general_benchmark",
                        "split": "held_out_test",
                        "local_path": ds_rel.as_posix(),
                        "sha256": sha,
                        "byte_size": size,
                        "sample_count": 1,
                        "unique_source_count": 1,
                        "label_counts": {"entailment": 1, "contradiction": 0, "neutral": 0},
                        "source_name": "ANLI v1.0",
                        "source_url": "https://dl.fbaipublicfiles.com/anli/anli_v1.0.zip",
                        "pinned_revision": "anli_v1.0",
                        "upstream_archive_sha256": "e5c058f2bb4e6190b0651badca2c590e45db95248f8b28cde674615ee40820bf",
                        "license": "CC-BY-NC-4.0",
                        "commercial_use_permitted": False,
                        "training_contamination_status": "clean_out_of_distribution",
                        "permitted_usage": "Local noncommercial benchmark only.",
                        "acquisition_date_utc": "2026-12-20T18:10:00Z",
                    }
                ],
            }
            man_path = root / "dataset_manifest.json"
            write_json_atomic(man_path, valid_manifest)
            res = validate_dataset_manifest(man_path, datasets_root=root)
            self.assertEqual(res["verified_artifact_count"], 1)

            # Tampered SHA-256 must fail closed.
            bad_sha = copy.deepcopy(valid_manifest)
            bad_sha["artifacts"][0]["sha256"] = "0" * 64
            write_json_atomic(man_path, bad_sha)
            with self.assertRaisesRegex(ManifestValidationError, "SHA-256 mismatch"):
                validate_dataset_manifest(man_path, datasets_root=root)

            # Unreviewed status on compiled_evaluation_split must fail closed.
            bad_rev = copy.deepcopy(valid_manifest)
            bad_rev["artifacts"][0]["human_review_status"] = "pending_human_review"
            write_json_atomic(man_path, bad_rev)
            with self.assertRaisesRegex(ManifestValidationError, "unreviewed"):
                validate_dataset_manifest(man_path, datasets_root=root)

            # MultiNLI train reference must fail closed.
            bad_train = copy.deepcopy(valid_manifest)
            bad_train["artifacts"][0]["source_name"] = "MultiNLI v1.0"
            bad_train["artifacts"][0]["local_path"] = "general_benchmark/multinli_train.jsonl"
            write_json_atomic(man_path, bad_train)
            with self.assertRaisesRegex(ManifestValidationError, "MultiNLI training data"):
                validate_dataset_manifest(man_path, datasets_root=root)

    def test_archive_safety_and_deterministic_mnli_anli_conversion(self):
        allowed = frozenset({"multinli_1.0/multinli_1.0_dev_matched.jsonl"})
        forbidden = frozenset({"multinli_1.0/multinli_1.0_train.jsonl"})
        for unsafe in (
            "../evil.jsonl",
            "/etc/passwd",
            "C:/evil.jsonl",
            "multinli_1.0/multinli_1.0_train.jsonl",
            "multinli_1.0/unlisted.jsonl",
        ):
            with self.assertRaises(DatasetAcquisitionError):
                _validate_zip_member_name(
                    unsafe,
                    allowed_members=allowed,
                    forbidden_members=forbidden,
                )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            # 1. Synthetic MultiNLI zip testing '-' exclusion, duplicate handling, and determinism.
            mnli_zip = tmp_dir / "mnli.zip"
            mnli_cfg = {
                "source_name": "MultiNLI v1.0",
                "archive_url": "https://cims.nyu.edu/~sbowman/multinli/multinli_1.0.zip",
                "archive_sha256": "a" * 64,
                "pinned_revision": "multinli_1.0",
                "license": "OANC",
                "commercial_use_permitted": False,
                "training_contamination_status": "validation_only",
                "permitted_usage": "Local benchmark.",
                "allowed_archive_members": [
                    "multinli_1.0/README.txt",
                    "multinli_1.0/multinli_1.0_dev_matched.jsonl",
                    "multinli_1.0/multinli_1.0_dev_mismatched.jsonl",
                ],
                "forbidden_archive_members": ["multinli_1.0/multinli_1.0_train.jsonl"],
                "stratified_per_genre_per_label": 1,
            }
            matched_rows = [
                {
                    "gold_label": "-",
                    "pairID": "0n",
                    "promptID": 1,
                    "genre": "fiction",
                    "sentence1": "No consensus premise.",
                    "sentence2": "No consensus hypothesis.",
                }
            ]
            for idx, lbl in enumerate(("entailment", "contradiction", "neutral"), start=10):
                matched_rows.append(
                    {
                        "gold_label": lbl,
                        "pairID": f"{idx}{lbl[0]}",
                        "promptID": idx,
                        "genre": "fiction",
                        "sentence1": f"Matched fiction premise number {idx} with distinct vocabulary {lbl}.",
                        "sentence2": f"Matched fiction hypothesis number {idx} for class {lbl}.",
                    }
                )
            mismatched_rows = []
            for idx, lbl in enumerate(("entailment", "contradiction", "neutral"), start=20):
                mismatched_rows.append(
                    {
                        "gold_label": lbl,
                        "pairID": f"{idx}{lbl[0]}",
                        "promptID": idx,
                        "genre": "letters",
                        "sentence1": f"Mismatched letters premise number {idx} with distinct words {lbl}.",
                        "sentence2": f"Mismatched letters hypothesis number {idx} for class {lbl}.",
                    }
                )
            # Add an exact duplicate with matching gold_label (recorded in exclusions, not crashed).
            dup_row = dict(mismatched_rows[0], pairID="999dup")
            mismatched_rows.append(dup_row)
            # Add an upstream pairID/promptID collision on a distinct passage (mirrors MNLI OUP collisions).
            mismatched_rows.append(
                {
                    "gold_label": "contradiction",
                    "pairID": mismatched_rows[1]["pairID"],
                    "promptID": mismatched_rows[1]["promptID"],
                    "genre": "letters",
                    "sentence1": "Completely unrelated book passage about child care subsidies.",
                    "sentence2": "Formal child care receives zero subsidies.",
                }
            )

            with zipfile.ZipFile(mnli_zip, "w") as zf:
                zf.writestr("multinli_1.0/README.txt", "README")
                zf.writestr(
                    "multinli_1.0/multinli_1.0_dev_matched.jsonl",
                    "\n".join(json.dumps(r) for r in matched_rows) + "\n",
                )
                zf.writestr(
                    "multinli_1.0/multinli_1.0_dev_mismatched.jsonl",
                    "\n".join(json.dumps(r) for r in mismatched_rows) + "\n",
                )

            out_a = tmp_dir / "out_a"
            out_b = tmp_dir / "out_b"
            entries_a = convert_multinli_archive(
                mnli_zip,
                output_dir=out_a,
                source_cfg=mnli_cfg,
                seed=42,
                acquisition_date_utc="2026-12-20T18:00:00Z",
            )
            entries_b = convert_multinli_archive(
                mnli_zip,
                output_dir=out_b,
                source_cfg=mnli_cfg,
                seed=42,
                acquisition_date_utc="2026-12-20T18:00:00Z",
            )
            self.assertEqual(
                [e["sha256"] for e in entries_a],
                [e["sha256"] for e in entries_b],
            )
            self.assertEqual(
                entries_a[0]["upstream_exclusions"]["no_consensus_gold_label_dash_count"],
                1,
            )
            self.assertEqual(
                len(entries_a[2]["upstream_exclusions"]["exact_duplicate_pair_exclusions"]),
                1,
            )
            self.assertEqual(entries_a[2]["sample_count"], 4)

            # Conflicting gold labels on duplicate MNLI pair must fail closed.
            bad_mnli_zip = tmp_dir / "bad_mnli.zip"
            conflict_rows = list(mismatched_rows[:-1]) + [
                dict(mismatched_rows[0], pairID="999conflict", gold_label="contradiction")
            ]
            with zipfile.ZipFile(bad_mnli_zip, "w") as zf:
                zf.writestr("multinli_1.0/README.txt", "README")
                zf.writestr(
                    "multinli_1.0/multinli_1.0_dev_matched.jsonl",
                    "\n".join(json.dumps(r) for r in matched_rows) + "\n",
                )
                zf.writestr(
                    "multinli_1.0/multinli_1.0_dev_mismatched.jsonl",
                    "\n".join(json.dumps(r) for r in conflict_rows) + "\n",
                )
            with self.assertRaisesRegex(DatasetAcquisitionError, "conflicting gold labels"):
                convert_multinli_archive(
                    bad_mnli_zip,
                    output_dir=tmp_dir / "out_bad",
                    source_cfg=mnli_cfg,
                    seed=42,
                    acquisition_date_utc="2026-12-20T18:00:00Z",
                )

            # 2. Synthetic ANLI zip testing shared-context filtering and isolated pair generation.
            anli_zip = tmp_dir / "anli.zip"
            anli_cfg = {
                "source_name": "ANLI v1.0",
                "archive_url": "https://dl.fbaipublicfiles.com/anli/anli_v1.0.zip",
                "archive_sha256": "b" * 64,
                "pinned_revision": "anli_v1.0",
                "license": "CC-BY-NC-4.0",
                "commercial_use_permitted": False,
                "training_contamination_status": "clean_ood",
                "permitted_usage": "Local noncommercial benchmark.",
                "allowed_archive_members": [
                    "anli_v1.0/README.txt",
                    "anli_v1.0/R1/dev.jsonl",
                    "anli_v1.0/R1/test.jsonl",
                    "anli_v1.0/R2/dev.jsonl",
                    "anli_v1.0/R2/test.jsonl",
                    "anli_v1.0/R3/dev.jsonl",
                    "anli_v1.0/R3/test.jsonl",
                ],
                "forbidden_archive_members": ["anli_v1.0/R1/train.jsonl"],
                "stratified_test_per_round": 3,
                "isolated_cal_per_round": 3,
            }
            vocab = ("alpha", "bravo", "charlie", "delta", "echo", "foxtrot")
            with zipfile.ZipFile(anli_zip, "w") as zf:
                zf.writestr("anli_v1.0/README.txt", "ANLI README")
                for r_idx, r_tag in enumerate(("R1", "R2", "R3")):
                    shared_ctx = f"Shared upstream context paragraph for round {r_tag} leakage check."
                    dev_rows = [
                        {
                            "uid": f"{r_tag}_dev_leak",
                            "context": shared_ctx,
                            "hypothesis": f"Dev claim on shared context {r_tag}.",
                            "label": "e",
                        }
                    ]
                    test_rows = []
                    for c_idx, short_lbl in enumerate(("e", "c", "n")):
                        tok = vocab[c_idx]
                        r_tok = vocab[r_idx + 3]
                        dev_rows.append(
                            {
                                "uid": f"{r_tag}_dev_{short_lbl}",
                                "context": f"Clean calibration passage {r_tok} {tok} solar orbital telemetry {c_idx}.",
                                "hypothesis": f"Calibration hypothesis {r_tok} {tok} orbital check {c_idx}.",
                                "label": short_lbl,
                            }
                        )
                        test_rows.append(
                            {
                                "uid": f"{r_tag}_test_{short_lbl}",
                                "context": (
                                    shared_ctx
                                    if c_idx == 0
                                    else f"Held out test passage {r_tok} {tok} marine glacier bathymetry {c_idx}."
                                ),
                                "hypothesis": f"Held out test claim {r_tok} {tok} glacier survey {c_idx}.",
                                "label": short_lbl,
                            }
                        )
                    zf.writestr(
                        f"anli_v1.0/{r_tag}/dev.jsonl",
                        "\n".join(json.dumps(x) for x in dev_rows) + "\n",
                    )
                    zf.writestr(
                        f"anli_v1.0/{r_tag}/test.jsonl",
                        "\n".join(json.dumps(x) for x in test_rows) + "\n",
                    )

            anli_entries = convert_anli_archive(
                anli_zip,
                license_bytes=b"CC-BY-NC-4.0",
                output_dir=tmp_dir / "out_anli",
                source_cfg=anli_cfg,
                seed=7,
                acquisition_date_utc="2026-12-20T18:00:00Z",
            )
            isolated_entries = [
                e for e in anli_entries if e.get("split_pair_id") == "anli_all_rounds_isolated_eval"
            ]
            self.assertEqual(len(isolated_entries), 2)
            self.assertTrue(all(e["enforce_pair_split_isolation"] for e in isolated_entries))


if __name__ == "__main__":
    unittest.main()
