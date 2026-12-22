"""Deterministic, checksum-verified M1.3 dataset acquisition and preparation pipeline.

Responsibilities:
1. Download or verify pinned upstream benchmark artifacts against SHA-256 checksums
   declared in ``benchmarks/config/m1_3_dataset_sources.json``.
2. Enforce strict non-contamination and archive-safety boundaries:
   - Never open or extract ``MultiNLI train`` or ``ANLI train`` splits.
   - Validate ZIP member names against allowlists and block path traversal.
   - Purge temporary raw ``.zip`` archives containing training splits after conversion.
3. Convert MultiNLI validation splits and ANLI R1-R3 dev/test splits into validated
   9-field M1.3 ``general_benchmark`` JSONL datasets, recording exact upstream
   exclusions (no-consensus ``"-"`` labels and upstream exact duplicates) and
   deterministic stratified evaluation subsets.
4. Stage pinned RAGTruth raw artifacts and extract unreviewed single-passage QA
   candidate worksheets (``review_status="pending_human_review"``, ``gold_label=None``)
   without fabricating automatic NLI labels.
5. Seed an unreviewed ``veridoc_domain`` starter candidate worksheet across all 7
   target categories (``review_status="pending_human_review"``, ``gold_label=None``).
6. Write and verify ``benchmarks/datasets/dataset_manifest.json``.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re
import sys
from typing import Any
import zipfile

import httpx

SCRIPTS_DIR = Path(__file__).resolve().parent
BENCHMARKS_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from m1_3_dataset_validation import (  # noqa: E402
    compute_sha256,
    validate_annotation_file,
    validate_compiled_dataset_file,
    validate_dataset_manifest,
    validate_usable_text,
)
from nli_eval_metrics import (  # noqa: E402
    NEAR_DUPLICATE_JACCARD_THRESHOLD,
    NLI_LABELS,
    DatasetValidationError,
    LabelledNLIExample,
    load_json_file,
    normalize_text_for_dedup,
    validate_split_isolation,
    write_json_atomic,
)


DEFAULT_SOURCES_CONFIG = BENCHMARKS_ROOT / "config" / "m1_3_dataset_sources.json"
DEFAULT_DATASETS_ROOT = BENCHMARKS_ROOT / "datasets"
_ANLI_LABEL_MAP: Mapping[str, str] = {
    "e": "entailment",
    "n": "neutral",
    "c": "contradiction",
}
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


class DatasetAcquisitionError(RuntimeError):
    """Raised when download, checksum verification, archive safety, or conversion fails."""


def _ensure_verified_download(
    *,
    url: str,
    dest_path: Path,
    expected_sha256: str,
    expected_byte_size: int,
    timeout_seconds: float = 300.0,
) -> tuple[str, int]:
    """Reuse an existing file if its SHA-256 matches; otherwise stream-download and verify."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.is_file():
        existing_sha, existing_bytes = compute_sha256(dest_path)
        if existing_sha == expected_sha256 and existing_bytes == expected_byte_size:
            return existing_sha, existing_bytes
        dest_path.unlink()

    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    digest = hashlib.sha256()
    byte_count = 0
    try:
        with httpx.stream(
            "GET",
            url,
            follow_redirects=True,
            timeout=timeout_seconds,
        ) as response:
            response.raise_for_status()
            with part_path.open("wb") as handle:
                for chunk in response.iter_bytes(1024 * 512):
                    handle.write(chunk)
                    digest.update(chunk)
                    byte_count += len(chunk)
    except Exception as exc:
        part_path.unlink(missing_ok=True)
        raise DatasetAcquisitionError(f"Failed downloading {url!r}: {exc}") from exc

    actual_sha = digest.hexdigest()
    if byte_count != expected_byte_size:
        part_path.unlink(missing_ok=True)
        raise DatasetAcquisitionError(
            f"Byte-size mismatch for {url!r}: expected {expected_byte_size}, got {byte_count}."
        )
    if actual_sha != expected_sha256:
        part_path.unlink(missing_ok=True)
        raise DatasetAcquisitionError(
            f"SHA-256 mismatch for {url!r}: expected {expected_sha256}, got {actual_sha}."
        )
    part_path.replace(dest_path)
    return actual_sha, byte_count


def _validate_zip_member_name(
    member_name: str,
    *,
    allowed_members: frozenset[str],
    forbidden_members: frozenset[str],
) -> None:
    if (
        member_name.startswith("/")
        or member_name.startswith("\\")
        or "\\" in member_name
        or ":" in member_name
        or ".." in Path(member_name).parts
    ):
        raise DatasetAcquisitionError(
            f"Unsafe ZIP archive member path rejected: {member_name!r}."
        )
    if member_name in forbidden_members or "train" in member_name.casefold():
        raise DatasetAcquisitionError(
            f"Forbidden training/contaminated archive member blocked: {member_name!r}."
        )
    if member_name not in allowed_members:
        raise DatasetAcquisitionError(
            f"Archive member {member_name!r} is not in the explicit allowlist."
        )


def _write_examples_jsonl(path: Path, examples: Sequence[LabelledNLIExample]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="\n") as handle:
        for ex in examples:
            payload = {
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
            handle.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n")
    tmp_path.replace(path)


def _write_annotations_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), ensure_ascii=False, allow_nan=False) + "\n")
    tmp_path.replace(path)


def _word_tokens(text: str) -> frozenset[str]:
    return frozenset(re.findall(r"\w+", text.casefold()))


def _stratified_unique_source_sample(
    examples: Sequence[LabelledNLIExample],
    *,
    per_category_per_label: Mapping[tuple[str, str], int],
    seed: int,
) -> list[LabelledNLIExample]:
    """Deterministically sample examples across (category, label) strata with unique source_ids."""
    buckets: dict[tuple[str, str], list[LabelledNLIExample]] = defaultdict(list)
    for ex in sorted(examples, key=lambda item: item.example_id):
        buckets[(ex.category, ex.label)].append(ex)

    rng = random.Random(seed)
    used_sources: set[str] = set()
    used_premises: set[str] = set()
    used_hypotheses: set[str] = set()
    selected_token_sigs: list[tuple[frozenset[str], frozenset[str]]] = []
    selected: list[LabelledNLIExample] = []

    for key in sorted(per_category_per_label.keys()):
        target = per_category_per_label[key]
        pool = list(buckets.get(key, ()))
        rng.shuffle(pool)
        picked = 0
        for candidate in pool:
            norm_p = normalize_text_for_dedup(candidate.premise)
            norm_h = normalize_text_for_dedup(candidate.hypothesis)
            if (
                candidate.source_id in used_sources
                or norm_p in used_premises
                or norm_h in used_hypotheses
            ):
                continue
            cand_p_tok = _word_tokens(candidate.premise)
            cand_h_tok = _word_tokens(candidate.hypothesis)
            has_near_dup = False
            for sel_p_tok, sel_h_tok in selected_token_sigs:
                p_union = cand_p_tok | sel_p_tok
                p_sim = (len(cand_p_tok & sel_p_tok) / len(p_union)) if p_union else 1.0
                if p_sim < NEAR_DUPLICATE_JACCARD_THRESHOLD:
                    continue
                h_union = cand_h_tok | sel_h_tok
                h_sim = (len(cand_h_tok & sel_h_tok) / len(h_union)) if h_union else 1.0
                if h_sim >= NEAR_DUPLICATE_JACCARD_THRESHOLD:
                    has_near_dup = True
                    break
            if has_near_dup:
                continue
            selected.append(candidate)
            selected_token_sigs.append((cand_p_tok, cand_h_tok))
            used_sources.add(candidate.source_id)
            used_premises.add(norm_p)
            used_hypotheses.add(norm_h)
            picked += 1
            if picked == target:
                break
        if picked != target:
            raise DatasetAcquisitionError(
                f"Insufficient unique-source examples for stratum {key}: "
                f"needed {target}, found {picked}."
            )

    selected.sort(key=lambda item: item.example_id)
    return selected


def convert_multinli_archive(
    archive_path: Path,
    *,
    output_dir: Path,
    source_cfg: Mapping[str, Any],
    seed: int,
    acquisition_date_utc: str,
) -> list[dict[str, Any]]:
    """Extract only MultiNLI validation_matched and validation_mismatched into M1.3 JSONL."""
    allowed = frozenset(source_cfg["allowed_archive_members"])
    forbidden = frozenset(source_cfg["forbidden_archive_members"])
    per_stratum = int(source_cfg["stratified_per_genre_per_label"])
    archive_sha = str(source_cfg["archive_sha256"])

    manifest_entries: list[dict[str, Any]] = []
    split_specs = (
        (
            "multinli_1.0/multinli_1.0_dev_matched.jsonl",
            "matched",
            "multinli_validation_matched",
        ),
        (
            "multinli_1.0/multinli_1.0_dev_mismatched.jsonl",
            "mismatched",
            "multinli_validation_mismatched",
        ),
    )

    with zipfile.ZipFile(archive_path, "r") as zf:
        readme_member = "multinli_1.0/README.txt"
        _validate_zip_member_name(
            readme_member, allowed_members=allowed, forbidden_members=forbidden
        )
        readme_dest = output_dir / "raw_metadata" / "multinli_README.txt"
        readme_dest.parent.mkdir(parents=True, exist_ok=True)
        readme_dest.write_bytes(zf.read(readme_member))

        for member_name, short_tag, dataset_prefix in split_specs:
            _validate_zip_member_name(
                member_name, allowed_members=allowed, forbidden_members=forbidden
            )
            examples: list[LabelledNLIExample] = []
            seen_pairs: dict[tuple[str, str], tuple[str, str]] = {}
            no_consensus_count = 0
            duplicate_exclusions: list[dict[str, Any]] = []
            genres_seen: set[str] = set()

            with zf.open(member_name, "r") as handle:
                for line_no, raw_bytes in enumerate(handle, start=1):
                    line = raw_bytes.decode("utf-8").strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    gold = row["gold_label"]
                    if gold == "-":
                        no_consensus_count += 1
                        continue
                    if gold not in NLI_LABELS:
                        raise DatasetAcquisitionError(
                            f"{member_name}:{line_no}: unexpected gold_label {gold!r}."
                        )

                    pair_id = str(row["pairID"]).strip()
                    prompt_id = str(row["promptID"]).strip()
                    genre = str(row["genre"]).strip()
                    genres_seen.add(genre)
                    premise = row["sentence1"]
                    hypothesis = row["sentence2"]

                    norm_premise = normalize_text_for_dedup(premise)
                    norm_pair = (
                        norm_premise,
                        normalize_text_for_dedup(hypothesis),
                    )
                    if norm_pair in seen_pairs:
                        first_id, first_label = seen_pairs[norm_pair]
                        if first_label != gold:
                            raise DatasetAcquisitionError(
                                f"{member_name}:{line_no}: conflicting gold labels on duplicate "
                                f"pair {pair_id!r} ({gold!r}) vs {first_id!r} ({first_label!r})."
                            )
                        duplicate_exclusions.append(
                            {
                                "line_no": line_no,
                                "excluded_pair_id": pair_id,
                                "retained_pair_id": first_id,
                                "gold_label": gold,
                            }
                        )
                        continue
                    seen_pairs[norm_pair] = (pair_id, gold)

                    # Upstream MultiNLI dev_mismatched reuses 27 pairID/promptID values across
                    # unrelated OUP passages; include 1-based JSONL line number and premise hash
                    # so every distinct passage and example has a deterministic, collision-free ID.
                    premise_hash = hashlib.sha256(norm_premise.encode("utf-8")).hexdigest()[:12]
                    examples.append(
                        LabelledNLIExample(
                            example_id=f"mnli_{short_tag}_L{line_no:05d}_{pair_id}",
                            track="general_benchmark",
                            split="held_out_test",
                            source_id=f"mnli_prompt_{prompt_id}_{premise_hash}",
                            category=f"mnli_{genre}",
                            premise=premise,
                            hypothesis=hypothesis,
                            label=gold,
                            provenance=f"multinli_1.0:dev_{short_tag}",
                        )
                    )

            full_rel = Path("general_benchmark") / f"{dataset_prefix}_full.jsonl"
            full_path = output_dir / full_rel
            _write_examples_jsonl(full_path, examples)
            _, full_meta = validate_compiled_dataset_file(
                full_path,
                expected_track="general_benchmark",
                expected_split="held_out_test",
            )
            manifest_entries.append(
                {
                    "dataset_id": f"{dataset_prefix}_full",
                    "artifact_role": "compiled_evaluation_split",
                    "human_review_status": "peer_reviewed_public_benchmark",
                    "track": "general_benchmark",
                    "split": "held_out_test",
                    "local_path": full_rel.as_posix(),
                    "sha256": full_meta["sha256"],
                    "byte_size": full_meta["byte_size"],
                    "sample_count": full_meta["sample_count"],
                    "unique_source_count": full_meta["unique_source_count"],
                    "label_counts": full_meta["label_counts"],
                    "category_counts": full_meta["category_counts"],
                    "source_name": source_cfg["source_name"],
                    "source_url": source_cfg["archive_url"],
                    "pinned_revision": source_cfg["pinned_revision"],
                    "upstream_archive_sha256": archive_sha,
                    "license": source_cfg["license"],
                    "commercial_use_permitted": source_cfg["commercial_use_permitted"],
                    "training_contamination_status": source_cfg[
                        "training_contamination_status"
                    ],
                    "permitted_usage": source_cfg["permitted_usage"],
                    "acquisition_date_utc": acquisition_date_utc,
                    "sampling": {"is_subsampled": False, "seed": None},
                    "upstream_exclusions": {
                        "no_consensus_gold_label_dash_count": no_consensus_count,
                        "exact_duplicate_pair_exclusions": duplicate_exclusions,
                    },
                }
            )

            strata = {
                (f"mnli_{genre}", label): per_stratum
                for genre in sorted(genres_seen)
                for label in NLI_LABELS
            }
            strat_examples = _stratified_unique_source_sample(
                examples,
                per_category_per_label=strata,
                seed=seed,
            )
            strat_count = len(strat_examples)
            strat_rel = (
                Path("general_benchmark") / f"{dataset_prefix}_strat{strat_count}.jsonl"
            )
            strat_path = output_dir / strat_rel
            _write_examples_jsonl(strat_path, strat_examples)
            _, strat_meta = validate_compiled_dataset_file(
                strat_path,
                expected_track="general_benchmark",
                expected_split="held_out_test",
            )
            manifest_entries.append(
                {
                    "dataset_id": f"{dataset_prefix}_strat{strat_count}",
                    "artifact_role": "compiled_evaluation_split",
                    "human_review_status": "peer_reviewed_public_benchmark",
                    "track": "general_benchmark",
                    "split": "held_out_test",
                    "local_path": strat_rel.as_posix(),
                    "sha256": strat_meta["sha256"],
                    "byte_size": strat_meta["byte_size"],
                    "sample_count": strat_meta["sample_count"],
                    "unique_source_count": strat_meta["unique_source_count"],
                    "label_counts": strat_meta["label_counts"],
                    "category_counts": strat_meta["category_counts"],
                    "source_name": source_cfg["source_name"],
                    "source_url": source_cfg["archive_url"],
                    "pinned_revision": source_cfg["pinned_revision"],
                    "upstream_archive_sha256": archive_sha,
                    "license": source_cfg["license"],
                    "commercial_use_permitted": source_cfg["commercial_use_permitted"],
                    "training_contamination_status": source_cfg[
                        "training_contamination_status"
                    ],
                    "permitted_usage": source_cfg["permitted_usage"],
                    "acquisition_date_utc": acquisition_date_utc,
                    "sampling": {
                        "is_subsampled": True,
                        "seed": seed,
                        "per_genre_per_label": per_stratum,
                        "unique_prompt_sources_enforced": True,
                    },
                    "upstream_exclusions": {
                        "sampled_from_dataset_id": f"{dataset_prefix}_full",
                    },
                }
            )

    return manifest_entries


def _context_source_id(context_text: str) -> str:
    norm = normalize_text_for_dedup(context_text)
    digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]
    return f"anli_ctx_{digest}"


def _filter_dev_disjoint_from_test(
    dev_examples: Sequence[LabelledNLIExample],
    test_examples: Sequence[LabelledNLIExample],
) -> tuple[list[LabelledNLIExample], dict[str, int]]:
    """Filter dev examples so zero source, premise, hypothesis, or near-duplicate leaks into test."""
    test_sources = {ex.source_id for ex in test_examples}
    test_premises = {normalize_text_for_dedup(ex.premise) for ex in test_examples}
    test_hypotheses = {normalize_text_for_dedup(ex.hypothesis) for ex in test_examples}
    test_token_sigs = [
        (
            frozenset(re.findall(r"\w+", ex.premise.casefold())),
            frozenset(re.findall(r"\w+", ex.hypothesis.casefold())),
        )
        for ex in test_examples
    ]

    removed_source_or_premise = 0
    removed_hypothesis = 0
    removed_near_dup = 0
    clean_dev: list[LabelledNLIExample] = []

    for ex in dev_examples:
        norm_p = normalize_text_for_dedup(ex.premise)
        norm_h = normalize_text_for_dedup(ex.hypothesis)
        if ex.source_id in test_sources or norm_p in test_premises:
            removed_source_or_premise += 1
            continue
        if norm_h in test_hypotheses:
            removed_hypothesis += 1
            continue

        p_tokens = frozenset(re.findall(r"\w+", ex.premise.casefold()))
        h_tokens = frozenset(re.findall(r"\w+", ex.hypothesis.casefold()))
        is_near = False
        for tp, th in test_token_sigs:
            p_union = p_tokens | tp
            if not p_union or (len(p_tokens & tp) / len(p_union)) < NEAR_DUPLICATE_JACCARD_THRESHOLD:
                continue
            h_union = h_tokens | th
            if h_union and (len(h_tokens & th) / len(h_union)) >= NEAR_DUPLICATE_JACCARD_THRESHOLD:
                is_near = True
                break
        if is_near:
            removed_near_dup += 1
            continue
        clean_dev.append(ex)

    return clean_dev, {
        "removed_shared_context_count": removed_source_or_premise,
        "removed_shared_hypothesis_count": removed_hypothesis,
        "removed_near_duplicate_count": removed_near_dup,
    }


def convert_anli_archive(
    archive_path: Path,
    *,
    license_bytes: bytes,
    output_dir: Path,
    source_cfg: Mapping[str, Any],
    seed: int,
    acquisition_date_utc: str,
) -> list[dict[str, Any]]:
    """Extract ANLI R1-R3 dev/test splits (never train) and build isolated evaluation pairs."""
    allowed = frozenset(source_cfg["allowed_archive_members"])
    forbidden = frozenset(source_cfg["forbidden_archive_members"])
    archive_sha = str(source_cfg["archive_sha256"])
    test_per_round = int(source_cfg["stratified_test_per_round"])
    cal_per_round = int(source_cfg["isolated_cal_per_round"])

    meta_dir = output_dir / "raw_metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)
    (meta_dir / "anli_LICENSE.txt").write_bytes(license_bytes)

    manifest_entries: list[dict[str, Any]] = []
    all_full_dev: list[LabelledNLIExample] = []
    all_full_test: list[LabelledNLIExample] = []

    with zipfile.ZipFile(archive_path, "r") as zf:
        readme_member = "anli_v1.0/README.txt"
        _validate_zip_member_name(
            readme_member, allowed_members=allowed, forbidden_members=forbidden
        )
        (meta_dir / "anli_README.txt").write_bytes(zf.read(readme_member))

        for round_upper in ("R1", "R2", "R3"):
            round_lower = round_upper.lower()
            round_examples: dict[str, list[LabelledNLIExample]] = {}
            for raw_split, m13_split in (("dev", "calibration"), ("test", "held_out_test")):
                member = f"anli_v1.0/{round_upper}/{raw_split}.jsonl"
                _validate_zip_member_name(
                    member, allowed_members=allowed, forbidden_members=forbidden
                )
                parsed: list[LabelledNLIExample] = []
                with zf.open(member, "r") as handle:
                    for line_no, raw_bytes in enumerate(handle, start=1):
                        line = raw_bytes.decode("utf-8").strip()
                        if not line:
                            continue
                        row = json.loads(line)
                        raw_lbl = row["label"]
                        if raw_lbl not in _ANLI_LABEL_MAP:
                            raise DatasetAcquisitionError(
                                f"{member}:{line_no}: invalid ANLI label {raw_lbl!r}."
                            )
                        uid = str(row["uid"]).strip()
                        context = row["context"]
                        hypothesis = row["hypothesis"]
                        parsed.append(
                            LabelledNLIExample(
                                example_id=f"anli_{round_lower}_{raw_split}_{uid}",
                                track="general_benchmark",
                                split=m13_split,
                                source_id=_context_source_id(context),
                                category=f"anli_{round_lower}",
                                premise=context,
                                hypothesis=hypothesis,
                                label=_ANLI_LABEL_MAP[raw_lbl],
                                provenance=f"anli_v1.0:{round_upper}_{raw_split}",
                            )
                        )
                round_examples[raw_split] = parsed

            shared_contexts = len(
                {ex.source_id for ex in round_examples["dev"]}
                & {ex.source_id for ex in round_examples["test"]}
            )
            all_full_dev.extend(round_examples["dev"])
            all_full_test.extend(round_examples["test"])

            for raw_split, m13_split in (("dev", "calibration"), ("test", "held_out_test")):
                rel_path = (
                    Path("general_benchmark") / f"anli_{round_lower}_{raw_split}_full.jsonl"
                )
                out_path = output_dir / rel_path
                _write_examples_jsonl(out_path, round_examples[raw_split])
                _, meta = validate_compiled_dataset_file(
                    out_path,
                    expected_track="general_benchmark",
                    expected_split=m13_split,
                )
                manifest_entries.append(
                    {
                        "dataset_id": f"anli_{round_lower}_{raw_split}_full",
                        "artifact_role": "compiled_evaluation_split",
                        "human_review_status": "peer_reviewed_public_benchmark",
                        "track": "general_benchmark",
                        "split": m13_split,
                        "split_pair_id": f"anli_{round_lower}_upstream_full",
                        "enforce_pair_split_isolation": False,
                        "local_path": rel_path.as_posix(),
                        "sha256": meta["sha256"],
                        "byte_size": meta["byte_size"],
                        "sample_count": meta["sample_count"],
                        "unique_source_count": meta["unique_source_count"],
                        "label_counts": meta["label_counts"],
                        "category_counts": meta["category_counts"],
                        "source_name": source_cfg["source_name"],
                        "source_url": source_cfg["archive_url"],
                        "pinned_revision": source_cfg["pinned_revision"],
                        "upstream_archive_sha256": archive_sha,
                        "license": source_cfg["license"],
                        "commercial_use_permitted": source_cfg["commercial_use_permitted"],
                        "training_contamination_status": source_cfg[
                            "training_contamination_status"
                        ],
                        "permitted_usage": source_cfg["permitted_usage"],
                        "acquisition_date_utc": acquisition_date_utc,
                        "sampling": {"is_subsampled": False, "seed": None},
                        "upstream_cross_split_overlap": {
                            "dev_vs_test_shared_context_sources": shared_contexts,
                            "note": (
                                "Official ANLI dev and test splits share context paragraphs upstream; "
                                "evaluate full test splits standalone or use the context-isolated pair."
                            ),
                        },
                    }
                )

    # 1. Unbiased stratified sample of official ANLI R1-R3 test splits (sampled blindly from test).
    test_strata: dict[tuple[str, str], int] = {}
    for round_tag in ("anli_r1", "anli_r2", "anli_r3"):
        base_q, rem = divmod(test_per_round, len(NLI_LABELS))
        for idx, lbl in enumerate(NLI_LABELS):
            test_strata[(round_tag, lbl)] = base_q + (1 if idx < rem else 0)

    strat_test = _stratified_unique_source_sample(
        all_full_test,
        per_category_per_label=test_strata,
        seed=seed,
    )

    # 2. Context-disjoint calibration sample from ANLI R1-R3 dev splits (filtering dev against full test).
    disjoint_dev_pool, removal_stats = _filter_dev_disjoint_from_test(
        all_full_dev,
        all_full_test,
    )
    cal_strata: dict[tuple[str, str], int] = {}
    for round_tag in ("anli_r1", "anli_r2", "anli_r3"):
        base_q, rem = divmod(cal_per_round, len(NLI_LABELS))
        for idx, lbl in enumerate(NLI_LABELS):
            cal_strata[(round_tag, lbl)] = base_q + (1 if idx < rem else 0)

    isolated_cal = _stratified_unique_source_sample(
        disjoint_dev_pool,
        per_category_per_label=cal_strata,
        seed=seed + 1,
    )
    validate_split_isolation(isolated_cal, strat_test)

    for ds_id, m13_split, items, extra_sampling in (
        (
            f"anli_all_rounds_dev_isolated_cal{len(isolated_cal)}",
            "calibration",
            isolated_cal,
            {
                "is_subsampled": True,
                "seed": seed + 1,
                "per_round_count": cal_per_round,
                "dev_leakage_filter_against_full_test": removal_stats,
            },
        ),
        (
            f"anli_all_rounds_test_strat{len(strat_test)}",
            "held_out_test",
            strat_test,
            {
                "is_subsampled": True,
                "seed": seed,
                "per_round_count": test_per_round,
                "unbiased_blind_test_stratification": True,
            },
        ),
    ):
        rel_path = Path("general_benchmark") / f"{ds_id}.jsonl"
        out_path = output_dir / rel_path
        _write_examples_jsonl(out_path, items)
        _, meta = validate_compiled_dataset_file(
            out_path,
            expected_track="general_benchmark",
            expected_split=m13_split,
        )
        manifest_entries.append(
            {
                "dataset_id": ds_id,
                "artifact_role": "compiled_evaluation_split",
                "human_review_status": "peer_reviewed_public_benchmark",
                "track": "general_benchmark",
                "split": m13_split,
                "split_pair_id": "anli_all_rounds_isolated_eval",
                "enforce_pair_split_isolation": True,
                "local_path": rel_path.as_posix(),
                "sha256": meta["sha256"],
                "byte_size": meta["byte_size"],
                "sample_count": meta["sample_count"],
                "unique_source_count": meta["unique_source_count"],
                "label_counts": meta["label_counts"],
                "category_counts": meta["category_counts"],
                "source_name": source_cfg["source_name"],
                "source_url": source_cfg["archive_url"],
                "pinned_revision": source_cfg["pinned_revision"],
                "upstream_archive_sha256": archive_sha,
                "license": source_cfg["license"],
                "commercial_use_permitted": source_cfg["commercial_use_permitted"],
                "training_contamination_status": source_cfg["training_contamination_status"],
                "permitted_usage": source_cfg["permitted_usage"],
                "acquisition_date_utc": acquisition_date_utc,
                "sampling": extra_sampling,
            }
        )

    return manifest_entries


def prepare_ragtruth_diagnostic_candidates(
    *,
    raw_dir: Path,
    output_dir: Path,
    source_cfg: Mapping[str, Any],
    seed: int,
    acquisition_date_utc: str,
) -> list[dict[str, Any]]:
    """Verify raw RAGTruth files and stage unreviewed single-claim QA diagnostic candidates."""
    manifest_entries: list[dict[str, Any]] = []
    files_cfg = source_cfg["files"]

    for fname in ("LICENSE", "source_info.jsonl", "response.jsonl"):
        fmeta = files_cfg[fname]
        rel_path = Path("raw_reference") / "ragtruth" / fname
        dest_path = output_dir / rel_path
        src_cached = raw_dir / "ragtruth" / fname
        if src_cached.is_file() and not dest_path.is_file():
            sha, sz = compute_sha256(src_cached)
            if sha == fmeta["sha256"] and sz == fmeta["byte_size"]:
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                src_cached.replace(dest_path)
        actual_sha, actual_sz = _ensure_verified_download(
            url=fmeta["url"],
            dest_path=dest_path,
            expected_sha256=fmeta["sha256"],
            expected_byte_size=int(fmeta["byte_size"]),
        )
        manifest_entries.append(
            {
                "dataset_id": f"ragtruth_raw_{fname.replace('.', '_')}",
                "artifact_role": "raw_reference_only",
                "human_review_status": "raw_unconverted",
                "local_path": rel_path.as_posix(),
                "sha256": actual_sha,
                "byte_size": actual_sz,
                "source_name": source_cfg["source_name"],
                "source_url": fmeta["url"],
                "pinned_revision": source_cfg["pinned_revision"],
                "upstream_archive_sha256": actual_sha,
                "license": source_cfg["license"],
                "commercial_use_permitted": source_cfg["commercial_use_permitted"],
                "training_contamination_status": source_cfg["training_contamination_status"],
                "permitted_usage": source_cfg["permitted_usage"],
                "acquisition_date_utc": acquisition_date_utc,
            }
        )

    # Deterministically stage bounded-length QA test candidates WITHOUT auto-assigning gold_label.
    qa_sources: dict[str, dict[str, Any]] = {}
    src_info_path = output_dir / "raw_reference" / "ragtruth" / "source_info.jsonl"
    with src_info_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("task_type") != "QA":
                continue
            info_obj = row.get("source_info")
            if not isinstance(info_obj, dict):
                continue
            passages = str(info_obj.get("passages", ""))
            if not passages.strip() or len(passages) > 950:
                continue
            try:
                validate_usable_text(
                    passages,
                    field_name="premise",
                    location=f"ragtruth_src:{row['source_id']}",
                    reject_c1_controls=True,
                )
            except DatasetValidationError:
                continue
            qa_sources[str(row["source_id"])] = {
                "passages": passages,
                "upstream_source": str(row.get("source", "QA")),
            }

    candidates_by_source: dict[str, dict[str, Any]] = {}
    resp_path = output_dir / "raw_reference" / "ragtruth" / "response.jsonl"
    with resp_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            sid = str(row.get("source_id", ""))
            if row.get("split") != "test" or row.get("quality") != "good" or sid not in qa_sources:
                continue
            if sid in candidates_by_source:
                continue
            resp_text = str(row.get("response", "")).strip()
            sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(resp_text) if s.strip()]
            chosen_claim: str | None = None
            for sent in sentences:
                if 30 <= len(sent) <= 240:
                    try:
                        validate_usable_text(
                            sent,
                            field_name="hypothesis",
                            location=f"ragtruth_resp:{row['id']}",
                            reject_c1_controls=True,
                        )
                    except DatasetValidationError:
                        continue
                    chosen_claim = sent
                    break
            if chosen_claim is None:
                continue
            span_types = sorted(
                {
                    str(lbl.get("label_type", ""))
                    for lbl in (row.get("labels") or [])
                    if isinstance(lbl, dict) and lbl.get("label_type")
                }
            )
            hint = (
                f"Upstream RAGTruth response span tags: {span_types}"
                if span_types
                else "Upstream RAGTruth response had zero hallucination span tags (verify single-passage entailment vs neutral)."
            )
            candidates_by_source[sid] = {
                "response_id": str(row["id"]),
                "model": str(row.get("model", "unknown")),
                "premise": qa_sources[sid]["passages"],
                "hypothesis": chosen_claim,
                "upstream_source": qa_sources[sid]["upstream_source"],
                "hint": hint,
            }

    limit = int(source_cfg["candidate_sample_limit"])
    ordered_sids = sorted(candidates_by_source.keys())
    rng = random.Random(seed)
    rng.shuffle(ordered_sids)
    picked_sids = sorted(ordered_sids[: min(limit, len(ordered_sids))])
    cal_cutoff = max(1, int(round(len(picked_sids) * 0.4)))

    worksheet_rows: list[dict[str, Any]] = []
    for idx, sid in enumerate(picked_sids):
        item = candidates_by_source[sid]
        split = "calibration" if idx < cal_cutoff else "held_out_test"
        worksheet_rows.append(
            {
                "example_id": f"ragtruth_qa_cand_{item['response_id']}",
                "track": "supplementary_diagnostic",
                "split": split,
                "source_id": f"ragtruth_src_{sid}",
                "category": "ragtruth_single_passage_qa",
                "premise": item["premise"],
                "hypothesis": item["hypothesis"],
                "gold_label": None,
                "review_status": "pending_human_review",
                "candidate_origin": f"ragtruth_test_qa:{item['model']}",
                "source_license": "MIT-annotations-over-MS-MARCO-research-only",
                "source_locator": f"ParticleMedia/RAGTruth:source_id={sid}:response_id={item['response_id']}",
                "reviewer_id": None,
                "reviewed_at_utc": None,
                "review_notes": item["hint"],
            }
        )

    ws_rel = Path("supplementary_diagnostic") / "ragtruth_qa_candidates.annotations.jsonl"
    ws_path = output_dir / ws_rel
    _write_annotations_jsonl(ws_path, worksheet_rows)
    _, ws_summary = validate_annotation_file(ws_path, require_complete=False)
    manifest_entries.append(
        {
            "dataset_id": "ragtruth_qa_candidates_v1",
            "artifact_role": "annotation_worksheet",
            "human_review_status": "pending_human_review",
            "track": "supplementary_diagnostic",
            "local_path": ws_rel.as_posix(),
            "sha256": ws_summary["sha256"],
            "byte_size": ws_summary["byte_size"],
            "total_records": ws_summary["total_records"],
            "review_status_counts": ws_summary["review_status_counts"],
            "source_name": source_cfg["source_name"],
            "source_url": files_cfg["response.jsonl"]["url"],
            "pinned_revision": source_cfg["pinned_revision"],
            "upstream_archive_sha256": files_cfg["response.jsonl"]["sha256"],
            "license": source_cfg["license"],
            "commercial_use_permitted": source_cfg["commercial_use_permitted"],
            "training_contamination_status": source_cfg["training_contamination_status"],
            "permitted_usage": source_cfg["permitted_usage"],
            "acquisition_date_utc": acquisition_date_utc,
        }
    )
    return manifest_entries


def seed_veridoc_candidate_worksheet(
    *,
    output_dir: Path,
    acquisition_date_utc: str,
) -> dict[str, Any]:
    """Create a source-disjoint, unreviewed veridoc_domain starter worksheet across all 7 categories.

    Every row is explicitly staged with ``gold_label=None`` and
    ``review_status="pending_human_review"`` so AI-authored candidates can never
    masquerade as human-verified evaluation ground truth.
    """
    specs = (
        # Calibration sources (7 distinct sources across the 7 target categories)
        (
            "vd_cal_cand_0001",
            "calibration",
            "vd_src_cal_01",
            "direct_support",
            "Section 3.1 (Snapshot Retention): Automated PostgreSQL base backups run every 24 hours at 02:00 UTC and are retained in encrypted object storage for 35 calendar days.",
            "Automated PostgreSQL base backups are kept in encrypted object storage for 35 calendar days.",
            "Candidate targets direct_support (verify entailment).",
        ),
        (
            "vd_cal_cand_0002",
            "calibration",
            "vd_src_cal_02",
            "paraphrase_support",
            "Because the lithium-iron-phosphate battery pack exceeded 58 degrees Celsius during fast charging, the thermal controller opened the main contactor.",
            "The main contactor was opened by the thermal controller after the lithium-iron-phosphate pack temperature rose above 58 degrees Celsius during fast charging.",
            "Candidate targets paraphrase_support (verify active-to-passive paraphrase entailment).",
        ),
        (
            "vd_cal_cand_0003",
            "calibration",
            "vd_src_cal_03",
            "numeric_date_mismatch",
            "In Q3 2025, the regional desalination facility produced 14.6 million cubic meters of potable water at an energy intensity of 3.4 kWh per cubic meter.",
            "The regional desalination facility produced 24.6 million cubic meters of potable water in Q3 2025.",
            "Candidate targets numeric_date_mismatch (14.6M vs 24.6M).",
        ),
        (
            "vd_cal_cand_0004",
            "calibration",
            "vd_src_cal_04",
            "entity_negation_mismatch",
            "External gRPC reflection endpoints are disabled in all production Kubernetes namespaces by the admission webhook.",
            "Production Kubernetes namespaces enable external gRPC reflection endpoints by default.",
            "Candidate targets entity_negation_mismatch (disabled vs enabled).",
        ),
        (
            "vd_cal_cand_0005",
            "calibration",
            "vd_src_cal_05",
            "high_overlap_neutral",
            "The 2024 municipal transit upgrade replaced legacy diesel buses on Route 18 with twelve battery-electric articulated coaches.",
            "Replacing legacy diesel buses on Route 18 with twelve battery-electric coaches reduced weekday operating costs by 22 percent in 2024.",
            "Candidate targets high_overlap_neutral (cost reduction unstated).",
        ),
        (
            "vd_cal_cand_0006",
            "calibration",
            "vd_src_cal_06",
            "extrinsic_hallucination",
            "Each optical ground terminal uses a 70-centimeter Ritchey-Chretien telescope mounted inside an automated weather dome.",
            "The optical ground terminal dome was manufactured in Munich and certified to ISO 14644 cleanroom standards.",
            "Candidate targets extrinsic_hallucination (manufacturer and ISO certification absent).",
        ),
        (
            "vd_cal_cand_0007",
            "calibration",
            "vd_src_cal_07",
            "quantifier_hedge_shift",
            "In the pilot usability study, several clinicians noted that dark-mode tables improved chart readability during night shifts.",
            "Every clinician in the pilot usability study reported improved chart readability from dark-mode tables during night shifts.",
            "Candidate targets quantifier_hedge_shift ('several' strengthened to 'every').",
        ),
        # Held-out test sources (7 distinct sources disjoint from calibration)
        (
            "vd_test_cand_0001",
            "held_out_test",
            "vd_src_test_01",
            "direct_support",
            "Rule 8.4: Upload payloads larger than 10 MiB are rejected by the ingestion gateway with HTTP status 413.",
            "The ingestion gateway rejects upload payloads exceeding 10 MiB with HTTP status 413.",
            "Candidate targets direct_support (verify entailment).",
        ),
        (
            "vd_test_cand_0002",
            "held_out_test",
            "vd_src_test_02",
            "paraphrase_support",
            "Until both cryptographic hardware tokens sign the release manifest, the firmware deployment pipeline remains locked.",
            "The firmware deployment pipeline stays locked unless the release manifest has been signed by both cryptographic hardware tokens.",
            "Candidate targets paraphrase_support (verify conditional equivalence).",
        ),
        (
            "vd_test_cand_0003",
            "held_out_test",
            "vd_src_test_03",
            "numeric_date_mismatch",
            "Cohort A received 150 milligrams of the oral inhibitor twice daily over a 16-week observation period.",
            "Cohort A was given 350 milligrams of the oral inhibitor twice daily during the 16-week observation period.",
            "Candidate targets numeric_date_mismatch (150 mg vs 350 mg).",
        ),
        (
            "vd_test_cand_0004",
            "held_out_test",
            "vd_src_test_04",
            "entity_negation_mismatch",
            "Archived telemetry records store only hashed session identifiers and exclude raw client IPv4 addresses.",
            "Archived telemetry records retain raw client IPv4 addresses alongside session identifiers.",
            "Candidate targets entity_negation_mismatch (exclude vs retain).",
        ),
        (
            "vd_test_cand_0005",
            "held_out_test",
            "vd_src_test_05",
            "high_overlap_neutral",
            "During the January maintenance window, database administrators migrated the billing ledger from magnetic storage to NVMe RAID arrays.",
            "Migrating the billing ledger to NVMe RAID arrays during the January maintenance window eliminated checkout timeouts.",
            "Candidate targets high_overlap_neutral (checkout timeout impact unstated).",
        ),
        (
            "vd_test_cand_0006",
            "held_out_test",
            "vd_src_test_06",
            "extrinsic_hallucination",
            "The wetland restoration parcel covers 480 hectares along the lower estuary tidal flats.",
            "Acoustic bird monitors installed across the restoration parcel recorded 64 migratory species in spring.",
            "Candidate targets extrinsic_hallucination (acoustic bird monitors absent from chunk).",
        ),
        (
            "vd_test_cand_0007",
            "held_out_test",
            "vd_src_test_07",
            "quantifier_hedge_shift",
            "Preliminary wind-tunnel measurements indicate the revised winglet profile may reduce cruise drag at Mach 0.78.",
            "Wind-tunnel measurements prove the revised winglet profile always reduces drag across all flight regimes.",
            "Candidate targets quantifier_hedge_shift ('may ... at Mach 0.78' -> 'prove ... always ... all flight regimes').",
        ),
    )

    rows = [
        {
            "example_id": ex_id,
            "track": "veridoc_domain",
            "split": split,
            "source_id": src_id,
            "category": cat,
            "premise": premise,
            "hypothesis": hypothesis,
            "gold_label": None,
            "review_status": "pending_human_review",
            "candidate_origin": "ai_assisted_candidate",
            "source_license": "CC0-1.0-synthetic-technical-seed",
            "source_locator": f"veridoc_seed_v1:{src_id}",
            "reviewer_id": None,
            "reviewed_at_utc": None,
            "review_notes": note,
        }
        for ex_id, split, src_id, cat, premise, hypothesis, note in specs
    ]

    ws_rel = Path("veridoc_domain") / "veridoc_candidates_v1.annotations.jsonl"
    ws_path = output_dir / ws_rel
    _write_annotations_jsonl(ws_path, rows)
    _, ws_summary = validate_annotation_file(ws_path, require_complete=False)
    return {
        "dataset_id": "veridoc_domain_candidates_v1",
        "artifact_role": "annotation_worksheet",
        "human_review_status": "pending_human_review",
        "track": "veridoc_domain",
        "local_path": ws_rel.as_posix(),
        "sha256": ws_summary["sha256"],
        "byte_size": ws_summary["byte_size"],
        "total_records": ws_summary["total_records"],
        "review_status_counts": ws_summary["review_status_counts"],
        "source_name": "VeriDoc M1.3 Unreviewed Domain Candidate Seed Worksheet",
        "source_url": "local://benchmarks/VERIDOC_ANNOTATION_GUIDE.md",
        "pinned_revision": "veridoc_annotation_seed_v1",
        "upstream_archive_sha256": None,
        "license": "CC0-1.0",
        "commercial_use_permitted": True,
        "training_contamination_status": "clean_unreviewed_domain_candidates",
        "permitted_usage": "Unreviewed candidate worksheet ONLY. Must undergo human review and explicit gold_label approval before compilation into evaluation splits.",
        "acquisition_date_utc": acquisition_date_utc,
    }


def run_acquisition_pipeline(
    *,
    sources_config_path: Path = DEFAULT_SOURCES_CONFIG,
    datasets_root: Path = DEFAULT_DATASETS_ROOT,
    purge_raw_archives: bool = True,
) -> dict[str, Any]:
    """Execute end-to-end checksum-verified dataset preparation and manifest validation."""
    cfg = load_json_file(sources_config_path)
    seed = int(cfg["deterministic_sampling_seed"])
    sources = cfg["sources"]
    now_utc = datetime.now(timezone.utc).isoformat()
    raw_dir = datasets_root / "_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    artifacts: list[dict[str, Any]] = []

    # 1. MultiNLI v1.0 (validation_matched & validation_mismatched ONLY; train blocked).
    mnli_cfg = sources["multinli_v1_0"]
    mnli_zip = raw_dir / "multinli_1.0.zip"
    _ensure_verified_download(
        url=mnli_cfg["archive_url"],
        dest_path=mnli_zip,
        expected_sha256=mnli_cfg["archive_sha256"],
        expected_byte_size=int(mnli_cfg["archive_byte_size"]),
    )
    artifacts.extend(
        convert_multinli_archive(
            mnli_zip,
            output_dir=datasets_root,
            source_cfg=mnli_cfg,
            seed=seed,
            acquisition_date_utc=now_utc,
        )
    )
    if purge_raw_archives:
        mnli_zip.unlink(missing_ok=True)

    # 2. ANLI v1.0 (R1-R3 dev & test ONLY; train blocked; CC-BY-NC-4.0 local-only).
    anli_cfg = sources["anli_v1_0"]
    anli_zip = raw_dir / "anli_v1.0.zip"
    _ensure_verified_download(
        url=anli_cfg["archive_url"],
        dest_path=anli_zip,
        expected_sha256=anli_cfg["archive_sha256"],
        expected_byte_size=int(anli_cfg["archive_byte_size"]),
    )
    anli_lic_path = raw_dir / "anli_LICENSE"
    _ensure_verified_download(
        url=anli_cfg["license_url"],
        dest_path=anli_lic_path,
        expected_sha256=anli_cfg["license_sha256"],
        expected_byte_size=int(anli_cfg["license_byte_size"]),
    )
    anli_license_bytes = anli_lic_path.read_bytes()
    artifacts.extend(
        convert_anli_archive(
            anli_zip,
            license_bytes=anli_license_bytes,
            output_dir=datasets_root,
            source_cfg=anli_cfg,
            seed=seed,
            acquisition_date_utc=now_utc,
        )
    )
    if purge_raw_archives:
        anli_zip.unlink(missing_ok=True)
        anli_lic_path.unlink(missing_ok=True)

    # 3. RAGTruth (raw pinned artifacts + unreviewed single-claim QA candidate worksheet).
    rag_cfg = sources["ragtruth"]
    artifacts.extend(
        prepare_ragtruth_diagnostic_candidates(
            raw_dir=raw_dir,
            output_dir=datasets_root,
            source_cfg=rag_cfg,
            seed=seed,
            acquisition_date_utc=now_utc,
        )
    )
    if purge_raw_archives and raw_dir.exists():
        # Clean up temporary staging folder once raw_reference and compiled outputs are verified.
        for leftover in sorted(raw_dir.rglob("*"), reverse=True):
            if leftover.is_file():
                leftover.unlink()
            elif leftover.is_dir():
                leftover.rmdir()
        raw_dir.rmdir()

    # 4. VeriDoc-domain unreviewed candidate seed worksheet across all 7 categories.
    artifacts.append(
        seed_veridoc_candidate_worksheet(
            output_dir=datasets_root,
            acquisition_date_utc=now_utc,
        )
    )

    manifest = {
        "schema_version": 1,
        "generated_at_utc": now_utc,
        "deterministic_sampling_seed": seed,
        "raw_training_archives_purged": purge_raw_archives,
        "artifacts": artifacts,
    }
    manifest_path = datasets_root / "dataset_manifest.json"
    write_json_atomic(manifest_path, manifest)

    verification = validate_dataset_manifest(
        manifest_path,
        datasets_root=datasets_root,
    )
    return {
        "manifest_path": str(manifest_path),
        "verified_artifact_count": verification["verified_artifact_count"],
        "pair_isolation_results": verification["pair_isolation_results"],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Acquire, convert, and checksum-lock M1.3 evaluation datasets locally."
    )
    parser.add_argument(
        "--sources-config",
        type=Path,
        default=DEFAULT_SOURCES_CONFIG,
    )
    parser.add_argument(
        "--datasets-root",
        type=Path,
        default=DEFAULT_DATASETS_ROOT,
    )
    parser.add_argument(
        "--keep-raw-archives",
        action="store_true",
        help="Retain raw .zip archives under _raw/ (default purges them so zero training splits remain on disk).",
    )
    args = parser.parse_args(argv)
    report = run_acquisition_pipeline(
        sources_config_path=args.sources_config,
        datasets_root=args.datasets_root,
        purge_raw_archives=not args.keep_raw_archives,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
