
"""Explicitly invoked, idempotent migration utility for legacy Qdrant PDF points."""

from dataclasses import dataclass, field
from typing import Any

from qdrant_client import QdrantClient


@dataclass
class MigrationReport:
    """Summary of a legacy Qdrant PDF point migration run."""

    collection_name: str
    dry_run: bool = False
    total_scanned: int = 0
    migrated: int = 0
    skipped: int = 0
    failed: int = 0
    errors: list[str] = field(default_factory=list)


def _is_valid_page_number(value: Any) -> bool:
    """Return True when value is a positive integer, excluding booleans."""
    return (
        not isinstance(value, bool)
        and isinstance(value, int)
        and value >= 1
    )


def _build_locator_patch(
    payload: dict[str, Any],
) -> tuple[dict[str, Any], str | None]:
    """Validate existing locator metadata and build a safe locator patch."""
    patch: dict[str, Any] = {}

    has_locator_type = (
        "locator_type" in payload and payload["locator_type"] is not None
    )
    locator_type = payload.get("locator_type")

    if has_locator_type and (
        not isinstance(locator_type, str) or not locator_type.strip()
    ):
        return {}, "invalid 'locator_type'; must be a non-empty string."

    has_locator = "locator" in payload and payload["locator"] is not None
    locator = payload.get("locator")

    if has_locator:
        if not isinstance(locator, dict) or not locator:
            return {}, "invalid 'locator'; must be a non-empty dict."

        if locator_type == "page" or "page_number" in locator:
            if not _is_valid_page_number(locator.get("page_number")):
                return (
                    {},
                    "invalid 'locator.page_number'; must be an integer >= 1.",
                )

        if (
            not has_locator_type
            and _is_valid_page_number(locator.get("page_number"))
        ):
            patch["locator_type"] = "page"

        return patch, None

    if "page_number" in payload and payload["page_number"] is not None:
        page_number = payload["page_number"]

        if not _is_valid_page_number(page_number):
            return {}, "invalid 'page_number'; must be an integer >= 1."

        patch["locator"] = {"page_number": page_number}

        if not has_locator_type:
            patch["locator_type"] = "page"

    return patch, None


def migrate_legacy_pdf_points(
    client: QdrantClient,
    collection_name: str,
    batch_size: int = 100,
    dry_run: bool = False,
) -> MigrationReport:
    """Backfill source_type and source_id on legacy PDF points in Qdrant.

    The migration is idempotent and must be invoked explicitly.
    It preserves point IDs, vectors, document_id, and unrelated payload fields.
    """
    if not isinstance(collection_name, str) or not collection_name.strip():
        raise ValueError("collection_name cannot be empty.")

    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, int)
        or batch_size <= 0
    ):
        raise ValueError("batch_size must be a positive integer.")

    report = MigrationReport(
        collection_name=collection_name,
        dry_run=dry_run,
    )

    if not client.collection_exists(collection_name):
        return report

    offset: Any = None

    while True:
        records, next_offset = client.scroll(
            collection_name=collection_name,
            limit=batch_size,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )

        if not records:
            break

        for record in records:
            report.total_scanned += 1
            payload = record.payload

            if not isinstance(payload, dict):
                report.failed += 1
                report.errors.append(
                    f"Point {record.id}: payload is missing or not a dict."
                )
                continue

            has_source_type = "source_type" in payload
            has_source_id = "source_id" in payload

            existing_source_type = payload.get("source_type")
            existing_source_id = payload.get("source_id")

            valid_source_type = (
                isinstance(existing_source_type, str)
                and bool(existing_source_type.strip())
            )
            valid_source_id = (
                isinstance(existing_source_id, str)
                and bool(existing_source_id.strip())
            )

            # Already migrated: leave the point unchanged.
            if valid_source_type and valid_source_id:
                report.skipped += 1
                continue

            # Partial or malformed identity must not be treated as legacy PDF.
            if has_source_type or has_source_id:
                report.failed += 1
                report.errors.append(
                    f"Point {record.id}: incomplete or invalid "
                    "'source_type'/'source_id' metadata."
                )
                continue

            document_id = payload.get("document_id")

            if not isinstance(document_id, str) or not document_id.strip():
                report.failed += 1
                report.errors.append(
                    f"Point {record.id}: missing or invalid "
                    "'document_id' for legacy PDF migration."
                )
                continue

            locator_patch, locator_error = _build_locator_patch(payload)

            if locator_error is not None:
                report.failed += 1
                report.errors.append(
                    f"Point {record.id}: {locator_error}"
                )
                continue

            # Only add fields. Existing payload fields remain untouched.
            patch = {
                **locator_patch,
                "source_type": "pdf",
                "source_id": document_id,
            }

            if dry_run:
                report.migrated += 1
                continue

            try:
                client.set_payload(
                    collection_name=collection_name,
                    payload=patch,
                    points=[record.id],
                )
                report.migrated += 1

            except Exception as exc:
                report.failed += 1
                report.errors.append(
                    f"Point {record.id}: failed to update payload: {exc}"
                )

        if next_offset is None:
            break

        offset = next_offset

    return report
