"""Unit tests for the legacy Qdrant PDF point migration utility."""

import uuid

from qdrant_client import QdrantClient, models

from app.services.qdrant_migration import migrate_legacy_pdf_points


def _basis_vector(dim: int, active_index: int) -> list[float]:
    vec = [0.0] * dim
    vec[active_index] = 1.0
    return vec


def _create_collection(client: QdrantClient, name: str, dim: int = 8) -> None:
    client.create_collection(
        collection_name=name,
        vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
    )


def test_migration_backfills_legacy_points_with_pagination_and_preserves_fields():
    """Legacy PDF points are migrated in batches while preserving IDs, vectors, and extra fields."""
    client = QdrantClient(":memory:")
    collection = "migrate_test"
    _create_collection(client, collection, dim=8)

    legacy_id_1 = str(uuid.uuid5(uuid.NAMESPACE_DNS, "doc-1:1:0"))
    legacy_id_2 = str(uuid.uuid5(uuid.NAMESPACE_DNS, "doc-1:2:1"))
    legacy_id_3 = str(uuid.uuid5(uuid.NAMESPACE_DNS, "doc-2:1:0"))
    already_migrated_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, "web:web-1:0"))

    vec_1 = _basis_vector(8, 0)
    vec_2 = _basis_vector(8, 1)
    vec_3 = _basis_vector(8, 2)
    vec_4 = _basis_vector(8, 3)

    client.upsert(
        collection_name=collection,
        points=[
            models.PointStruct(
                id=legacy_id_1,
                vector=vec_1,
                payload={
                    "document_id": "doc-1",
                    "page_number": 1,
                    "chunk_index": 0,
                    "text": "Legacy 1",
                    "custom_tag": "preserve-me",
                },
            ),
            models.PointStruct(
                id=legacy_id_2,
                vector=vec_2,
                payload={
                    "document_id": "doc-1",
                    "page_number": 2,
                    "chunk_index": 1,
                    "text": "Legacy 2",
                },
            ),
            models.PointStruct(
                id=legacy_id_3,
                vector=vec_3,
                payload={
                    "document_id": "doc-2",
                    "page_number": 1,
                    "chunk_index": 0,
                    "text": "Legacy 3",
                },
            ),
            models.PointStruct(
                id=already_migrated_id,
                vector=vec_4,
                payload={
                    "source_type": "web",
                    "source_id": "web-1",
                    "chunk_index": 0,
                    "text": "Already generic",
                    "locator_type": "url",
                    "locator": {"url": "https://example.com"},
                },
            ),
        ],
    )

    # Dry run must not modify points
    dry_report = migrate_legacy_pdf_points(
        client=client,
        collection_name=collection,
        batch_size=2,
        dry_run=True,
    )
    assert dry_report.total_scanned == 4
    assert dry_report.migrated == 3
    assert dry_report.skipped == 1
    assert dry_report.failed == 0

    before_records = client.retrieve(collection_name=collection, ids=[legacy_id_1], with_payload=True)
    assert "source_type" not in before_records[0].payload

    # Real run with pagination (batch_size=2 across 4 points)
    report = migrate_legacy_pdf_points(
        client=client,
        collection_name=collection,
        batch_size=2,
        dry_run=False,
    )
    assert report.total_scanned == 4
    assert report.migrated == 3
    assert report.skipped == 1
    assert report.failed == 0
    assert report.errors == []

    # Verify point IDs, vectors, document_id, and unrelated payload fields are preserved
    migrated_1 = client.retrieve(
        collection_name=collection,
        ids=[legacy_id_1],
        with_payload=True,
        with_vectors=True,
    )[0]
    assert migrated_1.id == legacy_id_1
    assert migrated_1.vector == vec_1
    assert migrated_1.payload["source_type"] == "pdf"
    assert migrated_1.payload["source_id"] == "doc-1"
    assert migrated_1.payload["document_id"] == "doc-1"
    assert migrated_1.payload["page_number"] == 1
    assert migrated_1.payload["custom_tag"] == "preserve-me"
    assert migrated_1.payload["locator_type"] == "page"
    assert migrated_1.payload["locator"] == {"page_number": 1}

    # Idempotency: second run skips all 4 points
    second_report = migrate_legacy_pdf_points(
        client=client,
        collection_name=collection,
        batch_size=2,
    )
    assert second_report.total_scanned == 4
    assert second_report.migrated == 0
    assert second_report.skipped == 4
    assert second_report.failed == 0


def test_migration_reports_malformed_and_write_failures_accurately():
    """Malformed points and Qdrant write errors are counted in failed and errors."""
    client = QdrantClient(":memory:")
    collection = "migrate_failures"
    _create_collection(client, collection, dim=8)

    bad_id = "00000000-0000-0000-0000-000000000001"
    good_id = "00000000-0000-0000-0000-000000000002"

    client.upsert(
        collection_name=collection,
        points=[
            models.PointStruct(
                id=bad_id,
                vector=_basis_vector(8, 0),
                payload={"text": "No document_id or source_id"},
            ),
            models.PointStruct(
                id=good_id,
                vector=_basis_vector(8, 1),
                payload={"document_id": "doc-good", "page_number": 1, "chunk_index": 0, "text": "ok"},
            ),
        ],
    )

    def failing_set_payload(*args, **kwargs):
        raise RuntimeError("simulated write failure")

    client.set_payload = failing_set_payload  # type: ignore[method-assign]

    report = migrate_legacy_pdf_points(client=client, collection_name=collection, batch_size=10)
    assert report.total_scanned == 2
    assert report.migrated == 0
    assert report.skipped == 0
    assert report.failed == 2
    assert len(report.errors) == 2
    assert any(bad_id in err for err in report.errors)
    assert any(good_id in err for err in report.errors)


def test_migration_missing_collection_returns_empty_report():
    """Migrating a non-existent collection is a safe no-op."""
    client = QdrantClient(":memory:")
    report = migrate_legacy_pdf_points(client=client, collection_name="does_not_exist")
    assert report.total_scanned == 0
    assert report.migrated == 0
    assert report.skipped == 0
    assert report.failed == 0


def test_migration_rejects_incomplete_or_invalid_source_identity_even_with_document_id():
    """Points with partial or invalid source_type/source_id fail and are left untouched."""
    client = QdrantClient(":memory:")
    collection = "migrate_partial_source"
    _create_collection(client, collection, dim=8)

    only_type_id = "00000000-0000-0000-0000-000000000010"
    only_id_id = "00000000-0000-0000-0000-000000000011"
    empty_type_id = "00000000-0000-0000-0000-000000000012"

    client.upsert(
        collection_name=collection,
        points=[
            models.PointStruct(
                id=only_type_id,
                vector=_basis_vector(8, 0),
                payload={"source_type": "web", "document_id": "doc-1", "text": "partial"},
            ),
            models.PointStruct(
                id=only_id_id,
                vector=_basis_vector(8, 1),
                payload={"source_id": "web-1", "document_id": "doc-1", "text": "partial"},
            ),
            models.PointStruct(
                id=empty_type_id,
                vector=_basis_vector(8, 2),
                payload={"source_type": "  ", "source_id": "s1", "document_id": "doc-1", "text": "bad"},
            ),
        ],
    )

    report = migrate_legacy_pdf_points(client=client, collection_name=collection)
    assert report.total_scanned == 3
    assert report.migrated == 0
    assert report.skipped == 0
    assert report.failed == 3
    assert len(report.errors) == 3

    rec = client.retrieve(collection_name=collection, ids=[only_type_id], with_payload=True)[0]
    assert rec.payload["source_type"] == "web"
    assert "source_id" not in rec.payload


def test_migration_validates_and_preserves_locator_metadata():
    """Valid existing locators are preserved; page locator_type is inferred only for PDF page locators; malformed locators fail."""
    client = QdrantClient(":memory:")
    collection = "migrate_locators"
    _create_collection(client, collection, dim=8)

    valid_loc_no_type = "00000000-0000-0000-0000-000000000020"
    valid_custom_loc = "00000000-0000-0000-0000-000000000021"
    malformed_loc = "00000000-0000-0000-0000-000000000022"
    malformed_page = "00000000-0000-0000-0000-000000000023"

    client.upsert(
        collection_name=collection,
        points=[
            models.PointStruct(
                id=valid_loc_no_type,
                vector=_basis_vector(8, 0),
                payload={"document_id": "doc-1", "locator": {"page_number": 3}, "text": "a"},
            ),
            models.PointStruct(
                id=valid_custom_loc,
                vector=_basis_vector(8, 1),
                payload={
                    "document_id": "doc-2",
                    "locator_type": "section",
                    "locator": {"section": "intro"},
                    "text": "b",
                },
            ),
            models.PointStruct(
                id=malformed_loc,
                vector=_basis_vector(8, 2),
                payload={"document_id": "doc-3", "locator": "not-a-dict", "text": "c"},
            ),
            models.PointStruct(
                id=malformed_page,
                vector=_basis_vector(8, 3),
                payload={"document_id": "doc-4", "page_number": 0, "text": "d"},
            ),
        ],
    )

    report = migrate_legacy_pdf_points(client=client, collection_name=collection)
    assert report.total_scanned == 4
    assert report.migrated == 2
    assert report.skipped == 0
    assert report.failed == 2
    assert len(report.errors) == 2

    rec1 = client.retrieve(collection_name=collection, ids=[valid_loc_no_type], with_payload=True)[0]
    assert rec1.payload["locator_type"] == "page"
    assert rec1.payload["locator"] == {"page_number": 3}

    rec2 = client.retrieve(collection_name=collection, ids=[valid_custom_loc], with_payload=True)[0]
    assert rec2.payload["locator_type"] == "section"
    assert rec2.payload["locator"] == {"section": "intro"}
