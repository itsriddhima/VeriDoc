"""Unit tests for Qdrant local vector store using in-memory mode."""

import math
import uuid
import pytest
from qdrant_client import models

from app.services.text_chunker import TextChunk
from app.services.vector_store import QdrantVectorStore, VectorStoreError


def _pdf_chunk(document_id: str, page_number: int, chunk_index: int, text: str) -> TextChunk:
    return TextChunk(
        source_type="pdf",
        source_id=document_id,
        chunk_index=chunk_index,
        text=text,
        locator_type="page",
        locator={"page_number": page_number},
    )


def _basis_vector(dim: int, active_index: int, weight: float = 1.0) -> list[float]:
    vec = [0.0] * dim
    vec[active_index] = weight
    return vec


def test_ensure_collection_is_idempotent_and_uses_cosine_768():
    """ensure_collection() creates a 768-dim cosine collection and is safe to repeat."""
    store = QdrantVectorStore(path=":memory:", collection_name="test_chunks", vector_size=768)

    store.ensure_collection()
    store.ensure_collection()

    info = store.client.get_collection("test_chunks")
    assert info.config.params.vectors.size == 768
    assert info.config.params.vectors.distance == models.Distance.COSINE


def test_upsert_search_and_delete_document_chunks():
    """Upserted chunks are searchable with metadata and cleanly deleted by document_id."""
    store = QdrantVectorStore(path=":memory:", collection_name="test_chunks", vector_size=768)

    chunks = [
        _pdf_chunk(
            document_id="doc-a",
            page_number=1,
            chunk_index=0,
            text="Water boils at 100 degrees Celsius at sea level.",
        ),
        _pdf_chunk(
            document_id="doc-a",
            page_number=2,
            chunk_index=1,
            text="The Pacific Ocean is the largest ocean on Earth.",
        ),
        _pdf_chunk(
            document_id="doc-b",
            page_number=1,
            chunk_index=0,
            text="Mars has two small moons named Phobos and Deimos.",
        ),
    ]
    embeddings = [
        _basis_vector(768, 0),
        _basis_vector(768, 1),
        _basis_vector(768, 2),
    ]

    inserted = store.upsert_chunks(chunks, embeddings)
    assert inserted == 3

    results = store.search(query_vector=_basis_vector(768, 0), top_k=2)
    assert len(results) == 2
    assert results[0].document_id == "doc-a"
    assert results[0].page_number == 1
    assert results[0].chunk_index == 0
    assert results[0].text == "Water boils at 100 degrees Celsius at sea level."
    assert results[0].score > results[1].score

    # Delete all chunks for doc-a and verify only doc-b remains
    store.delete_document_chunks("doc-a")
    remaining = store.search(query_vector=_basis_vector(768, 2), top_k=5)
    assert len(remaining) == 1
    assert remaining[0].document_id == "doc-b"
    assert remaining[0].page_number == 1
    assert remaining[0].chunk_index == 0


def test_search_and_delete_on_empty_collection_return_gracefully():
    """Searching or deleting when collection does not exist or is empty does not fail."""
    store = QdrantVectorStore(path=":memory:", collection_name="empty_chunks", vector_size=768)

    assert store.search(query_vector=_basis_vector(768, 0), top_k=5) == []
    store.delete_document_chunks("nonexistent-doc")

    store.ensure_collection()
    assert store.search(query_vector=_basis_vector(768, 0), top_k=5) == []


def test_replace_document_chunks_removes_stale_chunks_and_preserves_other_docs():
    """Replacing a document with fewer chunks removes stale chunks without touching other docs."""
    store = QdrantVectorStore(path=":memory:", collection_name="replace_test", vector_size=768)

    initial_a = [
        _pdf_chunk(document_id="doc-a", page_number=1, chunk_index=0, text="Old chunk 0"),
        _pdf_chunk(document_id="doc-a", page_number=2, chunk_index=1, text="Old chunk 1"),
        _pdf_chunk(document_id="doc-a", page_number=3, chunk_index=2, text="Old chunk 2"),
    ]
    other_b = [
        _pdf_chunk(document_id="doc-b", page_number=1, chunk_index=0, text="Doc B chunk"),
    ]
    store.replace_document_chunks(
        "doc-a",
        initial_a,
        [_basis_vector(768, 0), _basis_vector(768, 1), _basis_vector(768, 2)],
    )
    store.replace_document_chunks("doc-b", other_b, [_basis_vector(768, 3)])

    updated_a = [
        _pdf_chunk(document_id="doc-a", page_number=1, chunk_index=0, text="New chunk 0"),
    ]
    replaced = store.replace_document_chunks("doc-a", updated_a, [_basis_vector(768, 0)])
    assert replaced == 1

    doc_a_results = store.search(query_vector=_basis_vector(768, 0), top_k=10, document_id="doc-a")
    assert len(doc_a_results) == 1
    assert doc_a_results[0].text == "New chunk 0"

    doc_b_results = store.search(query_vector=_basis_vector(768, 3), top_k=10, document_id="doc-b")
    assert len(doc_b_results) == 1
    assert doc_b_results[0].text == "Doc B chunk"


def test_replace_document_chunks_handles_storage_failure_explicitly():
    """Storage failures during replace raise VectorStoreError without deleting existing data."""
    store = QdrantVectorStore(path=":memory:", collection_name="fail_replace", vector_size=768)
    chunk = _pdf_chunk(document_id="doc-a", page_number=1, chunk_index=0, text="Existing")
    store.replace_document_chunks("doc-a", [chunk], [_basis_vector(768, 0)])

    original_upsert = store.client.upsert

    def failing_upsert(*args, **kwargs):
        raise RuntimeError("disk full")

    store.client.upsert = failing_upsert
    try:
        with pytest.raises(VectorStoreError, match="Failed to upsert replacement chunks"):
            store.replace_document_chunks(
                "doc-a",
                [_pdf_chunk(document_id="doc-a", page_number=1, chunk_index=0, text="New")],
                [_basis_vector(768, 1)],
            )
    finally:
        store.client.upsert = original_upsert

    results = store.search(query_vector=_basis_vector(768, 0), top_k=5, document_id="doc-a")
    assert len(results) == 1
    assert results[0].text == "Existing"


@pytest.mark.parametrize("bad_value", [math.nan, math.inf, -math.inf])
def test_search_rejects_non_finite_and_wrong_dimension_query_vectors(bad_value: float):
    """Query vectors with NaN, Inf, or wrong dimensions raise ValueError."""
    store = QdrantVectorStore(path=":memory:", collection_name="validate_query", vector_size=768)

    bad_vec = [bad_value] + [0.0] * 767
    with pytest.raises(ValueError, match="finite"):
        store.search(query_vector=bad_vec, top_k=5)

    with pytest.raises(ValueError, match="768-dimensional"):
        store.search(query_vector=[0.1] * 10, top_k=5)


def test_search_raises_vector_store_error_on_malformed_payload():
    """Malformed Qdrant point payloads are surfaced as VectorStoreError."""
    store = QdrantVectorStore(path=":memory:", collection_name="bad_payload", vector_size=768)
    store.ensure_collection()
    store.client.upsert(
        collection_name="bad_payload",
        points=[
            models.PointStruct(
                id="00000000-0000-0000-0000-000000000099",
                vector=_basis_vector(768, 0),
                payload={"document_id": "doc-bad", "text": "missing page_number"},
            )
        ],
    )

    with pytest.raises(VectorStoreError, match="missing required field"):
        store.search(query_vector=_basis_vector(768, 0), top_k=5)


def test_deterministic_point_ids_and_generic_payloads_for_pdf_and_non_pdf():
    """PDF keeps legacy UUID5 IDs and document_id; web/image use source-aware IDs and payloads."""
    store = QdrantVectorStore(path=":memory:", collection_name="generic_payloads", vector_size=768)

    pdf_chunk = _pdf_chunk(document_id="shared-id", page_number=4, chunk_index=0, text="PDF evidence")
    web_chunk = TextChunk(
        source_type="web",
        source_id="shared-id",
        chunk_index=0,
        text="Web evidence",
        locator_type="url",
        locator={"url": "https://example.com/research"},
    )
    img_chunk = TextChunk(
        source_type="image",
        source_id="shared-id",
        chunk_index=0,
        text="Image OCR evidence",
        locator_type="bounding_box",
        locator={"bounding_box": [1, 2, 3, 4]},
    )

    store.upsert_chunks(
        [pdf_chunk, web_chunk, img_chunk],
        [_basis_vector(768, 0), _basis_vector(768, 1), _basis_vector(768, 2)],
    )

    records, _ = store.client.scroll(collection_name="generic_payloads", limit=10, with_payload=True)
    by_type = {r.payload["source_type"]: r for r in records}
    assert set(by_type) == {"pdf", "web", "image"}

    expected_pdf_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, "shared-id:4:0"))
    assert by_type["pdf"].id == expected_pdf_id
    assert by_type["pdf"].payload["document_id"] == "shared-id"
    assert by_type["pdf"].payload["locator"] == {"page_number": 4}

    assert by_type["web"].id == str(uuid.uuid5(uuid.NAMESPACE_DNS, "web:shared-id:0"))
    assert "document_id" not in by_type["web"].payload
    assert by_type["web"].payload["locator_type"] == "url"
    assert by_type["web"].payload["locator"] == {"url": "https://example.com/research"}

    assert by_type["image"].id == str(uuid.uuid5(uuid.NAMESPACE_DNS, "image:shared-id:0"))
    assert "document_id" not in by_type["image"].payload
    assert by_type["image"].payload["locator"] == {"bounding_box": [1, 2, 3, 4]}


def test_source_isolation_on_search_replace_and_delete():
    """Filtering, replacing, and deleting by (source_type, source_id) is strictly isolated."""
    store = QdrantVectorStore(path=":memory:", collection_name="source_isolation", vector_size=768)

    store.replace_source_chunks(
        "pdf",
        "same-uuid",
        [_pdf_chunk("same-uuid", 1, 0, "PDF text")],
        [_basis_vector(768, 0)],
    )
    store.replace_source_chunks(
        "web",
        "same-uuid",
        [
            TextChunk("web", "same-uuid", 0, "Web old 0", "url", {"url": "https://a.test"}),
            TextChunk("web", "same-uuid", 1, "Web old 1", "url", {"url": "https://a.test/2"}),
        ],
        [_basis_vector(768, 0), _basis_vector(768, 1)],
    )

    # Replace web source with 1 chunk; pdf source with same ID must remain untouched
    store.replace_source_chunks(
        "web",
        "same-uuid",
        [TextChunk("web", "same-uuid", 0, "Web new 0", "url", {"url": "https://a.test"})],
        [_basis_vector(768, 0)],
    )

    web_only = store.search(_basis_vector(768, 0), top_k=10, source_type="web", source_id="same-uuid")
    assert len(web_only) == 1
    assert web_only[0].text == "Web new 0"
    assert web_only[0].document_id is None
    assert web_only[0].locator == {"url": "https://a.test"}

    pdf_only = store.search(_basis_vector(768, 0), top_k=10, source_type="pdf", source_id="same-uuid")
    assert len(pdf_only) == 1
    assert pdf_only[0].text == "PDF text"
    assert pdf_only[0].document_id == "same-uuid"

    store.delete_source_chunks("web", "same-uuid")
    assert store.search(_basis_vector(768, 0), top_k=10, source_type="web") == []
    assert len(store.search(_basis_vector(768, 0), top_k=10, source_type="pdf")) == 1


def test_search_reads_legacy_pdf_points_transparently():
    """Unmigrated legacy PDF points (document_id + page_number only) are parsed into RetrievedPassage."""
    store = QdrantVectorStore(path=":memory:", collection_name="legacy_read", vector_size=768)
    store.ensure_collection()
    store.client.upsert(
        collection_name="legacy_read",
        points=[
            models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_DNS, "legacy-doc:2:0")),
                vector=_basis_vector(768, 0),
                payload={
                    "document_id": "legacy-doc",
                    "page_number": 2,
                    "chunk_index": 0,
                    "text": "Legacy PDF passage",
                },
            )
        ],
    )

    results = store.search(_basis_vector(768, 0), top_k=5, document_id="legacy-doc")
    assert len(results) == 1
    assert results[0].source_type == "pdf"
    assert results[0].source_id == "legacy-doc"
    assert results[0].document_id == "legacy-doc"
    assert results[0].page_number == 2
    assert results[0].locator_type == "page"
    assert results[0].locator == {"page_number": 2}
    assert results[0].text == "Legacy PDF passage"
