"""Unit tests for Qdrant local vector store using in-memory mode."""

import math
import pytest
from qdrant_client import models

from app.services.text_chunker import TextChunk
from app.services.vector_store import QdrantVectorStore, VectorStoreError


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
        TextChunk(
            document_id="doc-a",
            page_number=1,
            chunk_index=0,
            text="Water boils at 100 degrees Celsius at sea level.",
        ),
        TextChunk(
            document_id="doc-a",
            page_number=2,
            chunk_index=1,
            text="The Pacific Ocean is the largest ocean on Earth.",
        ),
        TextChunk(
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
        TextChunk(document_id="doc-a", page_number=1, chunk_index=0, text="Old chunk 0"),
        TextChunk(document_id="doc-a", page_number=2, chunk_index=1, text="Old chunk 1"),
        TextChunk(document_id="doc-a", page_number=3, chunk_index=2, text="Old chunk 2"),
    ]
    other_b = [
        TextChunk(document_id="doc-b", page_number=1, chunk_index=0, text="Doc B chunk"),
    ]
    store.replace_document_chunks(
        "doc-a",
        initial_a,
        [_basis_vector(768, 0), _basis_vector(768, 1), _basis_vector(768, 2)],
    )
    store.replace_document_chunks("doc-b", other_b, [_basis_vector(768, 3)])

    updated_a = [
        TextChunk(document_id="doc-a", page_number=1, chunk_index=0, text="New chunk 0"),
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
    chunk = TextChunk(document_id="doc-a", page_number=1, chunk_index=0, text="Existing")
    store.replace_document_chunks("doc-a", [chunk], [_basis_vector(768, 0)])

    original_upsert = store.client.upsert

    def failing_upsert(*args, **kwargs):
        raise RuntimeError("disk full")

    store.client.upsert = failing_upsert
    try:
        with pytest.raises(VectorStoreError, match="Failed to upsert replacement chunks"):
            store.replace_document_chunks(
                "doc-a",
                [TextChunk(document_id="doc-a", page_number=1, chunk_index=0, text="New")],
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
