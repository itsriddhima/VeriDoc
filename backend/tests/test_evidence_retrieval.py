"""Unit tests for the semantic evidence retrieval service."""

from collections.abc import Sequence

import pytest

from app.services.embedding_provider import EmbeddingProviderError
from app.services.evidence_retrieval import EvidenceRetrievalService
from app.services.pdf_extractor import ExtractedPage
from app.services.text_chunker import TextChunk, TextChunker
from app.services.vector_store import QdrantVectorStore


class FakeEmbeddingProvider:
    """Deterministic local embedding stub for testing retrieval without Ollama."""

    def __init__(self, dimensions: int = 768) -> None:
        self.dimensions = dimensions
        self.calls: list[str] = []

    def embed(self, text: str) -> list[float]:
        self.calls.append(text)
        return self._encode(text)

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed(text) for text in texts]

    def _encode(self, text: str) -> list[float]:
        lowered = text.lower()
        vec = [0.0] * self.dimensions
        if "boil" in lowered or "water" in lowered or "celsius" in lowered:
            vec[0] = 1.0
        if "moon" in lowered or "mars" in lowered:
            vec[1] = 1.0
        if "ocean" in lowered or "pacific" in lowered:
            vec[2] = 1.0
        if not any(vec):
            vec[3] = 1.0
        return vec


def test_retrieve_returns_relevant_passages_with_metadata_and_scores():
    """Indexing pages and querying with a claim returns ranked passages and metadata."""
    embedder = FakeEmbeddingProvider()
    store = QdrantVectorStore(path=":memory:", collection_name="retrieval_test", vector_size=768)
    chunker = TextChunker(chunk_size=200, chunk_overlap=20)
    service = EvidenceRetrievalService(
        embedding_provider=embedder,
        vector_store=store,
        text_chunker=chunker,
        default_top_k=2,
    )

    count = service.index_pages(
        document_id="doc-science",
        pages=[
            ExtractedPage(page_number=1, text="Water boils at 100 degrees Celsius."),
            ExtractedPage(page_number=2, text="The Pacific Ocean is vast."),
            ExtractedPage(page_number=3, text="Mars has two moons."),
        ],
    )
    assert count == 3

    results = service.retrieve("Water boils at 100 Celsius.", top_k=2)

    assert len(results) == 2
    top = results[0]
    assert top.document_id == "doc-science"
    assert top.page_number == 1
    assert top.chunk_index == 0
    assert top.text == "Water boils at 100 degrees Celsius."
    assert top.score == pytest.approx(1.0)


def test_retrieve_handles_empty_query_and_empty_collection():
    """Empty queries return [] without calling embedder; empty collections return []."""
    embedder = FakeEmbeddingProvider()
    store = QdrantVectorStore(path=":memory:", collection_name="empty_retrieval", vector_size=768)
    service = EvidenceRetrievalService(embedding_provider=embedder, vector_store=store)

    assert service.retrieve("") == []
    assert service.retrieve("   \n\t ") == []
    assert embedder.calls == []

    assert service.retrieve("Any factual claim.") == []
    assert len(embedder.calls) == 1


def test_delete_document_removes_indexed_evidence():
    """Deleting a document removes its passages from subsequent retrieval results."""
    embedder = FakeEmbeddingProvider()
    store = QdrantVectorStore(path=":memory:", collection_name="delete_retrieval", vector_size=768)
    service = EvidenceRetrievalService(embedding_provider=embedder, vector_store=store)

    service.index_pages(
        document_id="doc-1",
        pages=[ExtractedPage(page_number=1, text="Mars has two moons.")],
    )
    assert len(service.retrieve("Mars moons", top_k=5)) == 1

    service.delete_document("doc-1")
    assert service.retrieve("Mars moons", top_k=5) == []


def test_reindex_with_fewer_chunks_removes_stale_passages():
    """Re-indexing a document with fewer pages removes stale chunks from previous versions."""
    embedder = FakeEmbeddingProvider()
    store = QdrantVectorStore(path=":memory:", collection_name="reindex_retrieval", vector_size=768)
    service = EvidenceRetrievalService(embedding_provider=embedder, vector_store=store)

    service.index_pages(
        document_id="doc-1",
        pages=[
            ExtractedPage(page_number=1, text="Water boils at 100 degrees Celsius."),
            ExtractedPage(page_number=2, text="Mars has two moons."),
        ],
    )
    assert len(service.retrieve("Mars moons", top_k=5, document_id="doc-1")) == 2

    service.index_pages(
        document_id="doc-1",
        pages=[
            ExtractedPage(page_number=1, text="The Pacific Ocean is vast."),
        ],
    )
    remaining = service.retrieve("Pacific Ocean", top_k=5, document_id="doc-1")
    assert len(remaining) == 1
    assert remaining[0].text == "The Pacific Ocean is vast."


def test_reindex_preserves_existing_data_when_embedding_fails():
    """If embedding fails during re-indexing, previously indexed chunks remain intact."""
    class FailingOnSecondDocEmbedder(FakeEmbeddingProvider):
        def __init__(self) -> None:
            super().__init__()
            self.fail_batch = False

        def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
            if self.fail_batch:
                raise EmbeddingProviderError("Ollama unavailable")
            return super().embed_batch(texts)

    embedder = FailingOnSecondDocEmbedder()
    store = QdrantVectorStore(path=":memory:", collection_name="safe_reindex", vector_size=768)
    service = EvidenceRetrievalService(embedding_provider=embedder, vector_store=store)

    service.index_pages(
        document_id="doc-1",
        pages=[ExtractedPage(page_number=1, text="Water boils at 100 degrees Celsius.")],
    )

    embedder.fail_batch = True
    with pytest.raises(EmbeddingProviderError, match="Ollama unavailable"):
        service.index_pages(
            document_id="doc-1",
            pages=[ExtractedPage(page_number=1, text="New content.")],
        )

    results = service.retrieve("Water boils", top_k=5, document_id="doc-1")
    assert len(results) == 1
    assert results[0].text == "Water boils at 100 degrees Celsius."


def test_close_closes_vector_store():
    """EvidenceRetrievalService.close() closes the underlying vector store."""
    embedder = FakeEmbeddingProvider()
    store = QdrantVectorStore(path=":memory:", collection_name="close_test", vector_size=768)
    closed = False
    original_close = store.close

    def tracked_close() -> None:
        nonlocal closed
        closed = True
        original_close()

    store.close = tracked_close
    service = EvidenceRetrievalService(embedding_provider=embedder, vector_store=store)

    service.close()
    assert closed is True


def test_index_text_and_retrieve_with_source_filters():
    """Generic index_text, retrieve filters, and delete_source isolate sources cleanly."""
    embedder = FakeEmbeddingProvider()
    store = QdrantVectorStore(path=":memory:", collection_name="generic_retrieval", vector_size=768)
    service = EvidenceRetrievalService(embedding_provider=embedder, vector_store=store)

    pdf_count = service.index_pages(
        document_id="src-1",
        pages=[ExtractedPage(page_number=1, text="Water boils at 100 degrees Celsius.")],
    )
    web_count = service.index_text(
        source_type="web",
        source_id="src-1",
        text="Water boils at 100 degrees Celsius according to chemistry docs.",
        locator_type="url",
        locator={"url": "https://example.com/water"},
    )
    assert pdf_count == 1
    assert web_count == 1

    web_results = service.retrieve(
        "Water boils",
        top_k=5,
        source_type="web",
        source_id="src-1",
    )
    assert len(web_results) == 1
    assert web_results[0].source_type == "web"
    assert web_results[0].source_id == "src-1"
    assert web_results[0].locator_type == "url"
    assert web_results[0].locator == {"url": "https://example.com/water"}

    service.delete_source("web", "src-1")
    assert service.retrieve("Water boils", top_k=5, source_type="web") == []
    pdf_results = service.retrieve("Water boils", top_k=5, source_type="pdf", source_id="src-1")
    assert len(pdf_results) == 1


def test_hybrid_rrf_recovers_lexical_and_numeric_match_missed_by_dense():
    """RRF recovers exact identifier/number chunk even when dense embeddings tie at 0."""
    embedder = FakeEmbeddingProvider()
    store = QdrantVectorStore(path=":memory:", collection_name="hybrid_rrf_test", vector_size=768)
    service = EvidenceRetrievalService(
        embedding_provider=embedder,
        vector_store=store,
        default_top_k=1,
        hybrid_search=True,
        rrf_k=60,
        hybrid_candidate_limit=5,
    )
    service.index_pages(
        document_id="doc-hyb",
        pages=[
            ExtractedPage(page_number=1, text="General corporate overview and strategy summary."),
            ExtractedPage(page_number=2, text="Quarterly operational commentary without financial metrics."),
            ExtractedPage(
                page_number=4,
                text="On November 12, 2025, the Board authorized a $50.0 million share repurchase program.",
            ),
        ],
    )
    results = service.retrieve("November 12, 2025 $50.0 million share repurchase", document_id="doc-hyb", top_k=1)
    assert len(results) == 1
    assert results[0].page_number == 4
    assert "repurchase" in results[0].text


def test_hybrid_rrf_preserves_document_isolation():
    """Hybrid BM25+RRF must never leak lexical matches across document boundaries."""
    embedder = FakeEmbeddingProvider()
    store = QdrantVectorStore(path=":memory:", collection_name="hybrid_iso_test", vector_size=768)
    service = EvidenceRetrievalService(
        embedding_provider=embedder,
        vector_store=store,
        hybrid_search=True,
    )
    service.index_pages(
        document_id="doc-a",
        pages=[ExtractedPage(page_number=1, text="Unrelated handbook text about office hours.")],
    )
    service.index_pages(
        document_id="doc-b",
        pages=[ExtractedPage(page_number=2, text="Secret code ZX-9942 applies exclusively to doc-b.")],
    )
    results = service.retrieve("Secret code ZX-9942", document_id="doc-a", top_k=5)
    assert results
    assert all(r.document_id == "doc-a" for r in results)
    assert all("ZX-9942" not in r.text for r in results)


def test_hybrid_search_can_be_disabled_for_dense_only_mode():
    """Setting hybrid_search=False reproduces dense-only retrieval."""
    embedder = FakeEmbeddingProvider()
    store = QdrantVectorStore(path=":memory:", collection_name="dense_only_test", vector_size=768)
    service = EvidenceRetrievalService(
        embedding_provider=embedder,
        vector_store=store,
        hybrid_search=False,
    )
    service.index_pages(
        document_id="doc-dense",
        pages=[ExtractedPage(page_number=1, text="Mars has two moons.")],
    )
    results = service.retrieve("Mars moons", document_id="doc-dense", top_k=5)
    assert len(results) == 1
    assert results[0].score == pytest.approx(1.0)


def test_hybrid_retrieve_scans_full_document_beyond_500_chunks():
    """Document-scoped BM25+RRF must retrieve relevant chunks beyond index 500."""
    embedder = FakeEmbeddingProvider()
    store = QdrantVectorStore(path=":memory:", collection_name="large_doc_test", vector_size=768)
    service = EvidenceRetrievalService(
        embedding_provider=embedder,
        vector_store=store,
        default_top_k=3,
        hybrid_search=True,
        rrf_k=60,
        hybrid_candidate_limit=20,
    )

    total_chunks = 650
    target_index = 610
    chunks = [
        TextChunk(
            source_type="pdf",
            source_id="doc-large",
            chunk_index=idx,
            text=(
                "Section 14.2: Project Helios allocated $742.5 million under grant ID HLX-8801."
                if idx == target_index
                else f"Routine administrative appendix paragraph number {idx} without target metrics."
            ),
            locator_type="page",
            locator={"page_number": (idx // 10) + 1},
        )
        for idx in range(total_chunks)
    ]
    assert service.index_chunks("pdf", "doc-large", chunks) == total_chunks

    # Index another document containing the same target terms to verify isolation.
    service.index_chunks(
        "pdf",
        "doc-other",
        [
            TextChunk(
                source_type="pdf",
                source_id="doc-other",
                chunk_index=0,
                text="Project Helios allocated $742.5 million under grant ID HLX-8801 in doc-other.",
                locator_type="page",
                locator={"page_number": 1},
            )
        ],
    )

    # Include "Water" in the query so FakeEmbeddingProvider encodes it on vec[0],
    # giving 0.0 dense cosine similarity against all vec[3] document chunks.
    results = service.retrieve(
        "Water Project Helios $742.5 million grant HLX-8801",
        document_id="doc-large",
        top_k=3,
    )
    assert results
    assert results[0].document_id == "doc-large"
    assert results[0].chunk_index == target_index
    assert "HLX-8801" in results[0].text
    assert all(r.document_id == "doc-large" for r in results)


def test_list_source_passages_unbounded_pagination_and_deterministic_order():
    """list_source_passages(limit=None) paginates past 500 chunks in deterministic order."""
    embedder = FakeEmbeddingProvider()
    store = QdrantVectorStore(path=":memory:", collection_name="pagination_test", vector_size=768)
    service = EvidenceRetrievalService(embedding_provider=embedder, vector_store=store)

    total_chunks = 650
    chunks = [
        TextChunk(
            source_type="pdf",
            source_id="doc-paginated",
            chunk_index=idx,
            text=f"Chunk {idx} content.",
            locator_type="page",
            locator={"page_number": (idx // 10) + 1},
        )
        for idx in range(total_chunks)
    ]
    service.index_chunks("pdf", "doc-paginated", chunks)

    full_pool = store.list_source_passages(document_id="doc-paginated", limit=None)
    assert len(full_pool) == total_chunks
    assert [p.chunk_index for p in full_pool] == list(range(total_chunks))

    bounded_pool = store.list_source_passages(document_id="doc-paginated")
    assert len(bounded_pool) == 500

    with pytest.raises(ValueError, match="limit must be positive"):
        store.list_source_passages(document_id="doc-paginated", limit=0)
