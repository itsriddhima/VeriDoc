"""Semantic evidence retrieval service combining chunking, embeddings, and Qdrant."""

from collections.abc import Sequence
from typing import Any

from app.core.config import settings
from app.services.embedding_provider import EmbeddingProvider, OllamaEmbeddingProvider
from app.services.pdf_extractor import ExtractedPage
from app.services.text_chunker import TextChunk, TextChunker
from app.services.vector_store import QdrantVectorStore, RetrievedPassage


class EvidenceRetrievalService:
    """Index source evidence chunks and retrieve semantic evidence for claims."""

    def __init__(
        self,
        embedding_provider: EmbeddingProvider | None = None,
        vector_store: QdrantVectorStore | None = None,
        text_chunker: TextChunker | None = None,
        default_top_k: int | None = None,
    ) -> None:
        self.embedding_provider = embedding_provider or OllamaEmbeddingProvider()
        self.vector_store = vector_store or QdrantVectorStore()
        self.text_chunker = text_chunker or TextChunker()
        self.default_top_k = (
            default_top_k if default_top_k is not None else settings.retrieval_top_k
        )

        if self.default_top_k <= 0:
            raise ValueError("default_top_k must be positive.")

    def index_chunks(
        self,
        source_type: str,
        source_id: str,
        chunks: Sequence[TextChunk],
    ) -> int:
        """Embed pre-chunked evidence and replace all chunks for the specified source."""
        if not chunks:
            return self.vector_store.replace_source_chunks(
                source_type=source_type,
                source_id=source_id,
                chunks=[],
                embeddings=[],
            )

        embeddings = self.embedding_provider.embed_batch(
            [chunk.text for chunk in chunks]
        )
        return self.vector_store.replace_source_chunks(
            source_type=source_type,
            source_id=source_id,
            chunks=chunks,
            embeddings=embeddings,
        )

    def index_text(
        self,
        source_type: str,
        source_id: str,
        text: str,
        locator_type: str | None = None,
        locator: dict[str, Any] | None = None,
    ) -> int:
        """Chunk generic extracted text, embed it, and replace source chunks in Qdrant."""
        chunks = self.text_chunker.chunk_text(
            source_type=source_type,
            source_id=source_id,
            text=text,
            locator_type=locator_type,
            locator=locator,
        )
        return self.index_chunks(
            source_type=source_type,
            source_id=source_id,
            chunks=chunks,
        )

    def index_pages(
        self,
        document_id: str,
        pages: Sequence[ExtractedPage],
    ) -> int:
        """Chunk extracted PDF pages, embed them, and replace document chunks in Qdrant."""
        chunks = self.text_chunker.chunk_pages(document_id=document_id, pages=pages)
        return self.index_chunks(
            source_type="pdf",
            source_id=document_id,
            chunks=chunks,
        )

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        source_type: str | None = None,
        source_id: str | None = None,
        document_id: str | None = None,
    ) -> list[RetrievedPassage]:
        """Retrieve top-k relevant passages for a natural-language claim."""
        if not query or not query.strip():
            return []

        limit = top_k if top_k is not None else self.default_top_k
        if limit <= 0:
            raise ValueError("top_k must be positive.")

        query_vector = self.embedding_provider.embed(query)
        return self.vector_store.search(
            query_vector=query_vector,
            top_k=limit,
            source_type=source_type,
            source_id=source_id,
            document_id=document_id,
        )

    def delete_source(self, source_type: str, source_id: str) -> None:
        """Remove all indexed evidence chunks for a source."""
        self.vector_store.delete_source_chunks(
            source_type=source_type,
            source_id=source_id,
        )

    def delete_document(self, document_id: str) -> None:
        """Remove all indexed evidence chunks for a PDF document."""
        self.delete_source(source_type="pdf", source_id=document_id)

    def close(self) -> None:
        """Release underlying vector store resources."""
        self.vector_store.close()
