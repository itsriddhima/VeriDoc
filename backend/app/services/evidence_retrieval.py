"""Semantic evidence retrieval service combining chunking, embeddings, and Qdrant."""

from collections.abc import Sequence

from app.core.config import settings
from app.services.embedding_provider import EmbeddingProvider, OllamaEmbeddingProvider
from app.services.pdf_extractor import ExtractedPage
from app.services.text_chunker import TextChunker
from app.services.vector_store import QdrantVectorStore, RetrievedPassage


class EvidenceRetrievalService:
    """Index extracted document pages and retrieve semantic evidence for claims."""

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

    def index_pages(
        self,
        document_id: str,
        pages: Sequence[ExtractedPage],
    ) -> int:
        """Chunk extracted PDF pages, embed them, and replace document chunks in Qdrant."""
        chunks = self.text_chunker.chunk_pages(document_id=document_id, pages=pages)
        if not chunks:
            return self.vector_store.replace_document_chunks(
                document_id=document_id,
                chunks=[],
                embeddings=[],
            )

        embeddings = self.embedding_provider.embed_batch(
            [chunk.text for chunk in chunks]
        )
        return self.vector_store.replace_document_chunks(
            document_id=document_id,
            chunks=chunks,
            embeddings=embeddings,
        )

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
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
            document_id=document_id,
        )

    def delete_document(self, document_id: str) -> None:
        """Remove all indexed evidence chunks for a document."""
        self.vector_store.delete_document_chunks(document_id)

    def close(self) -> None:
        """Release underlying vector store resources."""
        self.vector_store.close()
