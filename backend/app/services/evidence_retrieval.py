"""Semantic evidence retrieval service combining chunking, embeddings, and Qdrant."""

from collections.abc import Sequence
from typing import Any

from app.core.config import settings
from app.services.bm25 import BM25Index, reciprocal_rank_fusion
from app.services.embedding_provider import EmbeddingProvider, OllamaEmbeddingProvider
from app.services.pdf_extractor import ExtractedPage
from app.services.text_chunker import TextChunk, TextChunker
from app.services.vector_store import QdrantVectorStore, RetrievedPassage


def _passage_key(passage: RetrievedPassage) -> str:
    """Stable deduplication key preserving source isolation."""
    return f"{passage.source_type}:{passage.source_id}:{passage.chunk_index}"


class EvidenceRetrievalService:
    """Index source evidence chunks and retrieve semantic evidence for claims."""

    def __init__(
        self,
        embedding_provider: EmbeddingProvider | None = None,
        vector_store: QdrantVectorStore | None = None,
        text_chunker: TextChunker | None = None,
        default_top_k: int | None = None,
        hybrid_search: bool | None = None,
        rrf_k: int | None = None,
        hybrid_candidate_limit: int | None = None,
    ) -> None:
        self.embedding_provider = embedding_provider or OllamaEmbeddingProvider()
        self.vector_store = vector_store or QdrantVectorStore()
        self.text_chunker = text_chunker or TextChunker()
        self.default_top_k = (
            default_top_k if default_top_k is not None else settings.retrieval_top_k
        )
        self.hybrid_search = (
            hybrid_search if hybrid_search is not None else settings.hybrid_search_enabled
        )
        self.rrf_k = rrf_k if rrf_k is not None else settings.hybrid_rrf_k
        self.hybrid_candidate_limit = (
            hybrid_candidate_limit
            if hybrid_candidate_limit is not None
            else settings.hybrid_candidate_limit
        )

        if self.default_top_k <= 0:
            raise ValueError("default_top_k must be positive.")
        if self.rrf_k <= 0:
            raise ValueError("rrf_k must be positive.")
        if self.hybrid_candidate_limit <= 0:
            raise ValueError("hybrid_candidate_limit must be positive.")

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

        candidate_limit = max(limit, self.hybrid_candidate_limit) if self.hybrid_search else limit
        query_vector = self.embedding_provider.embed(query)
        dense_passages = self.vector_store.search(
            query_vector=query_vector,
            top_k=candidate_limit,
            source_type=source_type,
            source_id=source_id,
            document_id=document_id,
        )
        if not self.hybrid_search:
            return dense_passages[:limit]

        is_source_scoped = document_id is not None or source_id is not None
        pool = self.vector_store.list_source_passages(
            source_type=source_type,
            source_id=source_id,
            document_id=document_id,
            limit=None if is_source_scoped else 500,
        )
        if not pool:
            return dense_passages[:limit]

        # Build passage lookup preserving dense cosine score when available.
        by_key: dict[str, RetrievedPassage] = {
            _passage_key(p): p for p in pool
        }
        dense_keys: list[str] = []
        for p in dense_passages:
            key = _passage_key(p)
            by_key[key] = p
            dense_keys.append(key)

        bm25 = BM25Index([p.text for p in pool])
        bm25_hits = bm25.top_k(query, candidate_limit)
        bm25_keys = [_passage_key(pool[idx]) for idx, _ in bm25_hits]

        fused = reciprocal_rank_fusion(
            [dense_keys, bm25_keys],
            k=self.rrf_k,
        )
        if not fused:
            return dense_passages[:limit]

        ranked_keys = sorted(
            fused.keys(),
            key=lambda key: (-fused[key], -(by_key[key].score if key in by_key else 0.0), key),
        )
        return [by_key[key] for key in ranked_keys[:limit] if key in by_key]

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
