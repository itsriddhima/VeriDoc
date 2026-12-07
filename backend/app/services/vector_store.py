"""Qdrant local vector storage for indexed document chunks."""

from collections.abc import Sequence
from dataclasses import dataclass
import math
from pathlib import Path
import uuid

from qdrant_client import QdrantClient, models

from app.core.config import settings
from app.services.text_chunker import TextChunk


class VectorStoreError(Exception):
    """Raised when vector storage operations fail."""


@dataclass(frozen=True)
class RetrievedPassage:
    """A passage retrieved from the vector store with metadata and similarity score."""

    text: str
    document_id: str
    page_number: int
    chunk_index: int
    score: float


class QdrantVectorStore:
    """Local Qdrant vector store for document chunk embeddings."""

    def __init__(
        self,
        client: QdrantClient | None = None,
        path: str | Path | None = None,
        collection_name: str | None = None,
        vector_size: int | None = None,
    ) -> None:
        self.collection_name = (
            collection_name
            if collection_name is not None
            else settings.qdrant_collection_name
        )
        self.vector_size = (
            vector_size if vector_size is not None else settings.embedding_dimensions
        )

        if not self.collection_name:
            raise ValueError("collection_name cannot be empty.")
        if self.vector_size <= 0:
            raise ValueError("vector_size must be positive.")

        if client is not None:
            self.client = client
        elif path == ":memory:":
            self.client = QdrantClient(":memory:")
        else:
            storage_path = Path(path if path is not None else settings.qdrant_path)
            storage_path.mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(storage_path))

    def ensure_collection(self) -> None:
        """Create the Qdrant collection if it does not already exist."""
        try:
            if not self.client.collection_exists(self.collection_name):
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=models.VectorParams(
                        size=self.vector_size,
                        distance=models.Distance.COSINE,
                    ),
                )
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to ensure Qdrant collection '{self.collection_name}': {exc}"
            ) from exc

    def upsert_chunks(
        self,
        chunks: Sequence[TextChunk],
        embeddings: Sequence[Sequence[float]],
    ) -> int:
        """Index text chunks and their embeddings into Qdrant."""
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length.")

        if not chunks:
            return 0

        points = self._build_points(chunks, embeddings)
        self.ensure_collection()
        try:
            self.client.upsert(
                collection_name=self.collection_name,
                points=points,
            )
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to upsert {len(points)} chunk(s) into Qdrant: {exc}"
            ) from exc

        return len(points)

    def replace_document_chunks(
        self,
        document_id: str,
        chunks: Sequence[TextChunk],
        embeddings: Sequence[Sequence[float]],
    ) -> int:
        """Replace all indexed chunks for a document without leaving stale chunks."""
        if not document_id or not document_id.strip():
            raise ValueError("document_id cannot be empty.")
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length.")

        for chunk in chunks:
            if chunk.document_id != document_id:
                raise ValueError(
                    f"Chunk document_id '{chunk.document_id}' does not match '{document_id}'."
                )

        if not chunks:
            self.delete_document_chunks(document_id)
            return 0

        points = self._build_points(chunks, embeddings)
        new_point_ids = [point.id for point in points]

        self.ensure_collection()
        try:
            self.client.upsert(
                collection_name=self.collection_name,
                points=points,
            )
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to upsert replacement chunks for document '{document_id}': {exc}"
            ) from exc

        try:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="document_id",
                                match=models.MatchValue(value=document_id),
                            )
                        ],
                        must_not=[models.HasIdCondition(has_id=new_point_ids)],
                    )
                ),
            )
        except Exception as exc:
            raise VectorStoreError(
                f"Upserted new chunks for document '{document_id}', "
                f"but failed to remove stale chunks: {exc}"
            ) from exc

        return len(points)

    def search(
        self,
        query_vector: Sequence[float],
        top_k: int | None = None,
        document_id: str | None = None,
    ) -> list[RetrievedPassage]:
        """Search for the top-k most similar passages in Qdrant."""
        limit = top_k if top_k is not None else settings.retrieval_top_k
        if limit <= 0:
            raise ValueError("top_k must be positive.")

        validated_query = self._validate_vector(query_vector, label="query vector")

        try:
            if not self.client.collection_exists(self.collection_name):
                return []

            query_filter = None
            if document_id is not None:
                query_filter = models.Filter(
                    must=[
                        models.FieldCondition(
                            key="document_id",
                            match=models.MatchValue(value=document_id),
                        )
                    ]
                )

            response = self.client.query_points(
                collection_name=self.collection_name,
                query=validated_query,
                query_filter=query_filter,
                limit=limit,
                with_payload=True,
            )
        except VectorStoreError:
            raise
        except Exception as exc:
            raise VectorStoreError(f"Qdrant search failed: {exc}") from exc

        return [self._parse_retrieved_passage(point) for point in response.points]

    def delete_document_chunks(self, document_id: str) -> None:
        """Delete all indexed chunks belonging to the specified document."""
        if not document_id or not document_id.strip():
            raise ValueError("document_id cannot be empty.")

        try:
            if not self.client.collection_exists(self.collection_name):
                return

            self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="document_id",
                                match=models.MatchValue(value=document_id),
                            )
                        ]
                    )
                ),
            )
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to delete chunks for document '{document_id}': {exc}"
            ) from exc

    def close(self) -> None:
        """Close the underlying Qdrant client."""
        self.client.close()

    def _validate_vector(
        self,
        vector: Sequence[float],
        label: str = "vector",
    ) -> list[float]:
        """Validate vector length and ensure all elements are finite numbers."""
        if len(vector) != self.vector_size:
            raise ValueError(
                f"Expected {self.vector_size}-dimensional {label}, got {len(vector)}."
            )

        validated: list[float] = []
        for value in vector:
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(
                    f"Invalid {label}: all values must be finite numbers."
                )
            validated.append(float(value))
        return validated

    def _build_points(
        self,
        chunks: Sequence[TextChunk],
        embeddings: Sequence[Sequence[float]],
    ) -> list[models.PointStruct]:
        """Build deterministic Qdrant PointStruct records from chunks and vectors."""
        points: list[models.PointStruct] = []
        for chunk, embedding in zip(chunks, embeddings, strict=True):
            validated_vector = self._validate_vector(embedding, label="chunk vector")
            point_id = str(
                uuid.uuid5(
                    uuid.NAMESPACE_DNS,
                    f"{chunk.document_id}:{chunk.page_number}:{chunk.chunk_index}",
                )
            )
            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=validated_vector,
                    payload={
                        "document_id": chunk.document_id,
                        "page_number": chunk.page_number,
                        "chunk_index": chunk.chunk_index,
                        "text": chunk.text,
                    },
                )
            )
        return points

    def _parse_retrieved_passage(
        self,
        point: models.ScoredPoint,
    ) -> RetrievedPassage:
        """Validate a Qdrant search result point and convert it to RetrievedPassage."""
        payload = point.payload
        if not isinstance(payload, dict):
            raise VectorStoreError("Qdrant search result is missing a valid payload.")

        required_keys = ("text", "document_id", "page_number", "chunk_index")
        missing = [key for key in required_keys if key not in payload]
        if missing:
            raise VectorStoreError(
                f"Qdrant search result payload is missing required field(s): {', '.join(missing)}."
            )

        text = payload["text"]
        document_id = payload["document_id"]
        page_number = payload["page_number"]
        chunk_index = payload["chunk_index"]
        score = point.score

        if not isinstance(text, str):
            raise VectorStoreError("Qdrant payload field 'text' must be a string.")
        if not isinstance(document_id, str) or not document_id.strip():
            raise VectorStoreError(
                "Qdrant payload field 'document_id' must be a non-empty string."
            )
        if (
            isinstance(page_number, bool)
            or not isinstance(page_number, int)
            or page_number < 1
        ):
            raise VectorStoreError(
                "Qdrant payload field 'page_number' must be an integer >= 1."
            )
        if (
            isinstance(chunk_index, bool)
            or not isinstance(chunk_index, int)
            or chunk_index < 0
        ):
            raise VectorStoreError(
                "Qdrant payload field 'chunk_index' must be an integer >= 0."
            )
        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(score)
        ):
            raise VectorStoreError("Qdrant search result score must be a finite number.")

        return RetrievedPassage(
            text=text,
            document_id=document_id,
            page_number=page_number,
            chunk_index=chunk_index,
            score=float(score),
        )
