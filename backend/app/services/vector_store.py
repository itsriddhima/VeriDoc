"""Qdrant local vector storage for indexed evidence chunks."""

from collections.abc import Sequence
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any
import uuid

from qdrant_client import QdrantClient, models

from app.core.config import settings
from app.services.text_chunker import TextChunk


class VectorStoreError(Exception):
    """Raised when vector storage operations fail."""


@dataclass(frozen=True)
class RetrievedPassage:
    """A passage retrieved from the vector store with source, locator, and score."""

    text: str
    source_type: str
    source_id: str
    chunk_index: int
    score: float
    locator_type: str | None = None
    locator: dict[str, Any] | None = None

    @property
    def document_id(self) -> str | None:
        """Return the document ID when this passage originates from a PDF source."""
        return self.source_id if self.source_type == "pdf" else None

    @property
    def page_number(self) -> int | None:
        """Return the 1-based page number when present in locator metadata."""
        if not isinstance(self.locator, dict):
            return None
        page = self.locator.get("page_number")
        if isinstance(page, bool) or not isinstance(page, int):
            return None
        return page


class QdrantVectorStore:
    """Local Qdrant vector store for source-agnostic evidence chunk embeddings."""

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

    def replace_source_chunks(
        self,
        source_type: str,
        source_id: str,
        chunks: Sequence[TextChunk],
        embeddings: Sequence[Sequence[float]],
    ) -> int:
        """Replace all indexed chunks for a source without leaving stale chunks."""
        self._validate_source_identity(source_type, source_id)
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length.")

        for chunk in chunks:
            if chunk.source_type != source_type or chunk.source_id != source_id:
                raise ValueError(
                    f"Chunk source ({chunk.source_type}, {chunk.source_id}) does not match "
                    f"({source_type}, {source_id})."
                )

        if not chunks:
            self.delete_source_chunks(source_type=source_type, source_id=source_id)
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
                f"Failed to upsert replacement chunks for {source_type} '{source_id}': {exc}"
            ) from exc

        stale_filter = self._build_source_filter(
            source_type=source_type,
            source_id=source_id,
            exclude_point_ids=new_point_ids,
        )
        try:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.FilterSelector(filter=stale_filter),
            )
        except Exception as exc:
            raise VectorStoreError(
                f"Upserted new chunks for {source_type} '{source_id}', "
                f"but failed to remove stale chunks: {exc}"
            ) from exc

        return len(points)

    def replace_document_chunks(
        self,
        document_id: str,
        chunks: Sequence[TextChunk],
        embeddings: Sequence[Sequence[float]],
    ) -> int:
        """Replace all indexed chunks for a PDF document without leaving stale chunks."""
        return self.replace_source_chunks(
            source_type="pdf",
            source_id=document_id,
            chunks=chunks,
            embeddings=embeddings,
        )

    def search(
        self,
        query_vector: Sequence[float],
        top_k: int | None = None,
        source_type: str | None = None,
        source_id: str | None = None,
        document_id: str | None = None,
    ) -> list[RetrievedPassage]:
        """Search for the top-k most similar passages in Qdrant."""
        limit = top_k if top_k is not None else settings.retrieval_top_k
        if limit <= 0:
            raise ValueError("top_k must be positive.")

        if document_id is not None:
            if not isinstance(document_id, str) or not document_id.strip():
                raise ValueError("document_id cannot be empty.")
            if source_type is not None and source_type != "pdf":
                raise ValueError("document_id filter can only be used with source_type='pdf'.")
            if source_id is not None and source_id != document_id:
                raise ValueError("Conflicting document_id and source_id filters.")
            source_type = "pdf"
            source_id = document_id

        if source_type is not None and (not isinstance(source_type, str) or not source_type.strip()):
            raise ValueError("source_type cannot be empty.")
        if source_id is not None and (not isinstance(source_id, str) or not source_id.strip()):
            raise ValueError("source_id cannot be empty.")

        validated_query = self._validate_vector(query_vector, label="query vector")

        try:
            if not self.client.collection_exists(self.collection_name):
                return []

            query_filter = self._build_source_filter(
                source_type=source_type,
                source_id=source_id,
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

    def list_source_passages(
        self,
        source_type: str | None = None,
        source_id: str | None = None,
        document_id: str | None = None,
        limit: int | None = 500,
    ) -> list[RetrievedPassage]:
        """List stored passages matching the exact source/document isolation filter."""
        if limit is not None and limit <= 0:
            raise ValueError("limit must be positive.")

        if document_id is not None:
            if not isinstance(document_id, str) or not document_id.strip():
                raise ValueError("document_id cannot be empty.")
            if source_type is not None and source_type != "pdf":
                raise ValueError("Conflicting document_id and source_type filters.")
            if source_id is not None and source_id != document_id:
                raise ValueError("Conflicting document_id and source_id filters.")
            source_type = "pdf"
            source_id = document_id

        if source_type is not None and (not isinstance(source_type, str) or not source_type.strip()):
            raise ValueError("source_type cannot be empty.")
        if source_id is not None and (not isinstance(source_id, str) or not source_id.strip()):
            raise ValueError("source_id cannot be empty.")

        try:
            if not self.client.collection_exists(self.collection_name):
                return []

            scroll_filter = self._build_source_filter(
                source_type=source_type,
                source_id=source_id,
            )
            passages: list[RetrievedPassage] = []
            offset: Any = None
            while limit is None or len(passages) < limit:
                batch_limit = 200 if limit is None else min(200, limit - len(passages))
                points, offset = self.client.scroll(
                    collection_name=self.collection_name,
                    scroll_filter=scroll_filter,
                    limit=batch_limit,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
                for point in points:
                    payload = point.payload or {}
                    text = payload.get("text")
                    p_source_type = payload.get("source_type")
                    p_source_id = payload.get("source_id")
                    chunk_index = payload.get("chunk_index")
                    if (
                        not isinstance(text, str)
                        or not isinstance(p_source_type, str)
                        or not isinstance(p_source_id, str)
                        or isinstance(chunk_index, bool)
                        or not isinstance(chunk_index, int)
                    ):
                        continue
                    passages.append(
                        RetrievedPassage(
                            text=text,
                            source_type=p_source_type,
                            source_id=p_source_id,
                            chunk_index=chunk_index,
                            score=0.0,
                            locator_type=payload.get("locator_type"),
                            locator=dict(payload["locator"]) if isinstance(payload.get("locator"), dict) else None,
                        )
                    )
                if offset is None or not points:
                    break
        except VectorStoreError:
            raise
        except Exception as exc:
            raise VectorStoreError(f"Qdrant scroll failed: {exc}") from exc

        passages.sort(key=lambda p: (p.source_type, p.source_id, p.chunk_index))
        return passages

    def delete_source_chunks(self, source_type: str, source_id: str) -> None:
        """Delete all indexed chunks belonging to the specified source."""
        self._validate_source_identity(source_type, source_id)

        try:
            if not self.client.collection_exists(self.collection_name):
                return

            delete_filter = self._build_source_filter(
                source_type=source_type,
                source_id=source_id,
            )
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.FilterSelector(filter=delete_filter),
            )
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to delete chunks for {source_type} '{source_id}': {exc}"
            ) from exc

    def delete_document_chunks(self, document_id: str) -> None:
        """Delete all indexed chunks belonging to the specified PDF document."""
        self.delete_source_chunks(source_type="pdf", source_id=document_id)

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

    def _validate_source_identity(self, source_type: str, source_id: str) -> None:
        """Ensure source_type and source_id are non-empty strings."""
        if not isinstance(source_type, str) or not source_type.strip():
            raise ValueError("source_type cannot be empty.")
        if not isinstance(source_id, str) or not source_id.strip():
            raise ValueError("source_id cannot be empty.")

    def _build_source_filter(
        self,
        source_type: str | None = None,
        source_id: str | None = None,
        exclude_point_ids: Sequence[str] | None = None,
    ) -> models.Filter | None:
        """Build a Qdrant filter for source isolation, preserving legacy PDF matching."""
        must: list[models.Condition] = []
        should: list[models.Condition] = []

        if source_type is not None and source_id is not None:
            if source_type == "pdf":
                should.extend(
                    [
                        models.Filter(
                            must=[
                                models.FieldCondition(
                                    key="source_type",
                                    match=models.MatchValue(value="pdf"),
                                ),
                                models.FieldCondition(
                                    key="source_id",
                                    match=models.MatchValue(value=source_id),
                                ),
                            ]
                        ),
                        models.Filter(
                            must=[
                                models.FieldCondition(
                                    key="document_id",
                                    match=models.MatchValue(value=source_id),
                                ),
                            ]
                        ),
                    ]
                )
            else:
                must.extend(
                    [
                        models.FieldCondition(
                            key="source_type",
                            match=models.MatchValue(value=source_type),
                        ),
                        models.FieldCondition(
                            key="source_id",
                            match=models.MatchValue(value=source_id),
                        ),
                    ]
                )
        elif source_type is not None:
            must.append(
                models.FieldCondition(
                    key="source_type",
                    match=models.MatchValue(value=source_type),
                )
            )
        elif source_id is not None:
            should.extend(
                [
                    models.FieldCondition(
                        key="source_id",
                        match=models.MatchValue(value=source_id),
                    ),
                    models.FieldCondition(
                        key="document_id",
                        match=models.MatchValue(value=source_id),
                    ),
                ]
            )

        must_not: list[models.Condition] = []
        if exclude_point_ids:
            must_not.append(models.HasIdCondition(has_id=list(exclude_point_ids)))

        if not must and not should and not must_not:
            return None

        return models.Filter(
            must=must or None,
            should=should or None,
            must_not=must_not or None,
        )

    def _build_point_id(self, chunk: TextChunk) -> str:
        """Generate a deterministic UUID5 point ID for a chunk."""
        if chunk.source_type == "pdf" and chunk.page_number is not None:
            seed = f"{chunk.source_id}:{chunk.page_number}:{chunk.chunk_index}"
        else:
            seed = f"{chunk.source_type}:{chunk.source_id}:{chunk.chunk_index}"
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, seed))

    def _build_payload(self, chunk: TextChunk) -> dict[str, Any]:
        """Build and validate a Qdrant point payload from a TextChunk."""
        if not isinstance(chunk.source_type, str) or not chunk.source_type.strip():
            raise ValueError("Chunk source_type cannot be empty.")
        if not isinstance(chunk.source_id, str) or not chunk.source_id.strip():
            raise ValueError("Chunk source_id cannot be empty.")
        if (
            isinstance(chunk.chunk_index, bool)
            or not isinstance(chunk.chunk_index, int)
            or chunk.chunk_index < 0
        ):
            raise ValueError("Chunk chunk_index must be an integer >= 0.")
        if not isinstance(chunk.text, str):
            raise ValueError("Chunk text must be a string.")
        if chunk.locator_type is not None and (
            not isinstance(chunk.locator_type, str) or not chunk.locator_type.strip()
        ):
            raise ValueError("Chunk locator_type must be a non-empty string or None.")
        if chunk.locator is not None and not isinstance(chunk.locator, dict):
            raise ValueError("Chunk locator must be a dict or None.")

        payload: dict[str, Any] = {
            "source_type": chunk.source_type,
            "source_id": chunk.source_id,
            "chunk_index": chunk.chunk_index,
            "text": chunk.text,
        }
        if chunk.locator_type is not None:
            payload["locator_type"] = chunk.locator_type
        if chunk.locator is not None:
            if "page_number" in chunk.locator:
                page = chunk.locator["page_number"]
                if isinstance(page, bool) or not isinstance(page, int) or page < 1:
                    raise ValueError("Locator 'page_number' must be an integer >= 1.")
            payload["locator"] = dict(chunk.locator)

        if chunk.source_type == "pdf":
            payload["document_id"] = chunk.source_id
            if chunk.page_number is not None:
                payload["page_number"] = chunk.page_number

        return payload

    def _build_points(
        self,
        chunks: Sequence[TextChunk],
        embeddings: Sequence[Sequence[float]],
    ) -> list[models.PointStruct]:
        """Build deterministic Qdrant PointStruct records from chunks and vectors."""
        points: list[models.PointStruct] = []
        for chunk, embedding in zip(chunks, embeddings, strict=True):
            validated_vector = self._validate_vector(embedding, label="chunk vector")
            point_id = self._build_point_id(chunk)
            payload = self._build_payload(chunk)
            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=validated_vector,
                    payload=payload,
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

        is_legacy_pdf = (
            "source_type" not in payload
            and "source_id" not in payload
            and "document_id" in payload
        )

        if is_legacy_pdf:
            required_keys = ("text", "document_id", "page_number", "chunk_index")
        else:
            required_keys = ("text", "source_type", "source_id", "chunk_index")

        missing = [key for key in required_keys if key not in payload]
        if missing:
            raise VectorStoreError(
                f"Qdrant search result payload is missing required field(s): {', '.join(missing)}."
            )

        text = payload["text"]
        chunk_index = payload["chunk_index"]
        score = point.score

        if not isinstance(text, str):
            raise VectorStoreError("Qdrant payload field 'text' must be a string.")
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

        if is_legacy_pdf:
            document_id = payload["document_id"]
            page_number = payload["page_number"]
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
            return RetrievedPassage(
                text=text,
                source_type="pdf",
                source_id=document_id,
                chunk_index=chunk_index,
                score=float(score),
                locator_type="page",
                locator={"page_number": page_number},
            )

        source_type = payload["source_type"]
        source_id = payload["source_id"]
        if not isinstance(source_type, str) or not source_type.strip():
            raise VectorStoreError(
                "Qdrant payload field 'source_type' must be a non-empty string."
            )
        if not isinstance(source_id, str) or not source_id.strip():
            raise VectorStoreError(
                "Qdrant payload field 'source_id' must be a non-empty string."
            )

        locator_type = payload.get("locator_type")
        if locator_type is not None and (
            not isinstance(locator_type, str) or not locator_type.strip()
        ):
            raise VectorStoreError(
                "Qdrant payload field 'locator_type' must be a non-empty string or None."
            )

        locator = payload.get("locator")
        if locator is not None and not isinstance(locator, dict):
            raise VectorStoreError(
                "Qdrant payload field 'locator' must be a dict or None."
            )
        if locator is None and "page_number" in payload:
            page_number = payload["page_number"]
            if (
                isinstance(page_number, bool)
                or not isinstance(page_number, int)
                or page_number < 1
            ):
                raise VectorStoreError(
                    "Qdrant payload field 'page_number' must be an integer >= 1."
                )
            locator_type = locator_type or "page"
            locator = {"page_number": page_number}

        return RetrievedPassage(
            text=text,
            source_type=source_type,
            source_id=source_id,
            chunk_index=chunk_index,
            score=float(score),
            locator_type=locator_type,
            locator=dict(locator) if locator is not None else None,
        )
