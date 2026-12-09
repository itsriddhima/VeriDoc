"""Pydantic schemas for web evidence ingestion, inspection, and retrieval."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class WebSourceIngestRequest(BaseModel):
    """Request body for ingesting a public webpage URL."""

    url: str = Field(..., min_length=1, max_length=2048)


class WebPageResponse(BaseModel):
    """Persisted webpage metadata."""

    page_id: str
    url: str
    canonical_url: str | None
    title: str | None
    http_status: int | None
    content_hash: str | None
    fetched_at: datetime
    extraction_metadata: dict[str, Any] | None


class WebSourceResponse(BaseModel):
    """Web source summary and ingestion metadata."""

    source_id: str
    original_url: str
    canonical_url: str | None
    title: str | None
    status: str
    created_at: datetime
    extraction_metadata: dict[str, Any] | None
    page_count: int
    indexed_chunk_count: int | None = None
    pages: list[WebPageResponse] = Field(default_factory=list)


class WebSourceListResponse(BaseModel):
    """Paginated list of web sources."""

    sources: list[WebSourceResponse]
    offset: int
    limit: int


class WebRetrieveRequest(BaseModel):
    """Request body for retrieving evidence from a specific web source."""

    query: str = Field(..., min_length=1)
    top_k: int | None = Field(default=None, ge=1, le=50)


class WebRetrievedPassageResponse(BaseModel):
    """Retrieved evidence passage with canonical URL provenance."""

    text: str
    score: float
    source_type: str
    source_id: str
    chunk_index: int
    locator_type: str | None
    locator: dict[str, Any] | None


class WebRetrieveResponse(BaseModel):
    """Response body for web source evidence retrieval."""

    source_id: str
    query: str
    passages: list[WebRetrievedPassageResponse]
