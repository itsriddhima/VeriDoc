
"""Response schemas for document operations."""

from pydantic import BaseModel, Field, field_validator


class ExtractedPageResponse(BaseModel):
    """Extracted text metadata for an individual page."""

    page_number: int = Field(ge=1)
    character_count: int = Field(ge=0)
    has_text: bool


class DocumentUploadResponse(BaseModel):
    """Response returned after successful document ingestion."""

    document_id: str
    filename: str
    content_type: str
    page_count: int
    extraction_status: str
    pages: list[ExtractedPageResponse]


class DocumentEvidenceRequest(BaseModel):
    """Request body for retrieving evidence from one PDF document."""

    query: str = Field(..., min_length=1)
    top_k: int | None = Field(default=None, ge=1, le=50, strict=True)

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        """Reject whitespace-only queries and normalize surrounding whitespace."""
        query = value.strip()
        if not query:
            raise ValueError("Query must be a non-empty string.")
        return query


class DocumentEvidencePassageResponse(BaseModel):
    """A retrieved passage with its PDF location and similarity score."""

    text: str
    document_id: str
    page_number: int | None = Field(default=None, ge=1)
    score: float


class DocumentEvidenceResponse(BaseModel):
    """Evidence passages retrieved from a single PDF document."""

    document_id: str
    query: str
    passages: list[DocumentEvidencePassageResponse]
