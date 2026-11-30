
"""Response schemas for document operations."""

from pydantic import BaseModel, Field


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
