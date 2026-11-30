
"""Orchestration service for document ingestion and management."""

from uuid import uuid4

from app.core.config import settings
from app.schemas.document import (
    DocumentUploadResponse,
    ExtractedPageResponse,
)
from app.services.file_storage import (
    DocumentNotFoundError,
    FileStorageError,
    LocalFileStorage,
)
from app.services.pdf_extractor import (
    PDFExtractionError,
    extract_pdf_pages,
)


class DocumentValidationError(Exception):
    """Raised when an uploaded document fails validation."""


class DocumentService:
    """Coordinates document validation, extraction and storage."""

    def __init__(self, storage: LocalFileStorage | None = None):
        self.storage = storage or LocalFileStorage(settings.upload_dir)
        self.max_upload_size = settings.max_upload_size
        self.allowed_content_types = settings.allowed_content_types

    def ingest_document(
        self,
        filename: str,
        content_type: str,
        content: bytes,
    ) -> DocumentUploadResponse:
        """Validate, extract and store an uploaded PDF."""

        safe_filename = filename.replace("\\", "/").rsplit("/", 1)[-1].strip()

        if not safe_filename:
            raise DocumentValidationError(
                "A valid filename must be provided."
            )

        if content_type not in self.allowed_content_types:
            raise DocumentValidationError(
                "Only PDF documents are supported."
            )

        if not content:
            raise DocumentValidationError("The uploaded file is empty.")

        if len(content) > self.max_upload_size:
            raise DocumentValidationError(
                "The uploaded file exceeds the maximum allowed size."
            )

        try:
            extracted_pages = extract_pdf_pages(content)
        except PDFExtractionError as exc:
            raise DocumentValidationError(str(exc)) from exc

        document_id = str(uuid4())

        self.storage.save(document_id, content)

        page_responses = [
            ExtractedPageResponse(
                page_number=page.page_number,
                character_count=len(page.text),
                has_text=bool(page.text.strip()),
            )
            for page in extracted_pages
        ]

        return DocumentUploadResponse(
            document_id=document_id,
            filename=safe_filename,
            content_type=content_type,
            page_count=len(extracted_pages),
            extraction_status="completed",
            pages=page_responses,
        )

    def get_document_path(self, document_id: str):
        """Retrieve the storage path of an existing document."""

        return self.storage.get_path(document_id)

    def delete_document(self, document_id: str) -> None:
        """Delete an existing document."""

        self.storage.delete(document_id)
