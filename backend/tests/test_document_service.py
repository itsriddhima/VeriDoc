
"""Tests for the document ingestion service."""

from io import BytesIO
from tempfile import TemporaryDirectory
from pathlib import Path

import pytest
from pypdf import PdfWriter

from app.services.document_service import (
    DocumentService,
    DocumentValidationError,
)
from app.services.file_storage import LocalFileStorage


def create_pdf() -> bytes:
    """Create a valid one-page PDF in memory."""

    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)

    output = BytesIO()
    writer.write(output)

    return output.getvalue()


def create_service(directory: str) -> DocumentService:
    """Create a service using isolated temporary storage."""

    storage = LocalFileStorage(Path(directory))
    return DocumentService(storage=storage)


def test_valid_pdf_is_ingested():
    with TemporaryDirectory() as directory:
        service = create_service(directory)

        response = service.ingest_document(
            filename="sample.pdf",
            content_type="application/pdf",
            content=create_pdf(),
        )

        stored_file = Path(directory) / f"{response.document_id}.pdf"

        assert response.filename == "sample.pdf"
        assert response.page_count == 1
        assert response.extraction_status == "completed"
        assert stored_file.exists()


def test_invalid_content_type_is_rejected():
    with TemporaryDirectory() as directory:
        service = create_service(directory)

        with pytest.raises(DocumentValidationError, match="Only PDF"):
            service.ingest_document(
                filename="sample.txt",
                content_type="text/plain",
                content=b"sample content",
            )


def test_empty_content_is_rejected():
    with TemporaryDirectory() as directory:
        service = create_service(directory)

        with pytest.raises(DocumentValidationError, match="empty"):
            service.ingest_document(
                filename="sample.pdf",
                content_type="application/pdf",
                content=b"",
            )


def test_invalid_pdf_is_rejected():
    with TemporaryDirectory() as directory:
        service = create_service(directory)

        with pytest.raises(DocumentValidationError, match="valid PDF"):
            service.ingest_document(
                filename="sample.pdf",
                content_type="application/pdf",
                content=b"This is not a PDF",
            )


def test_filename_path_is_not_used_for_storage():
    with TemporaryDirectory() as directory:
        service = create_service(directory)

        response = service.ingest_document(
            filename="C:\\Users\\someone\\sample.pdf",
            content_type="application/pdf",
            content=create_pdf(),
        )

        assert response.filename == "sample.pdf"
        assert len(list(Path(directory).glob("*.pdf"))) == 1
