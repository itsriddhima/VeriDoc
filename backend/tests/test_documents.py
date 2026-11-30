
"""Integration tests for document upload API."""

from io import BytesIO
from uuid import UUID

from fastapi.testclient import TestClient
from pypdf import PdfWriter

from app.core.config import settings
from app.main import app


client = TestClient(app)


def create_pdf() -> bytes:
    """Generate a valid one-page PDF."""

    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)

    output = BytesIO()
    writer.write(output)

    return output.getvalue()


def test_upload_valid_pdf(tmp_path, monkeypatch):
    """A valid PDF should be stored and return metadata."""

    monkeypatch.setattr(settings, "upload_dir", tmp_path)

    response = client.post(
        "/api/v1/documents",
        files={
            "file": (
                "sample.pdf",
                create_pdf(),
                "application/pdf",
            )
        },
    )

    assert response.status_code == 201

    data = response.json()

    assert data["filename"] == "sample.pdf"
    assert data["page_count"] == 1
    assert data["extraction_status"] == "completed"

    UUID(data["document_id"])

    stored_file = tmp_path / f"{data['document_id']}.pdf"
    assert stored_file.exists()


def test_upload_invalid_pdf(tmp_path, monkeypatch):
    """Invalid PDF content should return HTTP 400."""

    monkeypatch.setattr(settings, "upload_dir", tmp_path)

    response = client.post(
        "/api/v1/documents",
        files={
            "file": (
                "invalid.pdf",
                b"This is not a PDF",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 400
    assert "valid PDF" in response.json()["detail"]
    assert list(tmp_path.glob("*.pdf")) == []


def test_upload_unsupported_content_type():
    """Unsupported content types should be rejected."""

    response = client.post(
        "/api/v1/documents",
        files={
            "file": (
                "sample.txt",
                b"Some text",
                "text/plain",
            )
        },
    )

    assert response.status_code == 400
    assert "Only PDF" in response.json()["detail"]


def test_upload_exceeding_size_limit(monkeypatch):
    """Uploads exceeding the configured limit should return HTTP 413."""

    monkeypatch.setattr(settings, "max_upload_size", 10)

    response = client.post(
        "/api/v1/documents",
        files={
            "file": (
                "large.pdf",
                b"x" * 11,
                "application/pdf",
            )
        },
    )

    assert response.status_code == 413


def test_upload_without_file():
    """A missing upload field should return HTTP 422."""

    response = client.post("/api/v1/documents")

    assert response.status_code == 422
