
"""Integration tests for document retrieval and deletion."""

from io import BytesIO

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


def upload_test_pdf(tmp_path, monkeypatch) -> tuple[str, bytes]:
    """Upload a PDF and return its ID and original bytes."""

    monkeypatch.setattr(settings, "upload_dir", tmp_path)

    original_content = create_pdf()

    response = client.post(
        "/api/v1/documents",
        files={
            "file": (
                "sample.pdf",
                original_content,
                "application/pdf",
            )
        },
    )

    assert response.status_code == 201

    document_id = response.json()["document_id"]

    return document_id, original_content


def test_retrieve_existing_document(tmp_path, monkeypatch):
    document_id, original_content = upload_test_pdf(
        tmp_path, monkeypatch
    )

    response = client.get(f"/api/v1/documents/{document_id}")

    assert response.status_code == 200
    assert response.content == original_content
    assert response.headers["content-type"] == "application/pdf"


def test_retrieve_nonexistent_document():
    response = client.get(
        "/api/v1/documents/00000000-0000-0000-0000-000000000000"
    )

    assert response.status_code == 404


def test_retrieve_invalid_document_id():
    response = client.get("/api/v1/documents/not-a-uuid")

    assert response.status_code == 404


def test_delete_existing_document(tmp_path, monkeypatch):
    document_id, _ = upload_test_pdf(tmp_path, monkeypatch)

    response = client.delete(f"/api/v1/documents/{document_id}")

    assert response.status_code == 204

    stored_file = tmp_path / f"{document_id}.pdf"
    assert not stored_file.exists()


def test_delete_nonexistent_document():
    response = client.delete(
        "/api/v1/documents/00000000-0000-0000-0000-000000000000"
    )

    assert response.status_code == 404


def test_deleted_document_cannot_be_retrieved(tmp_path, monkeypatch):
    document_id, _ = upload_test_pdf(tmp_path, monkeypatch)

    delete_response = client.delete(
        f"/api/v1/documents/{document_id}"
    )

    assert delete_response.status_code == 204

    get_response = client.get(
        f"/api/v1/documents/{document_id}"
    )

    assert get_response.status_code == 404
