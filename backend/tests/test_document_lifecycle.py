
"""Integration tests for document retrieval and deletion."""

from io import BytesIO

from fastapi.testclient import TestClient
from pypdf import PdfWriter
import pytest

from app.api.routes.documents import get_evidence_retrieval_service
from app.core.config import settings
from app.core.database import Base, create_db_engine, create_session_factory, get_db
from app.main import app
from app.services.evidence_retrieval import EvidenceRetrievalService
from app.services.pdf_extractor import ExtractedPage
from app.services.vector_store import QdrantVectorStore


class _StubEmbeddingProvider:
    def embed(self, text: str) -> list[float]:
        vector = [0.0] * 768
        is_water_related = any(
            term in text.lower() for term in ("water", "boil", "celsius")
        )
        vector[0 if is_water_related else 1] = 1.0
        return vector

    def embed_batch(self, texts) -> list[list[float]]:
        return [self.embed(t) for t in texts]


@pytest.fixture(autouse=True)
def isolated_backend(tmp_path):
    """Isolate database and Qdrant vector store for each test."""

    engine = create_db_engine(f"sqlite:///{(tmp_path / 'lifecycle.db').as_posix()}")
    Base.metadata.create_all(bind=engine)
    session_factory = create_session_factory(engine)
    retrieval = EvidenceRetrievalService(
        embedding_provider=_StubEmbeddingProvider(),
        vector_store=QdrantVectorStore(path=":memory:", collection_name="lifecycle_docs", vector_size=768),
    )

    def override_get_db():
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_evidence_retrieval_service] = lambda: retrieval
    try:
        yield retrieval
    finally:
        app.dependency_overrides.pop(get_db, None)
        app.dependency_overrides.pop(get_evidence_retrieval_service, None)
        retrieval.close()
        engine.dispose()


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


def test_retrieve_document_evidence_returns_passage_metadata(
    tmp_path,
    monkeypatch,
    isolated_backend,
):
    document_id, _ = upload_test_pdf(tmp_path, monkeypatch)
    isolated_backend.index_pages(
        document_id=document_id,
        pages=[
            ExtractedPage(page_number=3, text="Water boils at 100 degrees Celsius."),
            ExtractedPage(page_number=4, text="The Pacific Ocean is vast."),
        ],
    )

    response = client.post(
        f"/api/v1/documents/{document_id}/retrieve",
        json={"query": "At what temperature does water boil?", "top_k": 1},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["document_id"] == document_id
    assert data["query"] == "At what temperature does water boil?"
    assert data["passages"] == [
        {
            "text": "Water boils at 100 degrees Celsius.",
            "document_id": document_id,
            "page_number": 3,
            "score": pytest.approx(1.0),
        }
    ]


def test_retrieve_document_evidence_never_returns_another_document(
    tmp_path,
    monkeypatch,
    isolated_backend,
):
    requested_id, _ = upload_test_pdf(tmp_path, monkeypatch)
    other_id, _ = upload_test_pdf(tmp_path, monkeypatch)
    isolated_backend.index_pages(
        document_id=requested_id,
        pages=[ExtractedPage(page_number=1, text="Evidence from the requested PDF.")],
    )
    isolated_backend.index_pages(
        document_id=other_id,
        pages=[ExtractedPage(page_number=2, text="Evidence from another PDF.")],
    )

    response = client.post(
        f"/api/v1/documents/{requested_id}/retrieve",
        json={"query": "Evidence", "top_k": 10},
    )

    assert response.status_code == 200
    passages = response.json()["passages"]
    assert passages
    assert {passage["document_id"] for passage in passages} == {requested_id}
    assert {passage["text"] for passage in passages} == {
        "Evidence from the requested PDF."
    }


def test_retrieve_document_evidence_for_missing_document_returns_404():
    response = client.post(
        "/api/v1/documents/00000000-0000-0000-0000-000000000000/retrieve",
        json={"query": "Any evidence?"},
    )

    assert response.status_code == 404


def test_retrieve_document_evidence_with_no_matches_returns_empty_passages(
    tmp_path,
    monkeypatch,
):
    document_id, _ = upload_test_pdf(tmp_path, monkeypatch)

    response = client.post(
        f"/api/v1/documents/{document_id}/retrieve",
        json={"query": "Any evidence?"},
    )

    assert response.status_code == 200
    assert response.json()["passages"] == []


@pytest.mark.parametrize(
    "payload",
    [
        {"query": ""},
        {"query": "   "},
        {"query": "Evidence", "top_k": 0},
        {"query": "Evidence", "top_k": 51},
        {"query": "Evidence", "top_k": True},
        {"top_k": 5},
    ],
)
def test_retrieve_document_evidence_rejects_invalid_requests(payload):
    response = client.post(
        "/api/v1/documents/00000000-0000-0000-0000-000000000000/retrieve",
        json=payload,
    )

    assert response.status_code == 422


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
