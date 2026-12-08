"""Focused M1 tests for DB-backed PDF ingestion, Qdrant indexing, failure handling, and lifecycle."""

from io import BytesIO
import logging
from pathlib import Path
from uuid import UUID

from fastapi.testclient import TestClient
from pypdf import PdfWriter
import pytest
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

from app.api.routes.documents import get_evidence_retrieval_service
from app.core.config import settings
from app.core.database import Base, create_db_engine, create_session_factory, get_db
from app.main import app
from app.models import Claim, Document, DocumentPage, ExtractionRun, RunDocument
from app.services.document_service import (
    DocumentIndexingError,
    DocumentPersistenceError,
    DocumentService,
    DocumentValidationError,
)
from app.services.embedding_provider import EmbeddingProviderError
from app.services.evidence_retrieval import EvidenceRetrievalService
from app.services.file_storage import FileStorageError, LocalFileStorage
from app.services.pdf_extractor import ExtractedPage
from app.services.vector_store import QdrantVectorStore, VectorStoreError


class KeywordEmbeddingProvider:
    """Deterministic embedding stub that encodes keywords for retrieval verification."""

    def __init__(self, dimensions: int = 768) -> None:
        self.dimensions = dimensions
        self.calls: list[str] = []

    def embed(self, text: str) -> list[float]:
        self.calls.append(text)
        vec = [0.0] * self.dimensions
        lowered = text.lower()
        if "solar" in lowered or "sun" in lowered:
            vec[0] = 1.0
        if "mars" in lowered or "planet" in lowered:
            vec[1] = 1.0
        if not any(vec):
            vec[2] = 1.0
        return vec

    def embed_batch(self, texts) -> list[list[float]]:
        return [self.embed(text) for text in texts]


def _make_pdf_bytes(num_pages: int = 2) -> bytes:
    """Create a valid multi-page PDF."""

    writer = PdfWriter()
    for _ in range(num_pages):
        writer.add_blank_page(width=612, height=792)
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


@pytest.fixture()
def m1_env(tmp_path, monkeypatch):
    """Provide isolated SQLite DB, upload dir, and in-memory Qdrant retrieval service."""

    upload_dir = tmp_path / "uploads"
    monkeypatch.setattr(settings, "upload_dir", upload_dir)

    engine = create_db_engine(f"sqlite:///{(tmp_path / 'm1.db').as_posix()}")
    Base.metadata.create_all(bind=engine)
    session_factory = create_session_factory(engine)

    embedder = KeywordEmbeddingProvider()
    vector_store = QdrantVectorStore(
        path=":memory:",
        collection_name="m1_test_chunks",
        vector_size=768,
    )
    retrieval = EvidenceRetrievalService(
        embedding_provider=embedder,
        vector_store=vector_store,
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
        yield {
            "upload_dir": upload_dir,
            "engine": engine,
            "session_factory": session_factory,
            "retrieval": retrieval,
            "embedder": embedder,
            "vector_store": vector_store,
        }
    finally:
        app.dependency_overrides.pop(get_db, None)
        app.dependency_overrides.pop(get_evidence_retrieval_service, None)
        retrieval.close()
        engine.dispose()


def test_pdf_ingestion_persists_document_pages_and_indexes_qdrant(m1_env, monkeypatch):
    """Successful PDF upload persists Document, DocumentPages, file, and Qdrant vectors."""

    fake_pages = [
        ExtractedPage(page_number=1, text="Solar energy comes from the sun."),
        ExtractedPage(page_number=2, text="Mars is the fourth planet."),
    ]
    monkeypatch.setattr(
        "app.services.document_service.extract_pdf_pages",
        lambda _content: fake_pages,
    )

    client = TestClient(app)
    response = client.post(
        "/api/v1/documents",
        files={"file": ("astronomy.pdf", _make_pdf_bytes(2), "application/pdf")},
    )

    assert response.status_code == 201
    payload = response.json()
    doc_id = payload["document_id"]
    assert payload["filename"] == "astronomy.pdf"
    assert payload["content_type"] == "application/pdf"
    assert payload["page_count"] == 2
    assert payload["extraction_status"] == "completed"
    assert payload["pages"] == [
        {"page_number": 1, "character_count": len(fake_pages[0].text), "has_text": True},
        {"page_number": 2, "character_count": len(fake_pages[1].text), "has_text": True},
    ]

    stored_file = m1_env["upload_dir"] / f"{doc_id}.pdf"
    assert stored_file.is_file()

    with m1_env["session_factory"]() as session:
        doc = session.get(Document, UUID(doc_id))
        assert doc is not None
        assert doc.filename == "astronomy.pdf"
        assert doc.content_type == "application/pdf"
        assert doc.page_count == 2
        assert doc.status == "completed"
        assert doc.file_path == str(stored_file)
        assert [(p.page_number, p.extracted_text, p.character_count) for p in doc.pages] == [
            (1, "Solar energy comes from the sun.", len("Solar energy comes from the sun.")),
            (2, "Mars is the fourth planet.", len("Mars is the fourth planet.")),
        ]

    hits = m1_env["retrieval"].retrieve("sun solar", top_k=2, document_id=doc_id)
    assert len(hits) == 2
    assert hits[0].document_id == doc_id
    assert hits[0].page_number == 1
    assert "Solar energy" in hits[0].text


def test_reindex_is_deterministic_and_prevents_duplicate_pages_or_stale_vectors(m1_env, monkeypatch):
    """Re-indexing uses SQL pages as source of truth and removes stale Qdrant chunks."""

    fake_pages = [
        ExtractedPage(page_number=1, text="Solar energy comes from the sun."),
        ExtractedPage(page_number=2, text="Mars is the fourth planet."),
    ]
    monkeypatch.setattr(
        "app.services.document_service.extract_pdf_pages",
        lambda _content: fake_pages,
    )

    with m1_env["session_factory"]() as session:
        service = DocumentService(
            db=session,
            storage=LocalFileStorage(m1_env["upload_dir"]),
            retrieval_service=m1_env["retrieval"],
        )
        uploaded = service.ingest_document("test.pdf", "application/pdf", _make_pdf_bytes(2))
        doc_uuid = UUID(uploaded.document_id)

        # Update SQL pages (source of truth) to remove page 2 and change page 1
        doc = session.get(Document, doc_uuid)
        doc.pages.clear()
        session.flush()
        doc.pages.append(
            DocumentPage(
                page_number=1,
                extracted_text="Updated solar energy text.",
                character_count=len("Updated solar energy text."),
            )
        )
        doc.page_count = 1
        session.commit()

        count = service.reindex_document(uploaded.document_id)
        assert count == 1

        pages_in_db = session.scalars(
            select(DocumentPage).where(DocumentPage.document_id == doc_uuid)
        ).all()
        assert len(pages_in_db) == 1
        assert pages_in_db[0].page_number == 1

    mars_hits = m1_env["retrieval"].retrieve("Mars planet", top_k=5, document_id=uploaded.document_id)
    assert len(mars_hits) == 1
    assert mars_hits[0].text == "Updated solar energy text."


def test_extraction_failure_leaves_no_file_or_db_record(m1_env):
    """Invalid PDF extraction leaves no stored file and no Document record."""

    with m1_env["session_factory"]() as session:
        service = DocumentService(
            db=session,
            storage=LocalFileStorage(m1_env["upload_dir"]),
            retrieval_service=m1_env["retrieval"],
        )
        with pytest.raises(DocumentValidationError):
            service.ingest_document("bad.pdf", "application/pdf", b"not-a-pdf")

        assert session.scalars(select(Document)).all() == []
    assert list(m1_env["upload_dir"].glob("*.pdf")) == []


def test_storage_failure_leaves_no_db_record(m1_env, monkeypatch):
    """Storage failure prevents DB persistence and vector indexing."""

    with m1_env["session_factory"]() as session:
        storage = LocalFileStorage(m1_env["upload_dir"])

        def fail_save(_doc_id, _content):
            raise FileStorageError("Disk full")

        monkeypatch.setattr(storage, "save", fail_save)
        service = DocumentService(
            db=session,
            storage=storage,
            retrieval_service=m1_env["retrieval"],
        )

        with pytest.raises(FileStorageError, match="Disk full"):
            service.ingest_document("doc.pdf", "application/pdf", _make_pdf_bytes(1))

        assert session.scalars(select(Document)).all() == []


def test_database_flush_failure_cleans_up_stored_file(m1_env, monkeypatch):
    """DB flush failure rolls back and deletes the newly stored PDF file."""

    with m1_env["session_factory"]() as session:
        def fail_flush():
            raise SQLAlchemyError("Simulated DB flush error")

        monkeypatch.setattr(session, "flush", fail_flush)
        service = DocumentService(
            db=session,
            storage=LocalFileStorage(m1_env["upload_dir"]),
            retrieval_service=m1_env["retrieval"],
        )

        with pytest.raises(DocumentPersistenceError):
            service.ingest_document("doc.pdf", "application/pdf", _make_pdf_bytes(1))

    assert list(m1_env["upload_dir"].glob("*.pdf")) == []


def test_qdrant_failure_rolls_back_db_and_cleans_up_file(m1_env, monkeypatch):
    """Qdrant/embedding failure rolls back SQL, cleans up file, and never reports success."""

    monkeypatch.setattr(
        "app.services.document_service.extract_pdf_pages",
        lambda _content: [ExtractedPage(page_number=1, text="Solar energy.")],
    )

    def fail_index(*_args, **_kwargs):
        raise EmbeddingProviderError("Ollama down")

    monkeypatch.setattr(m1_env["retrieval"], "index_pages", fail_index)

    client = TestClient(app)
    response = client.post(
        "/api/v1/documents",
        files={"file": ("doc.pdf", _make_pdf_bytes(1), "application/pdf")},
    )
    assert response.status_code == 500

    with m1_env["session_factory"]() as session:
        assert session.scalars(select(Document)).all() == []
        assert session.scalars(select(DocumentPage)).all() == []
    assert list(m1_env["upload_dir"].glob("*.pdf")) == []


def test_db_commit_failure_after_indexing_cleans_up_file_and_vectors(m1_env, monkeypatch):
    """DB commit failure after Qdrant indexing removes both the stored file and vectors."""

    monkeypatch.setattr(
        "app.services.document_service.extract_pdf_pages",
        lambda _content: [ExtractedPage(page_number=1, text="Solar energy.")],
    )

    with m1_env["session_factory"]() as session:
        def fail_commit():
            raise SQLAlchemyError("Simulated commit failure")

        monkeypatch.setattr(session, "commit", fail_commit)
        service = DocumentService(
            db=session,
            storage=LocalFileStorage(m1_env["upload_dir"]),
            retrieval_service=m1_env["retrieval"],
        )

        with pytest.raises(DocumentPersistenceError):
            service.ingest_document("doc.pdf", "application/pdf", _make_pdf_bytes(1))

    assert list(m1_env["upload_dir"].glob("*.pdf")) == []
    assert m1_env["retrieval"].retrieve("Solar energy", top_k=5) == []


def test_reindex_failure_marks_document_index_failed(m1_env, monkeypatch):
    """If re-indexing fails, Document.status is marked 'index_failed' in SQL."""

    monkeypatch.setattr(
        "app.services.document_service.extract_pdf_pages",
        lambda _content: [ExtractedPage(page_number=1, text="Solar energy.")],
    )

    with m1_env["session_factory"]() as session:
        service = DocumentService(
            db=session,
            storage=LocalFileStorage(m1_env["upload_dir"]),
            retrieval_service=m1_env["retrieval"],
        )
        uploaded = service.ingest_document("doc.pdf", "application/pdf", _make_pdf_bytes(1))

        def fail_index(*_args, **_kwargs):
            raise VectorStoreError("Qdrant write error")

        monkeypatch.setattr(m1_env["retrieval"], "index_pages", fail_index)

        with pytest.raises(DocumentIndexingError):
            service.reindex_document(uploaded.document_id)

        doc = session.get(Document, UUID(uploaded.document_id))
        assert doc is not None
        assert doc.status == "index_failed"


def test_cleanup_failures_are_logged_and_observable(m1_env, monkeypatch, caplog):
    """Compensation cleanup failures are logged at ERROR level and never silently ignored."""

    with m1_env["session_factory"]() as session:
        storage = LocalFileStorage(m1_env["upload_dir"])
        service = DocumentService(
            db=session,
            storage=storage,
            retrieval_service=m1_env["retrieval"],
        )

        def fail_flush():
            raise SQLAlchemyError("DB down")

        def fail_delete(_doc_id):
            raise FileStorageError("Permission denied on cleanup")

        monkeypatch.setattr(session, "flush", fail_flush)
        monkeypatch.setattr(storage, "delete", fail_delete)

        with caplog.at_level(logging.ERROR):
            with pytest.raises(DocumentPersistenceError):
                service.ingest_document("doc.pdf", "application/pdf", _make_pdf_bytes(1))

        assert "File cleanup failed during compensation" in caplog.text


def test_delete_document_cleans_vectors_and_file_while_preserving_history(m1_env, monkeypatch):
    """Soft-deleting a document removes vectors, file, and pages while preserving runs/claims."""

    monkeypatch.setattr(
        "app.services.document_service.extract_pdf_pages",
        lambda _content: [
            ExtractedPage(page_number=1, text="Solar energy comes from the sun."),
        ],
    )

    client = TestClient(app)
    upload_resp = client.post(
        "/api/v1/documents",
        files={"file": ("history.pdf", _make_pdf_bytes(1), "application/pdf")},
    )
    assert upload_resp.status_code == 201
    doc_id = upload_resp.json()["document_id"]
    doc_uuid = UUID(doc_id)

    with m1_env["session_factory"]() as session:
        run = ExtractionRun(response_text="Solar energy comes from the sun.", status="completed")
        run.claims.append(
            Claim(
                text="Solar energy comes from the sun.",
                claim_index=0,
                start_char=0,
                end_char=32,
            )
        )
        session.add(run)
        session.flush()
        session.add(RunDocument(run_id=run.id, document_id=doc_uuid))
        session.commit()
        run_id = run.id

    del_resp = client.delete(f"/api/v1/documents/{doc_id}")
    assert del_resp.status_code == 204

    assert not (m1_env["upload_dir"] / f"{doc_id}.pdf").exists()
    assert m1_env["retrieval"].retrieve("Solar energy", top_k=5, document_id=doc_id) == []
    assert client.get(f"/api/v1/documents/{doc_id}").status_code == 404
    assert client.delete(f"/api/v1/documents/{doc_id}").status_code == 404

    with m1_env["session_factory"]() as session:
        preserved_doc = session.get(Document, doc_uuid)
        assert preserved_doc is not None
        assert preserved_doc.status == "deleted"
        assert preserved_doc.file_path is None
        assert preserved_doc.pages == []

        preserved_links = session.scalars(
            select(RunDocument).where(RunDocument.document_id == doc_uuid)
        ).all()
        assert len(preserved_links) == 1
        assert preserved_links[0].run_id == run_id

        preserved_run = session.get(ExtractionRun, run_id)
        assert preserved_run is not None
        assert len(preserved_run.claims) == 1
        assert preserved_run.claims[0].text == "Solar energy comes from the sun."
