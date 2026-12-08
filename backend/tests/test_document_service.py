
"""Tests for the document ingestion service."""

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from pypdf import PdfWriter

from app.core.database import Base, create_db_engine, create_session_factory
from app.services.document_service import (
    DocumentService,
    DocumentValidationError,
)
from app.services.evidence_retrieval import EvidenceRetrievalService
from app.services.file_storage import LocalFileStorage
from app.services.vector_store import QdrantVectorStore


class StubEmbeddingProvider:
    """Deterministic local embedding stub for unit tests."""

    def embed(self, text: str) -> list[float]:
        return [1.0] + [0.0] * 767

    def embed_batch(self, texts) -> list[list[float]]:
        return [self.embed(text) for text in texts]


def create_pdf() -> bytes:
    """Create a valid one-page PDF in memory."""

    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)

    output = BytesIO()
    writer.write(output)

    return output.getvalue()


def create_service(directory: str) -> tuple[DocumentService, object]:
    """Create a service using isolated temporary storage, SQLite DB, and in-memory Qdrant."""

    root = Path(directory)
    engine = create_db_engine(f"sqlite:///{(root / 'test.db').as_posix()}")
    Base.metadata.create_all(bind=engine)
    session = create_session_factory(engine)()

    storage = LocalFileStorage(root / "uploads")
    retrieval = EvidenceRetrievalService(
        embedding_provider=StubEmbeddingProvider(),
        vector_store=QdrantVectorStore(path=":memory:", collection_name="test_docs", vector_size=768),
    )
    return DocumentService(db=session, storage=storage, retrieval_service=retrieval), (session, engine)


def test_valid_pdf_is_ingested():
    with TemporaryDirectory() as directory:
        service, (session, engine) = create_service(directory)
        try:
            response = service.ingest_document(
                filename="sample.pdf",
                content_type="application/pdf",
                content=create_pdf(),
            )

            stored_file = Path(directory) / "uploads" / f"{response.document_id}.pdf"

            assert response.filename == "sample.pdf"
            assert response.page_count == 1
            assert response.extraction_status == "completed"
            assert stored_file.exists()
        finally:
            session.close()
            engine.dispose()


def test_invalid_content_type_is_rejected():
    with TemporaryDirectory() as directory:
        service, (session, engine) = create_service(directory)
        try:
            with pytest.raises(DocumentValidationError, match="Only PDF"):
                service.ingest_document(
                    filename="sample.txt",
                    content_type="text/plain",
                    content=b"sample content",
                )
        finally:
            session.close()
            engine.dispose()


def test_empty_content_is_rejected():
    with TemporaryDirectory() as directory:
        service, (session, engine) = create_service(directory)
        try:
            with pytest.raises(DocumentValidationError, match="empty"):
                service.ingest_document(
                    filename="sample.pdf",
                    content_type="application/pdf",
                    content=b"",
                )
        finally:
            session.close()
            engine.dispose()


def test_invalid_pdf_is_rejected():
    with TemporaryDirectory() as directory:
        service, (session, engine) = create_service(directory)
        try:
            with pytest.raises(DocumentValidationError, match="valid PDF"):
                service.ingest_document(
                    filename="sample.pdf",
                    content_type="application/pdf",
                    content=b"This is not a PDF",
                )
        finally:
            session.close()
            engine.dispose()


def test_filename_path_is_not_used_for_storage():
    with TemporaryDirectory() as directory:
        service, (session, engine) = create_service(directory)
        try:
            response = service.ingest_document(
                filename="C:\\Users\\someone\\sample.pdf",
                content_type="application/pdf",
                content=create_pdf(),
            )

            assert response.filename == "sample.pdf"
            assert len(list((Path(directory) / "uploads").glob("*.pdf"))) == 1
        finally:
            session.close()
            engine.dispose()
