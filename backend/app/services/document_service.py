"""Orchestration service for document ingestion, persistence, indexing, and lifecycle."""

import logging
from pathlib import Path
from uuid import UUID, uuid4

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.document import Document, DocumentPage
from app.schemas.document import (
    DocumentUploadResponse,
    ExtractedPageResponse,
)
from app.services.embedding_provider import EmbeddingProviderError
from app.services.evidence_retrieval import EvidenceRetrievalService
from app.services.file_storage import (
    DocumentNotFoundError,
    FileStorageError,
    LocalFileStorage,
)
from app.services.pdf_extractor import (
    ExtractedPage,
    PDFExtractionError,
    extract_pdf_pages,
)
from app.services.vector_store import RetrievedPassage, VectorStoreError

logger = logging.getLogger(__name__)


class DocumentValidationError(Exception):
    """Raised when an uploaded document fails validation."""


class DocumentPersistenceError(Exception):
    """Raised when document metadata or pages cannot be persisted."""


class DocumentIndexingError(Exception):
    """Raised when document vector indexing fails."""


class DocumentService:
    """Coordinates document validation, extraction, storage, DB persistence, and indexing."""

    def __init__(
        self,
        db: Session,
        storage: LocalFileStorage | None = None,
        retrieval_service: EvidenceRetrievalService | None = None,
    ):
        self.db = db
        self.storage = storage or LocalFileStorage(settings.upload_dir)
        self.retrieval_service = retrieval_service or EvidenceRetrievalService()
        self.max_upload_size = settings.max_upload_size
        self.allowed_content_types = settings.allowed_content_types

    def ingest_document(
        self,
        filename: str,
        content_type: str,
        content: bytes,
    ) -> DocumentUploadResponse:
        """Validate, extract, store, persist, and index an uploaded PDF."""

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

        doc_uuid = uuid4()
        document_id = str(doc_uuid)

        stored_path = self.storage.save(document_id, content)
        vectors_indexed = False

        try:
            document = Document(
                id=doc_uuid,
                filename=safe_filename,
                file_path=str(stored_path),
                content_type=content_type,
                page_count=len(extracted_pages),
                status="completed",
            )
            document.pages = [
                DocumentPage(
                    page_number=page.page_number,
                    extracted_text=page.text,
                    character_count=len(page.text),
                )
                for page in extracted_pages
            ]

            self.db.add(document)
            self.db.flush()

            try:
                self.retrieval_service.index_pages(
                    document_id=document_id,
                    pages=extracted_pages,
                )
                vectors_indexed = True
            except (EmbeddingProviderError, VectorStoreError) as exc:
                raise DocumentIndexingError(
                    f"Failed to index document '{document_id}' in vector store: {exc}"
                ) from exc

            self.db.commit()

        except DocumentIndexingError:
            self._compensate_failed_ingestion(
                document_id=document_id,
                cleanup_vectors=True,
            )
            raise

        except SQLAlchemyError as exc:
            self._compensate_failed_ingestion(
                document_id=document_id,
                cleanup_vectors=vectors_indexed,
            )
            raise DocumentPersistenceError(
                f"Failed to persist document '{document_id}': {exc}"
            ) from exc

        except Exception:
            self._compensate_failed_ingestion(
                document_id=document_id,
                cleanup_vectors=vectors_indexed,
            )
            raise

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

    def _compensate_failed_ingestion(
        self,
        document_id: str,
        cleanup_vectors: bool,
    ) -> None:
        """Roll back DB session and clean up stored file and vectors on failure."""

        try:
            self.db.rollback()
        except Exception:
            logger.exception(
                "Database rollback failed during compensation for document %s.",
                document_id,
            )

        if cleanup_vectors:
            try:
                self.retrieval_service.delete_source(
                    source_type="pdf",
                    source_id=document_id,
                )
            except Exception:
                logger.exception(
                    "Vector cleanup failed during compensation for document %s.",
                    document_id,
                )

        try:
            self.storage.delete(document_id)
        except DocumentNotFoundError:
            pass
        except Exception:
            logger.exception(
                "File cleanup failed during compensation for document %s.",
                document_id,
            )

    def _parse_document_uuid(self, document_id: str) -> UUID:
        """Parse a document UUID string or raise DocumentNotFoundError."""

        try:
            return UUID(document_id)
        except (ValueError, TypeError, AttributeError) as exc:
            raise DocumentNotFoundError(
                "The requested document was not found."
            ) from exc

    def _get_active_document(self, document_id: str) -> Document:
        """Fetch an active document or raise DocumentNotFoundError."""

        doc_uuid = self._parse_document_uuid(document_id)
        document = self.db.get(Document, doc_uuid)

        if document is None or document.status in {"deleted", "deletion_pending"}:
            raise DocumentNotFoundError("The requested document was not found.")

        return document

    def get_document_path(self, document_id: str) -> Path:
        """Retrieve the storage path of an existing, active document."""

        document = self._get_active_document(document_id)
        if document.file_path is None:
            raise DocumentNotFoundError("The requested document was not found.")
        return self.storage.get_path(str(document.id))

    def retrieve_evidence(
        self,
        document_id: str,
        query: str,
        top_k: int | None = None,
    ) -> list[RetrievedPassage]:
        """Retrieve evidence from one active PDF and enforce document isolation."""

        document = self._get_active_document(document_id)
        canonical_document_id = str(document.id)
        passages = self.retrieval_service.retrieve(
            query=query,
            top_k=top_k,
            document_id=canonical_document_id,
        )

        if any(passage.document_id != canonical_document_id for passage in passages):
            raise VectorStoreError(
                "Document-scoped retrieval returned evidence from another source."
            )

        return passages

    def reindex_document(self, document_id: str) -> int:
        """Re-index an existing document's persisted SQL pages into Qdrant."""

        document = self._get_active_document(document_id)
        pages = [
            ExtractedPage(
                page_number=page.page_number,
                text=page.extracted_text,
            )
            for page in sorted(document.pages, key=lambda p: p.page_number)
        ]

        try:
            indexed_count = self.retrieval_service.index_pages(
                document_id=str(document.id),
                pages=pages,
            )
        except (EmbeddingProviderError, VectorStoreError) as exc:
            logger.exception("Re-indexing failed for document %s.", document.id)
            document.status = "index_failed"
            try:
                self.db.commit()
            except SQLAlchemyError:
                self.db.rollback()
                logger.exception(
                    "Failed to record index_failed status for document %s.",
                    document.id,
                )
            raise DocumentIndexingError(
                f"Failed to re-index document '{document.id}': {exc}"
            ) from exc

        document.status = "completed"
        try:
            self.db.commit()
        except SQLAlchemyError as exc:
            self.db.rollback()
            raise DocumentPersistenceError(
                f"Failed to update status after re-indexing document '{document.id}': {exc}"
            ) from exc

        return indexed_count

    def delete_document(self, document_id: str) -> None:
        """Retryably soft-delete a document and clean up its external resources."""

        doc_uuid = self._parse_document_uuid(document_id)
        document = self.db.get(Document, doc_uuid)

        if document is None or document.status == "deleted":
            raise DocumentNotFoundError("The requested document was not found.")

        doc_id_str = str(document.id)

        # Phase 1: Persist deletion intent.
        if document.status != "deletion_pending":
            document.status = "deletion_pending"

            try:
                self.db.commit()
            except SQLAlchemyError as exc:
                self.db.rollback()
                logger.exception(
                    "Failed to mark document %s as deletion_pending.",
                    doc_id_str,
                )
                raise DocumentPersistenceError(
                    f"Failed to initiate deletion of document '{doc_id_str}': {exc}"
                ) from exc

        # Phase 2: Delete vectors.
        try:
            self.retrieval_service.delete_source(
                source_type="pdf",
                source_id=doc_id_str,
            )
        except VectorStoreError as exc:
            logger.exception("Vector deletion failed for document %s.", doc_id_str)
            raise DocumentIndexingError(
                f"Failed to delete vectors for document '{doc_id_str}': {exc}"
            ) from exc

        # Phase 3: Delete stored PDF.
        try:
            self.storage.delete(doc_id_str)
        except DocumentNotFoundError:
            logger.warning(
                "Stored file already missing during deletion of document %s.",
                doc_id_str,
            )
        except FileStorageError:
            logger.exception("File deletion failed for document %s.", doc_id_str)
            raise

        # Phase 4: Finalize database deletion.
        document.status = "deleted"
        document.file_path = None
        document.pages.clear()

        try:
            self.db.commit()
        except SQLAlchemyError as exc:
            self.db.rollback()
            logger.exception(
                "Final database deletion commit failed for document %s.",
                doc_id_str,
            )
            raise DocumentPersistenceError(
                f"Failed to finalize deletion of document '{doc_id_str}': {exc}"
            ) from exc