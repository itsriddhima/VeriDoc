"""API endpoints for document ingestion and management."""

from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    Response,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.api.dependencies import get_evidence_retrieval_service
from app.core.config import settings
from app.core.database import get_db
from app.schemas.document import (
    DocumentEvidencePassageResponse,
    DocumentEvidenceRequest,
    DocumentEvidenceResponse,
    DocumentUploadResponse,
)
from app.services.embedding_provider import EmbeddingProviderError
from app.services.document_service import (
    DocumentIndexingError,
    DocumentPersistenceError,
    DocumentService,
    DocumentValidationError,
)
from app.services.evidence_retrieval import EvidenceRetrievalService
from app.services.file_storage import (
    DocumentNotFoundError,
    FileStorageError,
)
from app.services.vector_store import VectorStoreError


router = APIRouter(tags=["documents"])


def get_document_service(
    db: Session = Depends(get_db),
    retrieval_service: EvidenceRetrievalService = Depends(get_evidence_retrieval_service),
) -> DocumentService:
    """Provide a document service instance for the request."""

    return DocumentService(db=db, retrieval_service=retrieval_service)


@router.post(
    "/documents",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_document(
    file: UploadFile = File(...),
    document_service: DocumentService = Depends(get_document_service),
) -> DocumentUploadResponse:
    """Upload, validate, extract, persist, index, and store a PDF document."""

    try:
        content = await file.read(settings.max_upload_size + 1)

        if len(content) > settings.max_upload_size:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail="The uploaded file exceeds the maximum allowed size.",
            )

        try:
            return document_service.ingest_document(
                filename=file.filename or "",
                content_type=file.content_type or "",
                content=content,
            )

        except DocumentValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

        except FileStorageError as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="The uploaded document could not be stored.",
            ) from exc

        except DocumentIndexingError as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="The uploaded document could not be indexed.",
            ) from exc

        except DocumentPersistenceError as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="The uploaded document could not be persisted.",
            ) from exc

    finally:
        await file.close()


@router.post(
    "/documents/{document_id}/retrieve",
    response_model=DocumentEvidenceResponse,
)
def retrieve_document_evidence(
    document_id: str,
    payload: DocumentEvidenceRequest,
    document_service: DocumentService = Depends(get_document_service),
) -> DocumentEvidenceResponse:
    """Retrieve semantically relevant evidence scoped to one PDF document."""

    try:
        passages = document_service.retrieve_evidence(
            document_id=document_id,
            query=payload.query,
            top_k=payload.top_k,
        )
    except DocumentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="The requested document was not found.",
        ) from exc
    except (EmbeddingProviderError, VectorStoreError) as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Evidence retrieval failed.",
        ) from exc

    canonical_document_id = str(UUID(document_id))
    return DocumentEvidenceResponse(
        document_id=canonical_document_id,
        query=payload.query,
        passages=[
            DocumentEvidencePassageResponse(
                text=passage.text,
                document_id=canonical_document_id,
                page_number=passage.page_number,
                score=passage.score,
            )
            for passage in passages
        ],
    )


@router.get("/documents/{document_id}")
def retrieve_document(
    document_id: str,
    document_service: DocumentService = Depends(get_document_service),
):
    """Retrieve the original PDF document."""

    try:
        file_path = document_service.get_document_path(document_id)

        return FileResponse(
            path=file_path,
            media_type="application/pdf",
            filename=f"{document_id}.pdf",
        )

    except DocumentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="The requested document was not found.",
        ) from exc

    except FileStorageError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="The document could not be retrieved.",
        ) from exc


@router.delete(
    "/documents/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def delete_document(
    document_id: str,
    document_service: DocumentService = Depends(get_document_service),
):
    """Delete a stored document."""

    try:
        document_service.delete_document(document_id)
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    except DocumentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="The requested document was not found.",
        ) from exc

    except (FileStorageError, DocumentIndexingError, DocumentPersistenceError) as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="The document could not be deleted.",
        ) from exc
