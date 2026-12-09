"""API endpoints for web evidence ingestion, management, and retrieval."""

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy.orm import Session

from app.api.dependencies import get_evidence_retrieval_service
from app.core.database import get_db
from app.models.web_source import WebPage, WebSource
from app.schemas.web_source import (
    WebPageResponse,
    WebRetrievedPassageResponse,
    WebRetrieveRequest,
    WebRetrieveResponse,
    WebSourceIngestRequest,
    WebSourceListResponse,
    WebSourceResponse,
)
from app.services.embedding_provider import EmbeddingProviderError
from app.services.evidence_retrieval import EvidenceRetrievalService
from app.services.html_extractor import HTMLExtractionError
from app.services.vector_store import VectorStoreError
from app.services.web_fetcher import (
    BlockedDestinationError,
    FetchFailedError,
    InvalidURLError,
    UnsupportedContentError,
)
from app.services.web_source_service import (
    WebSourceIndexingError,
    WebSourceNotFoundError,
    WebSourcePersistenceError,
    WebSourceService,
    WebSourceStateError,
)

router = APIRouter(tags=["web-sources"])


def get_web_source_service(
    db: Session = Depends(get_db),
    retrieval_service: EvidenceRetrievalService = Depends(get_evidence_retrieval_service),
) -> WebSourceService:
    """Provide a WebSourceService instance for the request."""
    return WebSourceService(db=db, retrieval_service=retrieval_service)


def _to_page_response(page: WebPage) -> WebPageResponse:
    return WebPageResponse(
        page_id=str(page.id),
        url=page.url,
        canonical_url=page.canonical_url,
        title=page.title,
        http_status=page.http_status,
        content_hash=page.content_hash,
        fetched_at=page.fetched_at,
        extraction_metadata=page.extraction_metadata,
    )


def _to_source_response(
    source: WebSource,
    *,
    include_pages: bool = True,
    indexed_chunk_count: int | None = None,
) -> WebSourceResponse:
    pages = [_to_page_response(p) for p in source.pages] if include_pages else []
    return WebSourceResponse(
        source_id=str(source.id),
        original_url=source.original_url,
        canonical_url=source.canonical_url,
        title=source.title,
        status=source.status,
        created_at=source.created_at,
        extraction_metadata=source.extraction_metadata,
        page_count=len(source.pages),
        indexed_chunk_count=indexed_chunk_count,
        pages=pages,
    )


@router.post(
    "/web-sources",
    response_model=WebSourceResponse,
    status_code=status.HTTP_201_CREATED,
)
def ingest_web_source(
    payload: WebSourceIngestRequest,
    service: WebSourceService = Depends(get_web_source_service),
) -> WebSourceResponse:
    """Fetch, extract, persist, and index a public webpage URL."""
    try:
        result = service.ingest_url(payload.url)
        return _to_source_response(
            result.web_source,
            include_pages=True,
            indexed_chunk_count=result.indexed_chunk_count,
        )
    except (InvalidURLError, BlockedDestinationError, UnsupportedContentError, HTMLExtractionError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except WebSourceStateError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except FetchFailedError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc
    except (WebSourceIndexingError, WebSourcePersistenceError) as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="The web source could not be processed.",
        ) from exc


@router.get("/web-sources", response_model=WebSourceListResponse)
def list_web_sources(
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=100),
    include_deleted: bool = Query(default=False),
    service: WebSourceService = Depends(get_web_source_service),
) -> WebSourceListResponse:
    """List persisted web sources."""
    sources = service.list_sources(
        offset=offset,
        limit=limit,
        include_deleted=include_deleted,
    )
    return WebSourceListResponse(
        sources=[_to_source_response(s, include_pages=False) for s in sources],
        offset=offset,
        limit=limit,
    )


@router.get("/web-sources/{source_id}", response_model=WebSourceResponse)
def get_web_source(
    source_id: str,
    service: WebSourceService = Depends(get_web_source_service),
) -> WebSourceResponse:
    """Get a web source and its persisted pages."""
    try:
        source = service.get_source(source_id)
        return _to_source_response(source, include_pages=True)
    except WebSourceNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post("/web-sources/{source_id}/reingest", response_model=WebSourceResponse)
def reingest_web_source(
    source_id: str,
    service: WebSourceService = Depends(get_web_source_service),
) -> WebSourceResponse:
    """Refresh and re-index an existing web source."""
    try:
        result = service.reingest_source(source_id)
        return _to_source_response(
            result.web_source,
            include_pages=True,
            indexed_chunk_count=result.indexed_chunk_count,
        )
    except WebSourceNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except WebSourceStateError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except (InvalidURLError, BlockedDestinationError, UnsupportedContentError, HTMLExtractionError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except FetchFailedError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc
    except (WebSourceIndexingError, WebSourcePersistenceError) as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="The web source could not be re-indexed.",
        ) from exc


@router.post("/web-sources/{source_id}/retrieve", response_model=WebRetrieveResponse)
def retrieve_web_evidence(
    source_id: str,
    payload: WebRetrieveRequest,
    service: WebSourceService = Depends(get_web_source_service),
) -> WebRetrieveResponse:
    """Retrieve semantic evidence passages scoped to a single web source."""
    try:
        passages = service.retrieve_evidence(
            source_id=source_id,
            query=payload.query,
            top_k=payload.top_k,
        )
        return WebRetrieveResponse(
            source_id=source_id,
            query=payload.query,
            passages=[
                WebRetrievedPassageResponse(
                    text=p.text,
                    score=p.score,
                    source_type=p.source_type,
                    source_id=p.source_id,
                    chunk_index=p.chunk_index,
                    locator_type=p.locator_type,
                    locator=p.locator,
                )
                for p in passages
            ],
        )
    except WebSourceNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except WebSourceStateError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except (EmbeddingProviderError, VectorStoreError) as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Evidence retrieval failed.",
        ) from exc


@router.delete("/web-sources/{source_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_web_source(
    source_id: str,
    service: WebSourceService = Depends(get_web_source_service),
) -> Response:
    """Retryably soft-delete a web source and its Qdrant vectors."""
    try:
        service.delete_source(source_id)
        return Response(status_code=status.HTTP_204_NO_CONTENT)
    except WebSourceNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except (WebSourceIndexingError, WebSourcePersistenceError) as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="The web source could not be deleted.",
        ) from exc
