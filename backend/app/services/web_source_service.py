"""Orchestration for web evidence ingestion, indexing, retrieval, and deletion.

Database persistence and vector indexing are separate operations. A source is
persisted as ``indexing`` before its vectors are replaced, and becomes
``completed`` only after indexing succeeds.

V1 models one submitted URL as one logical source with one current page.
Redirect destinations are transport details, not separate page identities.
Deletion is retryable because SQL and vector-store operations cannot share an
atomic transaction.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import ipaddress
import logging
from typing import Any
from urllib.parse import urlsplit, urlunsplit
from uuid import UUID

import idna
from sqlalchemy import or_, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.models.web_source import WebPage, WebSource
from app.services.evidence_retrieval import EvidenceRetrievalService
from app.services.html_extractor import HTMLExtractor
from app.services.text_chunker import TextChunk
from app.services.vector_store import RetrievedPassage
from app.services.web_fetcher import WebFetcher


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public exceptions and result
# ---------------------------------------------------------------------------


class WebSourceNotFoundError(Exception):
    """Raised when a requested web source does not exist or is deleted."""


class WebSourceStateError(Exception):
    """Raised when a source is in a state that disallows an operation."""


class WebSourcePersistenceError(Exception):
    """Raised when source metadata or extracted content cannot be persisted."""


class WebSourceIndexingError(Exception):
    """Raised when vector indexing or deletion fails."""


@dataclass(frozen=True)
class WebIngestionResult:
    """Outcome of a successful web-source ingestion."""

    web_source: WebSource
    web_page: WebPage
    indexed_chunk_count: int


# ---------------------------------------------------------------------------
# URL identity
# ---------------------------------------------------------------------------


def _normalize_url_for_identity(url: str) -> str:
    """Normalize an HTTP(S) URL for stable database identity matching.

    This is not a security check and must never replace WebFetcher's SSRF
    validation. Fragments are removed; paths and query strings are preserved.
    """
    if not isinstance(url, str):
        raise ValueError("URL must be a string.")
    if not url or len(url) > 2048:
        raise ValueError("URL must contain between 1 and 2048 characters.")
    if url != url.strip():
        raise ValueError("URL cannot contain leading or trailing whitespace.")
    if any(char.isspace() or ord(char) < 32 for char in url):
        raise ValueError("URL cannot contain whitespace or control characters.")
    if "\\" in url:
        raise ValueError("Backslashes are not supported in URLs.")

    try:
        parts = urlsplit(url)
        scheme = parts.scheme.lower()
        hostname = parts.hostname

        if scheme not in {"http", "https"}:
            raise ValueError("Only HTTP and HTTPS URLs are supported.")
        if not hostname:
            raise ValueError("URL must contain a hostname.")
        if parts.username is not None or parts.password is not None:
            raise ValueError("URLs containing credentials are not supported.")

        port = parts.port  # Also validates malformed/out-of-range ports.

        if ":" in hostname:
            if "%" in hostname:
                raise ValueError("Scoped IPv6 addresses are not supported.")
            normalized_host = f"[{ipaddress.IPv6Address(hostname).compressed}]"
        else:
            normalized_host = (
                idna.encode(
                    hostname.rstrip("."),
                    uts46=True,
                    std3_rules=True,
                )
                .decode("ascii")
                .lower()
            )

        if not normalized_host:
            raise ValueError("URL must contain a valid hostname.")

        is_default_port = (
            (scheme == "http" and port == 80)
            or (scheme == "https" and port == 443)
        )
        netloc = (
            normalized_host
            if port is None or is_default_port
            else f"{normalized_host}:{port}"
        )

        normalized = urlunsplit(
            (scheme, netloc, parts.path or "/", parts.query, "")
        )
        if len(normalized) > 2048:
            raise ValueError("Normalized URL exceeds 2048 characters.")
        return normalized

    except (ValueError, idna.IDNAError) as exc:
        raise ValueError("Invalid URL identity.") from exc


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------


class WebSourceService:
    """Coordinate web fetching, extraction, persistence, and vector indexing.

    The caller owns the SQLAlchemy session and injected infrastructure
    clients. This service does not close or otherwise take ownership of them.
    """

    _DELETION_STATES = frozenset({"deletion_pending", "deleted"})
    _INDEXABLE_STATUS = "completed"

    def __init__(
        self,
        db: Session,
        fetcher: WebFetcher | None = None,
        extractor: HTMLExtractor | None = None,
        retrieval_service: EvidenceRetrievalService | None = None,
    ) -> None:
        if db is None:
            raise ValueError("A database session is required.")

        self.db = db
        self.fetcher = fetcher if fetcher is not None else WebFetcher()
        self.extractor = extractor if extractor is not None else HTMLExtractor()
        self.retrieval_service = (
            retrieval_service
            if retrieval_service is not None
            else EvidenceRetrievalService()
        )

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    def ingest_url(self, url: str) -> WebIngestionResult:
        """Fetch, extract, persist, and index one URL.

        Fetching and extraction happen before any database mutation. Failed
        fetches or extraction therefore leave the previously stored page
        untouched. A successful extraction replaces the current page record.
        """
        requested_input = _normalize_url_for_identity(url)

        fetch_result = self.fetcher.fetch(requested_input)
        requested_url = _normalize_url_for_identity(
            fetch_result.requested_url
        )
        final_url = _normalize_url_for_identity(fetch_result.final_url)

        extracted = self.extractor.extract(fetch_result.html)
        extracted_text = extracted.text

        if not isinstance(extracted_text, str) or not extracted_text.strip():
            raise ValueError("The webpage did not contain indexable text.")

        fetched_at = datetime.now(timezone.utc)
        content_hash = hashlib.sha256(
            extracted_text.encode("utf-8")
        ).hexdigest()
        metadata = {
            "content_type": fetch_result.content_type,
            "character_count": len(extracted_text),
        }

        url_candidates = {
            requested_input,
            requested_url,
            final_url,
        }

        web_source, web_page = self._persist_ingestion(
            url_candidates=url_candidates,
            requested_url=requested_url,
            final_url=final_url,
            extracted_text=extracted_text,
            title=extracted.title,
            fetched_at=fetched_at,
            http_status=fetch_result.status_code,
            content_hash=content_hash,
            metadata=metadata,
        )

        indexed_count = self._index_source(web_source)
        return WebIngestionResult(
            web_source=web_source,
            web_page=web_page,
            indexed_chunk_count=indexed_count,
        )

    def _persist_ingestion(
        self,
        *,
        url_candidates: set[str],
        requested_url: str,
        final_url: str,
        extracted_text: str,
        title: str | None,
        fetched_at: datetime,
        http_status: int,
        content_hash: str,
        metadata: dict[str, Any],
    ) -> tuple[WebSource, WebPage]:
        """Atomically persist source metadata and its single current page.

        A source represents one submitted URL in V1. If its redirect target
        changes, the existing page row is updated rather than adding another
        page. Any legacy duplicate page rows for this source are consolidated
        in the same transaction so obsolete content cannot be re-indexed.
        """
        try:
            matching_sources = self.db.scalars(
                select(WebSource).where(
                    or_(
                        WebSource.original_url.in_(url_candidates),
                        WebSource.canonical_url.in_(url_candidates),
                    )
                )
            ).all()

            if len(matching_sources) > 1:
                raise WebSourcePersistenceError(
                    "Multiple web sources match the same URL identity."
                )

            web_source = matching_sources[0] if matching_sources else None

            if (
                web_source is not None
                and web_source.status in self._DELETION_STATES
            ):
                raise WebSourceStateError(
                    "Cannot ingest a source that is deleted or pending deletion."
                )

            if web_source is None:
                web_source = WebSource(
                    original_url=requested_url,
                    canonical_url=final_url,
                    title=title,
                    status="indexing",
                    extraction_metadata=metadata,
                )
                self.db.add(web_source)
                self.db.flush()
            else:
                web_source.canonical_url = final_url
                web_source.title = title
                web_source.status = "indexing"
                web_source.extraction_metadata = metadata

            # Load all pages for the source, not just pages matching the new
            # redirect URL. A changed redirect would otherwise leave the old
            # destination behind and _index_source would index both versions.
            existing_pages = list(
                self.db.scalars(
                    select(WebPage)
                    .where(WebPage.web_source_id == web_source.id)
                    .order_by(
                        WebPage.fetched_at.desc(),
                        WebPage.id,
                    )
                ).all()
            )

            page = self._choose_page_to_update(
                existing_pages=existing_pages,
                url_candidates=url_candidates,
            )

            if page is None:
                page = WebPage(
                    web_source_id=web_source.id,
                    url=final_url,
                    canonical_url=final_url,
                    title=title,
                    extracted_text=extracted_text,
                    fetched_at=fetched_at,
                    http_status=http_status,
                    content_hash=content_hash,
                    extraction_metadata=metadata,
                )
                self.db.add(page)
            else:
                page.url = final_url
                page.canonical_url = final_url
                page.title = title
                page.extracted_text = extracted_text
                page.fetched_at = fetched_at
                page.http_status = http_status
                page.content_hash = content_hash
                page.extraction_metadata = metadata

            # V1 invariant: exactly one current WebPage per WebSource.
            # Delete legacy/obsolete rows in this same transaction.
            for obsolete_page in existing_pages:
                if obsolete_page.id != page.id:
                    self.db.delete(obsolete_page)

            self.db.commit()
            self.db.refresh(web_source)
            self.db.refresh(page)
            return web_source, page

        except (WebSourceStateError, WebSourcePersistenceError):
            self.db.rollback()
            raise
        except SQLAlchemyError as exc:
            self.db.rollback()
            raise WebSourcePersistenceError(
                "Failed to persist the web source and extracted page."
            ) from exc
        except Exception:
            self.db.rollback()
            raise

    @staticmethod
    def _choose_page_to_update(
        *,
        existing_pages: list[WebPage],
        url_candidates: set[str],
    ) -> WebPage | None:
        """Choose the best existing page to preserve as the current row.

        Prefer a row matching the requested or current final URL. If a redirect
        changed, fall back to the newest existing row so its identity is
        updated in place. Remaining legacy rows are removed by the caller.
        """
        if not existing_pages:
            return None

        matching_pages = [
            page
            for page in existing_pages
            if page.url in url_candidates
            or page.canonical_url in url_candidates
        ]
        candidates = matching_pages or existing_pages

        # existing_pages is already newest-first. UUID provides a stable
        # deterministic tie-breaker through the query ordering.
        return candidates[0]

    def reingest_source(self, source_id: str) -> WebIngestionResult:
        """Fetch the source's original URL again and refresh its evidence."""
        web_source = self.get_source(source_id)
        if web_source.status in self._DELETION_STATES:
            raise WebSourceStateError(
                "Cannot re-ingest a source that is deleted or pending deletion."
            )
        return self.ingest_url(web_source.original_url)

    # ------------------------------------------------------------------
    # Source queries
    # ------------------------------------------------------------------

    def list_sources(
        self,
        offset: int = 0,
        limit: int = 50,
        include_deleted: bool = False,
    ) -> list[WebSource]:
        """List sources from newest to oldest."""
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise ValueError("Offset must be a non-negative integer.")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("Limit must be a positive integer.")
        if not isinstance(include_deleted, bool):
            raise ValueError("include_deleted must be a boolean.")

        statement = select(WebSource).order_by(
            WebSource.created_at.desc(),
            WebSource.id,
        )
        if not include_deleted:
            statement = statement.where(WebSource.status != "deleted")

        return list(
            self.db.scalars(statement.offset(offset).limit(limit)).all()
        )

    def get_source(self, source_id: str) -> WebSource:
        """Return a source by UUID, hiding deleted sources."""
        source_uuid = self._parse_source_uuid(source_id)
        web_source = self.db.get(WebSource, source_uuid)

        if web_source is None or web_source.status == "deleted":
            raise WebSourceNotFoundError(
                "The requested web source was not found."
            )
        return web_source

    # ------------------------------------------------------------------
    # Evidence retrieval
    # ------------------------------------------------------------------

    def retrieve_evidence(
        self,
        source_id: str,
        query: str,
        top_k: int | None = None,
    ) -> list[RetrievedPassage]:
        """Retrieve evidence scoped to one completed web source."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")
        if top_k is not None and (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or top_k <= 0
        ):
            raise ValueError("top_k must be a positive integer.")

        web_source = self.get_source(source_id)
        if web_source.status != self._INDEXABLE_STATUS:
            raise WebSourceStateError(
                f"Web source '{source_id}' is not indexed "
                f"(status: {web_source.status})."
            )

        return self.retrieval_service.retrieve(
            query=query.strip(),
            top_k=top_k,
            source_type="web",
            source_id=str(web_source.id),
        )

    # ------------------------------------------------------------------
    # Deletion
    # ------------------------------------------------------------------

    def delete_source(self, source_id: str) -> None:
        """Soft-delete a source and remove its vectors using a retryable flow.

        The source is first marked ``deletion_pending``. Vector deletion is
        then attempted. Only after it succeeds is the source marked ``deleted``.
        Retrying a pending deletion is safe when vector deletion is idempotent.
        """
        web_source = self.get_source(source_id)
        source_uuid = str(web_source.id)

        if web_source.status != "deletion_pending":
            web_source.status = "deletion_pending"
            try:
                self.db.commit()
                self.db.refresh(web_source)
            except SQLAlchemyError as exc:
                self.db.rollback()
                raise WebSourcePersistenceError(
                    f"Failed to initiate deletion for web source '{source_uuid}'."
                ) from exc

        try:
            self.retrieval_service.delete_source(
                source_type="web",
                source_id=source_uuid,
            )
        except Exception as exc:
            logger.exception(
                "Vector deletion failed for web source %s.",
                source_uuid,
            )
            raise WebSourceIndexingError(
                f"Failed to delete vectors for web source '{source_uuid}'. "
                "The source remains deletion_pending."
            ) from exc

        web_source.status = "deleted"
        try:
            self.db.commit()
            self.db.refresh(web_source)
        except SQLAlchemyError as exc:
            self.db.rollback()
            raise WebSourcePersistenceError(
                "Vectors were deleted, but the final database state could "
                f"not be persisted for '{source_uuid}'. Retry deletion."
            ) from exc

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------

    def _index_source(self, web_source: WebSource) -> int:
        """Replace the complete vector index for this source."""
        source_uuid = str(web_source.id)

        try:
            pages = list(
                self.db.scalars(
                    select(WebPage)
                    .where(WebPage.web_source_id == web_source.id)
                    .order_by(WebPage.fetched_at, WebPage.id)
                ).all()
            )
            if len(pages) != 1:
                raise ValueError(
                    "A V1 web source must have exactly one persisted page; "
                    f"found {len(pages)}."
                )

            page = pages[0]
            page_url = page.canonical_url or page.url
            chunks: list[TextChunk] = (
                self.retrieval_service.text_chunker.chunk_text(
                    source_type="web",
                    source_id=source_uuid,
                    text=page.extracted_text,
                    locator_type="url",
                    locator={"url": page_url},
                    start_index=0,
                )
            )
            if not chunks:
                raise ValueError(
                    "Web source extraction produced no indexable chunks."
                )

            indexed_count = self.retrieval_service.index_chunks(
                source_type="web",
                source_id=source_uuid,
                chunks=chunks,
            )
            if (
                isinstance(indexed_count, bool)
                or not isinstance(indexed_count, int)
                or indexed_count < 0
            ):
                raise ValueError(
                    "Retrieval service returned an invalid indexed count."
                )

        except Exception as exc:
            logger.exception("Indexing failed for web source %s.", source_uuid)
            self._record_index_failure(web_source, source_uuid)
            raise WebSourceIndexingError(
                f"Failed to index web source '{source_uuid}'."
            ) from exc

        web_source.status = "completed"
        try:
            self.db.commit()
            self.db.refresh(web_source)
        except SQLAlchemyError as exc:
            self.db.rollback()
            raise WebSourcePersistenceError(
                "Evidence was indexed, but the source could not be marked "
                f"completed for '{source_uuid}'. Re-ingestion is required."
            ) from exc

        return indexed_count

    def _record_index_failure(
        self,
        web_source: WebSource,
        source_uuid: str,
    ) -> None:
        """Persist index_failed without masking the original indexing error."""
        try:
            web_source.status = "index_failed"
            self.db.commit()
            self.db.refresh(web_source)
        except SQLAlchemyError:
            self.db.rollback()
            logger.exception(
                "Could not persist index_failed for web source %s.",
                source_uuid,
            )

    # ------------------------------------------------------------------
    # Internal validation
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_source_uuid(source_id: str) -> UUID:
        """Parse a UUID or raise the public not-found exception."""
        if not isinstance(source_id, str) or not source_id.strip():
            raise WebSourceNotFoundError(
                "The requested web source was not found."
            )
        try:
            return UUID(source_id)
        except (ValueError, TypeError, AttributeError) as exc:
            raise WebSourceNotFoundError(
                "The requested web source was not found."
            ) from exc
