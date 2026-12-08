
"""Orchestration service for fetching, extracting, and persisting web evidence."""

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import idna
from urllib.parse import urlsplit, urlunsplit

from sqlalchemy import or_, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.models.web_source import WebPage, WebSource
from app.services.html_extractor import HTMLExtractor
from app.services.web_fetcher import WebFetcher


class WebSourcePersistenceError(Exception):
    """Raised when persisting a web source or page fails."""


@dataclass(frozen=True)
class WebIngestionResult:
    """Result of ingesting a single webpage."""

    web_source: WebSource
    web_page: WebPage


def _normalize_url_for_identity(url: str) -> str:
    """Normalize URL identity without changing its query or path."""

    if not isinstance(url, str) or not url or len(url) > 2048:
        raise ValueError("URL must be a non-empty string of at most 2048 characters.")

    try:
        parts = urlsplit(url)
        scheme = parts.scheme.lower()
        hostname = parts.hostname

        if scheme not in {"http", "https"} or not hostname:
            raise ValueError("Only HTTP and HTTPS URLs with a hostname are supported.")

        if parts.username is not None or parts.password is not None:
            raise ValueError("URLs containing credentials are not supported.")

        port = parts.port

        if ":" in hostname:
            # IPv6 literals must remain bracketed in the URL authority.
            normalized_host = f"[{hostname.lower()}]"
        else:
            normalized_host = idna.encode(
                hostname.rstrip("."),
                uts46=True,
                std3_rules=True,
            ).decode("ascii").lower()

        if port is not None and not (
            (scheme == "http" and port == 80)
            or (scheme == "https" and port == 443)
        ):
            netloc = f"{normalized_host}:{port}"
        else:
            netloc = normalized_host

        # An empty HTTP path is requested as "/" by HTTP clients.
        path = parts.path or "/"

        normalized = urlunsplit(
            (scheme, netloc, path, parts.query, "")
        )

        if len(normalized) > 2048:
            raise ValueError("Normalized URL exceeds the supported length.")

        return normalized

    except (ValueError, idna.IDNAError) as exc:
        raise ValueError("Invalid URL identity.") from exc


class WebSourceService:
    """Coordinates secure webpage fetching, extraction, and persistence."""

    def __init__(
        self,
        db: Session,
        fetcher: WebFetcher | None = None,
        extractor: HTMLExtractor | None = None,
    ) -> None:
        self.db = db
        self.fetcher = fetcher or WebFetcher()
        self.extractor = extractor or HTMLExtractor()

    def ingest_url(self, url: str) -> WebIngestionResult:
        """Fetch, extract, and persist one publicly accessible webpage."""

        # Network and extraction work happen before the DB transaction.
        fetch_result = self.fetcher.fetch(url)
        extracted = self.extractor.extract(fetch_result.html)

        requested_url = fetch_result.requested_url
        final_url = fetch_result.final_url

        normalized_requested_url = _normalize_url_for_identity(requested_url)
        normalized_final_url = _normalize_url_for_identity(final_url)

        fetched_at = datetime.now(timezone.utc)
        content_hash = hashlib.sha256(
            extracted.text.encode("utf-8")
        ).hexdigest()

        metadata = {
            "content_type": fetch_result.content_type,
            "character_count": len(extracted.text),
        }

        try:
            # Match both the requested URL and the final URL after redirects.
            source_statement = select(WebSource).where(
                or_(
                    WebSource.original_url.in_(
                        {requested_url, normalized_requested_url}
                    ),
                    WebSource.canonical_url.in_(
                        {final_url, normalized_final_url}
                    ),
                )
            )

            matching_sources = self.db.scalars(source_statement).all()

            if len(matching_sources) > 1:
                raise WebSourcePersistenceError(
                    "The requested and final URLs match different web sources."
                )

            if matching_sources:
                web_source = matching_sources[0]
                web_source.canonical_url = normalized_final_url
                web_source.title = extracted.title
                web_source.status = "completed"
                web_source.extraction_metadata = metadata
            else:
                web_source = WebSource(
                    original_url=requested_url,
                    canonical_url=normalized_final_url,
                    title=extracted.title,
                    status="completed",
                    extraction_metadata=metadata,
                )
                self.db.add(web_source)
                self.db.flush()

            # Detect duplicate page records rather than silently choosing one.
            page_statement = select(WebPage).where(
                WebPage.web_source_id == web_source.id,
                WebPage.url.in_({final_url, normalized_final_url}),
            )

            matching_pages = self.db.scalars(page_statement).all()

            if len(matching_pages) > 1:
                raise WebSourcePersistenceError(
                    "Multiple page records match the same web source URL."
                )

            page_values = {
                "url": normalized_final_url,
                "canonical_url": normalized_final_url,
                "title": extracted.title,
                "extracted_text": extracted.text,
                "fetched_at": fetched_at,
                "http_status": fetch_result.status_code,
                "content_hash": content_hash,
                "extraction_metadata": metadata,
            }

            if matching_pages:
                web_page = matching_pages[0]
                for field, value in page_values.items():
                    setattr(web_page, field, value)
            else:
                web_page = WebPage(
                    web_source_id=web_source.id,
                    **page_values,
                )
                self.db.add(web_page)

            self.db.flush()
            self.db.commit()

        except WebSourcePersistenceError:
            self.db.rollback()
            raise

        except SQLAlchemyError as exc:
            self.db.rollback()
            raise WebSourcePersistenceError(
                "Failed to persist web source."
            ) from exc

        except Exception:
            self.db.rollback()
            raise

        return WebIngestionResult(
            web_source=web_source,
            web_page=web_page,
        )
