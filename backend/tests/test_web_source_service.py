
"""Unit tests for WebSourceService ingestion and persistence."""

from types import SimpleNamespace

import httpx
import pytest
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

from app.core.database import Base, create_db_engine, create_session_factory
from app.models.web_source import WebPage, WebSource
from app.services.html_extractor import HTMLExtractionError, HTMLExtractor
from app.services.web_fetcher import (
    BlockedDestinationError,
    WebFetcher,
    WebFetchError,
)
from app.services.web_source_service import (
    WebSourcePersistenceError,
    WebSourceService,
    _normalize_url_for_identity,
)


@pytest.fixture
def db_session(tmp_path):
    """Provide an isolated SQLite session for each test."""
    engine = create_db_engine(
        f"sqlite:///{(tmp_path / 'web_test.db').as_posix()}"
    )
    Base.metadata.create_all(bind=engine)
    session_factory = create_session_factory(engine)
    session = session_factory()

    try:
        yield session
    finally:
        session.close()
        engine.dispose()


def _make_fetcher(html: bytes, status_code: int = 200) -> WebFetcher:
    """Create a fetcher with a deterministic public DNS result."""
    return WebFetcher(
        dns_resolver=lambda _host, _port: ["93.184.216.34"],
        transport=httpx.MockTransport(
            lambda _request: httpx.Response(
                status_code,
                headers={"Content-Type": "text/html; charset=utf-8"},
                content=html,
            )
        ),
    )


class _StaticFetcher:
    """Return a predefined fetch result without making a network request."""

    def __init__(
        self,
        requested_url: str,
        final_url: str,
        html: bytes,
    ):
        self.result = SimpleNamespace(
            requested_url=requested_url,
            final_url=final_url,
            html=html.decode("utf-8"),
            content_type="text/html; charset=utf-8",
            status_code=200,
        )

    def fetch(self, _url):
        return self.result


def _make_service(db_session, html: bytes, fetcher=None):
    """Create a service with a deterministic HTML extractor."""
    return WebSourceService(
        db=db_session,
        fetcher=fetcher or _make_fetcher(html),
        extractor=HTMLExtractor(),
    )


def test_ingest_url_persists_web_source_and_web_page(db_session):
    """Successful ingestion creates source and page records."""
    html = (
        b"<html><head><title>Climate Report</title></head>"
        b"<body><p>CO2 levels rose.</p></body></html>"
    )

    service = _make_service(db_session, html)
    result = service.ingest_url("https://example.com/climate")

    assert result.web_source.original_url == "https://example.com/climate"
    assert result.web_source.canonical_url == "https://example.com/climate"
    assert result.web_source.title == "Climate Report"
    assert result.web_source.status == "completed"

    assert result.web_page.web_source_id == result.web_source.id
    assert result.web_page.url == "https://example.com/climate"
    assert result.web_page.extracted_text == "CO2 levels rose."
    assert result.web_page.http_status == 200
    assert len(result.web_page.content_hash) == 64

    assert len(db_session.scalars(select(WebSource)).all()) == 1
    assert len(db_session.scalars(select(WebPage)).all()) == 1


def test_reingestion_updates_existing_records_without_duplicates(db_session):
    """Re-ingestion updates existing records instead of creating duplicates."""
    service_v1 = _make_service(
        db_session,
        b"<html><title>V1</title><body><p>Version one.</p></body></html>",
    )
    result_v1 = service_v1.ingest_url("https://example.com/doc")

    service_v2 = _make_service(
        db_session,
        b"<html><title>V2</title><body><p>Version two.</p></body></html>",
    )
    result_v2 = service_v2.ingest_url("https://example.com/doc")

    assert result_v2.web_source.id == result_v1.web_source.id
    assert result_v2.web_page.id == result_v1.web_page.id
    assert result_v2.web_source.title == "V2"
    assert result_v2.web_page.extracted_text == "Version two."

    assert len(db_session.scalars(select(WebSource)).all()) == 1
    assert len(db_session.scalars(select(WebPage)).all()) == 1


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        (
            "HTTPS://EXAMPLE.COM:443/document#section",
            "https://example.com/document",
        ),
        (
            "http://EXAMPLE.COM:80/document",
            "http://example.com/document",
        ),
        (
            "https://example.com",
            "https://example.com/",
        ),
        (
            "https://example.com/document?version=2#section",
            "https://example.com/document?version=2",
        ),
        (
            "https://bücher.example/document",
            "https://xn--bcher-kva.example/document",
        ),
    ],
)
def test_url_identity_normalization(url, expected):
    """Equivalent URL forms receive a consistent identity."""
    assert _normalize_url_for_identity(url) == expected


@pytest.mark.parametrize(
    "url",
    [
        "",
        "not-a-url",
        "ftp://example.com/file",
        "https:///missing-host",
        "https://user:password@example.com/",
        "https://example.com:invalid/",
    ],
)
def test_url_identity_rejects_invalid_urls(url):
    """Malformed and unsupported URLs are rejected."""
    with pytest.raises(ValueError):
        _normalize_url_for_identity(url)


def test_equivalent_requested_url_reuses_existing_canonical_source(db_session):
    """A normalized requested URL can match an existing canonical URL."""
    existing = WebSource(
        original_url="https://example.com/old",
        canonical_url="https://example.com/document",
        status="completed",
    )
    db_session.add(existing)
    db_session.commit()

    fetcher = _StaticFetcher(
        requested_url="HTTPS://EXAMPLE.COM:443/document#section",
        final_url="https://example.com/document",
        html=b"<html><title>Updated</title><body><p>New text.</p></body></html>",
    )

    service = _make_service(db_session, b"", fetcher)
    result = service.ingest_url("https://example.com/document")

    assert result.web_source.id == existing.id
    assert result.web_source.title == "Updated"
    assert result.web_page.extracted_text == "New text."

    assert len(db_session.scalars(select(WebSource)).all()) == 1
    assert len(db_session.scalars(select(WebPage)).all()) == 1


def test_redirect_matching_two_sources_raises_conflict(db_session):
    """Requested and final URLs must not silently merge separate sources."""
    requested_source = WebSource(
        original_url="https://example.com/start",
        canonical_url="https://example.com/start",
        status="completed",
    )
    final_source = WebSource(
        original_url="https://example.com/final",
        canonical_url="https://example.com/final",
        status="completed",
    )

    db_session.add_all([requested_source, final_source])
    db_session.commit()

    fetcher = _StaticFetcher(
        requested_url="https://example.com/start",
        final_url="https://example.com/final",
        html=b"<html><body><p>Redirected content.</p></body></html>",
    )
    service = _make_service(db_session, b"", fetcher)

    with pytest.raises(WebSourcePersistenceError):
        service.ingest_url("https://example.com/start")

    assert len(db_session.scalars(select(WebSource)).all()) == 2
    assert db_session.scalars(select(WebPage)).all() == []


def test_blocked_fetch_does_not_persist_records(db_session):
    """A blocked destination must not create database records."""
    service = WebSourceService(
        db=db_session,
        fetcher=WebFetcher(),
        extractor=HTMLExtractor(),
    )

    with pytest.raises(BlockedDestinationError):
        service.ingest_url("http://127.0.0.1/secret")

    assert db_session.scalars(select(WebSource)).all() == []
    assert db_session.scalars(select(WebPage)).all() == []


def test_extraction_failure_does_not_persist_records(db_session):
    """An extraction failure must not create database records."""
    service = _make_service(
        db_session,
        b"<html><body><script>const value = 1;</script></body></html>",
    )

    with pytest.raises(HTMLExtractionError):
        service.ingest_url("https://example.com/empty")

    assert db_session.scalars(select(WebSource)).all() == []
    assert db_session.scalars(select(WebPage)).all() == []


def test_database_failure_rolls_back_and_session_remains_usable(
    db_session,
    monkeypatch,
):
    """A failed commit rolls back and leaves the session usable."""
    service = _make_service(
        db_session,
        b"<html><body><p>Valid text.</p></body></html>",
    )

    def fail_commit():
        raise SQLAlchemyError("Simulated database failure")

    monkeypatch.setattr(db_session, "commit", fail_commit)

    with pytest.raises(WebSourcePersistenceError):
        service.ingest_url("https://example.com/fail")

    assert db_session.scalars(select(WebSource)).all() == []
    assert db_session.scalars(select(WebPage)).all() == []

    # Restore the original commit method before retrying.
    monkeypatch.undo()

    result = service.ingest_url("https://example.com/retry")

    assert result.web_source.status == "completed"
    assert len(db_session.scalars(select(WebSource)).all()) == 1
    assert len(db_session.scalars(select(WebPage)).all()) == 1


def test_http_error_does_not_persist_records(db_session):
    """An unsuccessful HTTP response must not create records."""
    html = b"<html><body><p>Not found.</p></body></html>"

    service = _make_service(
        db_session,
        html,
        fetcher=_make_fetcher(html, status_code=404),
    )

    with pytest.raises(WebFetchError):
        service.ingest_url("https://example.com/missing")

    assert db_session.scalars(select(WebSource)).all() == []
    assert db_session.scalars(select(WebPage)).all() == []
